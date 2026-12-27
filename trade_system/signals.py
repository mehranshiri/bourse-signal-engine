"""Live signals: daily Order sheet, Holdings valuation and live decision report.

`generate_signals` is the composition seam. It gathers inputs and delegates to:

* `TargetPortfolio` for **Target weights**,
* `RiskPolicy` for stops, drawdown rules, caps and costs,
* `LiveState` for the **Protection window**, **Peak equity**, tranche progress and persistence,
* `OrderPlanner` for the **Order** sheet,
* `DeadlinePlan` for the repayment schedule and **Liquidation window**.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd

from .config import Settings
from .deadline import DeadlinePlan
from .factors import composite_scores
from .live_state import LiveState, append_equity_history
from .orders import OrderPlanner, OrderPriority, Reason
from .portfolio import PortfolioSnapshot
from .risk_policy import RiskPolicy
from .target_portfolio import TargetPortfolio
from .trading_calendar import decision_sessions_between, sessions_between
from .universe import classify_etf
from .utils import normalize_symbol


def _market_lookup(market_df: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    if market_df is None or market_df.empty:
        return lookup
    for _, row in market_df.iterrows():
        symbol = normalize_symbol(row.get("symbol"))
        if symbol:
            lookup[symbol] = row.to_dict()
    return lookup


def _price_toman(row: dict[str, Any] | None, fallback_close: float | None, rial_per_toman: float) -> float | None:
    if row:
        for key in ("last_price_rial", "close_price_rial", "prev_close_rial"):
            val = row.get(key)
            if val is not None and pd.notna(val) and float(val) > 0:
                return float(val) / rial_per_toman
    return fallback_close


def build_current_holdings(
    portfolio: PortfolioSnapshot,
    market_df: pd.DataFrame | None,
    close_panel: pd.DataFrame,
    config: Settings,
    as_of: dt.date | None = None,
) -> tuple[pd.DataFrame, float, float]:
    rial_per_toman = config.capital.rial_per_toman
    lookup = _market_lookup(market_df)
    close_ffill = close_panel.ffill() if not close_panel.empty else pd.DataFrame()
    last_date = close_ffill.index[-1] if not close_ffill.empty else None
    rows: list[dict[str, Any]] = []
    for h in portfolio.holdings:
        symbol = normalize_symbol(h.symbol)
        mrow = lookup.get(symbol)
        fallback = (
            float(close_ffill.loc[last_date, symbol])
            if last_date is not None and symbol in close_ffill.columns and pd.notna(close_ffill.loc[last_date, symbol])
            else h.closing_price_toman
        )
        price = _price_toman(mrow, fallback, rial_per_toman) or 0.0
        qty = float(h.quantity)
        value = qty * price if price > 0 else float(h.value_toman)
        sector = str((mrow or {}).get("sector") or h.sector_description or "UNKNOWN")
        is_etf = bool(
            (mrow and ("صندوق" in str(mrow.get("sector", "")) or "صندوق" in str(mrow.get("name", ""))))
        )
        if is_etf:
            sector_eff = f"ETF:{classify_etf(mrow or {})}"
        else:
            sector_eff = sector
        rows.append(
            {
                "symbol": symbol,
                "name": str((mrow or {}).get("name") or h.name),
                "quantity": qty,
                "avg_buy_price_toman": h.avg_buy_price_toman,
                "price_toman": price,
                "value_toman": value,
                "cost_basis_toman": (h.avg_buy_price_toman or 0.0) * qty,
                "pnl_toman": value - (h.avg_buy_price_toman or 0.0) * qty,
                "sector": sector_eff,
                "is_etf": is_etf,
                "tmin_toman": (float(mrow["min_price_rial"]) / rial_per_toman) if mrow and pd.notna(mrow.get("min_price_rial")) else None,
                "tmax_toman": (float(mrow["max_price_rial"]) / rial_per_toman) if mrow and pd.notna(mrow.get("max_price_rial")) else None,
            }
        )
    df = pd.DataFrame(rows)
    stocks_value = float(df["value_toman"].sum()) if not df.empty else 0.0
    cash = float(portfolio.cash_toman)
    total = stocks_value + cash
    if not df.empty and total > 0:
        df["weight"] = df["value_toman"] / total
    else:
        df["weight"] = 0.0
    return df, stocks_value, total


def generate_signals(
    config: Settings,
    panels: dict[str, pd.DataFrame],
    factors: dict[str, pd.DataFrame],
    universe_meta: pd.DataFrame,
    market_df: pd.DataFrame | None,
    portfolio: PortfolioSnapshot,
    weights: dict[str, float] | None = None,
    benchmark: pd.DataFrame | None = None,
    as_of: dt.date | None = None,
    persist_state: bool = False,
    protection_days: int = 14,
    gate_passed: bool = True,
) -> dict[str, Any]:
    as_of = as_of or dt.date.today()
    close_panel = panels["close"]
    if close_panel.empty:
        raise RuntimeError("Price panel is empty; fetch data first")
    eval_ts = pd.Timestamp(close_panel.index[-1])

    if weights is None:
        candidates = config.model.factor_weight_candidates
        weights = dict(candidates[0]) if candidates else {}
    scores_df = composite_scores(factors, weights)
    score_row = scores_df.iloc[-1].dropna().sort_values(ascending=False) if not scores_df.empty else pd.Series(dtype=float)

    target_portfolio = TargetPortfolio(universe_meta, config)
    eligible = target_portfolio.eligibility(panels)
    eligible_row = eligible.iloc[-1] if not eligible.empty and len(eligible.index) > 0 else pd.Series(dtype=bool)
    policy = RiskPolicy(config)
    planner = OrderPlanner(config, policy, target_portfolio)

    holdings_df, stocks_value, total_equity = build_current_holdings(portfolio, market_df, close_panel, config, as_of)
    cash = float(portfolio.cash_toman)

    state = LiveState.load(config)
    peak = state.update_peak(total_equity)
    was_fresh = state.is_fresh
    protection_active = True if was_fresh else state.protection_active(as_of)
    state.ensure_started(as_of, total_equity, protection_days)
    if not was_fresh and as_of.isoformat() >= str(state.protection_until or ""):
        protection_active = False

    deadline_plan = DeadlinePlan.from_settings(config, as_of)
    liquidation_mode = deadline_plan.liquidation_mode
    repayment_plan = deadline_plan.to_dict(cash)

    benchmark_symbol = config.backtest.benchmark_symbol
    benchmark_close = (
        benchmark.get(benchmark_symbol)
        if benchmark is not None and benchmark_symbol in benchmark
        else None
    )
    regime_caps = policy.regime_caps(benchmark_close)
    equity_caps = policy.equity_cap_series(benchmark_close)
    regime_cap = float(regime_caps.iloc[-1]) if not regime_caps.empty else 1.0
    min_cash_pct = policy.min_cash_pct
    equity_cap = float(equity_caps.iloc[-1]) if not equity_caps.empty else 1.0 - min_cash_pct
    max_position_pct = config.target.max_position_pct
    max_sector_pct = config.target.max_sector_pct

    # Stop levels and mandatory risk sells.
    holding_rows: list[dict[str, Any]] = []
    mandatory_sells: dict[str, dict[str, Any]] = {}

    def schedule_sell(symbol: str, target_qty: float, priority: int, reason: str) -> None:
        existing = mandatory_sells.get(symbol)
        if existing is None:
            mandatory_sells[symbol] = {"reason": reason, "target_qty": float(target_qty), "priority": int(priority)}
            return
        existing_qty = float(existing.get("target_qty", 0.0))
        new_qty = float(target_qty)
        if new_qty < existing_qty - 1e-9 or (
            abs(new_qty - existing_qty) <= 1e-9 and priority < int(existing.get("priority", 99))
        ):
            mandatory_sells[symbol] = {"reason": reason, "target_qty": new_qty, "priority": int(priority)}

    atr_all = policy.atr_panel(panels)
    market_lookup = _market_lookup(market_df)
    for _, row in holdings_df.iterrows():
        symbol = str(row["symbol"])
        atr_series = atr_all[symbol] if symbol in atr_all.columns else None
        stop = policy.stop_level(panels["close"].get(symbol), atr_series)
        high, atr, stop_level = (stop.high, stop.atr, stop.level) if stop else (None, None, None)
        stop_hit = stop_level is not None and float(row["price_toman"]) > 0 and float(row["price_toman"]) <= stop_level
        holding_rows.append(
            {
                **row.to_dict(),
                "score": float(score_row.get(symbol, np.nan)) if symbol in score_row.index else np.nan,
                "trailing_high_toman": high,
                "atr_toman": atr,
                "stop_level_toman": stop_level,
                "stop_hit": bool(stop_hit),
            }
        )
        if stop_hit:
            schedule_sell(symbol, 0.0, OrderPriority.TRAILING_STOP, Reason.TRAILING_STOP)

    # Drawdown rules shared with the simulator through the Risk policy.
    exposure = max(0.0, (total_equity - cash) / total_equity) if total_equity > 0 else 0.0
    risk_state = policy.equity_risk(total_equity, peak, exposure)
    risk_flags = {
        "drawdown": risk_state.drawdown,
        "peak_equity_toman": peak,
        "halt_new_buys": risk_state.halt_new_buys,
        "reduce_risk": risk_state.reduce_risk,
        "hard_stop": risk_state.hard_stop,
        "gate_failed": not gate_passed,
    }
    if risk_state.hard_stop:
        for _, row in holdings_df.iterrows():
            schedule_sell(str(row["symbol"]), 0.0, OrderPriority.HARD_DRAWDOWN_STOP, Reason.HARD_DRAWDOWN_STOP)
        liquidation_mode = True

    # Drawdown reduce-risk: trim all positions proportionally to the target exposure.
    if risk_state.target_exposure is not None and not risk_state.hard_stop and total_equity > 0 and exposure > 0:
        scale = min(1.0, risk_state.target_exposure / exposure)
        if scale < 1.0:
            for _, row in holdings_df.iterrows():
                target_qty = math.floor(float(row["quantity"]) * scale)
                schedule_sell(
                    str(row["symbol"]),
                    float(target_qty),
                    OrderPriority.RISK_TRIM,
                    Reason.DRAWDOWN_REDUCE_RISK,
                )

    # Position and sector caps are enforced at Decision sessions by the Order planner.

    # After mandatory sells, compute projected cash.
    cash_after_mandatory = cash
    for _, row in holdings_df.iterrows():
        symbol = str(row["symbol"])
        if symbol in mandatory_sells:
            sell_qty = max(0.0, float(row["quantity"]) - float(mandatory_sells[symbol]["target_qty"]))
            cash_after_mandatory += sell_qty * float(row["price_toman"]) * policy.sell_cost_factor

    # Decision cadence: every N weeks on the decision weekday, counted in Sessions.
    rebalance_every_n = max(1, config.backtest.rebalance_every_n_weeks)
    decision_weekday = config.backtest.rebalance_decision_weekday
    last_decision_date = state.last_decision()
    if last_decision_date is None:
        is_decision = True
    else:
        is_decision = (
            as_of.weekday() == decision_weekday
            and decision_sessions_between(close_panel.index, last_decision_date, as_of, decision_weekday)
            >= rebalance_every_n
        )

    # Target allocation (top-ranked, caps respected).
    if risk_flags["hard_stop"] or liquidation_mode or not gate_passed or not is_decision:
        target_weights: dict[str, float] = {}
    elif risk_flags["halt_new_buys"]:
        target_weights = {}
    else:
        held_symbols = (
            set(holdings_df["symbol"].astype(str)) if "symbol" in holdings_df.columns else set()
        )
        target_weights = target_portfolio.select(
            score_row,
            eligible_row,
            equity_cap,
            current_holdings=held_symbols,
        )

    post_mandatory_qty = planner.post_mandatory_qty(holdings_df, mandatory_sells)
    current_stock_after_mandatory = float(
        sum(
            post_mandatory_qty.get(str(row["symbol"]), 0.0) * float(row["price_toman"])
            for _, row in holdings_df.iterrows()
        )
    )
    deployable_cash = max(0.0, cash_after_mandatory - min_cash_pct * total_equity)
    max_stock_value = equity_cap * total_equity
    deployable_cash = min(deployable_cash, max(0.0, max_stock_value - current_stock_after_mandatory))
    if risk_flags["halt_new_buys"] or risk_flags["hard_stop"] or liquidation_mode or not gate_passed:
        deployable_cash = 0.0

    # Staged deployment of the investable cash (for example 50% now, 50% after five Sessions).
    deployment_plan: dict[str, Any] = {"active": False}
    tranches = list(config.capital.deployment_tranches)
    interval_sessions = config.capital.deployment_interval_sessions
    if tranches and deployable_cash > 0:
        dep_state = state.deployment
        if "base_deployable_toman" not in dep_state:
            dep_state["base_deployable_toman"] = float(deployable_cash)
            dep_state["tranche_index"] = 0
            dep_state["last_tranche_date"] = None
        index = int(dep_state.get("tranche_index", 0))
        if index < len(tranches):
            base = float(dep_state.get("base_deployable_toman", deployable_cash))
            last_date_str = dep_state.get("last_tranche_date")
            sessions_since = None
            if last_date_str:
                try:
                    last_date = dt.date.fromisoformat(str(last_date_str))
                    sessions_since = sessions_between(close_panel.index, last_date, as_of)
                except ValueError:
                    sessions_since = None
            ready = last_date_str is None or sessions_since is None or sessions_since >= interval_sessions
            if ready:
                if index == len(tranches) - 1:
                    allowed = deployable_cash
                else:
                    allowed = min(deployable_cash, base * float(tranches[index]))
                deployable_cash = max(0.0, allowed)
                deployment_plan = {
                    "active": True,
                    "tranche_index": index + 1,
                    "tranche_count": len(tranches),
                    "tranche_fraction": float(tranches[index]),
                    "tranche_amount_toman": deployable_cash,
                    "base_deployable_toman": base,
                    "sessions_until_next": 0,
                    "last_tranche_date": last_date_str,
                }
            else:
                deployable_cash = 0.0
                deployment_plan = {
                    "active": True,
                    "tranche_index": index + 1,
                    "tranche_count": len(tranches),
                    "base_deployable_toman": base,
                    "sessions_until_next": max(0, interval_sessions - int(sessions_since or 0)),
                    "last_tranche_date": last_date_str,
                }

    rebalance_active = (
        is_decision
        and not protection_active
        and not risk_flags["halt_new_buys"]
        and not risk_flags["hard_stop"]
        and not liquidation_mode
        and gate_passed
    )
    orders = planner.plan(
        holdings_df=holdings_df,
        market_lookup=market_lookup,
        atr_all=atr_all,
        score_row=score_row,
        mandatory_sells=mandatory_sells,
        target_weights=target_weights,
        total_equity=total_equity,
        deployable_cash=deployable_cash,
        protection_active=protection_active,
        rebalance=rebalance_active,
        close_panel=close_panel,
    )

    # Optional cleanup suggestion for tiny weak positions during protection.
    cleanup_candidates = []
    if protection_active:
        for _, row in holdings_df.iterrows():
            symbol = str(row["symbol"])
            weight = float(row["value_toman"]) / total_equity if total_equity > 0 else 0.0
            score = float(row.get("score", np.nan)) if pd.notna(row.get("score")) else np.nan
            if weight < config.risk.small_position_pct and pd.notna(score) and score < 0.5:
                cleanup_candidates.append(
                    {
                        "symbol": symbol,
                        "weight": weight,
                        "score": score,
                        "reason": "below_2pct_and_weak_score",
                    }
                )

    # Repayment liquidation plan.
    if liquidation_mode:
        sell_plan, projected_cash = deadline_plan.sell_plan(
            holdings_df, score_row, mandatory_sells, cash_after_mandatory
        )
        repayment_plan["sell_plan"] = sell_plan
        repayment_plan["projected_cash_after_plan_toman"] = projected_cash

    orders_df = pd.DataFrame(orders)
    if not orders_df.empty:
        orders_df = orders_df.sort_values(["priority", "action", "symbol"], ascending=[True, True, True]).reset_index(drop=True)
    else:
        orders_df = pd.DataFrame(
            columns=["symbol", "name", "action", "priority", "quantity", "price_ref_toman", "estimated_value_toman", "estimated_cost_toman", "reason"]
        )

    if persist_state and deployment_plan.get("active") and any(order.get("action") == "BUY" for order in orders):
        dep_state = state.deployment
        dep_state["tranche_index"] = int(deployment_plan.get("tranche_index", 1))
        dep_state["last_tranche_date"] = as_of.isoformat()

    holdings_out = pd.DataFrame(holding_rows)
    if not holdings_out.empty:
        holdings_out = holdings_out.sort_values("value_toman", ascending=False).reset_index(drop=True)

    sector_weights = (
        holdings_out.groupby("sector")["value_toman"].sum().div(total_equity).sort_values(ascending=False).to_dict()
        if not holdings_out.empty and total_equity > 0
        else {}
    )

    result = {
        "as_of": as_of.isoformat(),
        "evaluation_date": str(eval_ts.date()),
        "weights": weights,
        "portfolio": {
            "stocks_value_toman": stocks_value,
            "cash_toman": cash,
            "total_equity_toman": total_equity,
            "drawdown": risk_state.drawdown,
            "peak_equity_toman": peak,
            "sector_weights": sector_weights,
        },
        "market_regime": {"equity_cap": equity_cap, "benchmark_regime_cap": regime_cap},
        "risk": risk_flags,
        "risk_thresholds": {
            "halt_new_buys": config.risk.drawdown_halt_new_buys,
            "reduce_risk": config.risk.drawdown_reduce_risk,
            "hard_stop": config.risk.drawdown_hard_stop,
            "reduce_risk_target_exposure": config.risk.reduce_risk_target_exposure,
            "min_cash_pct": min_cash_pct,
        },
        "protection_active": protection_active,
        "decision": {
            "is_decision": is_decision,
            "last_decision_date": last_decision_date.isoformat() if last_decision_date else None,
            "rebalance_every_n_weeks": rebalance_every_n,
            "decision_weekday": decision_weekday,
        },
        "deadline": repayment_plan,
        "deployment_plan": deployment_plan,
        "orders": orders_df.to_dict(orient="records"),
        "holdings": holdings_out.to_dict(orient="records"),
        "cleanup_candidates": cleanup_candidates,
        "top_scores": [
            {"symbol": str(s), "score": float(v)}
            for s, v in score_row.head(25).items()
        ],
        "state": state.to_dict(),
        "state_path": str(config.resolve_path("data/state/live_state.json")),
    }
    if persist_state:
        if is_decision and gate_passed and not risk_flags["hard_stop"] and not liquidation_mode:
            state.last_decision_date = as_of.isoformat()
        state.save(config)
        append_equity_history(config, as_of, total_equity, cash, stocks_value)
    return result
