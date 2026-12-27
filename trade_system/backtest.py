from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import Settings
from .factors import composite_scores
from .orders import Reason
from .risk_policy import RiskPolicy
from .target_portfolio import TargetPortfolio
from .trading_calendar import decision_sessions_between


@dataclass
class WalkForwardWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass
class SimResult:
    equity: pd.Series
    trades: pd.DataFrame
    picks: pd.DataFrame
    stopped: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


def generate_windows(config: Settings) -> list[WalkForwardWindow]:
    start = pd.Timestamp(config.backtest.start_date)
    end = pd.Timestamp(config.backtest.end_date)
    train_months = config.backtest.train_months
    test_months = config.backtest.test_months
    windows: list[WalkForwardWindow] = []
    cursor = start + pd.DateOffset(months=train_months)
    while cursor < end:
        test_end = min(cursor + pd.DateOffset(months=test_months), end)
        windows.append(
            WalkForwardWindow(
                train_start=cursor - pd.DateOffset(months=train_months),
                train_end=cursor,
                test_start=cursor,
                test_end=test_end,
            )
        )
        cursor = cursor + pd.DateOffset(months=test_months)
    return windows


def _try_trade_price(open_row: pd.Series, volume_row: pd.Series, symbol: str) -> float | None:
    if symbol not in open_row.index:
        return None
    price = open_row.get(symbol)
    volume = volume_row.get(symbol) if symbol in volume_row.index else np.nan
    if pd.isna(price) or price <= 0:
        return None
    if pd.notna(volume) and volume <= 0:
        return None
    return float(price)


def simulate_window(
    panels: dict[str, pd.DataFrame],
    scores: pd.DataFrame,
    eligible: pd.DataFrame,
    universe_meta: pd.DataFrame,
    config: Settings,
    start: pd.Timestamp,
    end: pd.Timestamp,
    benchmark_close: pd.Series | None,
) -> SimResult:
    close = panels["close"].astype(float).ffill()
    open_ = panels["open"].astype(float)
    volume = panels.get("volume", pd.DataFrame(index=close.index)).astype(float)
    all_dates = close.index
    sim_dates = all_dates[(all_dates >= start) & (all_dates <= end)]
    if len(sim_dates) == 0:
        return SimResult(pd.Series(dtype=float), pd.DataFrame(), pd.DataFrame())

    target_portfolio = TargetPortfolio(universe_meta, config)
    policy = RiskPolicy(config)
    decision_weekday = config.backtest.rebalance_decision_weekday
    buy_cost_factor = policy.buy_cost_factor
    sell_cost_factor = policy.sell_cost_factor
    min_cash_pct = policy.min_cash_pct
    rebalance_every_n = max(1, config.backtest.rebalance_every_n_weeks)
    min_trade_weight_diff = config.target.min_trade_weight_diff
    equity_caps = policy.equity_cap_series(benchmark_close)
    stop_levels = policy.stop_panel(panels) if config.backtest.trailing_stops else None

    cash = 1.0
    holdings: dict[str, float] = {}
    equity_records: dict[pd.Timestamp, float] = {}
    trades: list[dict[str, Any]] = []
    pick_records: list[dict[str, Any]] = []
    open_picks: list[dict[str, Any]] = []
    pending_target: dict[str, float] | None = None
    pending_meta: dict[str, Any] = {}
    pending_liquidation = False
    pending_stop_sells: set[str] = set()
    stopped = False
    peak_equity = 1.0
    last_decision_date: pd.Timestamp | None = None
    daily_stats: list[dict[str, Any]] = []

    def mark_equity(date: pd.Timestamp, price_row: pd.Series) -> float:
        value = cash
        for symbol, shares in holdings.items():
            px = price_row.get(symbol, np.nan)
            if pd.isna(px):
                px = 0.0
            value += shares * float(px)
        return value

    def close_pick(pick: dict[str, Any], exit_date: pd.Timestamp, exit_price: float) -> None:
        entry = float(pick["entry_price"])
        net_return = (exit_price * sell_cost_factor) / (entry * buy_cost_factor) - 1.0
        rec = dict(pick)
        rec["exit_date"] = exit_date
        rec["exit_price"] = exit_price
        rec["net_return"] = net_return
        rec["hit"] = net_return > 0
        pick_records.append(rec)

    def execute_pending(date: pd.Timestamp) -> None:
        nonlocal cash, holdings, pending_target, pending_meta, pending_liquidation, stopped, open_picks, pending_stop_sells
        if pending_target is None and not pending_liquidation and not pending_stop_sells:
            return
        open_row = open_.loc[date]
        volume_row = volume.loc[date]
        sold_prices: dict[str, float] = {}
        bought_prices: dict[str, float] = {}

        # 1) Trailing-stop sells scheduled at the previous close.
        remaining_stops: set[str] = set()
        for symbol in list(pending_stop_sells):
            shares = holdings.get(symbol, 0.0)
            if shares <= 1e-12:
                continue
            price = _try_trade_price(open_row, volume_row, symbol)
            if price is None:
                remaining_stops.add(symbol)
                continue
            gross = shares * price
            proceeds = gross * sell_cost_factor
            cash += proceeds
            holdings.pop(symbol, None)
            sold_prices[symbol] = price
            trades.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "side": "SELL",
                    "shares": shares,
                    "price": price,
                    "gross_value": gross,
                    "cost": gross - proceeds,
                    "reason": Reason.TRAILING_STOP,
                }
            )
        pending_stop_sells = remaining_stops

        if pending_target is None and not pending_liquidation:
            for pick in list(open_picks):
                symbol = pick["symbol"]
                if symbol not in holdings and symbol in sold_prices:
                    close_pick(pick, date, sold_prices[symbol])
                    open_picks.remove(pick)
            return

        target = {} if pending_liquidation else (pending_target or {})
        # Mark total equity at open for sizing.
        equity_open = cash
        for symbol, shares in holdings.items():
            px = open_row.get(symbol, np.nan)
            if pd.isna(px):
                px = close.loc[date].get(symbol, 0.0)
            equity_open += shares * float(px)
        # Sells first.
        all_symbols = set(holdings) | set(target)
        for symbol in list(all_symbols):
            current_shares = holdings.get(symbol, 0.0)
            price = _try_trade_price(open_row, volume_row, symbol)
            target_weight = target.get(symbol, 0.0)
            if price is None:
                continue
            current_weight = current_shares * price / equity_open if equity_open > 0 else 0.0
            if (
                min_trade_weight_diff > 0
                and current_shares > 0
                and target_weight > 0
                and abs(target_weight - current_weight) < min_trade_weight_diff
            ):
                continue
            target_value = target_weight * equity_open
            # The simulation uses a unit equity base (1.0) while prices are in Toman, so shares
            # must stay fractional; integer rounding would always produce zero-share orders.
            target_shares = target_value / price if target_value > 0 else 0.0
            if current_shares > target_shares + 1e-9:
                sell_shares = current_shares - target_shares
                gross = sell_shares * price
                proceeds = gross * sell_cost_factor
                cash += proceeds
                holdings[symbol] = current_shares - sell_shares
                if holdings[symbol] <= 1e-9:
                    holdings.pop(symbol, None)
                    sold_prices[symbol] = price
                trades.append(
                    {
                        "date": date,
                        "symbol": symbol,
                        "side": "SELL",
                        "shares": sell_shares,
                        "price": price,
                        "gross_value": gross,
                        "cost": gross - proceeds,
                        "reason": pending_meta.get("reason", "rebalance"),
                    }
                )
        # Buys: obey available cash.
        buy_orders = []
        for symbol in list(target.keys()):
            current_shares = holdings.get(symbol, 0.0)
            price = _try_trade_price(open_row, volume_row, symbol)
            if price is None:
                continue
            current_weight = current_shares * price / equity_open if equity_open > 0 else 0.0
            if (
                min_trade_weight_diff > 0
                and current_shares > 0
                and abs(target[symbol] - current_weight) < min_trade_weight_diff
            ):
                continue
            target_shares = target[symbol] * equity_open / price
            if target_shares > current_shares + 1e-9:
                buy_orders.append((symbol, target_shares - current_shares, price))
        if buy_orders:
            total_cost = sum(sh * px * buy_cost_factor for _, sh, px in buy_orders)
            scale = min(1.0, cash / total_cost) if total_cost > 0 else 0.0
            for symbol, shares, price in buy_orders:
                buy_shares = shares * scale
                if buy_shares <= 0:
                    continue
                gross = buy_shares * price
                cost = gross * buy_cost_factor
                if cost > cash + 1e-9:
                    continue
                was_flat = holdings.get(symbol, 0.0) <= 1e-9
                cash -= cost
                holdings[symbol] = holdings.get(symbol, 0.0) + buy_shares
                if was_flat:
                    bought_prices[symbol] = price
                trades.append(
                    {
                        "date": date,
                        "symbol": symbol,
                        "side": "BUY",
                        "shares": buy_shares,
                        "price": price,
                        "gross_value": gross,
                        "cost": cost - gross,
                        "reason": pending_meta.get("reason", "rebalance"),
                    }
                )

        # 2) Position-level accuracy tracking: one pick per holding period, costs charged once.
        for pick in list(open_picks):
            symbol = pick["symbol"]
            if symbol in holdings:
                continue
            fallback = open_row.get(symbol, close.loc[date].get(symbol, np.nan))
            exit_price = sold_prices.get(symbol, fallback)
            if pd.isna(exit_price):
                continue
            close_pick(pick, date, float(exit_price))
            open_picks.remove(pick)
        picked_symbols = {p["symbol"] for p in open_picks}
        for symbol, shares in holdings.items():
            if shares <= 1e-12 or symbol in picked_symbols:
                continue
            fallback = open_row.get(symbol, close.loc[date].get(symbol, np.nan))
            entry_price = bought_prices.get(symbol, fallback)
            if pd.isna(entry_price):
                continue
            open_picks.append(
                {
                    "decision_date": pending_meta.get("decision_date", date),
                    "exec_date": date,
                    "symbol": symbol,
                    "score": pending_meta.get("scores", {}).get(symbol),
                    "weight": target.get(symbol, 0.0),
                    "entry_price": float(entry_price),
                }
            )
        pending_target = None
        pending_meta = {}
        pending_liquidation = False

    for date in sim_dates:
        execute_pending(date)
        close_row = close.loc[date]
        equity = mark_equity(date, close_row)
        equity_records[date] = equity
        peak_equity = max(peak_equity, equity)
        drawdown = 1.0 - equity / peak_equity if peak_equity > 0 else 0.0
        daily_stats.append(
            {
                "date": date,
                "equity": equity,
                "cash": cash,
                "exposure": (equity - cash) / equity if equity > 0 else 0.0,
                "holdings": len(holdings),
            }
        )

        if stopped:
            continue

        exposure = (equity - cash) / equity if equity > 0 else 0.0
        risk_state = policy.equity_risk(equity, peak_equity, exposure)

        if risk_state.hard_stop:
            pending_liquidation = True
            pending_target = {}
            pending_meta = {"decision_date": date, "reason": Reason.HARD_DRAWDOWN_STOP, "scores": {}}
            stopped = True
            continue

        if stop_levels is not None and holdings:
            for symbol in list(holdings):
                if symbol not in stop_levels.columns:
                    continue
                stop = stop_levels.at[date, symbol] if date in stop_levels.index else np.nan
                px = close_row.get(symbol, np.nan)
                if pd.notna(stop) and pd.notna(px) and float(px) <= float(stop):
                    pending_stop_sells.add(symbol)

        # Drawdown reduce-risk is checked daily (matching the live signals).
        if risk_state.target_exposure is not None and pending_target is None and not pending_liquidation:
            scale = min(1.0, risk_state.target_exposure / exposure)
            current_weights: dict[str, float] = {}
            for symbol, shares in holdings.items():
                if symbol in pending_stop_sells:
                    continue
                px = close_row.get(symbol, np.nan)
                if pd.notna(px) and equity > 0:
                    current_weights[symbol] = (shares * float(px) / equity) * scale
            pending_target = current_weights
            pending_meta = {"decision_date": date, "reason": Reason.DRAWDOWN_REDUCE_RISK, "scores": {}}

        if int(date.weekday()) == decision_weekday:
            if pending_target is not None or pending_liquidation:
                continue
            if (
                last_decision_date is not None
                and decision_sessions_between(close.index, last_decision_date, date, decision_weekday)
                < rebalance_every_n
            ):
                continue
            last_decision_date = date
            score_row = scores.loc[date] if date in scores.index else pd.Series(dtype=float)
            eligible_row = eligible.loc[date] if date in eligible.index else pd.Series(dtype=bool)
            if risk_state.halt_new_buys:
                # Stop new buys; keep existing holdings as-is.
                pending_target = None
                pending_meta = {}
            else:
                equity_cap = float(equity_caps.get(date, 1.0 - min_cash_pct))
                stop_exclude = set(pending_stop_sells)
                target = target_portfolio.select(
                    score_row,
                    eligible_row,
                    equity_cap,
                    current_holdings=set(holdings) - stop_exclude,
                )
                if stop_exclude:
                    target = {s: w for s, w in target.items() if s not in stop_exclude}
                pending_target = target
                pending_meta = {
                    "decision_date": date,
                    "reason": Reason.REBALANCE,
                    "scores": {s: float(score_row.get(s, np.nan)) for s in target},
                }

    # Close remaining open picks at last close for accuracy accounting.
    last_date = sim_dates[-1]
    last_close = close.loc[last_date]
    for pick in open_picks:
        px_exit = last_close.get(pick["symbol"], np.nan)
        if pd.isna(px_exit):
            continue
        entry = pick["entry_price"]
        net_return = (float(px_exit) * sell_cost_factor) / (entry * buy_cost_factor) - 1.0
        rec = dict(pick)
        rec["exit_date"] = last_date
        rec["exit_price"] = float(px_exit)
        rec["net_return"] = net_return
        rec["hit"] = net_return > 0
        pick_records.append(rec)

    equity_series = pd.Series(equity_records).sort_index()
    return SimResult(
        equity=equity_series,
        trades=pd.DataFrame(trades),
        picks=pd.DataFrame(pick_records),
        stopped=stopped,
        meta={"daily": pd.DataFrame(daily_stats)},
    )


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_peak = equity.cummax()
    dd = 1.0 - equity / running_peak
    return float(dd.max())


def annualized_return(equity: pd.Series, periods_per_year: float = 252.0) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return 0.0
    years = max((len(equity) - 1) / periods_per_year, 1e-9)
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def sharpe_ratio(returns: pd.Series) -> float:
    returns = returns.dropna()
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    return float((returns.mean() / returns.std()) * np.sqrt(252.0))


def _window_diagnostics(daily: pd.DataFrame | None, trades: pd.DataFrame | None) -> dict[str, Any]:
    if daily is None or daily.empty:
        return {}
    equity = daily["equity"].astype(float)
    mean_equity = float(equity.mean()) if len(equity) else 0.0
    cash_ratio = (daily["cash"].astype(float) / equity.where(equity > 0)).fillna(0.0)
    cost = 0.0
    reasons = pd.Series(dtype=str)
    if trades is not None and not trades.empty:
        if "cost" in trades.columns:
            cost = float(pd.to_numeric(trades["cost"], errors="coerce").fillna(0.0).sum())
        if "reason" in trades.columns:
            reasons = trades["reason"].astype(str)
    return {
        "days": int(len(daily)),
        "avg_exposure": float(daily["exposure"].astype(float).mean()),
        "avg_cash_pct": float(cash_ratio.mean()),
        "avg_holdings": float(daily["holdings"].astype(float).mean()),
        "cost_sum": cost,
        "cost_drag": cost / mean_equity if mean_equity > 0 else 0.0,
        "trades_count": int(len(trades)) if trades is not None else 0,
        "stop_sell_count": int((reasons == Reason.TRAILING_STOP).sum()) if len(reasons) else 0,
        "reduce_risk_trades": int((reasons == Reason.DRAWDOWN_REDUCE_RISK).sum()) if len(reasons) else 0,
        "hard_stop_trades": int((reasons == Reason.HARD_DRAWDOWN_STOP).sum()) if len(reasons) else 0,
    }


def _aggregate_diagnostics(window_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [w.get("diagnostics", {}) for w in window_summaries if w.get("diagnostics")]
    if not rows:
        return {}
    total_days = sum(int(r.get("days", 0)) for r in rows)
    if total_days <= 0:
        return {}
    return {
        "avg_exposure": sum(float(r.get("avg_exposure", 0.0)) * int(r.get("days", 0)) for r in rows) / total_days,
        "avg_cash_pct": sum(float(r.get("avg_cash_pct", 0.0)) * int(r.get("days", 0)) for r in rows) / total_days,
        "avg_holdings": sum(float(r.get("avg_holdings", 0.0)) * int(r.get("days", 0)) for r in rows) / total_days,
        "cost_drag": float(sum(float(r.get("cost_drag", 0.0)) for r in rows)),
        "trades_count": int(sum(int(r.get("trades_count", 0)) for r in rows)),
        "stop_sell_count": int(sum(int(r.get("stop_sell_count", 0)) for r in rows)),
        "reduce_risk_trades": int(sum(int(r.get("reduce_risk_trades", 0)) for r in rows)),
        "hard_stop_trades": int(sum(int(r.get("hard_stop_trades", 0)) for r in rows)),
    }


def evaluate_gate(
    oos_equity: pd.Series,
    oos_benchmark: pd.Series,
    pick_returns: pd.Series,
    window_summaries: list[dict[str, Any]],
    config: Settings,
) -> dict[str, Any]:
    equity = oos_equity.dropna()
    bench = oos_benchmark.reindex(equity.index).ffill()
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0) if len(equity) > 1 else 0.0
    bench_valid = bench.dropna()
    benchmark_available = len(bench_valid) > 1
    bench_return = float(bench_valid.iloc[-1] / bench_valid.iloc[0] - 1.0) if benchmark_available else 0.0
    ann_return = annualized_return(equity)
    vol = float(equity.pct_change().dropna().std() * np.sqrt(252.0)) if len(equity) > 2 else 0.0
    mdd = max_drawdown(equity)
    hit_rate = float((pick_returns > 0).mean()) if len(pick_returns) > 0 else 0.0
    rolling_3m = equity.pct_change(63).dropna()
    median_roll_3m = float(rolling_3m.median()) if len(rolling_3m) else 0.0
    frac_ge_target = float((rolling_3m >= config.goal.target_return).mean()) if len(rolling_3m) else 0.0

    hard_dd = config.gate.hard_drawdown_gate
    min_hit_rate = config.gate.min_hit_rate
    min_median_3m = config.gate.min_median_3m_return
    cash_annual = config.gate.cash_benchmark_annual_return
    oos_days = max((equity.index[-1] - equity.index[0]).days, 0) if len(equity) > 1 else 0
    cash_return = (1.0 + cash_annual) ** (oos_days / 365.0) - 1.0 if cash_annual > 0 else 0.0

    last_three = window_summaries[-3:]
    stability_ok = (
        sum(
            1
            for w in last_three
            if float(w.get("return", 0.0)) > 0 and float(w.get("max_drawdown", 0.0)) <= hard_dd + 1e-9
        )
        >= 2
    )
    checks = {
        "positive_return": total_return > 0,
        "beats_cash_benchmark": total_return > cash_return,
        "drawdown_within_limit": mdd <= hard_dd + 1e-9,
        "hit_rate_ok": hit_rate >= min_hit_rate,
        "median_3m_ok": median_roll_3m >= min_median_3m,
        "stability_last3_ok": stability_ok,
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "total_return": total_return,
        "annualized_return": ann_return,
        "benchmark_return": bench_return,
        "benchmark_available": benchmark_available,
        "cash_benchmark_return": cash_return,
        "cash_benchmark_annual_return": cash_annual,
        "excess_return": total_return - bench_return,
        "excess_vs_cash": total_return - cash_return,
        "volatility": vol,
        "sharpe": sharpe_ratio(equity.pct_change()),
        "max_drawdown": mdd,
        "hit_rate": hit_rate,
        "picks_count": int(len(pick_returns)),
        "rolling_3m_median": median_roll_3m,
        "rolling_3m_fraction_ge_target": frac_ge_target,
        "rolling_3m_windows": int(len(rolling_3m)),
        "stability_last3_ok": stability_ok,
        "min_hit_rate": min_hit_rate,
        "min_median_3m_return": min_median_3m,
        "hard_drawdown_gate": hard_dd,
    }


def run_walk_forward(
    panels: dict[str, pd.DataFrame],
    factors: dict[str, pd.DataFrame],
    universe_meta: pd.DataFrame,
    benchmark: pd.DataFrame,
    config: Settings,
) -> dict[str, Any]:
    candidates = [dict(weights) for weights in config.model.factor_weight_candidates]
    if not candidates:
        raise ValueError("No factor_weight_candidates configured")
    eligible = TargetPortfolio(universe_meta, config).eligibility(panels)
    scores_by_candidate = [composite_scores(factors, weights) for weights in candidates]
    benchmark_symbol = config.backtest.benchmark_symbol
    bench_primary = (
        benchmark.get(benchmark_symbol)
        if benchmark is not None and benchmark_symbol in benchmark
        else None
    )
    windows = generate_windows(config)
    if not windows:
        raise ValueError("No walk-forward windows generated; check backtest dates and window sizes")

    window_summaries: list[dict[str, Any]] = []
    oos_returns: list[pd.Series] = []
    all_picks: list[pd.DataFrame] = []
    all_trades: list[pd.DataFrame] = []

    for window in windows:
        best_idx = 0
        best_objective = -np.inf
        for idx, scores in enumerate(scores_by_candidate):
            train_res = simulate_window(
                panels, scores, eligible, universe_meta, config, window.train_start, window.train_end, bench_primary
            )
            if train_res.equity.empty:
                continue
            ann = annualized_return(train_res.equity)
            mdd = max_drawdown(train_res.equity)
            objective = ann / max(mdd, 0.02)
            if objective > best_objective:
                best_objective = objective
                best_idx = idx
        chosen_weights = candidates[best_idx]
        test_res = simulate_window(
            panels,
            scores_by_candidate[best_idx],
            eligible,
            universe_meta,
            config,
            window.test_start,
            window.test_end,
            bench_primary,
        )
        if test_res.equity.empty:
            continue
        test_ret_series = test_res.equity.pct_change().fillna(0.0)
        oos_returns.append(test_ret_series)
        if not test_res.picks.empty:
            all_picks.append(test_res.picks)
        if not test_res.trades.empty:
            all_trades.append(test_res.trades)
        bench_slice = bench_primary.reindex(test_res.equity.index).ffill() if bench_primary is not None else None
        bench_return = (
            float(bench_slice.iloc[-1] / bench_slice.iloc[0] - 1.0)
            if bench_slice is not None and bench_slice.notna().sum() > 1
            else 0.0
        )
        strat_return = float(test_res.equity.iloc[-1] / test_res.equity.iloc[0] - 1.0)
        window_summaries.append(
            {
                "train_start": str(window.train_start.date()),
                "train_end": str(window.train_end.date()),
                "test_start": str(window.test_start.date()),
                "test_end": str(window.test_end.date()),
                "chosen_weights": chosen_weights,
                "train_objective": float(best_objective),
                "return": strat_return,
                "benchmark_return": bench_return,
                "excess_return": strat_return - bench_return,
                "beats_benchmark": strat_return > bench_return,
                "max_drawdown": max_drawdown(test_res.equity),
                "stopped": test_res.stopped,
                "diagnostics": _window_diagnostics(test_res.meta.get("daily"), test_res.trades),
            }
        )

    if not oos_returns:
        raise RuntimeError("Walk-forward produced no out-of-sample returns")
    oos_return_series = pd.concat(oos_returns).sort_index()
    oos_return_series = oos_return_series[~oos_return_series.index.duplicated(keep="last")]
    oos_equity = (1.0 + oos_return_series).cumprod()
    if bench_primary is not None:
        bench_ret = bench_primary.pct_change().reindex(oos_return_series.index).fillna(0.0)
        oos_benchmark = (1.0 + bench_ret).cumprod()
    else:
        oos_benchmark = pd.Series(1.0, index=oos_equity.index)
    picks_df = pd.concat(all_picks, ignore_index=True) if all_picks else pd.DataFrame()
    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    pick_returns = picks_df["net_return"].dropna() if (not picks_df.empty and "net_return" in picks_df) else pd.Series(dtype=float)
    gate = evaluate_gate(oos_equity, oos_benchmark, pick_returns, window_summaries, config)

    return {
        "windows": window_summaries,
        "oos_equity": oos_equity,
        "oos_benchmark": oos_benchmark,
        "picks": picks_df,
        "trades": trades_df,
        "gate": gate,
        "diagnostics": _aggregate_diagnostics(window_summaries),
    }
