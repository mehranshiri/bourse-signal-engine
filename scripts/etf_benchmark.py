from __future__ import annotations

import copy
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trade_system.backtest import max_drawdown, sharpe_ratio  # noqa: E402
from trade_system.config import Settings, load_config  # noqa: E402
from trade_system.data_store import load_panels  # noqa: E402

CATEGORY_ORDER = ("fixed_income", "gold", "equity_index")


def _weight_label(weights: dict[str, float]) -> str:
    return (
        f"{int(round(weights.get('fixed_income', 0.0) * 100))}FI_"
        f"{int(round(weights.get('gold', 0.0) * 100))}G_"
        f"{int(round(weights.get('equity_index', 0.0) * 100))}E"
    )


class EtfSimulator:
    def __init__(
        self,
        panels: dict[str, pd.DataFrame],
        etfs: pd.DataFrame,
        config: Settings,
        max_position_pct: float | None = None,
        category_caps: dict[str, float] | None = None,
    ) -> None:
        self.close = panels["close"].astype(float).ffill().copy()
        self.open = panels["open"].astype(float).reindex(self.close.index).copy()
        self.open = self.open.where(self.open > 0)
        self.config = config
        self.fee_buy = config.costs.fee_buy
        self.fee_sell = config.costs.fee_sell
        self.sale_tax = config.costs.sale_tax
        self.slippage = config.costs.slippage
        self.buy_cost = self.fee_buy + self.slippage
        self.sell_cost = self.fee_sell + self.sale_tax + self.slippage
        self.max_position_pct = max_position_pct
        self.category_caps = category_caps or {}

        self.etfs = etfs.copy()
        self.etf_symbols = [s for s in self.etfs["symbol"].astype(str) if s in self.close.columns]
        self.category_of = dict(zip(self.etfs["symbol"].astype(str), self.etfs["etf_category"].astype(str)))
        self.category_symbols: dict[str, list[str]] = {
            cat: [s for s in self.etf_symbols if self.category_of.get(s) == cat]
            for cat in CATEGORY_ORDER
        }
        self.history_count = self.close[self.etf_symbols].notna().cumsum() if self.etf_symbols else pd.DataFrame()

        self.category_index: dict[str, pd.Series] = {}
        for cat in CATEGORY_ORDER:
            syms = self.category_symbols.get(cat, [])
            if not syms:
                self.category_index[cat] = pd.Series(dtype=float)
                continue
            rets = self.close[syms].pct_change(fill_method=None)
            daily = rets.mean(axis=1, skipna=True).fillna(0.0)
            self.category_index[cat] = (1.0 + daily).cumprod()

        self.rebalance_cache: dict[str, set[pd.Timestamp]] = {}

    def rebalance_dates(self, freq: str) -> set[pd.Timestamp]:
        if freq not in self.rebalance_cache:
            periods = self.close.index.to_period(freq)
            grouped = pd.Series(self.close.index, index=periods).groupby(level=0).max()
            self.rebalance_cache[freq] = {pd.Timestamp(d) for d in grouped.values}
        return self.rebalance_cache[freq]

    def available_symbols(self, category: str, date: pd.Timestamp, min_history: int = 20) -> list[str]:
        syms = self.category_symbols.get(category, [])
        available: list[str] = []
        for symbol in syms:
            if symbol not in self.close.columns or date not in self.close.index:
                continue
            if pd.isna(self.close.at[date, symbol]):
                continue
            if self.history_count.empty or int(self.history_count.at[date, symbol]) < min_history:
                continue
            available.append(symbol)
        return available

    def category_weights_to_symbols(
        self,
        cat_weights: dict[str, float],
        date: pd.Timestamp,
        min_history: int = 20,
    ) -> dict[str, float]:
        target: dict[str, float] = {}
        for category, weight in cat_weights.items():
            weight = float(weight)
            if weight <= 0:
                continue
            available = self.available_symbols(category, date, min_history=min_history)
            if not available:
                continue
            per_symbol = weight / len(available)
            for symbol in available:
                target[symbol] = target.get(symbol, 0.0) + per_symbol
        if self.category_caps:
            for category, cap in self.category_caps.items():
                symbols = [symbol for symbol in target if self.category_of.get(symbol) == category]
                total = sum(target[symbol] for symbol in symbols)
                if total > cap + 1e-12:
                    factor = cap / total
                    for symbol in symbols:
                        target[symbol] *= factor
        if self.max_position_pct is not None:
            for symbol in list(target):
                if target[symbol] > self.max_position_pct:
                    target[symbol] = self.max_position_pct
        return target

    def category_momentum(self, category: str, date: pd.Timestamp, lookback: int) -> float:
        series = self.category_index.get(category, pd.Series(dtype=float)).loc[:date].dropna()
        if len(series) <= lookback:
            return float("-inf")
        return float(series.iloc[-1] / series.iloc[-lookback - 1] - 1.0)

    def category_above_ma(self, category: str, date: pd.Timestamp, ma_days: int) -> bool:
        series = self.category_index.get(category, pd.Series(dtype=float)).loc[:date].dropna()
        if len(series) < ma_days:
            return False
        ma = series.rolling(ma_days, min_periods=ma_days).mean().iloc[-1]
        return bool(pd.notna(ma) and series.iloc[-1] > ma)

    def static_target(self, weights: dict[str, float]) -> Callable[[pd.Timestamp], dict[str, float]]:
        def target(date: pd.Timestamp) -> dict[str, float]:
            return self.category_weights_to_symbols(weights, date)

        return target

    def trend_target(
        self,
        base_weights: dict[str, float],
        ma_days: int,
    ) -> Callable[[pd.Timestamp], dict[str, float]]:
        def target(date: pd.Timestamp) -> dict[str, float]:
            cat_weights: dict[str, float] = {}
            fixed_income_weight = float(base_weights.get("fixed_income", 0.0))
            for category in ("gold", "equity_index"):
                weight = float(base_weights.get(category, 0.0))
                if weight <= 0:
                    continue
                if self.category_above_ma(category, date, ma_days):
                    cat_weights[category] = weight
                else:
                    fixed_income_weight += weight
            if fixed_income_weight > 0:
                cat_weights["fixed_income"] = fixed_income_weight
            return self.category_weights_to_symbols(cat_weights, date)

        return target

    def dual_momentum_best_one(
        self,
        lookback: int,
        use_ma: bool,
        ma_days: int,
        include_fixed_income: bool,
    ) -> Callable[[pd.Timestamp], dict[str, float]]:
        def target(date: pd.Timestamp) -> dict[str, float]:
            candidates: list[tuple[float, str]] = []
            categories = CATEGORY_ORDER if include_fixed_income else ("gold", "equity_index")
            for category in categories:
                momentum = self.category_momentum(category, date, lookback)
                if not np.isfinite(momentum) or momentum <= 0:
                    continue
                if use_ma and not self.category_above_ma(category, date, ma_days):
                    continue
                candidates.append((momentum, category))
            if not candidates:
                return self.category_weights_to_symbols({"fixed_income": 1.0}, date)
            best_category = max(candidates)[1]
            return self.category_weights_to_symbols({best_category: 1.0}, date)

        return target

    def dual_momentum_top_two(
        self,
        lookback: int,
    ) -> Callable[[pd.Timestamp], dict[str, float]]:
        def target(date: pd.Timestamp) -> dict[str, float]:
            scored = [
                (self.category_momentum(category, date, lookback), category)
                for category in CATEGORY_ORDER
            ]
            scored = [(m, c) for m, c in scored if np.isfinite(m)]
            if not scored:
                return self.category_weights_to_symbols({"fixed_income": 1.0}, date)
            scored.sort(reverse=True)
            top = [category for _, category in scored[:2]]
            return self.category_weights_to_symbols({category: 0.5 for category in top}, date)

        return target

    def simulate(
        self,
        target_fn: Callable[[pd.Timestamp], dict[str, float]],
        rebalance_freq: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> dict[str, Any]:
        sim_dates = self.close.index[(self.close.index >= start) & (self.close.index <= end)]
        if len(sim_dates) < 2:
            raise ValueError("Simulation window has fewer than 2 trading days")

        decisions = sorted(self.rebalance_dates(rebalance_freq))
        prior_decisions = [d for d in decisions if d < sim_dates[0]]
        pending_target: dict[str, float] | None = target_fn(prior_decisions[-1]) if prior_decisions else None

        cash = 1.0
        shares: dict[str, float] = {symbol: 0.0 for symbol in self.etf_symbols}
        equity_records: list[float] = []
        exposures: list[float] = []
        cash_ratios: list[float] = []
        cost_total = 0.0
        trades = 0

        for date in sim_dates:
            if pending_target is not None:
                open_prices: dict[str, float] = {}
                for symbol in self.etf_symbols:
                    price = self.open.at[date, symbol] if date in self.open.index and symbol in self.open.columns else np.nan
                    if pd.isna(price) or price <= 0:
                        price = self.close.at[date, symbol] if symbol in self.close.columns else np.nan
                    if pd.notna(price) and price > 0:
                        open_prices[symbol] = float(price)

                equity_open = cash + sum(
                    shares.get(symbol, 0.0) * price
                    for symbol, price in open_prices.items()
                    if shares.get(symbol, 0.0) > 0
                )

                # Sell overweights and positions leaving the target.
                for symbol, price in open_prices.items():
                    held = shares.get(symbol, 0.0)
                    if held <= 0:
                        continue
                    target_weight = float(pending_target.get(symbol, 0.0))
                    target_value = target_weight * equity_open
                    current_value = held * price
                    if current_value <= target_value + 1e-12:
                        continue
                    sell_value = min(current_value - target_value, current_value)
                    sell_shares = sell_value / price
                    gross = sell_shares * price
                    cash += gross * (1.0 - self.sell_cost)
                    shares[symbol] = held - sell_shares
                    cost_total += gross * self.sell_cost
                    trades += 1

                # Buy underweights using available cash.
                for symbol, target_weight in sorted(pending_target.items(), key=lambda item: -item[1]):
                    if target_weight <= 0:
                        continue
                    price = open_prices.get(symbol)
                    if price is None:
                        continue
                    current_value = shares.get(symbol, 0.0) * price
                    desired_value = target_weight * equity_open - current_value
                    if desired_value <= 1e-12:
                        continue
                    required_cash = desired_value * (1.0 + self.buy_cost)
                    if required_cash > cash:
                        desired_value = max(0.0, cash / (1.0 + self.buy_cost))
                        required_cash = desired_value * (1.0 + self.buy_cost)
                    if desired_value <= 1e-12:
                        continue
                    shares[symbol] = shares.get(symbol, 0.0) + desired_value / price
                    cash -= required_cash
                    cost_total += desired_value * self.buy_cost
                    trades += 1
                    if cash < 0 and cash > -1e-9:
                        cash = 0.0

                pending_target = None

            close_equity = cash + sum(
                shares.get(symbol, 0.0) * float(self.close.at[date, symbol])
                for symbol in self.etf_symbols
                if pd.notna(self.close.at[date, symbol])
            )
            equity_records.append(close_equity)
            exposures.append(1.0 - cash / close_equity if close_equity > 0 else 0.0)
            cash_ratios.append(cash / close_equity if close_equity > 0 else 0.0)

            if date in self.rebalance_dates(rebalance_freq):
                pending_target = target_fn(date)

        equity_series = pd.Series(equity_records, index=sim_dates)
        total_return = float(equity_series.iloc[-1] / 1.0 - 1.0)
        years = len(equity_series) / 252.0
        annualized = float((1.0 + total_return) ** (1.0 / years) - 1.0) if years > 0 else 0.0
        equity_with_initial = pd.Series([1.0] + equity_records)
        mdd = max_drawdown(equity_with_initial)
        median_3m = float(equity_series.pct_change(63).dropna().median()) if len(equity_series) > 63 else 0.0
        mean_equity = float(equity_series.mean()) if len(equity_series) else 0.0
        return {
            "equity": equity_series,
            "total_return": total_return,
            "annualized_return": annualized,
            "max_drawdown": mdd,
            "sharpe": sharpe_ratio(equity_series.pct_change()),
            "median_3m": median_3m,
            "avg_exposure": float(np.mean(exposures)) if exposures else 0.0,
            "avg_cash_pct": float(np.mean(cash_ratios)) if cash_ratios else 0.0,
            "cost_drag": float(cost_total / mean_equity) if mean_equity > 0 else 0.0,
            "trades": trades,
        }


def main() -> int:
    base = load_config()
    panels = load_panels(base)
    if not panels or panels.get("close", pd.DataFrame()).empty:
        raise RuntimeError("No price panels found; run `fetch` first")
    universe = pd.read_csv(base.resolve_path("data/panels/universe.csv"))
    etfs = universe[
        universe["is_etf"].astype(str).str.lower().eq("true")
        & universe["eligible_for_buy"].astype(str).str.lower().eq("true")
    ].copy()
    if etfs.empty:
        raise RuntimeError("No eligible ETFs found in universe.csv")

    start = pd.Timestamp(str(base.get("backtest.start_date"))) + pd.DateOffset(
        months=int(base.get("backtest.train_months", 24))
    )
    end = pd.Timestamp(str(base.get("backtest.end_date")))
    sim = EtfSimulator(panels, etfs, base)
    max_pos = float(base.get("risk.max_position_pct", 0.20))
    max_sector = float(base.get("risk.max_sector_pct", 0.35))
    sim_proposed = EtfSimulator(
        panels,
        etfs,
        base,
        max_position_pct=max_pos,
        category_caps={"gold": max_sector, "equity_index": max_sector},
    )
    sim_current = EtfSimulator(
        panels,
        etfs,
        base,
        max_position_pct=max_pos,
        category_caps={"fixed_income": max_sector, "gold": max_sector, "equity_index": max_sector},
    )
    sim_dates = sim.close.index[(sim.close.index >= start) & (sim.close.index <= end)]

    oos_days = max((sim_dates[-1] - sim_dates[0]).days, 1)
    cash_annual = float(base.get("goal.cash_benchmark_annual_return", 0.20))
    benchmarks: dict[str, float] = {
        "cash_return": float((1.0 + cash_annual) ** (oos_days / 365.0) - 1.0),
    }
    for category in CATEGORY_ORDER:
        series = sim.category_index[category].reindex(sim_dates).ffill()
        benchmarks[f"{category}_ew"] = float(series.iloc[-1] / series.iloc[0] - 1.0) if series.notna().sum() > 1 else 0.0
    fi_benchmark = benchmarks["fixed_income_ew"]

    variants: list[dict[str, Any]] = []

    def add_variant(
        name: str,
        family: str,
        description: str,
        target_fn: Callable[[pd.Timestamp], dict[str, float]],
        rebalance_freq: str,
        weights: dict[str, float] | None = None,
        ma_days: int | None = None,
        lookback: int | None = None,
        simulator: EtfSimulator | None = None,
        cap_policy: str = "none",
    ) -> None:
        variants.append(
            {
                "name": name,
                "family": family,
                "description": description,
                "target_fn": target_fn,
                "rebalance_freq": rebalance_freq,
                "weights": weights or {},
                "ma_days": ma_days,
                "lookback": lookback,
                "simulator": simulator or sim,
                "cap_policy": cap_policy,
            }
        )

    static_weights = {
        "fi_only": {"fixed_income": 1.0},
        "gold_only": {"gold": 1.0},
        "equity_only": {"equity_index": 1.0},
        "all_equal": {"fixed_income": 1 / 3, "gold": 1 / 3, "equity_index": 1 / 3},
        "60FI_20G_20E": {"fixed_income": 0.60, "gold": 0.20, "equity_index": 0.20},
        "50FI_25G_25E": {"fixed_income": 0.50, "gold": 0.25, "equity_index": 0.25},
        "70FI_15G_15E": {"fixed_income": 0.70, "gold": 0.15, "equity_index": 0.15},
        "40FI_30G_30E": {"fixed_income": 0.40, "gold": 0.30, "equity_index": 0.30},
        "60FI_40G": {"fixed_income": 0.60, "gold": 0.40, "equity_index": 0.0},
    }
    for label, weights in static_weights.items():
        add_variant(
            name=f"static_{label}",
            family="static",
            description="Fixed category weights, rebalanced monthly",
            target_fn=sim.static_target(weights),
            rebalance_freq="M",
            weights=weights,
        )

    trend_bases = {
        "50FI_25G_25E": {"fixed_income": 0.50, "gold": 0.25, "equity_index": 0.25},
        "60FI_20G_20E": {"fixed_income": 0.60, "gold": 0.20, "equity_index": 0.20},
        "70FI_15G_15E": {"fixed_income": 0.70, "gold": 0.15, "equity_index": 0.15},
        "40FI_30G_30E": {"fixed_income": 0.40, "gold": 0.30, "equity_index": 0.30},
        "60FI_40G": {"fixed_income": 0.60, "gold": 0.40, "equity_index": 0.0},
    }
    for label, weights in trend_bases.items():
        for ma_days in (200, 100):
            add_variant(
                name=f"trend_{label}_{ma_days}MA_M",
                family="trend",
                description=f"Risk categories above {ma_days}-day MA, otherwise fixed income; monthly",
                target_fn=sim.trend_target(weights, ma_days),
                rebalance_freq="M",
                weights=weights,
                ma_days=ma_days,
            )
    for label in ("50FI_25G_25E", "60FI_20G_20E", "60FI_40G"):
        weights = trend_bases[label]
        add_variant(
            name=f"trend_{label}_200MA_Q",
            family="trend",
            description="Risk categories above 200-day MA, otherwise fixed income; quarterly",
            target_fn=sim.trend_target(weights, 200),
            rebalance_freq="Q",
            weights=weights,
            ma_days=200,
        )

    add_variant(
        name="dualmom_best1_6m_200MA",
        family="dualmom",
        description="Best of gold/equity by 6m momentum above 200-day MA, else fixed income",
        target_fn=sim.dual_momentum_best_one(126, True, 200, include_fixed_income=False),
        rebalance_freq="M",
        lookback=126,
        ma_days=200,
    )
    add_variant(
        name="dualmom_best1_12m_200MA",
        family="dualmom",
        description="Best of gold/equity by 12m momentum above 200-day MA, else fixed income",
        target_fn=sim.dual_momentum_best_one(252, True, 200, include_fixed_income=False),
        rebalance_freq="M",
        lookback=252,
        ma_days=200,
    )
    add_variant(
        name="dualmom_best1_6m_allcats",
        family="dualmom",
        description="Best of fixed income/gold/equity by 6m momentum, no trend filter",
        target_fn=sim.dual_momentum_best_one(126, False, 200, include_fixed_income=True),
        rebalance_freq="M",
        lookback=126,
    )
    add_variant(
        name="dualmom_top2_6m",
        family="dualmom",
        description="Top two categories by 6m momentum, equal weight",
        target_fn=sim.dual_momentum_top_two(126),
        rebalance_freq="M",
        lookback=126,
    )

    capped_bases = {
        "all_equal": static_weights["all_equal"],
        "50FI_25G_25E": static_weights["50FI_25G_25E"],
        "60FI_20G_20E": static_weights["60FI_20G_20E"],
        "70FI_15G_15E": static_weights["70FI_15G_15E"],
        "60FI_40G": static_weights["60FI_40G"],
    }
    for policy_name, sim_obj in (("proposed", sim_proposed), ("current", sim_current)):
        for label, weights in capped_bases.items():
            add_variant(
                name=f"{policy_name}_caps_static_{label}",
                family="capped_static",
                description=f"Static weights with {policy_name} ETF caps (20% per symbol)",
                target_fn=sim_obj.static_target(weights),
                rebalance_freq="M",
                weights=weights,
                simulator=sim_obj,
                cap_policy=policy_name,
            )
        add_variant(
            name=f"{policy_name}_caps_dualmom_top2_6m",
            family="capped_dualmom",
            description=f"Top two categories by 6m momentum with {policy_name} ETF caps",
            target_fn=sim_obj.dual_momentum_top_two(126),
            rebalance_freq="M",
            lookback=126,
            simulator=sim_obj,
            cap_policy=policy_name,
        )
        add_variant(
            name=f"{policy_name}_caps_dualmom_best1_6m_200MA",
            family="capped_dualmom",
            description=f"Best risk category by 6m momentum above 200MA with {policy_name} ETF caps",
            target_fn=sim_obj.dual_momentum_best_one(126, True, 200, include_fixed_income=False),
            rebalance_freq="M",
            lookback=126,
            ma_days=200,
            simulator=sim_obj,
            cap_policy=policy_name,
        )

    rows: list[dict[str, Any]] = []
    equity_series: dict[str, pd.Series] = {}
    for i, variant in enumerate(variants, start=1):
        print(f"[{i}/{len(variants)}] {variant['name']} ...", flush=True)
        result = variant["simulator"].simulate(
            variant["target_fn"],
            variant["rebalance_freq"],
            start,
            end,
        )
        equity_series[variant["name"]] = result["equity"]
        row = {
            "variant": variant["name"],
            "family": variant["family"],
            "description": variant["description"],
            "rebalance": variant["rebalance_freq"],
            "weights": variant["weights"],
            "ma_days": variant["ma_days"],
            "lookback": variant["lookback"],
            "cap_policy": variant["cap_policy"],
            "total_return": result["total_return"],
            "annualized_return": result["annualized_return"],
            "max_drawdown": result["max_drawdown"],
            "sharpe": result["sharpe"],
            "median_3m": result["median_3m"],
            "avg_exposure": result["avg_exposure"],
            "avg_cash_pct": result["avg_cash_pct"],
            "cost_drag": result["cost_drag"],
            "trades": result["trades"],
            "excess_vs_fi_etf": result["total_return"] - fi_benchmark,
        }
        rows.append(row)
        print(
            f"    return={row['total_return']:.2%} mdd={row['max_drawdown']:.2%} "
            f"exposure={row['avg_exposure']:.2%} cash={row['avg_cash_pct']:.2%} "
            f"costs={row['cost_drag']:.2%} trades={row['trades']} "
            f"excess_vs_fi={row['excess_vs_fi_etf']:.2%}",
            flush=True,
        )

    out_dir = base.resolve_path("data/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "oos_start": str(start.date()),
        "oos_end": str(end.date()),
        "benchmarks": benchmarks,
        "etfs": etfs[["symbol", "name", "etf_category"]].to_dict(orient="records"),
        "variants": rows,
    }
    (out_dir / "etf_benchmark.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(equity_series).to_csv(
        out_dir / "etf_benchmark_equity.csv",
        index_label="date",
        encoding="utf-8-sig",
    )

    print("\n=== Benchmarks over OOS period ===")
    for name, value in benchmarks.items():
        print(f"{name}: {value:.2%}")
    print("\n=== ETF benchmark results (sorted by return) ===")
    display = pd.DataFrame(rows).sort_values("total_return", ascending=False)
    columns = [
        "variant",
        "cap_policy",
        "total_return",
        "max_drawdown",
        "sharpe",
        "median_3m",
        "avg_exposure",
        "avg_cash_pct",
        "cost_drag",
        "trades",
        "excess_vs_fi_etf",
    ]
    display = display[columns].copy()
    for col in [
        "total_return",
        "max_drawdown",
        "median_3m",
        "avg_exposure",
        "avg_cash_pct",
        "cost_drag",
        "excess_vs_fi_etf",
    ]:
        display[col] = display[col].map(lambda x: f"{x:.2%}")
    display["sharpe"] = display["sharpe"].map(lambda x: f"{x:.2f}")
    print(display.to_string(index=False))
    print(f"\nSaved: {out_dir / 'etf_benchmark.json'}")
    print(f"Saved: {out_dir / 'etf_benchmark_equity.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
