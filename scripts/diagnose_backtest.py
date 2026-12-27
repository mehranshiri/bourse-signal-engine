from __future__ import annotations

import copy
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trade_system.backtest import run_walk_forward  # noqa: E402
from trade_system.config import Settings, build_settings, load_config  # noqa: E402
from trade_system.data_store import load_panels  # noqa: E402
from trade_system.factors import compute_raw_factors  # noqa: E402

FI_ETFS = ["پاسارگاد", "کیان", "اعتماد"]
GOLD_ETFS = ["عیار", "طلا", "مثقال"]
EQUITY_INDEX_ETFS = ["همسنگ", "همتراز", "هموزن"]


def make_config(base: Settings, overrides: dict[str, Any]) -> Settings:
    nested: dict[str, Any] = {}
    for dotted, value in overrides.items():
        node = nested
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = copy.deepcopy(value)
    return build_settings(nested, root=base.root)


def filter_universe(universe: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "all":
        return universe.copy()
    frame = universe.copy()
    if "eligible_for_buy" not in frame.columns:
        frame["eligible_for_buy"] = True
    is_etf = frame["is_etf"].astype(bool) if "is_etf" in frame.columns else pd.Series(False, index=frame.index)
    if mode == "etf_only":
        frame["eligible_for_buy"] = frame["eligible_for_buy"].astype(bool) & is_etf
    elif mode == "stocks_only":
        frame["eligible_for_buy"] = frame["eligible_for_buy"].astype(bool) & ~is_etf
    else:
        raise ValueError(f"Unknown universe mode: {mode}")
    return frame


def equal_weight_return(close: pd.DataFrame, symbols: list[str], index: pd.DatetimeIndex) -> float:
    available = [symbol for symbol in symbols if symbol in close.columns]
    if not available or len(index) < 2:
        return 0.0
    prices = close[available].reindex(index).ffill()
    returns = prices.pct_change(fill_method=None).mean(axis=1, skipna=True).fillna(0.0)
    return float((1.0 + returns).prod() - 1.0)


def main() -> int:
    base = load_config()
    panels = load_panels(base)
    if not panels or panels.get("close", pd.DataFrame()).empty:
        raise RuntimeError("No price panels found; run `fetch` first")
    universe = pd.read_csv(base.resolve_path("data/panels/universe.csv"))
    benchmark_path = base.resolve_path("data/panels/benchmark.csv")
    benchmark = pd.read_csv(benchmark_path, index_col="date", parse_dates=["date"]) if benchmark_path.exists() else None
    factors = compute_raw_factors(panels, base)

    all_overlays_off = {
        "backtest.trailing_stops": False,
        "risk.regime_equity_cap_below_fast": 1.0,
        "risk.regime_equity_cap_below_slow": 1.0,
        "risk.drawdown_halt_new_buys": 9.99,
        "risk.drawdown_reduce_risk": 9.99,
        "risk.drawdown_hard_stop": 9.99,
    }
    no_costs = {
        "costs.fee_buy": 0.0,
        "costs.fee_sell": 0.0,
        "costs.sale_tax": 0.0,
        "costs.slippage": 0.0,
    }
    variants: list[dict[str, Any]] = [
        {"name": "baseline", "overrides": {}},
        {"name": "no_costs", "overrides": no_costs},
        {"name": "no_trailing_stops", "overrides": {"backtest.trailing_stops": False}},
        {
            "name": "no_regime_caps",
            "overrides": {
                "risk.regime_equity_cap_below_fast": 1.0,
                "risk.regime_equity_cap_below_slow": 1.0,
            },
        },
        {
            "name": "no_drawdown_rules",
            "overrides": {
                "risk.drawdown_halt_new_buys": 9.99,
                "risk.drawdown_reduce_risk": 9.99,
                "risk.drawdown_hard_stop": 9.99,
            },
        },
        {"name": "pure_model_net", "overrides": all_overlays_off},
        {"name": "pure_model_gross", "overrides": {**all_overlays_off, **no_costs}},
        {
            "name": "momentum_only",
            "overrides": {"model.factor_weight_candidates": [{"momentum": 1.0}]},
        },
        {
            "name": "trend_only",
            "overrides": {"model.factor_weight_candidates": [{"trend": 1.0}]},
        },
        {
            "name": "vol_mom_only",
            "overrides": {"model.factor_weight_candidates": [{"vol_mom": 1.0}]},
        },
        {
            "name": "low_vol_only",
            "overrides": {"model.factor_weight_candidates": [{"low_vol": 1.0}]},
        },
        {"name": "etf_only", "overrides": {}, "universe": "etf_only"},
        {"name": "stocks_only", "overrides": {}, "universe": "stocks_only"},
    ]

    rows: list[dict[str, Any]] = []
    eq_series: dict[str, pd.Series] = {}
    detailed: list[dict[str, Any]] = []
    for i, variant in enumerate(variants, start=1):
        name = variant["name"]
        print(f"[{i}/{len(variants)}] {name} ...", flush=True)
        cfg = make_config(base, variant.get("overrides", {}))
        uni = filter_universe(universe, variant.get("universe", "all"))
        result = run_walk_forward(panels, factors, uni, benchmark, cfg)
        gate = result["gate"]
        diag = result.get("diagnostics", {})
        eq = result["oos_equity"]
        eq_series[name] = eq
        row = {
            "variant": name,
            "total_return": gate["total_return"],
            "annualized_return": gate["annualized_return"],
            "max_drawdown": gate["max_drawdown"],
            "sharpe": gate["sharpe"],
            "hit_rate": gate["hit_rate"],
            "median_3m": gate["rolling_3m_median"],
            "avg_exposure": diag.get("avg_exposure", 0.0),
            "avg_cash_pct": diag.get("avg_cash_pct", 0.0),
            "cost_drag": diag.get("cost_drag", 0.0),
            "trades_count": diag.get("trades_count", 0),
            "stop_sell_count": diag.get("stop_sell_count", 0),
            "reduce_risk_trades": diag.get("reduce_risk_trades", 0),
            "hard_stop_trades": diag.get("hard_stop_trades", 0),
            "gate_passed": gate["passed"],
            "failed_checks": ",".join(k for k, v in gate["checks"].items() if not v),
            "window_returns": [round(float(w["return"]), 6) for w in result["windows"]],
            "chosen_weights": [w["chosen_weights"] for w in result["windows"]],
        }
        rows.append(row)
        detailed.append(
            {
                "name": name,
                "overrides": variant.get("overrides", {}),
                "universe": variant.get("universe", "all"),
                "gate": gate,
                "diagnostics": diag,
                "windows": result["windows"],
            }
        )
        print(
            f"    return={row['total_return']:.2%} mdd={row['max_drawdown']:.2%} "
            f"exposure={row['avg_exposure']:.2%} cash={row['avg_cash_pct']:.2%} "
            f"costs={row['cost_drag']:.2%} stops={row['stop_sell_count']} gate={row['gate_passed']}",
            flush=True,
        )

    oos_index = eq_series["baseline"].index
    cash_annual = base.gate.cash_benchmark_annual_return
    oos_days = max((oos_index[-1] - oos_index[0]).days, 0)
    cash_return = (1.0 + cash_annual) ** (oos_days / 365.0) - 1.0
    fi_return = equal_weight_return(panels["close"], FI_ETFS, oos_index)
    gold_return = equal_weight_return(panels["close"], GOLD_ETFS, oos_index)
    eq_index_return = equal_weight_return(panels["close"], EQUITY_INDEX_ETFS, oos_index)
    tedpix_return = 0.0
    benchmark_symbol = base.backtest.benchmark_symbol
    if benchmark is not None and benchmark_symbol in benchmark.columns:
        series = benchmark[benchmark_symbol].reindex(oos_index).ffill()
        if series.notna().sum() > 1:
            tedpix_return = float(series.iloc[-1] / series.iloc[0] - 1.0)

    for row in rows:
        row["excess_vs_cash"] = row["total_return"] - cash_return
        row["excess_vs_fixed_income_etf"] = row["total_return"] - fi_return
        row["excess_vs_gold_etf"] = row["total_return"] - gold_return
        row["excess_vs_tedpix"] = row["total_return"] - tedpix_return

    out_dir = base.resolve_path("data/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "oos_start": str(oos_index[0].date()),
        "oos_end": str(oos_index[-1].date()),
        "benchmarks": {
            "cash_annual": cash_annual,
            "cash_return": cash_return,
            "fixed_income_etf_ew": fi_return,
            "gold_etf_ew": gold_return,
            "equity_index_etf_ew": eq_index_return,
            "tedpix": tedpix_return,
        },
        "variants": rows,
        "detailed": detailed,
    }
    (out_dir / "diagnostics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    eq_df = pd.DataFrame(eq_series)
    eq_df.to_csv(out_dir / "diagnostics_equity.csv", index_label="date", encoding="utf-8-sig")

    print("\n=== Benchmarks over OOS period ===")
    print(
        f"cash={cash_return:.2%} fixed_income_etf_ew={fi_return:.2%} "
        f"gold_etf_ew={gold_return:.2%} equity_index_etf_ew={eq_index_return:.2%} tedpix={tedpix_return:.2%}"
    )
    display_cols = [
        "variant",
        "total_return",
        "max_drawdown",
        "sharpe",
        "avg_exposure",
        "avg_cash_pct",
        "cost_drag",
        "stop_sell_count",
        "excess_vs_fixed_income_etf",
        "gate_passed",
        "failed_checks",
    ]
    display = pd.DataFrame(rows)[display_cols].copy()
    for col in [
        "total_return",
        "max_drawdown",
        "avg_exposure",
        "avg_cash_pct",
        "cost_drag",
        "excess_vs_fixed_income_etf",
    ]:
        display[col] = display[col].map(lambda x: f"{x:.2%}")
    display["sharpe"] = display["sharpe"].map(lambda x: f"{x:.2f}")
    print("\n=== Variant ablation ===")
    print(display.to_string(index=False))
    print(f"\nSaved: {out_dir / 'diagnostics.json'}")
    print(f"Saved: {out_dir / 'diagnostics_equity.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
