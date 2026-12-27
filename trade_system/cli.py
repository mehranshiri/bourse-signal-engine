from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from .backtest import run_walk_forward
from .config import Settings, load_config
from .data_store import (
    build_benchmarks,
    build_market_panels,
    download_candles,
    get_current_snapshot,
    load_panels,
    save_panels,
)
from .factors import compute_raw_factors
from .portfolio import load_portfolio, save_portfolio_snapshot
from .provider import MarketDataError, MarketDataProvider, create_provider
from .report import _json_default, save_reports
from .signals import generate_signals
from .universe import select_universe
from .utils import ensure_dir, format_toman, normalize_symbol


def _paths(config: Settings) -> dict[str, Path]:
    return {
        "universe": config.resolve_path("data/panels/universe.csv"),
        "snapshot": config.resolve_path("data/panels/all_symbols.csv"),
        "benchmark": config.resolve_path("data/panels/benchmark.csv"),
        "benchmark_info": config.resolve_path("data/panels/benchmark_info.json"),
        "backtest": config.resolve_path("data/results/backtest.json"),
        "backtest_equity": config.resolve_path("data/results/backtest_equity.csv"),
        "backtest_picks": config.resolve_path("data/results/backtest_picks.csv"),
        "backtest_trades": config.resolve_path("data/results/backtest_trades.csv"),
        "download_errors": config.resolve_path("data/panels/download_errors.json"),
    }


def _save_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")


def _load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_doctor(config: Settings, args: argparse.Namespace) -> int:
    print("Trade system doctor")
    print(f"Project root: {config.root_path}")
    print(f"Python: {sys.version.split()[0]}")
    provider = create_provider(config)
    print(f"Data provider: {provider.name}")
    for label, status in provider.doctor():
        print(f"{label}: {status}")
    for name in ["config/settings.json", "Portfolio-export.xlsx"]:
        p = config.resolve_path(name)
        print(f"{name}: {'found' if p.exists() else 'MISSING'}")
    return 0


def cmd_portfolio(config: Settings, args: argparse.Namespace) -> int:
    snapshot = load_portfolio(config)
    out = save_portfolio_snapshot(snapshot, config.resolve_path("data/portfolio_snapshot.csv"))
    print(f"Portfolio parsed from {snapshot.source_file}")
    print(f"Holdings: {len(snapshot.holdings)} | stocks={format_toman(snapshot.stocks_value_toman)} toman | cash={format_toman(snapshot.cash_toman)} | total={format_toman(snapshot.total_value_toman)}")
    for row in sorted(snapshot.to_records(), key=lambda r: r["value_toman"], reverse=True):
        print(
            f"  {row['symbol']:<8} qty={row['quantity']:>10.0f} value={format_toman(row['value_toman']):>14} "
            f"weight={row['weight_total']*100:5.1f}% avg_buy={format_toman(row['avg_buy_price_toman'])}"
        )
    print(f"Saved normalized snapshot: {out}")
    return 0


def cmd_fetch(config: Settings, args: argparse.Namespace) -> int:
    client = create_provider(config)
    portfolio = load_portfolio(config)
    holding_symbols = [h.symbol for h in portfolio.holdings]
    paths = _paths(config)

    print(f"Fetching all-symbols snapshot from provider: {client.name}...")
    all_symbols = client.fetch_all_symbols(force=bool(args.force))
    ensure_dir(paths["snapshot"].parent)
    all_symbols.to_csv(paths["snapshot"], index=False, encoding="utf-8-sig")
    print(f"  snapshot rows: {len(all_symbols)}")

    universe = select_universe(all_symbols, config, holding_symbols)
    if getattr(args, "limit", None):
        limit = int(args.limit)
        selected_symbols = set(universe.head(limit)["symbol"])
        selected_symbols.update(normalize_symbol(s) for s in holding_symbols)
        universe = universe[universe["symbol"].isin(selected_symbols)].reset_index(drop=True)
    universe.to_csv(paths["universe"], index=False, encoding="utf-8-sig")
    print(f"Universe selected: {len(universe)} symbols (etfs={int(universe.get('is_etf', pd.Series(dtype=bool)).sum())})")

    print("Downloading adjusted daily candles...")
    candles, errors = download_candles(
        client,
        universe["symbol"].tolist(),
        adjusted=True,
        force=bool(args.force),
        progress=True,
    )
    _save_json(paths["download_errors"], errors)
    print(f"  downloaded: {len(candles)} | errors: {len(errors)}")
    panels = build_market_panels(config, candles)
    save_panels(config, panels)
    if not panels["close"].empty:
        print(f"  panel range: {panels['close'].index.min().date()} .. {panels['close'].index.max().date()} | shapes={ {k: v.shape for k, v in panels.items()} }")
    else:
        print("WARNING: price panel is empty")

    try:
        benchmark, info = build_benchmarks(config, client, panels["close"])
        benchmark.to_csv(paths["benchmark"], index_label="date", encoding="utf-8-sig")
        _save_json(paths["benchmark_info"], info)
        print(f"Benchmark source: {info}")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: benchmark build failed: {exc}")
    return 0


def _read_universe(config: Settings) -> pd.DataFrame:
    path = _paths(config)["universe"]
    if not path.exists():
        raise FileNotFoundError("Universe metadata missing; run `fetch` first")
    return pd.read_csv(path)


def _read_benchmark(config: Settings) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    paths = _paths(config)
    if not paths["benchmark"].exists():
        return None, {}
    bench = pd.read_csv(paths["benchmark"], index_col="date", parse_dates=["date"])
    info = _load_json(paths["benchmark_info"]) or {}
    return bench, info


def cmd_backtest(config: Settings, args: argparse.Namespace) -> int:
    panels = load_panels(config)
    if not panels or panels["close"].empty:
        raise RuntimeError("No price panels found; run `fetch` first")
    universe = _read_universe(config)
    benchmark, bench_info = _read_benchmark(config)

    print("Computing factors...")
    factors = compute_raw_factors(panels, config)
    print("Running walk-forward backtest...")
    result = run_walk_forward(panels, factors, universe, benchmark, config)

    paths = _paths(config)
    last_weights = (
        result["windows"][-1]["chosen_weights"]
        if result["windows"]
        else (dict(config.model.factor_weight_candidates[0]) if config.model.factor_weight_candidates else {})
    )
    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "gate": result["gate"],
        "windows": result["windows"],
        "last_chosen_weights": last_weights,
        "benchmark_info": bench_info,
        "diagnostics": result.get("diagnostics", {}),
    }
    _save_json(paths["backtest"], payload)
    eq = pd.DataFrame({"equity": result["oos_equity"], "benchmark": result["oos_benchmark"]})
    ensure_dir(paths["backtest_equity"].parent)
    eq.to_csv(paths["backtest_equity"], index_label="date", encoding="utf-8-sig")
    result["picks"].to_csv(paths["backtest_picks"], index=False, encoding="utf-8-sig")
    result["trades"].to_csv(paths["backtest_trades"], index=False, encoding="utf-8-sig")

    gate = result["gate"]
    print("\n=== Backtest gate ===")
    print(f"PASSED: {gate['passed']}")
    print(f"total_return={gate['total_return']:.2%} benchmark={gate['benchmark_return']:.2%} excess={gate['excess_return']:.2%}")
    print(f"annualized={gate['annualized_return']:.2%} vol={gate['volatility']:.2%} sharpe={gate['sharpe']:.2f} max_dd={gate['max_drawdown']:.2%}")
    print(f"hit_rate={gate['hit_rate']:.2%} picks={gate['picks_count']} rolling_3m_median={gate['rolling_3m_median']:.2%} frac>=target={gate['rolling_3m_fraction_ge_target']:.2%}")
    for k, v in gate["checks"].items():
        print(f"  {k}: {'OK' if v else 'FAIL'}")
    diag = result.get("diagnostics") or {}
    if diag:
        print(
            f"diagnostics: avg_exposure={diag.get('avg_exposure', 0.0):.2%} "
            f"avg_cash={diag.get('avg_cash_pct', 0.0):.2%} "
            f"cost_drag={diag.get('cost_drag', 0.0):.2%} "
            f"trades={diag.get('trades_count', 0)} "
            f"stops={diag.get('stop_sell_count', 0)}"
        )
    print("\nWindows:")
    for w in result["windows"]:
        print(
            f"  test {w['test_start']}..{w['test_end']} return={w['return']:.2%} bench={w['benchmark_return']:.2%} "
            f"mdd={w['max_drawdown']:.2%} weights={w['chosen_weights']}"
        )
    return 0


def _load_snapshot(config: Settings, client: MarketDataProvider) -> pd.DataFrame | None:
    path = _paths(config)["snapshot"]
    try:
        snap = get_current_snapshot(client, force=False)
        snap.to_csv(path, index=False, encoding="utf-8-sig")
        return snap
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: current snapshot fetch failed ({exc}); using cached snapshot")
        if path.exists():
            return pd.read_csv(path)
        return None


def cmd_signals(config: Settings, args: argparse.Namespace) -> int:
    panels = load_panels(config)
    if not panels or panels["close"].empty:
        raise RuntimeError("No price panels found; run `fetch` first")
    universe = _read_universe(config)
    benchmark, bench_info = _read_benchmark(config)
    client = create_provider(config)
    snapshot = _load_snapshot(config, client)
    portfolio = load_portfolio(config)
    factors = compute_raw_factors(panels, config)

    paths = _paths(config)
    backtest_payload = _load_json(paths["backtest"])
    weights = None
    gate_passed = True
    if backtest_payload:
        weights = backtest_payload.get("last_chosen_weights")
        gate_passed = bool(backtest_payload.get("gate", {}).get("passed", False))
    else:
        print("WARNING: no backtest result found; gate is treated as passed=False (no new buys)")
        gate_passed = False
        weights = dict(config.model.factor_weight_candidates[0]) if config.model.factor_weight_candidates else {}

    as_of = dt.date.fromisoformat(args.as_of) if getattr(args, "as_of", None) else None
    signal_result = generate_signals(
        config=config,
        panels=panels,
        factors=factors,
        universe_meta=universe,
        market_df=snapshot,
        portfolio=portfolio,
        weights=weights,
        benchmark=benchmark,
        as_of=as_of,
        persist_state=bool(args.persist_state),
        gate_passed=gate_passed,
    )
    report_paths = save_reports(config, signal_result, backtest_payload)
    print(f"\n=== Signals {signal_result['as_of']} ===")
    print(
        f"equity={format_toman(signal_result['portfolio']['total_equity_toman'])} "
        f"stocks={format_toman(signal_result['portfolio']['stocks_value_toman'])} "
        f"cash={format_toman(signal_result['portfolio']['cash_toman'])} "
        f"drawdown={signal_result['portfolio']['drawdown']:.2%}"
    )
    print(
        f"gate_passed={gate_passed} protection_active={signal_result['protection_active']} "
        f"days_to_deadline={signal_result['deadline']['days_to_deadline']} "
        f"liquidation_mode={signal_result['deadline']['liquidation_mode']}"
    )
    orders = signal_result.get("orders", [])
    if orders:
        print("\nOrders:")
        for o in orders:
            print(
                f"  {o['action']:<4} {o['symbol']:<8} qty={float(o['quantity']):>10.0f} price={format_toman(o.get('price_ref_toman')):>12} "
                f"value={format_toman(o.get('estimated_value_toman')):>14} reason={o.get('reason')}"
            )
    else:
        print("No orders generated.")
    print("\nReports:")
    for k, p in report_paths.items():
        print(f"  {k}: {p}")
    return 0


def cmd_run(config: Settings, args: argparse.Namespace) -> int:
    if not getattr(args, "skip_fetch", False):
        cmd_fetch(config, args)
    cmd_backtest(config, args)
    # Convert run args to signals args namespace expectations.
    if not hasattr(args, "persist_state"):
        args.persist_state = True
    if not hasattr(args, "as_of"):
        args.as_of = None
    return cmd_signals(config, args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trade_system", description="Iran stock market decision-support system")
    parser.add_argument("--config", default=None, help="Path to settings.json")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="Check environment and API connectivity")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("portfolio", help="Parse Mofid portfolio export")
    p.set_defaults(func=cmd_portfolio)

    p = sub.add_parser("fetch", help="Fetch snapshot, universe and daily candles from the configured provider")
    p.add_argument("--force", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="Limit universe size for a quick test")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("backtest", help="Run walk-forward backtest and gate evaluation")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("signals", help="Generate daily signals, order sheet and report")
    p.add_argument("--persist-state", action="store_true")
    p.add_argument("--as-of", default=None)
    p.set_defaults(func=cmd_signals)

    p = sub.add_parser("run", help="Run fetch, backtest and signals in one go")
    p.add_argument("--force", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip-fetch", action="store_true")
    p.add_argument("--as-of", default=None)
    p.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    try:
        return int(args.func(config, args))
    except MarketDataError as exc:
        print(f"Data provider error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
