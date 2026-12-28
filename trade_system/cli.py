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
from .ledger import (
    backfill_from_reports,
    backup_ledger,
    capture_snapshot,
    find_order_context,
    format_history_text,
    ledger_history,
    record_cash_flow,
    record_trade,
)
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
    snapshot_date = dt.date.fromisoformat(args.as_of) if getattr(args, "as_of", None) else dt.date.today()
    warnings = capture_snapshot(
        config,
        snapshot,
        snapshot_date,
        source_path=config.resolve_path(config.capital.portfolio_file),
    )
    print(f"Ledger snapshot: {snapshot_date.isoformat()}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    return 0


def _prompt_text(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default not in (None, "") else ""
    raw = input(f"{label}{suffix}: ").strip()
    if raw:
        return raw
    return default if default is not None else ""


def _prompt_float(label: str, default: float | None = None) -> float:
    while True:
        default_text = f"{default:g}" if default is not None else None
        raw = _prompt_text(label, default_text)
        if raw == "":
            if default is not None:
                return float(default)
            continue
        try:
            return float(raw)
        except ValueError:
            print(f"Invalid number: {raw}")


def cmd_ledger_record(config: Settings, args: argparse.Namespace) -> int:
    today = dt.date.today()
    date_value = args.date if args.date is not None else _prompt_text("Trade date (YYYY-MM-DD)", today.isoformat())
    if not date_value:
        date_value = today.isoformat()
    trade_date = dt.date.fromisoformat(date_value)
    symbol = args.symbol if args.symbol is not None else _prompt_text("Symbol")
    if not symbol:
        raise ValueError("Symbol is required")
    side_value = args.side if args.side is not None else _prompt_text("Side (BUY/SELL)")
    side_value = str(side_value).strip().upper()
    if side_value not in {"BUY", "SELL"}:
        raise ValueError(f"Invalid side: {side_value}")
    context = find_order_context(config, trade_date, symbol, side_value)
    quantity = args.quantity if args.quantity is not None else _prompt_float("Quantity")
    auto_price = context.get("price_ref_toman") if context else None
    price_default = float(auto_price) if auto_price is not None else None
    price = args.price if args.price is not None else _prompt_float("Execution price (Toman)", price_default)
    fees = args.fees if args.fees is not None else _prompt_float("Fees (Toman)", 0.0)
    if args.reason is not None:
        reason = args.reason
    elif context and context.get("reason") is not None:
        reason = str(context["reason"])
    else:
        reason = _prompt_text("Reason", "")
    score = context.get("score") if context else None
    stop_level = context.get("stop_level_toman") if context else None
    trade = record_trade(
        config,
        trade_date=trade_date,
        symbol=symbol,
        side=side_value,
        quantity=quantity,
        price_toman=price,
        fees_toman=fees,
        reason=reason,
        decision_date=trade_date if context else None,
        score=float(score) if score is not None else None,
        stop_level_toman=float(stop_level) if stop_level is not None else None,
        context_json=json.dumps(context, ensure_ascii=False) if context else None,
        note=args.note,
    )
    print(
        f"Recorded {trade['side']} {trade['symbol']} qty={trade['quantity']:g} "
        f"price={format_toman(trade['price_toman'])} toman on {trade['trade_date']}"
    )
    return 0


def cmd_ledger_cash(config: Settings, args: argparse.Namespace) -> int:
    today = dt.date.today()
    date_value = args.date if args.date is not None else _prompt_text("Date (YYYY-MM-DD)", today.isoformat())
    if not date_value:
        date_value = today.isoformat()
    flow_date = dt.date.fromisoformat(date_value)
    kind_value = args.kind if args.kind is not None else _prompt_text("Kind (deposit/withdraw/repay)")
    kind = str(kind_value).strip().lower()
    if kind not in {"deposit", "withdraw", "repay"}:
        raise ValueError(f"Invalid cash flow kind: {kind}")
    amount = args.amount if args.amount is not None else _prompt_float("Amount (Toman)")
    note = args.note if args.note is not None else _prompt_text("Note", "")
    flow = record_cash_flow(config, date=flow_date, kind=kind, amount_toman=amount, note=note)
    print(
        f"Recorded {flow['kind']} of {format_toman(flow['amount_toman'])} toman on {flow['date']}"
    )
    return 0


def cmd_ledger_backfill(config: Settings, args: argparse.Namespace) -> int:
    result = backfill_from_reports(config)
    imported = ", ".join(result["imported"]) or "none"
    print(f"Backfilled snapshots: {imported}")
    if result["skipped"]:
        print(f"Skipped existing snapshots: {', '.join(result['skipped'])}")
    return 0


def cmd_ledger_backup(config: Settings, args: argparse.Namespace) -> int:
    path = backup_ledger(config)
    print(f"Ledger backup: {path}")
    return 0


def cmd_ledger_history(config: Settings, args: argparse.Namespace) -> int:
    payload = ledger_history(config)
    if getattr(args, "json_output", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_history_text(config, payload))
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
    rc = cmd_signals(config, args)
    if rc != 0:
        return rc
    snapshot_date = dt.date.fromisoformat(args.as_of) if getattr(args, "as_of", None) else dt.date.today()
    snapshot = load_portfolio(config)
    warnings = capture_snapshot(
        config,
        snapshot,
        snapshot_date,
        source_path=config.resolve_path(config.capital.portfolio_file),
    )
    print(f"Ledger snapshot: {snapshot_date.isoformat()}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trade_system", description="Iran stock market decision-support system")
    parser.add_argument("--config", default=None, help="Path to settings.json")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="Check environment and API connectivity")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("portfolio", help="Parse Mofid portfolio export")
    p.add_argument("--as-of", default=None, help="Snapshot date (YYYY-MM-DD)")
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

    p_ledger = sub.add_parser("ledger", help="Record executed trades, Holdings snapshots and history")
    ledger_sub = p_ledger.add_subparsers(dest="ledger_command", required=True)

    p_rec = ledger_sub.add_parser("record", help="Record an executed trade")
    p_rec.add_argument("--date", default=None, help="Trade date (YYYY-MM-DD)")
    p_rec.add_argument("--symbol", default=None)
    p_rec.add_argument("--side", default=None, help="BUY or SELL")
    p_rec.add_argument("--quantity", type=float, default=None)
    p_rec.add_argument("--price", type=float, default=None, help="Execution price in Toman")
    p_rec.add_argument("--fees", type=float, default=None, help="Fees in Toman")
    p_rec.add_argument("--reason", default=None)
    p_rec.add_argument("--note", default=None)
    p_rec.set_defaults(func=cmd_ledger_record)

    p_cash = ledger_sub.add_parser("cash", help="Record a deposit, withdrawal or repayment")
    p_cash.add_argument("--date", default=None, help="Flow date (YYYY-MM-DD)")
    p_cash.add_argument("--kind", default=None, help="deposit, withdraw or repay")
    p_cash.add_argument("--amount", type=float, default=None, help="Amount in Toman")
    p_cash.add_argument("--note", default=None)
    p_cash.set_defaults(func=cmd_ledger_cash)

    p_backfill = ledger_sub.add_parser("backfill", help="Import existing dated Holdings reports")
    p_backfill.set_defaults(func=cmd_ledger_backfill)

    p_backup = ledger_sub.add_parser("backup", help="Write a dated local ledger backup and keep the last 30")
    p_backup.set_defaults(func=cmd_ledger_backup)

    p_hist = ledger_sub.add_parser("history", help="Show ledger snapshots, performance and trade outcomes")
    p_hist.add_argument("--json", action="store_true", dest="json_output")
    p_hist.set_defaults(func=cmd_ledger_history)
    return parser


def main(argv: list[str] | None = None, config: Settings | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = config if config is not None else load_config(args.config)
    try:
        return int(args.func(settings, args))
    except MarketDataError as exc:
        print(f"Data provider error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
