"""SQLite ledger: executed trades, dated Holdings snapshots, cash flows and history.

The ledger stores made decisions only; it has no proposal table. A recorded trade may carry
the matched Order context from that date's signals report. It never stores fetched market
data beyond the benchmark levels copied onto snapshots. Money is stored as integer Rial and
rendered in Toman by the CLI.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, NamedTuple

import pandas as pd

from .config import Settings
from .portfolio import PortfolioSnapshot
from .utils import ensure_dir, format_pct, format_toman, normalize_symbol

LEDGER_PATH = "data/ledger.db"
BACKUP_DIR = "data/backups"
BACKUP_KEEP = 30
TRADE_SIDES = ("BUY", "SELL")
CASH_FLOW_KINDS = ("deposit", "withdraw", "repay")


class _HoldingRow(NamedTuple):
    snapshot_date: str
    symbol: str
    name: str | None
    quantity: float | None
    bonus_shares: float | None
    rights: float | None
    avg_buy_price_rial: int | None
    last_price_rial: int | None
    closing_price_rial: int | None
    value_rial: int | None
    pnl_rial: int | None
    pnl_pct: float | None
    weight: float | None

_SCHEMA_V1 = """
CREATE TABLE trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    decision_date TEXT,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    quantity REAL NOT NULL,
    price_rial INTEGER NOT NULL,
    fees_rial INTEGER NOT NULL DEFAULT 0,
    gross_rial INTEGER NOT NULL,
    reason TEXT,
    score REAL,
    stop_level_rial INTEGER,
    context_json TEXT,
    note TEXT
);

CREATE TABLE snapshots (
    date TEXT PRIMARY KEY,
    captured_at TEXT NOT NULL,
    source_file TEXT,
    source_hash TEXT,
    backfilled INTEGER NOT NULL DEFAULT 0,
    cash_rial INTEGER,
    stocks_value_rial INTEGER,
    total_rial INTEGER,
    tedpix REAL,
    tedpix_ew REAL,
    tedpix_date TEXT,
    tedpix_ew_date TEXT
);

CREATE TABLE holdings (
    snapshot_date TEXT NOT NULL REFERENCES snapshots(date) ON DELETE CASCADE,
    symbol TEXT NOT NULL,
    name TEXT,
    quantity REAL,
    bonus_shares REAL,
    rights REAL,
    avg_buy_price_rial INTEGER,
    last_price_rial INTEGER,
    closing_price_rial INTEGER,
    value_rial INTEGER,
    pnl_rial INTEGER,
    pnl_pct REAL,
    weight REAL,
    PRIMARY KEY (snapshot_date, symbol)
);

CREATE TABLE cash_flows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('deposit', 'withdraw', 'repay')),
    amount_rial INTEGER NOT NULL,
    note TEXT,
    recorded_at TEXT NOT NULL
);

CREATE INDEX idx_trades_date_symbol ON trades(trade_date, symbol);
CREATE INDEX idx_cash_flows_date ON cash_flows(date);
"""

_MIGRATIONS: tuple[tuple[int, str], ...] = ((1, _SCHEMA_V1),)


def _now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="microseconds")


def _parse_date(value: dt.date | str) -> dt.date:
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


def _to_rial(config: Settings, toman: float | int | None) -> int | None:
    if toman is None:
        return None
    return int(round(float(toman) * config.capital.rial_per_toman))


def _to_toman(config: Settings, rial: float | int | None) -> float | None:
    if rial is None:
        return None
    return float(rial) / config.capital.rial_per_toman


@contextmanager
def _connect(config: Settings) -> Iterator[sqlite3.Connection]:
    path = config.resolve_path(LEDGER_PATH)
    ensure_dir(path.parent)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        _migrate(conn)
        yield conn
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    for target, script in _MIGRATIONS:
        if version < target:
            conn.executescript(script)
            conn.execute(f"PRAGMA user_version = {target}")
            conn.commit()
            version = target


def record_trade(
    config: Settings,
    *,
    trade_date: dt.date | str,
    symbol: str,
    side: str,
    quantity: float,
    price_toman: float,
    fees_toman: float = 0.0,
    reason: str | None = None,
    decision_date: dt.date | str | None = None,
    score: float | None = None,
    stop_level_toman: float | None = None,
    context_json: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    trade_day = _parse_date(trade_date)
    normalized_symbol = normalize_symbol(symbol)
    normalized_side = str(side).strip().upper()
    if normalized_side not in TRADE_SIDES:
        raise ValueError(f"Invalid side: {side}")
    qty = float(quantity)
    price_value = float(price_toman)
    fees_value = float(fees_toman or 0.0)
    if qty <= 0:
        raise ValueError("Quantity must be positive")
    if price_value <= 0:
        raise ValueError("Price must be positive")
    if fees_value < 0:
        raise ValueError("Fees cannot be negative")
    price_rial = int(_to_rial(config, price_value))
    fees_rial = int(_to_rial(config, fees_value))
    gross_rial = int(round(qty * price_rial))
    decision_day = _parse_date(decision_date).isoformat() if decision_date else None
    recorded_at = _now_iso()
    with _connect(config) as conn:
        cursor = conn.execute(
            """
            INSERT INTO trades (
                recorded_at, trade_date, decision_date, symbol, side, quantity,
                price_rial, fees_rial, gross_rial, reason, score, stop_level_rial,
                context_json, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recorded_at,
                trade_day.isoformat(),
                decision_day,
                normalized_symbol,
                normalized_side,
                qty,
                price_rial,
                fees_rial,
                gross_rial,
                reason,
                float(score) if score is not None else None,
                _to_rial(config, stop_level_toman),
                context_json,
                note,
            ),
        )
        trade_id = int(cursor.lastrowid)
        conn.commit()
        row = conn.execute("SELECT * FROM trades WHERE id = ?", (trade_id,)).fetchone()
        return _trade_payload(config, row)


def _cash_flow_payload(config: Settings, row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "date": row["date"],
        "kind": row["kind"],
        "amount_toman": _to_toman(config, row["amount_rial"]),
        "note": row["note"],
        "recorded_at": row["recorded_at"],
    }


def record_cash_flow(
    config: Settings,
    *,
    date: dt.date | str,
    kind: str,
    amount_toman: float,
    note: str | None = None,
) -> dict[str, Any]:
    flow_day = _parse_date(date)
    normalized_kind = str(kind).strip().lower()
    if normalized_kind not in CASH_FLOW_KINDS:
        raise ValueError(f"Invalid cash flow kind: {kind}")
    amount_value = float(amount_toman)
    if amount_value <= 0:
        raise ValueError("Amount must be positive")
    amount_rial = int(_to_rial(config, amount_value))
    recorded_at = _now_iso()
    with _connect(config) as conn:
        cursor = conn.execute(
            "INSERT INTO cash_flows (date, kind, amount_rial, note, recorded_at) VALUES (?, ?, ?, ?, ?)",
            (flow_day.isoformat(), normalized_kind, amount_rial, note, recorded_at),
        )
        flow_id = int(cursor.lastrowid)
        conn.commit()
        row = conn.execute("SELECT * FROM cash_flows WHERE id = ?", (flow_id,)).fetchone()
        return _cash_flow_payload(config, row)


def find_order_context(
    config: Settings,
    trade_date: dt.date | str,
    symbol: str,
    side: str,
) -> dict[str, Any] | None:
    """Return the matching Order from that date's signals report, if any."""
    day = _parse_date(trade_date)
    path = config.resolve_path(f"reports/signals_{day.isoformat()}.json")
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    payload = data.get("signals", data) if isinstance(data, dict) else {}
    orders = payload.get("orders") or []
    target_symbol = normalize_symbol(symbol)
    target_side = str(side).strip().upper()
    for order in orders:
        if not isinstance(order, dict):
            continue
        if (
            normalize_symbol(order.get("symbol")) == target_symbol
            and str(order.get("action", "")).strip().upper() == target_side
        ):
            return dict(order)
    return None


def _decode_context(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


def _trade_payload(config: Settings, row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "recorded_at": row["recorded_at"],
        "trade_date": row["trade_date"],
        "decision_date": row["decision_date"],
        "symbol": row["symbol"],
        "side": row["side"],
        "quantity": float(row["quantity"]),
        "price_toman": _to_toman(config, row["price_rial"]),
        "fees_toman": _to_toman(config, row["fees_rial"]),
        "gross_toman": _to_toman(config, row["gross_rial"]),
        "reason": row["reason"],
        "score": row["score"],
        "stop_level_toman": _to_toman(config, row["stop_level_rial"]),
        "context": _decode_context(row["context_json"]),
        "note": row["note"],
    }


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _benchmark_series(config: Settings, symbol: str) -> list[tuple[dt.date, float]]:
    path = config.resolve_path("data/panels/benchmark.csv")
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path, index_col="date", parse_dates=["date"], encoding="utf-8-sig")
    except Exception:  # noqa: BLE001
        return []
    if symbol not in df.columns:
        return []
    series = pd.to_numeric(df[symbol], errors="coerce").dropna()
    pairs = [(pd.Timestamp(index).date(), float(value)) for index, value in series.items()]
    pairs.sort(key=lambda pair: pair[0])
    return pairs


def _benchmark_levels(config: Settings, snapshot_date: dt.date) -> dict[str, Any]:
    levels: dict[str, Any] = {
        "tedpix": None,
        "tedpix_date": None,
        "tedpix_ew": None,
        "tedpix_ew_date": None,
    }
    for key, symbol in (
        ("tedpix", config.backtest.benchmark_symbol),
        ("tedpix_ew", config.backtest.equal_weight_benchmark_symbol),
    ):
        pairs = [pair for pair in _benchmark_series(config, symbol) if pair[0] <= snapshot_date]
        if not pairs:
            continue
        actual_date, level = pairs[-1]
        levels[key] = level
        levels[f"{key}_date"] = actual_date.isoformat()
    return levels


def _reconcile_snapshot(
    conn: sqlite3.Connection,
    config: Settings,
    snapshot_day: dt.date,
    cash_rial: int | None,
    holding_rows: list[_HoldingRow],
) -> list[str]:
    day_iso = snapshot_day.isoformat()
    previous = conn.execute(
        "SELECT * FROM snapshots WHERE date < ? ORDER BY date DESC LIMIT 1", (day_iso,)
    ).fetchone()
    if previous is None:
        return []
    prev_date = previous["date"]
    warnings: list[str] = []
    prev_holdings = {
        row["symbol"]: float(row["quantity"] or 0.0)
        for row in conn.execute("SELECT symbol, quantity FROM holdings WHERE snapshot_date = ?", (prev_date,))
    }
    new_holdings = {row.symbol: float(row.quantity or 0.0) for row in holding_rows}
    net_trades: dict[str, float] = defaultdict(float)
    for row in conn.execute(
        """
        SELECT symbol, side, quantity FROM trades
        WHERE trade_date <= ?
          AND (trade_date > ? OR (trade_date = ? AND recorded_at > ?))
        """,
        (day_iso, prev_date, prev_date, previous["captured_at"]),
    ):
        qty = float(row["quantity"])
        net_trades[row["symbol"]] += qty if row["side"] == "BUY" else -qty
    for symbol in sorted(set(prev_holdings) | set(new_holdings)):
        delta = new_holdings.get(symbol, 0.0) - prev_holdings.get(symbol, 0.0)
        expected = net_trades.get(symbol, 0.0)
        if abs(delta - expected) > 1e-3:
            warnings.append(
                f"quantity mismatch for {symbol} on {day_iso}: snapshot change {delta:+g}, "
                f"recorded trades {expected:+g}"
            )
    if previous["cash_rial"] is not None and cash_rial is not None:
        expected_flow = 0
        for row in conn.execute(
            "SELECT kind, amount_rial FROM cash_flows WHERE date > ? AND date <= ?",
            (prev_date, day_iso),
        ):
            amount = int(row["amount_rial"])
            expected_flow += amount if row["kind"] == "deposit" else -amount
        delta_cash = int(cash_rial) - int(previous["cash_rial"])
        if abs(delta_cash - expected_flow) > 1:
            warnings.append(
                f"cash mismatch on {day_iso}: snapshot change "
                f"{format_toman(_to_toman(config, delta_cash))} toman, "
                f"recorded flows {format_toman(_to_toman(config, expected_flow))} toman"
            )
    return warnings


def _insert_snapshot(
    conn: sqlite3.Connection,
    *,
    day_iso: str,
    source_file: str | None,
    source_hash: str | None,
    backfilled: bool,
    cash_rial: int | None,
    stocks_rial: int | None,
    total_rial: int | None,
    benchmark: dict[str, Any],
    holding_rows: list[_HoldingRow],
) -> None:
    conn.execute("DELETE FROM snapshots WHERE date = ?", (day_iso,))
    conn.execute(
        """
        INSERT INTO snapshots (
            date, captured_at, source_file, source_hash, backfilled,
            cash_rial, stocks_value_rial, total_rial,
            tedpix, tedpix_ew, tedpix_date, tedpix_ew_date
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            day_iso,
            _now_iso(),
            source_file,
            source_hash,
            1 if backfilled else 0,
            cash_rial,
            stocks_rial,
            total_rial,
            benchmark["tedpix"],
            benchmark["tedpix_ew"],
            benchmark["tedpix_date"],
            benchmark["tedpix_ew_date"],
        ),
    )
    conn.executemany(
        """
        INSERT INTO holdings (
            snapshot_date, symbol, name, quantity, bonus_shares, rights,
            avg_buy_price_rial, last_price_rial, closing_price_rial,
            value_rial, pnl_rial, pnl_pct, weight
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        holding_rows,
    )
    conn.commit()


def capture_snapshot(
    config: Settings,
    portfolio: PortfolioSnapshot,
    snapshot_date: dt.date | str,
) -> list[str]:
    snapshot_day = _parse_date(snapshot_date)
    day_iso = snapshot_day.isoformat()
    source_path = config.resolve_path(config.capital.portfolio_file)
    source_file = source_path.name
    source_hash = _sha256_file(source_path)
    benchmark = _benchmark_levels(config, snapshot_day)
    cash_rial = _to_rial(config, portfolio.cash_toman)
    stocks_rial = _to_rial(config, portfolio.stocks_value_toman)
    total_rial = cash_rial + stocks_rial if cash_rial is not None and stocks_rial is not None else None
    total_toman = portfolio.total_value_toman
    holding_rows: list[_HoldingRow] = []
    for holding in portfolio.holdings:
        symbol = normalize_symbol(holding.symbol)
        weight = (holding.value_toman / total_toman) if total_toman else 0.0
        holding_rows.append(
            _HoldingRow(
                day_iso,
                symbol,
                holding.name,
                float(holding.quantity),
                float(holding.bonus_shares),
                float(holding.rights),
                _to_rial(config, holding.avg_buy_price_toman),
                _to_rial(config, holding.last_price_toman),
                _to_rial(config, holding.closing_price_toman),
                _to_rial(config, holding.value_toman),
                _to_rial(config, holding.pnl_toman),
                holding.pnl_pct,
                weight,
            )
        )
    with _connect(config) as conn:
        warnings = _reconcile_snapshot(conn, config, snapshot_day, cash_rial, holding_rows)
        _insert_snapshot(
            conn,
            day_iso=day_iso,
            source_file=source_file,
            source_hash=source_hash,
            backfilled=False,
            cash_rial=cash_rial,
            stocks_rial=stocks_rial,
            total_rial=total_rial,
            benchmark=benchmark,
            holding_rows=holding_rows,
        )
    return warnings


def _compute_performance(
    snapshot_rows: list[sqlite3.Row],
    flow_rows: list[sqlite3.Row],
) -> dict[str, Any]:
    complete = [
        row
        for row in snapshot_rows
        if row["cash_rial"] is not None and row["total_rial"] is not None
    ]
    result: dict[str, Any] = {
        "start_date": None,
        "end_date": None,
        "twr": None,
        "benchmark_return": None,
        "excess_return": None,
    }
    if len(complete) < 2:
        return result
    total_factor = 1.0
    valid = True
    for start, end in zip(complete, complete[1:]):
        start_date = _parse_date(start["date"])
        end_date = _parse_date(end["date"])
        days = (end_date - start_date).days
        if days <= 0 or start["total_rial"] == 0:
            valid = False
            break
        interval_flows: list[tuple[int, float]] = []
        for flow in flow_rows:
            flow_date = _parse_date(flow["date"])
            if start_date < flow_date <= end_date:
                amount = int(flow["amount_rial"])
                signed = amount if flow["kind"] == "deposit" else -amount
                weight = (end_date - flow_date).days / days
                interval_flows.append((signed, weight))
        net_flow = sum(amount for amount, _ in interval_flows)
        weighted_flow = sum(amount * weight for amount, weight in interval_flows)
        denominator = float(start["total_rial"]) + weighted_flow
        if denominator == 0:
            valid = False
            break
        interval_return = (float(end["total_rial"]) - float(start["total_rial"]) - net_flow) / denominator
        total_factor *= 1.0 + interval_return
    twr = (total_factor - 1.0) if valid else None
    start_level = complete[0]["tedpix"]
    end_level = complete[-1]["tedpix"]
    benchmark_return = None
    if start_level not in (None, 0) and end_level is not None:
        benchmark_return = float(end_level) / float(start_level) - 1.0
    excess_return = (
        twr - benchmark_return if twr is not None and benchmark_return is not None else None
    )
    result.update(
        {
            "start_date": complete[0]["date"],
            "end_date": complete[-1]["date"],
            "twr": twr,
            "benchmark_return": benchmark_return,
            "excess_return": excess_return,
        }
    )
    return result


def _benchmark_return(
    points: list[tuple[dt.date, float]],
    start_date: dt.date,
    end_date: dt.date,
) -> float | None:
    if not points:
        return None
    start_level = None
    end_level = None
    for date, level in points:
        if date <= start_date:
            start_level = level
        if date <= end_date:
            end_level = level
    if start_level in (None, 0) or end_level is None:
        return None
    return float(end_level) / float(start_level) - 1.0


def _compute_trade_outcomes(
    config: Settings,
    trade_rows: list[sqlite3.Row],
    holding_rows: list[sqlite3.Row],
    snapshot_rows: list[sqlite3.Row],
) -> list[dict[str, Any]]:
    benchmark_points = _benchmark_series(config, config.backtest.benchmark_symbol)
    if not benchmark_points:
        benchmark_points = [
            (_parse_date(row["date"]), float(row["tedpix"]))
            for row in snapshot_rows
            if row["tedpix"] is not None
        ]
    latest_prices: dict[str, tuple[dt.date, int]] = {}
    for row in holding_rows:
        price_rial = row["last_price_rial"] if row["last_price_rial"] is not None else row["closing_price_rial"]
        if price_rial is None:
            continue
        latest_prices[row["symbol"]] = (_parse_date(row["snapshot_date"]), int(price_rial))

    inventory: dict[str, dict[str, float]] = {}
    outcomes: list[dict[str, Any]] = []
    for row in trade_rows:
        symbol = row["symbol"]
        side = row["side"]
        quantity = float(row["quantity"])
        trade_date = _parse_date(row["trade_date"])
        # avg_entry_ordinal is the quantity-weighted average entry date as a date ordinal.
        state = inventory.setdefault(symbol, {"qty": 0.0, "cost": 0.0, "avg_entry_ordinal": 0.0})
        if side == "BUY":
            new_qty = state["qty"] + quantity
            if new_qty > 0:
                state["avg_entry_ordinal"] = (
                    state["avg_entry_ordinal"] * state["qty"] + trade_date.toordinal() * quantity
                ) / new_qty
            state["qty"] = new_qty
            state["cost"] += int(row["gross_rial"]) + int(row["fees_rial"])
            continue

        available = state["qty"]
        matched = min(available, quantity)
        if matched <= 1e-9 or available <= 1e-9:
            outcomes.append(
                {
                    "status": "realized",
                    "symbol": symbol,
                    "entry_date": None,
                    "exit_date": trade_date.isoformat(),
                    "quantity": quantity,
                    "avg_cost_toman": None,
                    "exit_price_toman": _to_toman(config, int(row["price_rial"])),
                    "pnl_toman": None,
                    "return_pct": None,
                    "holding_days": None,
                    "benchmark_return": None,
                }
            )
            continue

        avg_cost_rial = state["cost"] / available
        matched_cost_rial = avg_cost_rial * matched
        proceeds_total_rial = int(row["gross_rial"]) - int(row["fees_rial"])
        proceeds_rial = proceeds_total_rial * (matched / quantity) if quantity else 0.0
        pnl_rial = proceeds_rial - matched_cost_rial
        entry_ordinal = state["avg_entry_ordinal"]
        entry_date = dt.date.fromordinal(int(round(entry_ordinal)))
        holding_days = max(0, int(round(trade_date.toordinal() - entry_ordinal)))
        benchmark = _benchmark_return(benchmark_points, entry_date, trade_date)
        outcomes.append(
            {
                "status": "realized",
                "symbol": symbol,
                "entry_date": entry_date.isoformat(),
                "exit_date": trade_date.isoformat(),
                "quantity": matched,
                "avg_cost_toman": _to_toman(config, avg_cost_rial),
                "exit_price_toman": _to_toman(config, int(row["price_rial"])),
                "pnl_toman": _to_toman(config, pnl_rial),
                "return_pct": (pnl_rial / matched_cost_rial) if matched_cost_rial else None,
                "holding_days": holding_days,
                "benchmark_return": benchmark,
            }
        )
        state["qty"] = available - matched
        state["cost"] -= matched_cost_rial
        if state["qty"] <= 1e-9:
            state["qty"] = 0.0
            state["cost"] = 0.0
            state["avg_entry_ordinal"] = 0.0

    for symbol in sorted(inventory):
        state = inventory[symbol]
        if state["qty"] <= 1e-9:
            continue
        entry_ordinal = state["avg_entry_ordinal"]
        entry_date = dt.date.fromordinal(int(round(entry_ordinal)))
        avg_cost_rial = state["cost"] / state["qty"]
        price_info = latest_prices.get(symbol)
        if price_info is None:
            outcomes.append(
                {
                    "status": "open",
                    "symbol": symbol,
                    "entry_date": entry_date.isoformat(),
                    "exit_date": None,
                    "quantity": state["qty"],
                    "avg_cost_toman": _to_toman(config, avg_cost_rial),
                    "exit_price_toman": None,
                    "pnl_toman": None,
                    "return_pct": None,
                    "holding_days": None,
                    "benchmark_return": None,
                }
            )
            continue
        exit_date, price_rial = price_info
        market_value_rial = state["qty"] * price_rial
        pnl_rial = market_value_rial - state["cost"]
        return_pct = (pnl_rial / state["cost"]) if state["cost"] else None
        holding_days = max(0, int(round(exit_date.toordinal() - entry_ordinal)))
        outcomes.append(
            {
                "status": "open",
                "symbol": symbol,
                "entry_date": entry_date.isoformat(),
                "exit_date": exit_date.isoformat(),
                "quantity": state["qty"],
                "avg_cost_toman": _to_toman(config, avg_cost_rial),
                "exit_price_toman": _to_toman(config, price_rial),
                "pnl_toman": _to_toman(config, pnl_rial),
                "return_pct": return_pct,
                "holding_days": holding_days,
                "benchmark_return": _benchmark_return(benchmark_points, entry_date, exit_date),
            }
        )
    return outcomes


def _cell_value(row: dict[str, Any], key: str) -> Any:
    value = row.get(key)
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _cell_float(row: dict[str, Any], key: str) -> float | None:
    value = _cell_value(row, key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def backfill_from_reports(config: Settings) -> dict[str, list[str]]:
    """Import existing dated Holdings reports as backfilled snapshots."""
    reports_dir = config.resolve_path("reports")
    imported: list[str] = []
    skipped: list[str] = []
    if not reports_dir.exists():
        return {"imported": imported, "skipped": skipped}
    entries: list[tuple[dt.date, Path]] = []
    for path in reports_dir.glob("holdings_*.csv"):
        date_part = path.stem[len("holdings_") :]
        try:
            day = dt.date.fromisoformat(date_part)
        except ValueError:
            continue
        entries.append((day, path))
    entries.sort(key=lambda item: item[0])
    with _connect(config) as conn:
        for day, path in entries:
            day_iso = day.isoformat()
            existing = conn.execute("SELECT 1 FROM snapshots WHERE date = ?", (day_iso,)).fetchone()
            if existing is not None:
                skipped.append(day_iso)
                continue
            df = pd.read_csv(path, encoding="utf-8-sig")
            benchmark = _benchmark_levels(config, day)
            holding_rows: list[_HoldingRow] = []
            for record in df.to_dict(orient="records"):
                symbol_value = _cell_value(record, "symbol")
                symbol = normalize_symbol(symbol_value or "")
                if not symbol:
                    continue
                name_value = _cell_value(record, "name")
                holding_rows.append(
                    _HoldingRow(
                        day_iso,
                        symbol,
                        str(name_value) if name_value is not None else symbol,
                        _cell_float(record, "quantity"),
                        None,
                        None,
                        _to_rial(config, _cell_float(record, "avg_buy_price_toman")),
                        _to_rial(config, _cell_float(record, "price_toman")),
                        None,
                        _to_rial(config, _cell_float(record, "value_toman")),
                        _to_rial(config, _cell_float(record, "pnl_toman")),
                        None,
                        _cell_float(record, "weight"),
                    )
                )
            stocks_rial = sum(row.value_rial or 0 for row in holding_rows)
            _insert_snapshot(
                conn,
                day_iso=day_iso,
                source_file=path.name,
                source_hash=_sha256_file(path),
                backfilled=True,
                cash_rial=None,
                stocks_rial=stocks_rial,
                total_rial=None,
                benchmark=benchmark,
                holding_rows=holding_rows,
            )
            imported.append(day_iso)
    return {"imported": imported, "skipped": skipped}


def backup_ledger(config: Settings) -> Path:
    backup_dir = ensure_dir(config.resolve_path(BACKUP_DIR))
    target = backup_dir / f"ledger_{dt.date.today():%Y%m%d}.db"
    temp_target = backup_dir / f"{target.name}.tmp"
    with _connect(config) as source:
        if temp_target.exists():
            temp_target.unlink()
        destination = sqlite3.connect(temp_target)
        try:
            source.backup(destination)
        finally:
            destination.close()
    os.replace(temp_target, target)
    backups = sorted(backup_dir.glob("ledger_*.db"))
    for old in backups[:-BACKUP_KEEP]:
        old.unlink()
    return target


def ledger_history(config: Settings) -> dict[str, Any]:
    with _connect(config) as conn:
        trade_rows = conn.execute("SELECT * FROM trades ORDER BY trade_date, id").fetchall()
        snapshot_rows = conn.execute("SELECT * FROM snapshots ORDER BY date").fetchall()
        holding_rows = conn.execute(
            "SELECT * FROM holdings ORDER BY snapshot_date, value_rial DESC, symbol"
        ).fetchall()
        flow_rows = conn.execute("SELECT * FROM cash_flows ORDER BY date, id").fetchall()
    trades = [_trade_payload(config, row) for row in trade_rows]
    holdings_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in holding_rows:
        holdings_by_date[row["snapshot_date"]].append(
            {
                "symbol": row["symbol"],
                "name": row["name"],
                "quantity": row["quantity"],
                "bonus_shares": row["bonus_shares"],
                "rights": row["rights"],
                "avg_buy_price_toman": _to_toman(config, row["avg_buy_price_rial"]),
                "last_price_toman": _to_toman(config, row["last_price_rial"]),
                "closing_price_toman": _to_toman(config, row["closing_price_rial"]),
                "value_toman": _to_toman(config, row["value_rial"]),
                "pnl_toman": _to_toman(config, row["pnl_rial"]),
                "pnl_pct": row["pnl_pct"],
                "weight": row["weight"],
            }
        )
    snapshots = [
        {
            "date": row["date"],
            "captured_at": row["captured_at"],
            "source_file": row["source_file"],
            "source_hash": row["source_hash"],
            "backfilled": bool(row["backfilled"]),
            "cash_toman": _to_toman(config, row["cash_rial"]),
            "stocks_value_toman": _to_toman(config, row["stocks_value_rial"]),
            "total_toman": _to_toman(config, row["total_rial"]),
            "tedpix": row["tedpix"],
            "tedpix_date": row["tedpix_date"],
            "tedpix_ew": row["tedpix_ew"],
            "tedpix_ew_date": row["tedpix_ew_date"],
            "holdings": holdings_by_date.get(row["date"], []),
        }
        for row in snapshot_rows
    ]
    cash_flows = [_cash_flow_payload(config, row) for row in flow_rows]
    performance = _compute_performance(snapshot_rows, flow_rows)
    trade_outcomes = _compute_trade_outcomes(config, trade_rows, holding_rows, snapshot_rows)
    return {
        "snapshots": snapshots,
        "performance": performance,
        "trades": trades,
        "cash_flows": cash_flows,
        "trade_outcomes": trade_outcomes,
    }


def format_history_text(config: Settings, payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("Holdings snapshots:")
    if not payload["snapshots"]:
        lines.append("  (none)")
    for snap in payload["snapshots"]:
        marker = " [backfilled]" if snap.get("backfilled") else ""
        lines.append(
            f"  {snap['date']} equity={format_toman(snap.get('total_toman'))} toman "
            f"cash={format_toman(snap.get('cash_toman'))} toman{marker}"
        )
    perf = payload["performance"]
    if perf.get("twr") is None:
        lines.append("Performance: -")
    else:
        lines.append(
            f"Performance: TWR={format_pct(perf.get('twr'))} "
            f"benchmark={format_pct(perf.get('benchmark_return'))} "
            f"excess={format_pct(perf.get('excess_return'))} "
            f"({perf.get('start_date')}..{perf.get('end_date')})"
        )
    lines.append("Cash flows:")
    if not payload["cash_flows"]:
        lines.append("  (none)")
    for flow in payload["cash_flows"]:
        note = f" {flow['note']}" if flow.get("note") else ""
        lines.append(
            f"  {flow['date']} {flow['kind']} {format_toman(flow['amount_toman'])} toman{note}"
        )
    lines.append("Trades:")
    if not payload["trades"]:
        lines.append("  (none)")
    for trade in payload["trades"]:
        lines.append(
            f"  {trade['trade_date']} {trade['side']} {trade['symbol']} qty={trade['quantity']:g} "
            f"price={format_toman(trade['price_toman'])} toman "
            f"fees={format_toman(trade['fees_toman'])} toman reason={trade['reason'] or '-'}"
        )
    lines.append("Trade outcomes:")
    if not payload["trade_outcomes"]:
        lines.append("  (none)")
    for outcome in payload["trade_outcomes"]:
        lines.append(
            f"  {outcome['status']} {outcome['symbol']} qty={outcome['quantity']:g} "
            f"pnl={format_toman(outcome.get('pnl_toman'))} toman "
            f"return={format_pct(outcome.get('return_pct'))} "
            f"days={outcome.get('holding_days') if outcome.get('holding_days') is not None else '-'} "
            f"benchmark={format_pct(outcome.get('benchmark_return'))}"
        )
    return "\n".join(lines)
