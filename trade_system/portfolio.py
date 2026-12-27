from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import openpyxl

from .config import Settings
from .utils import ensure_dir, normalize_symbol, safe_float


@dataclass
class Holding:
    symbol: str
    name: str
    quantity: float
    bonus_shares: float
    rights: float
    value_toman: float
    last_price_toman: float | None
    closing_price_toman: float | None
    pnl_toman: float | None
    pnl_pct: float | None
    avg_buy_price_toman: float | None
    sector_description: str
    last_transaction_date: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PortfolioSnapshot:
    holdings: list[Holding]
    cash_toman: float
    rial_per_toman: float
    source_file: str

    @property
    def stocks_value_toman(self) -> float:
        return sum(h.value_toman for h in self.holdings)

    @property
    def total_value_toman(self) -> float:
        return self.stocks_value_toman + self.cash_toman

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "cash_toman": self.cash_toman,
            "stocks_value_toman": self.stocks_value_toman,
            "total_value_toman": self.total_value_toman,
            "holdings": [h.to_dict() for h in self.holdings],
        }

    def to_records(self) -> list[dict[str, Any]]:
        total = self.total_value_toman or 1.0
        rows: list[dict[str, Any]] = []
        for h in self.holdings:
            row = h.to_dict()
            row["weight_total"] = h.value_toman / total
            rows.append(row)
        return rows


def _get_value(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def load_mofid_portfolio(path: str | Path, cash_toman: float = 0.0, rial_per_toman: float = 10.0) -> PortfolioSnapshot:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Portfolio file not found: {path}")
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.active
    raw_headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    headers = [h.replace("\u200c", " ").replace("  ", " ").strip() for h in raw_headers]
    idx = {h: i for i, h in enumerate(headers)}

    holdings: list[Holding] = []
    for values in ws.iter_rows(min_row=2, values_only=True):
        if values is None or len(values) == 0:
            continue
        raw_symbol = values[idx.get("نام نماد", 0)] if len(values) > idx.get("نام نماد", 0) else None
        if raw_symbol is None or str(raw_symbol).strip() == "":
            continue
        row: dict[str, Any] = {}
        for h, i in idx.items():
            if i < len(values):
                row[h] = values[i]

        def num(*keys: str) -> float | None:
            return safe_float(_get_value(row, *keys))

        qty = num("تعداد دارایی") or 0.0
        value_rial = num("ارزش فعلی") or 0.0
        last_price_rial = num("آخرین قیمت")
        closing_price_rial = num("قیمت پایانی", "قیمت پایانی ")
        if closing_price_rial is None:
            closing_price_rial = last_price_rial
        avg_buy_rial = num("قیمت میانگین کل خرید با لحاظ کارمزد", "قیمت میانگین کل خرید با لحاظ کارمزد ")

        name = str(_get_value(row, "توضیح نماد") or raw_symbol).strip()
        holding = Holding(
            symbol=normalize_symbol(raw_symbol),
            name=name,
            quantity=qty,
            bonus_shares=num("تعداد سهام جایزه") or 0.0,
            rights=num("تعداد حق تقدم") or 0.0,
            value_toman=value_rial / rial_per_toman,
            last_price_toman=(last_price_rial / rial_per_toman) if last_price_rial is not None else None,
            closing_price_toman=(closing_price_rial / rial_per_toman) if closing_price_rial is not None else None,
            pnl_toman=(num("سود و زیان فعلی") or 0.0) / rial_per_toman,
            pnl_pct=num("درصد سود و زیان فعلی"),
            avg_buy_price_toman=(avg_buy_rial / rial_per_toman) if avg_buy_rial is not None else None,
            sector_description=name,
            last_transaction_date=str(_get_value(row, "تاریخ آخرین تراکنش و رویداد") or ""),
        )
        # Prefer the broker-reported current value; fall back to quantity * closing price.
        if holding.value_toman <= 0 and holding.quantity and holding.closing_price_toman:
            holding.value_toman = holding.quantity * holding.closing_price_toman
        holdings.append(holding)

    return PortfolioSnapshot(
        holdings=holdings,
        cash_toman=float(cash_toman),
        rial_per_toman=float(rial_per_toman),
        source_file=str(path.name),
    )


def load_portfolio(config: Settings) -> PortfolioSnapshot:
    portfolio_path = config.resolve_path(config.capital.portfolio_file)
    return load_mofid_portfolio(
        portfolio_path,
        cash_toman=config.capital.cash_toman,
        rial_per_toman=config.capital.rial_per_toman,
    )


def save_portfolio_snapshot(snapshot: PortfolioSnapshot, path: Path) -> Path:
    import csv

    ensure_dir(path.parent)
    rows = snapshot.to_records()
    fieldnames = list(rows[0].keys()) if rows else ["symbol"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
