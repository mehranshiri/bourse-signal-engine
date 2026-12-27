"""Live state: the persisted state of the live strategy.

Owns the **Protection window**, **Peak equity**, the last **Decision session**, **Tranche**
progress and the equity history file.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings
from .utils import ensure_dir

DEFAULT_PROTECTION_DAYS = 14
STATE_PATH = "data/state/live_state.json"
EQUITY_HISTORY_PATH = "data/state/equity_history.csv"


@dataclass
class LiveState:
    started_at: str | None = None
    protection_until: str | None = None
    peak_equity: float | None = None
    last_decision_date: str | None = None
    deployment: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, config: Settings) -> "LiveState":
        path = config.resolve_path(STATE_PATH)
        data: dict[str, Any] = {}
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
        peak = data.get("peak_equity")
        return cls(
            started_at=data.get("started_at"),
            protection_until=data.get("protection_until"),
            peak_equity=float(peak) if peak is not None else None,
            last_decision_date=data.get("last_decision_date"),
            deployment=dict(data.get("deployment") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.started_at is not None:
            out["started_at"] = self.started_at
        if self.protection_until is not None:
            out["protection_until"] = self.protection_until
        if self.peak_equity is not None:
            out["peak_equity"] = self.peak_equity
        if self.last_decision_date is not None:
            out["last_decision_date"] = self.last_decision_date
        if self.deployment:
            out["deployment"] = dict(self.deployment)
        return out

    def save(self, config: Settings) -> Path:
        path = config.resolve_path(STATE_PATH)
        ensure_dir(path.parent)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @property
    def is_fresh(self) -> bool:
        return self.started_at is None

    def update_peak(self, total_equity: float) -> float:
        if self.peak_equity is not None:
            return max(float(self.peak_equity), total_equity)
        return total_equity

    def protection_active(self, as_of: dt.date) -> bool:
        if self.protection_until:
            return as_of.isoformat() <= str(self.protection_until)
        return self.is_fresh

    def ensure_started(self, as_of: dt.date, total_equity: float, protection_days: int) -> None:
        if self.is_fresh:
            self.started_at = as_of.isoformat()
            self.protection_until = (as_of + dt.timedelta(days=protection_days)).isoformat()
            self.peak_equity = total_equity
        else:
            self.peak_equity = self.update_peak(total_equity)

    def last_decision(self) -> dt.date | None:
        if not self.last_decision_date:
            return None
        try:
            return dt.date.fromisoformat(str(self.last_decision_date))
        except ValueError:
            return None


def append_equity_history(
    config: Settings,
    as_of: dt.date,
    equity: float,
    cash: float,
    stocks: float,
) -> None:
    path = config.resolve_path(EQUITY_HISTORY_PATH)
    ensure_dir(path.parent)
    exists = path.exists()
    with path.open("a", encoding="utf-8") as f:
        if not exists:
            f.write("date,equity_toman,cash_toman,stocks_toman\n")
        f.write(f"{as_of.isoformat()},{equity:.0f},{cash:.0f},{stocks:.0f}\n")
