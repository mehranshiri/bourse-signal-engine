"""Deadline plan: repayment date, Liquidation window and repayment sell plan."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import Settings
from .trading_calendar import previous_trading_day
from .utils import jalali_to_gregorian


@dataclass(frozen=True)
class DeadlinePlan:
    deadline: dt.date
    deadline_jalali: str
    repay_toman: float
    start_days_before: int
    finish_sessions_before: int
    as_of: dt.date
    sell_factor: float

    @classmethod
    def from_settings(cls, config: Settings, as_of: dt.date) -> "DeadlinePlan":
        return cls(
            deadline=jalali_to_gregorian(config.capital.deadline_jalali),
            deadline_jalali=config.capital.deadline_jalali,
            repay_toman=config.capital.repay_toman,
            start_days_before=config.deadline.liquidation_start_days_before,
            finish_sessions_before=config.deadline.liquidation_finish_sessions_before,
            as_of=as_of,
            sell_factor=config.costs.sell_factor,
        )

    @property
    def days_to_deadline(self) -> int:
        return (self.deadline - self.as_of).days

    @property
    def liquidation_start(self) -> dt.date:
        return self.deadline - dt.timedelta(days=self.start_days_before)

    @property
    def liquidation_finish(self) -> dt.date:
        return previous_trading_day(self.deadline, self.finish_sessions_before)

    @property
    def liquidation_mode(self) -> bool:
        return self.days_to_deadline <= self.start_days_before

    def to_dict(self, cash_toman: float) -> dict[str, Any]:
        return {
            "deadline_gregorian": self.deadline.isoformat(),
            "deadline_jalali": self.deadline_jalali,
            "days_to_deadline": self.days_to_deadline,
            "liquidation_start_date": self.liquidation_start.isoformat(),
            "liquidation_finish_date": self.liquidation_finish.isoformat(),
            "repay_toman": self.repay_toman,
            "current_cash_toman": cash_toman,
            "liquidation_mode": self.liquidation_mode,
            "need_to_raise_toman": max(0.0, self.repay_toman - cash_toman),
        }

    def sell_plan(
        self,
        holdings_df: pd.DataFrame,
        score_row: pd.Series,
        mandatory_sells: dict[str, dict[str, Any]],
        cash_after_mandatory: float,
    ) -> tuple[list[dict[str, Any]], float]:
        """Sell plan raising the repayment amount from the weakest scored Holdings first."""
        need = max(0.0, self.repay_toman - cash_after_mandatory)
        plan: list[dict[str, Any]] = []
        if need > 0 and not holdings_df.empty:
            ranked = holdings_df.copy()
            ranked["score"] = ranked["symbol"].map(
                lambda s: float(score_row.get(s, np.nan)) if s in score_row.index else np.nan
            )
            ranked = ranked.sort_values("score", ascending=True, na_position="first")
            remaining_need = need
            for _, row in ranked.iterrows():
                if remaining_need <= 0:
                    break
                symbol = str(row["symbol"])
                price = float(row["price_toman"])
                if price <= 0:
                    continue
                available_qty = float(row["quantity"])
                if symbol in mandatory_sells:
                    available_qty = float(mandatory_sells[symbol]["target_qty"])
                if available_qty <= 0:
                    continue
                sell_value_needed = remaining_need / self.sell_factor
                qty = min(available_qty, math.ceil(sell_value_needed / price))
                value = qty * price
                plan.append(
                    {"symbol": symbol, "quantity": float(qty), "price_toman": price, "value_toman": value}
                )
                remaining_need -= value
        projected = cash_after_mandatory + sum(x["value_toman"] for x in plan)
        return plan, projected
