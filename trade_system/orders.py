"""Shared order vocabulary and the Order planner.

Live **Orders** and simulated trades use the same Reason labels so diagnostics, reports and tests
speak one language. `OrderPlanner` turns Holdings, **Target weights**, cash and risk decisions
into **Orders**.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .config import Settings

if TYPE_CHECKING:
    from .risk_policy import RiskPolicy
    from .target_portfolio import TargetPortfolio


class Reason:
    TRAILING_STOP = "trailing_stop"
    HARD_DRAWDOWN_STOP = "hard_drawdown_stop"
    DRAWDOWN_REDUCE_RISK = "drawdown_reduce_risk"
    POSITION_CAP = "position_cap"
    SECTOR_CAP = "sector_cap"
    RANK_DROP_REBALANCE = "rank_drop_rebalance"
    CASH_DEPLOYMENT = "cash_deployment"
    INITIAL_CASH_DEPLOYMENT = "initial_cash_deployment"
    REBALANCE = "rebalance"
    LIQUIDATION = "liquidation"


class OrderPriority:
    HARD_DRAWDOWN_STOP = 0
    TRAILING_STOP = 1
    RISK_TRIM = 2
    BUY = 3
    REBALANCE = 4


class OrderPlanner:
    """Builds the daily **Order** sheet from Holdings, Target weights, cash and risk rules."""

    def __init__(self, config: Settings, policy: "RiskPolicy", target_portfolio: "TargetPortfolio"):
        self.config = config
        self.policy = policy
        self.target_portfolio = target_portfolio
        self.target = config.target

    # ------------------------------------------------------------------ public
    def plan(
        self,
        *,
        holdings_df: pd.DataFrame,
        market_lookup: dict[str, dict[str, Any]],
        atr_all: pd.DataFrame,
        score_row: pd.Series,
        mandatory_sells: dict[str, dict[str, Any]],
        target_weights: dict[str, float],
        total_equity: float,
        deployable_cash: float,
        protection_active: bool,
        rebalance: bool,
        close_panel: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        orders = self.mandatory_sell_orders(holdings_df, mandatory_sells)
        post_qty = self.post_mandatory_qty(holdings_df, mandatory_sells)
        if rebalance:
            orders.extend(
                self.rebalance_sell_orders(
                    holdings_df,
                    score_row=score_row,
                    post_qty=post_qty,
                    target_weights=target_weights,
                    total_equity=total_equity,
                    mandatory_sells=mandatory_sells,
                )
            )
        orders.extend(
            self.buy_orders(
                holdings_df,
                market_lookup=market_lookup,
                atr_all=atr_all,
                score_row=score_row,
                mandatory_sells=mandatory_sells,
                target_weights=target_weights,
                post_qty=post_qty,
                total_equity=total_equity,
                deployable_cash=deployable_cash,
                protection_active=protection_active,
                close_panel=close_panel,
            )
        )
        return orders

    # --------------------------------------------------------------- helpers
    @staticmethod
    def post_mandatory_qty(
        holdings_df: pd.DataFrame, mandatory_sells: dict[str, dict[str, Any]]
    ) -> dict[str, float]:
        post: dict[str, float] = {}
        for _, row in holdings_df.iterrows():
            symbol = str(row["symbol"])
            qty = float(row["quantity"])
            if symbol in mandatory_sells:
                qty = min(qty, float(mandatory_sells[symbol]["target_qty"]))
            post[symbol] = qty
        return post

    def _order(
        self,
        row: dict[str, Any],
        *,
        action: str,
        priority: int,
        quantity: float,
        price: float,
        reason: str,
        score: Any = None,
    ) -> dict[str, Any]:
        gross = quantity * price
        if action == "BUY":
            cost = gross * (self.policy.buy_cost_factor - 1.0)
        else:
            cost = gross * (1.0 - self.policy.sell_cost_factor)
        order = {
            "symbol": row["symbol"],
            "name": row.get("name"),
            "action": action,
            "priority": priority,
            "quantity": quantity,
            "price_ref_toman": price,
            "price_min_toman": row.get("price_min_toman", row.get("tmin_toman")),
            "price_max_toman": row.get("price_max_toman", row.get("tmax_toman")),
            "estimated_value_toman": gross,
            "estimated_cost_toman": cost,
            "reason": reason,
            "score": float(score) if score is not None and pd.notna(score) else None,
        }
        if row.get("stop_level_toman") is not None:
            order["stop_level_toman"] = row.get("stop_level_toman")
        return order

    def mandatory_sell_orders(
        self, holdings_df: pd.DataFrame, mandatory_sells: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        orders: list[dict[str, Any]] = []
        for _, row in holdings_df.iterrows():
            symbol = str(row["symbol"])
            if symbol not in mandatory_sells:
                continue
            target_qty = float(mandatory_sells[symbol]["target_qty"])
            sell_qty = max(0.0, float(row["quantity"]) - target_qty)
            if sell_qty <= 0:
                continue
            price = float(row["price_toman"])
            orders.append(
                self._order(
                    row,
                    action="SELL",
                    priority=mandatory_sells[symbol]["priority"],
                    quantity=sell_qty,
                    price=price,
                    reason=mandatory_sells[symbol]["reason"],
                    score=row.get("score"),
                )
            )
        return orders

    def rebalance_sell_orders(
        self,
        holdings_df: pd.DataFrame,
        *,
        score_row: pd.Series,
        post_qty: dict[str, float],
        target_weights: dict[str, float],
        total_equity: float,
        mandatory_sells: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Sell down Holdings above their Target weight or the position and sector caps."""
        orders: list[dict[str, Any]] = []
        if holdings_df.empty or total_equity <= 0:
            return orders
        min_diff = self.target.min_trade_weight_diff
        cap_targets = {
            trim.symbol: trim
            for trim in self.policy.cap_breaches(holdings_df, total_equity, score_row)
        }
        for _, row in holdings_df.iterrows():
            symbol = str(row["symbol"])
            if symbol in mandatory_sells:
                continue
            qty = float(post_qty.get(symbol, 0.0))
            price = float(row["price_toman"])
            if qty <= 0 or price <= 0:
                continue
            target_weight = float(target_weights.get(symbol, 0.0))
            desired_qty = (target_weight * total_equity) / price
            reason = Reason.RANK_DROP_REBALANCE
            cap_trim = cap_targets.get(symbol)
            if cap_trim is not None and cap_trim.target_qty < desired_qty:
                desired_qty = cap_trim.target_qty
                reason = cap_trim.reason
            if target_weight > 0 and min_diff > 0:
                current_weight = qty * price / total_equity
                if abs(target_weight - current_weight) < min_diff:
                    continue
            excess_qty = qty - desired_qty
            sell_qty = min(qty, float(math.floor(excess_qty)))
            if sell_qty <= 0:
                continue
            orders.append(
                self._order(
                    row,
                    action="SELL",
                    priority=OrderPriority.REBALANCE,
                    quantity=sell_qty,
                    price=price,
                    reason=reason,
                    score=row.get("score"),
                )
            )
        return orders

    def buy_orders(
        self,
        holdings_df: pd.DataFrame,
        *,
        market_lookup: dict[str, dict[str, Any]],
        atr_all: pd.DataFrame,
        score_row: pd.Series,
        mandatory_sells: dict[str, dict[str, Any]],
        target_weights: dict[str, float],
        post_qty: dict[str, float],
        total_equity: float,
        deployable_cash: float,
        protection_active: bool,
        close_panel: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        orders: list[dict[str, Any]] = []
        holdings_map = {str(r["symbol"]): r for _, r in holdings_df.iterrows()}
        stopped_symbols = {
            sym
            for sym, info in mandatory_sells.items()
            if str(info.get("reason", "")).startswith((Reason.TRAILING_STOP, Reason.HARD_DRAWDOWN_STOP))
        }
        rial_per_toman = self.config.capital.rial_per_toman
        max_position_pct = self.target.max_position_pct
        max_sector_pct = self.target.max_sector_pct
        min_diff = self.target.min_trade_weight_diff

        post_values: dict[str, float] = {}
        post_sector_values: dict[str, float] = {}
        for _, row in holdings_df.iterrows():
            symbol = str(row["symbol"])
            value_after = post_qty.get(symbol, 0.0) * float(row["price_toman"])
            post_values[symbol] = value_after
            sector = str(row.get("sector") or "UNKNOWN")
            post_sector_values[sector] = post_sector_values.get(sector, 0.0) + value_after

        candidates: list[dict[str, Any]] = []
        for symbol, target_weight in target_weights.items():
            if symbol in stopped_symbols:
                continue
            if symbol in mandatory_sells and float(mandatory_sells[symbol]["target_qty"]) <= 0:
                continue
            market_row = market_lookup.get(symbol)
            if symbol in holdings_map:
                price = float(holdings_map[symbol]["price_toman"])
            else:
                fallback = (
                    float(close_panel[symbol].dropna().iloc[-1])
                    if symbol in close_panel.columns and close_panel[symbol].notna().any()
                    else None
                )
                price = _price_toman(market_row, fallback, rial_per_toman)
            if not price or price <= 0:
                continue
            atr_series = atr_all.get(symbol) if symbol in atr_all.columns else None
            atr_last = (
                float(atr_series.dropna().iloc[-1])
                if atr_series is not None and atr_series.notna().any()
                else None
            )
            current_qty = post_qty.get(symbol, 0.0) if symbol in holdings_map else 0.0
            current_value = current_qty * price
            target_value = target_weight * total_equity
            gap_value = max(0.0, target_value - current_value)
            if gap_value <= 0:
                continue
            if symbol in holdings_map and min_diff > 0 and total_equity > 0:
                current_weight = current_value / total_equity
                if abs(target_weight - current_weight) < min_diff:
                    continue
            sector = self.target_portfolio.sector_of(symbol)
            position_capacity = max(0.0, max_position_pct * total_equity - post_values.get(symbol, 0.0))
            sector_capacity = max(0.0, max_sector_pct * total_equity - post_sector_values.get(sector, 0.0))
            gap_value = min(gap_value, position_capacity, sector_capacity)
            if gap_value <= 0:
                continue
            name = (
                str(holdings_map[symbol]["name"])
                if symbol in holdings_map
                else str((market_lookup.get(symbol) or {}).get("name", symbol))
            )
            candidates.append(
                {
                    "symbol": symbol,
                    "name": name,
                    "price_toman": price,
                    "price_min_toman": _limit_price(holdings_map, market_lookup, symbol, rial_per_toman, "min"),
                    "price_max_toman": _limit_price(holdings_map, market_lookup, symbol, rial_per_toman, "max"),
                    "stop_level_toman": self.policy.entry_stop(price, atr_last),
                    "gap_value": gap_value,
                    "target_weight": target_weight,
                    "score": float(score_row.get(symbol, np.nan)) if symbol in score_row.index else np.nan,
                }
            )
        candidates.sort(key=lambda x: (x["score"] if pd.notna(x["score"]) else -1.0), reverse=True)

        remaining_cash = deployable_cash
        for cand in candidates:
            if remaining_cash <= 0:
                break
            spend = min(cand["gap_value"], remaining_cash)
            price = cand["price_toman"]
            qty = math.floor(spend / (price * self.policy.buy_cost_factor))
            if qty <= 0:
                continue
            order = self._order(
                cand,
                action="BUY",
                priority=OrderPriority.BUY,
                quantity=float(qty),
                price=price,
                reason=Reason.CASH_DEPLOYMENT
                if not protection_active
                else Reason.INITIAL_CASH_DEPLOYMENT,
                score=cand["score"],
            )
            orders.append(order)
            remaining_cash -= float(order["estimated_cost_toman"]) + float(order["estimated_value_toman"])
        return orders


def _price_toman(
    row: dict[str, Any] | None, fallback_close: float | None, rial_per_toman: float
) -> float | None:
    if row:
        for key in ("last_price_rial", "close_price_rial", "prev_close_rial"):
            val = row.get(key)
            if val is not None and pd.notna(val) and float(val) > 0:
                return float(val) / rial_per_toman
    return fallback_close


def _limit_price(
    holdings_map: dict[str, Any],
    market_lookup: dict[str, dict[str, Any]],
    symbol: str,
    rial_per_toman: float,
    side: str,
) -> float | None:
    if symbol in holdings_map:
        row = holdings_map[symbol]
        return row.get("tmin_toman") if side == "min" else row.get("tmax_toman")
    market_row = market_lookup.get(symbol)
    key = "min_price_rial" if side == "min" else "max_price_rial"
    if market_row and pd.notna(market_row.get(key)):
        return float(market_row[key]) / rial_per_toman
    return None
