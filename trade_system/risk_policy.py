"""The Risk policy: the single owner of the system's risk rules.

Both the walk-forward simulator and live signals call `RiskPolicy`. It owns **Trailing stop**
levels, **Drawdown** thresholds, the **Regime cap**, **Reduce risk** target exposure, cap trims
and trading cost factors. Indicator math (ATR, trailing high, regime moving averages) is private
to the implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Settings
from .orders import Reason


@dataclass(frozen=True)
class StopLevel:
    high: float
    atr: float | None
    level: float


@dataclass(frozen=True)
class EquityRiskState:
    drawdown: float
    halt_new_buys: bool
    reduce_risk: bool
    hard_stop: bool
    target_exposure: float | None


@dataclass(frozen=True)
class CapTrim:
    symbol: str
    target_qty: float
    reason: str


class RiskPolicy:
    def __init__(self, config: Settings):
        self.risk = config.risk
        self.costs = config.costs
        self.target = config.target

    # ------------------------------------------------------------------ costs
    @property
    def buy_cost_factor(self) -> float:
        return self.costs.buy_factor

    @property
    def sell_cost_factor(self) -> float:
        return self.costs.sell_factor

    @property
    def min_cash_pct(self) -> float:
        return self.risk.min_cash_pct

    # -------------------------------------------------------------- indicators
    def atr_panel(self, panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
        high = panels["high"].astype(float)
        low = panels["low"].astype(float)
        close = panels["close"].astype(float)
        prev_close = close.shift(1)
        tr = pd.concat(
            [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
            axis=0,
        )
        tr = tr.groupby(level=0).max()
        period = self.risk.atr_period
        return tr.rolling(period, min_periods=max(5, period // 2)).mean()

    def stop_panel(self, panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Trailing stop levels for every date and symbol (used by the simulator)."""
        close = panels["close"].astype(float)
        atr = self.atr_panel(panels)
        high = close.rolling(self.risk.trailing_high_days, min_periods=1).max()
        pct_stop = high * (1.0 - self.risk.stop_loss_pct)
        atr_stop = high - self.risk.atr_multiplier * atr
        return pct_stop.where(atr_stop.isna(), np.maximum(pct_stop, atr_stop))

    def stop_level(
        self,
        close_history: pd.Series | None,
        atr_series: pd.Series | None = None,
    ) -> StopLevel | None:
        """Scalar Trailing stop for one symbol (used by live signals)."""
        if close_history is None:
            return None
        recent = close_history.dropna().tail(self.risk.trailing_high_days)
        if recent.empty:
            return None
        high = float(recent.max())
        atr_last: float | None = None
        if atr_series is not None and atr_series.notna().any():
            atr_last = float(atr_series.dropna().iloc[-1])
        level = high * (1.0 - self.risk.stop_loss_pct)
        if atr_last is not None and atr_last > 0:
            level = max(level, high - self.risk.atr_multiplier * atr_last)
        return StopLevel(high=high, atr=atr_last, level=level)

    def entry_stop(self, price: float, atr: float | None) -> float:
        """Stop level attached to a new buy at `price`."""
        level = price * (1.0 - self.risk.stop_loss_pct)
        if atr is not None and atr > 0:
            level = max(level, price - self.risk.atr_multiplier * atr)
        return level

    # ------------------------------------------------------------ equity rules
    def equity_risk(self, equity: float, peak: float, exposure: float = 0.0) -> EquityRiskState:
        drawdown = 1.0 - equity / peak if peak > 0 else 0.0
        reduce_risk = drawdown >= self.risk.drawdown_reduce_risk
        hard_stop = drawdown >= self.risk.drawdown_hard_stop
        target_exposure = None
        if reduce_risk and not hard_stop and exposure > self.risk.reduce_risk_target_exposure:
            target_exposure = self.risk.reduce_risk_target_exposure
        return EquityRiskState(
            drawdown=drawdown,
            halt_new_buys=drawdown >= self.risk.drawdown_halt_new_buys,
            reduce_risk=reduce_risk,
            hard_stop=hard_stop,
            target_exposure=target_exposure,
        )

    def regime_caps(self, benchmark_close: pd.Series | None) -> pd.Series:
        """Maximum equity exposure (0.5 / 0.7 / 1.0) by Benchmark trend regime."""
        fast = self.risk.regime_fast_ma
        slow = self.risk.regime_slow_ma
        cap_fast = self.risk.regime_equity_cap_below_fast
        cap_slow = self.risk.regime_equity_cap_below_slow
        if benchmark_close is None or benchmark_close.dropna().empty:
            return pd.Series(1.0, index=[])
        s = benchmark_close.astype(float).sort_index().ffill()
        sma_fast = s.rolling(fast, min_periods=max(10, fast // 2)).mean()
        sma_slow = s.rolling(slow, min_periods=max(20, slow // 2)).mean()
        caps = pd.Series(1.0, index=s.index)
        caps[s < sma_fast] = cap_fast
        caps[s < sma_slow] = cap_slow
        return caps

    def equity_cap_series(self, benchmark_close: pd.Series | None) -> pd.Series:
        caps = self.regime_caps(benchmark_close)
        if caps.empty:
            return caps
        return caps.clip(upper=1.0 - self.risk.min_cash_pct)

    # ------------------------------------------------------------------ trims
    def cap_breaches(
        self,
        holdings: pd.DataFrame,
        equity: float,
        scores: pd.Series | None = None,
    ) -> list[CapTrim]:
        """Target quantities for positions above the position or sector cap."""
        if holdings is None or holdings.empty or equity <= 0:
            return []
        max_position_pct = self.target.max_position_pct
        max_sector_pct = self.target.max_sector_pct
        targets: dict[str, float] = {}
        reasons: dict[str, str] = {}
        for _, row in holdings.iterrows():
            symbol = str(row["symbol"])
            weight = float(row["value_toman"]) / equity
            if weight > max_position_pct + 1e-9:
                price = float(row["price_toman"])
                target_value = max_position_pct * equity
                target_qty = math.floor(target_value / price) if price > 0 else 0
                targets[symbol] = float(target_qty)
                reasons[symbol] = Reason.POSITION_CAP
        if "sector" in holdings.columns:
            sector_values = holdings.groupby("sector")["value_toman"].sum()
        else:
            sector_values = pd.Series(dtype=float)
        for sector, value in sector_values.items():
            if value / equity <= max_sector_pct + 1e-9:
                continue
            excess = value - max_sector_pct * equity
            sector_holdings = holdings[holdings["sector"] == sector].copy()
            if scores is not None:
                sector_holdings["_score"] = sector_holdings["symbol"].map(
                    lambda s: float(scores.get(s, np.nan)) if s in scores.index else np.nan
                )
            else:
                sector_holdings["_score"] = np.nan
            sector_holdings = sector_holdings.sort_values("_score", ascending=True, na_position="first")
            for _, row in sector_holdings.iterrows():
                if excess <= 0:
                    break
                symbol = str(row["symbol"])
                price = float(row["price_toman"])
                if price <= 0:
                    continue
                existing_target = targets.get(symbol, float(row["quantity"]))
                current_value = existing_target * price
                trim_value = min(excess, current_value)
                trim_qty = math.ceil(trim_value / price)
                targets[symbol] = max(0.0, existing_target - trim_qty)
                reasons[symbol] = Reason.SECTOR_CAP
                excess -= trim_value
        return [CapTrim(symbol=s, target_qty=targets[s], reason=reasons[s]) for s in reasons]
