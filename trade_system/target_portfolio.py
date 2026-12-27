"""Target portfolio construction.

The single owner of the rules that turn factor scores into a **Target portfolio**: eligibility,
sector map, ranking, position and sector caps, and the hold buffer. Both the walk-forward
simulator and live signals consume this module.
"""

from __future__ import annotations

import pandas as pd

from .config import Settings

UNKNOWN_SECTOR = "UNKNOWN"


class TargetPortfolio:
    """Universe metadata plus target settings, exposing eligibility and selection."""

    def __init__(self, universe_meta: pd.DataFrame, config: Settings):
        self.config = config
        self._sectors: dict[str, str] = {}
        self._buyable: set[str] = set()
        self._index(universe_meta)

    def _index(self, universe_meta: pd.DataFrame) -> None:
        if universe_meta is None or universe_meta.empty:
            self._sectors = {}
            self._buyable = set()
            return
        for _, row in universe_meta.iterrows():
            symbol = str(row.get("symbol", ""))
            if not symbol:
                continue
            if bool(row.get("is_etf", False)):
                self._sectors[symbol] = f"ETF:{row.get('etf_category', 'other')}"
            else:
                self._sectors[symbol] = str(row.get("sector") or UNKNOWN_SECTOR)
        if "eligible_for_buy" in universe_meta.columns:
            buyable_mask = universe_meta["eligible_for_buy"].astype(bool)
            self._buyable = set(universe_meta.loc[buyable_mask, "symbol"].astype(str))
        else:
            self._buyable = set(universe_meta["symbol"].astype(str))

    def sector_of(self, symbol: str) -> str:
        return self._sectors.get(str(symbol), UNKNOWN_SECTOR)

    def eligibility(self, panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Rolling mask of symbols that are Buyable, seasoned and liquid enough to hold."""
        close = panels["close"].astype(float)
        turnover = panels.get("turnover", close * 0.0).astype(float)
        min_history = self.config.universe.min_history_days
        liq_lb = self.config.model.liquidity_lookback
        min_adv_toman = self.config.universe.min_adv_toman
        history_count = close.notna().cumsum()
        adtv = turnover.rolling(liq_lb, min_periods=max(5, liq_lb // 2)).median()
        eligible = (history_count >= min_history) & (adtv >= min_adv_toman) & (close > 0)
        cols = [c for c in eligible.columns if c in self._buyable]
        return eligible[cols].fillna(False)

    def select(
        self,
        score_row: pd.Series,
        eligible_row: pd.Series,
        equity_cap: float,
        current_holdings: set[str] | None = None,
    ) -> dict[str, float]:
        """Return Target weights for one Decision session."""
        max_positions = self.config.target.max_positions
        max_position_pct = self.config.target.max_position_pct
        max_sector_pct = self.config.target.max_sector_pct
        hold_buffer_rank = self.config.target.hold_buffer_rank
        if score_row.empty or eligible_row is None:
            return {}
        weight_per_position = min(max_position_pct, equity_cap / max_positions)
        if weight_per_position <= 0:
            return {}
        candidates = score_row.dropna().sort_values(ascending=False)
        rank = {str(symbol): i + 1 for i, symbol in enumerate(candidates.index)}

        ordered: list[str] = []
        if hold_buffer_rank > 0 and current_holdings:
            # Keep incumbents while they remain inside the buffer (top N + buffer) to cut turnover.
            buffer_limit = max_positions + hold_buffer_rank
            incumbents = [
                str(s)
                for s in current_holdings
                if str(s) in rank
                and rank[str(s)] <= buffer_limit
                and bool(eligible_row.get(str(s), False))
            ]
            incumbents.sort(key=lambda s: rank[s])
            ordered.extend(incumbents)
        ordered.extend(str(s) for s in candidates.index if str(s) not in ordered)

        selected: dict[str, float] = {}
        sector_weights: dict[str, float] = {}
        for symbol in ordered:
            if symbol not in eligible_row.index or not bool(eligible_row.get(symbol, False)):
                continue
            sector = self.sector_of(symbol)
            if sector_weights.get(sector, 0.0) + weight_per_position > max_sector_pct + 1e-9:
                continue
            selected[symbol] = weight_per_position
            sector_weights[sector] = sector_weights.get(sector, 0.0) + weight_per_position
            if len(selected) >= max_positions:
                break
        return selected
