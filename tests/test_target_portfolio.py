from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from trade_system.config import build_settings
from trade_system.target_portfolio import TargetPortfolio


def make_universe() -> pd.DataFrame:
    rows = []
    for i in range(10):
        rows.append(
            {
                "symbol": f"S{i}",
                "sector": f"SEC{i % 2}",
                "is_etf": i == 9,
                "etf_category": "gold" if i == 9 else "",
                "eligible_for_buy": i != 8,
            }
        )
    return pd.DataFrame(rows)


def make_panels(symbols: list[str]) -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2025-01-01", periods=80)
    close = pd.DataFrame({s: 100.0 for s in symbols}, index=dates)
    volume = pd.DataFrame(1_000_000.0, index=dates, columns=symbols)
    return {"close": close, "open": close, "high": close, "low": close, "volume": volume, "turnover": close * volume}


class TargetPortfolioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = build_settings(
            {
                "universe": {"min_history_days": 10, "min_adv_toman": 1},
                "model": {"liquidity_lookback": 5},
                "target": {"max_positions": 4, "max_position_pct": 0.10, "max_sector_pct": 0.20},
            },
            root=Path(self.tmp.name),
        )
        self.universe = make_universe()
        self.portfolio = TargetPortfolio(self.universe, self.config)

    def test_sector_map_and_etf_category(self) -> None:
        self.assertEqual(self.portfolio.sector_of("S0"), "SEC0")
        self.assertEqual(self.portfolio.sector_of("S9"), "ETF:gold")
        self.assertEqual(self.portfolio.sector_of("MISSING"), "UNKNOWN")

    def test_eligibility_excludes_non_buyable_symbols(self) -> None:
        panels = make_panels([f"S{i}" for i in range(10)])
        eligible = self.portfolio.eligibility(panels)
        self.assertNotIn("S8", eligible.columns)
        self.assertTrue(bool(eligible.iloc[-1]["S0"]))
        self.assertFalse(bool(eligible.iloc[2]["S0"]))  # too little history early on

    def test_select_respects_caps_and_max_positions(self) -> None:
        scores = pd.Series({f"S{i}": 1.0 - i * 0.05 for i in range(9)})
        eligible_row = pd.Series({f"S{i}": True for i in range(9)})
        targets = self.portfolio.select(scores, eligible_row, equity_cap=1.0)
        # 0.20 sector cap allows two positions per sector at 0.10 each.
        self.assertLessEqual(len(targets), 4)
        by_sector: dict[str, int] = {}
        for symbol in targets:
            sector = self.portfolio.sector_of(symbol)
            by_sector[sector] = by_sector.get(sector, 0) + 1
        self.assertTrue(all(count <= 2 for count in by_sector.values()))
        self.assertTrue(all(abs(weight - 0.10) < 1e-12 for weight in targets.values()))

    def test_hold_buffer_keeps_incumbent(self) -> None:
        config = build_settings(
            {
                "universe": {"min_history_days": 10, "min_adv_toman": 1},
                "target": {"max_positions": 2, "max_position_pct": 0.5, "max_sector_pct": 1.0, "hold_buffer_rank": 1},
            },
            root=Path(self.tmp.name),
        )
        portfolio = TargetPortfolio(self.universe, config)
        scores = pd.Series({"S0": 0.9, "S1": 0.8, "S2": 0.7, "S3": 0.6})
        eligible_row = pd.Series({s: True for s in scores.index})
        # Without an incumbent: S0 and S1.
        self.assertEqual(set(portfolio.select(scores, eligible_row, 1.0)), {"S0", "S1"})
        # S2 is rank 3, inside the buffer (2 + 1), so it keeps a slot ahead of S1.
        self.assertEqual(set(portfolio.select(scores, eligible_row, 1.0, current_holdings={"S2"})), {"S0", "S2"})

    def test_select_empty_score_returns_empty(self) -> None:
        self.assertEqual(self.portfolio.select(pd.Series(dtype=float), pd.Series(dtype=bool), 1.0), {})


if __name__ == "__main__":
    unittest.main()
