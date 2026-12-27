from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from trade_system.backtest import simulate_window
from trade_system.config import build_settings


def make_panels() -> dict[str, pd.DataFrame]:
    dates = pd.to_datetime(
        ["2024-01-03", "2024-01-06", "2024-01-08", "2024-01-10", "2024-01-13", "2024-01-15"]
    )
    close = pd.DataFrame(
        {"AAA": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0], "BBB": [200.0, 201.0, 202.0, 203.0, 204.0, 205.0]},
        index=dates,
    )
    volume = pd.DataFrame(1000.0, index=dates, columns=["AAA", "BBB"])
    return {
        "close": close,
        "open": close * 1.001,
        "high": close * 1.01,
        "low": close * 0.99,
        "volume": volume,
        "turnover": close * volume,
    }


class BacktestSizingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = build_settings(root=Path(self.tmp.name))

    def test_simulate_window_executes_trades_with_unit_equity(self) -> None:
        panels = make_panels()
        dates = panels["close"].index
        scores = pd.DataFrame({"AAA": 0.9, "BBB": 0.8}, index=dates)
        eligible = pd.DataFrame(True, index=dates, columns=["AAA", "BBB"])
        universe_meta = pd.DataFrame(
            {
                "symbol": ["AAA", "BBB"],
                "is_etf": [False, False],
                "sector": ["S1", "S2"],
                "eligible_for_buy": [True, True],
            }
        )

        result = simulate_window(
            panels,
            scores,
            eligible,
            universe_meta,
            self.config,
            dates[0],
            dates[-1],
            benchmark_close=None,
        )

        self.assertFalse(result.trades.empty, "unit-equity simulation must still execute buys")
        self.assertTrue((result.trades["side"] == "BUY").any())
        self.assertGreater(result.trades["shares"].min(), 0)
        # Equity is normalised to 1.0 while prices are in Toman, so sizing stays fractional.
        self.assertTrue((result.trades["shares"] < 1).all())
        self.assertGreater(result.equity.nunique(), 1, "equity must move once positions are held")
        self.assertGreater(result.equity.iloc[-1], 0)


if __name__ == "__main__":
    unittest.main()
