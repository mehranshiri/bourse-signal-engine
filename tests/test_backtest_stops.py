from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from trade_system.backtest import simulate_window
from trade_system.config import build_settings


def make_single_symbol_panels(dates, closes, opens) -> dict[str, pd.DataFrame]:
    index = pd.to_datetime(dates)
    close = pd.DataFrame({"AAA": closes}, index=index)
    open_ = pd.DataFrame({"AAA": opens}, index=index)
    volume = pd.DataFrame({"AAA": [1000.0] * len(index)}, index=index)
    return {
        "close": close,
        "open": open_,
        "high": close * 1.01,
        "low": close * 0.99,
        "volume": volume,
        "turnover": close * volume,
    }


class BacktestStopAndPickTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = build_settings(root=Path(self.tmp.name))

    def _run(self, dates, closes, opens):
        panels = make_single_symbol_panels(dates, closes, opens)
        index = panels["close"].index
        scores = pd.DataFrame({"AAA": [0.9] * len(index)}, index=index)
        eligible = pd.DataFrame({"AAA": [True] * len(index)}, index=index)
        universe_meta = pd.DataFrame(
            {"symbol": ["AAA"], "is_etf": [False], "sector": ["S1"], "eligible_for_buy": [True]}
        )
        return simulate_window(
            panels,
            scores,
            eligible,
            universe_meta,
            self.config,
            index[0],
            index[-1],
            benchmark_close=None,
        )

    def test_trailing_stop_closes_position_at_next_open(self) -> None:
        dates = ["2024-01-03", "2024-01-06", "2024-01-07", "2024-01-08"]
        closes = [100.0, 100.0, 80.0, 79.0]  # 20% drop on 01-07 hits the 9% trailing stop
        opens = [100.0, 100.0, 99.0, 78.0]
        result = self._run(dates, closes, opens)

        stop_sells = result.trades[result.trades["reason"] == "trailing_stop"]
        self.assertEqual(len(stop_sells), 1)
        self.assertEqual(stop_sells.iloc[0]["side"], "SELL")
        self.assertEqual(stop_sells.iloc[0]["price"], 78.0)

        # The position-level pick closes once at the stop exit with a loss.
        self.assertEqual(len(result.picks), 1)
        self.assertEqual(result.picks.iloc[0]["exit_price"], 78.0)
        self.assertLess(result.picks.iloc[0]["net_return"], 0.0)

    def test_picks_track_holding_period_not_weekly_repicks(self) -> None:
        dates = [
            "2024-01-03",
            "2024-01-06",
            "2024-01-07",
            "2024-01-08",
            "2024-01-10",
            "2024-01-13",
            "2024-01-14",
            "2024-01-15",
        ]
        closes = [100.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0]
        opens = [100.0, 100.0, 100.5, 101.5, 102.5, 103.5, 104.5, 105.5]
        result = self._run(dates, closes, opens)

        # The symbol stays in the target across two weekly decisions but is one holding period.
        self.assertEqual(len(result.picks), 1)
        self.assertEqual(result.picks.iloc[0]["symbol"], "AAA")
        self.assertEqual(result.picks.iloc[0]["exit_price"], 106.0)
        self.assertFalse((result.trades["reason"] == "trailing_stop").any())


if __name__ == "__main__":
    unittest.main()
