from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from trade_system.config import build_settings
from trade_system.portfolio import Holding, PortfolioSnapshot
from trade_system.risk_policy import RiskPolicy
from trade_system.signals import generate_signals


def make_policy(root: Path) -> RiskPolicy:
    return RiskPolicy(build_settings(root=root))


def rising_panels(n: int = 75) -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2024-01-03", periods=n)  # starts on a Wednesday
    closes = [100.0 + 0.5 * k for k in range(n - 2)] + [125.0, 124.0]
    close = pd.DataFrame({"AAA": closes}, index=dates)
    open_ = close.copy()
    open_.iloc[1:] = close.iloc[:-1].values + 0.25
    open_.iloc[0] = closes[0]
    high = close + 1.0
    low = close - 1.0
    volume = pd.DataFrame(1_000_000.0, index=dates, columns=["AAA"])
    return {
        "close": close,
        "open": open_,
        "high": high,
        "low": low,
        "volume": volume,
        "turnover": close * volume,
    }


class RiskPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.policy = make_policy(self.root)

    def test_stop_level_picks_max_of_pct_and_atr(self) -> None:
        history = pd.Series([100.0] * 10)
        low_atr = self.policy.stop_level(history, pd.Series([1.0] * 10))
        self.assertIsNotNone(low_atr)
        self.assertAlmostEqual(low_atr.level, 100.0 - 2.0 * 1.0)  # ATR stop dominates

        high_atr = self.policy.stop_level(history, pd.Series([10.0] * 10))
        self.assertAlmostEqual(high_atr.level, 100.0 * 0.91)  # percentage stop dominates

        no_atr = self.policy.stop_level(history, None)
        self.assertAlmostEqual(no_atr.level, 100.0 * 0.91)

    def test_scalar_stop_matches_panel(self) -> None:
        panels = rising_panels()
        panel = self.policy.stop_panel(panels)
        atr = self.policy.atr_panel(panels)
        scalar = self.policy.stop_level(panels["close"]["AAA"], atr["AAA"])
        self.assertAlmostEqual(scalar.level, float(panel["AAA"].iloc[-1]), places=9)
        self.assertAlmostEqual(scalar.high, float(panels["close"]["AAA"].iloc[-60:].max()), places=9)

    def test_entry_stop(self) -> None:
        self.assertAlmostEqual(self.policy.entry_stop(100.0, 1.0), 98.0)
        self.assertAlmostEqual(self.policy.entry_stop(100.0, 10.0), 91.0)

    def test_equity_risk_flags(self) -> None:
        calm = self.policy.equity_risk(95.0, 100.0, exposure=0.9)
        self.assertFalse(calm.halt_new_buys)
        self.assertFalse(calm.reduce_risk)
        self.assertFalse(calm.hard_stop)
        self.assertIsNone(calm.target_exposure)

        halt = self.policy.equity_risk(87.0, 100.0, exposure=0.9)
        self.assertTrue(halt.halt_new_buys)
        self.assertTrue(halt.reduce_risk)
        self.assertFalse(halt.hard_stop)
        self.assertAlmostEqual(halt.target_exposure, 0.70)

        low_exposure = self.policy.equity_risk(87.0, 100.0, exposure=0.5)
        self.assertIsNone(low_exposure.target_exposure)

        hard = self.policy.equity_risk(85.0, 100.0, exposure=0.9)
        self.assertTrue(hard.hard_stop)
        self.assertIsNone(hard.target_exposure)

    def test_regime_and_equity_caps(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=260)
        rising = pd.Series([100.0 + 0.5 * k for k in range(260)], index=dates)
        self.assertAlmostEqual(float(self.policy.regime_caps(rising).iloc[-1]), 1.0)
        dropping = rising.copy()
        dropping.iloc[-20:] = 120.0
        self.assertAlmostEqual(float(self.policy.regime_caps(dropping).iloc[-1]), 0.5)
        self.assertAlmostEqual(float(self.policy.equity_cap_series(rising).iloc[-1]), 0.9)
        self.assertTrue(self.policy.regime_caps(None).empty)

    def test_cost_factors(self) -> None:
        self.assertAlmostEqual(self.policy.buy_cost_factor, 1.0 + 0.005 + 0.0025)
        self.assertAlmostEqual(self.policy.sell_cost_factor, 1.0 - 0.005 - 0.005 - 0.0025)

    def test_cap_breaches_position_and_sector(self) -> None:
        holdings = pd.DataFrame(
            [
                {"symbol": "BIG", "sector": "S1", "quantity": 300.0, "price_toman": 100.0, "value_toman": 30000.0},
                {"symbol": "A", "sector": "S2", "quantity": 120.0, "price_toman": 100.0, "value_toman": 12000.0},
                {"symbol": "B", "sector": "S2", "quantity": 120.0, "price_toman": 100.0, "value_toman": 12000.0},
                {"symbol": "C", "sector": "S2", "quantity": 120.0, "price_toman": 100.0, "value_toman": 12000.0},
            ]
        )
        # Equity 100k: BIG is 30% (cap 20%), S2 is 36% (cap 35%).
        scores = pd.Series({"A": 0.1, "B": 0.5, "C": 0.9, "BIG": 0.5})
        trims = {t.symbol: t for t in self.policy.cap_breaches(holdings, 100_000.0, scores)}
        self.assertIn("BIG", trims)
        self.assertEqual(trims["BIG"].reason, "position_cap")
        self.assertAlmostEqual(trims["BIG"].target_qty, 200.0)
        # Weakest score in S2 is trimmed first to close the 1000 Toman excess.
        self.assertIn("A", trims)
        self.assertEqual(trims["A"].reason, "sector_cap")
        self.assertAlmostEqual(trims["A"].target_qty, 110.0)
        self.assertNotIn("B", trims)


class RiskParityTests(unittest.TestCase):
    """The live order sheet and the simulator must agree on risk decisions for the same day."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = build_settings(
            {
                "universe": {"min_history_days": 10, "min_adv_toman": 1},
                "model": {"liquidity_lookback": 5},
            },
            root=self.root,
        )
        self.panels = rising_panels()
        dates = self.panels["close"].index
        self.universe = pd.DataFrame(
            [
                {
                    "symbol": "AAA",
                    "name": "Stock A",
                    "sector": "S1",
                    "is_etf": False,
                    "etf_category": "",
                    "eligible_for_buy": True,
                }
            ]
        )
        self.policy = RiskPolicy(self.config)

    def test_simulator_and_live_agree_on_trailing_stop_day(self) -> None:
        from trade_system.backtest import simulate_window

        dates = self.panels["close"].index
        scores = pd.DataFrame({"AAA": 0.9}, index=dates)
        eligible = pd.DataFrame({"AAA": True}, index=dates)
        sim = simulate_window(
            self.panels,
            scores,
            eligible,
            self.universe,
            self.config,
            dates[0],
            dates[-1],
            benchmark_close=None,
        )
        sim_stops = sim.trades[sim.trades["reason"] == "trailing_stop"]
        self.assertEqual(len(sim_stops), 1)
        self.assertEqual(sim_stops.iloc[0]["side"], "SELL")

        snapshot = pd.DataFrame(
            [
                {
                    "symbol": "AAA",
                    "name": "Stock A",
                    "sector": "S1",
                    "last_price_rial": 1250.0,
                    "close_price_rial": 1250.0,
                    "prev_close_rial": 1240.0,
                    "min_price_rial": 1100.0,
                    "max_price_rial": 1400.0,
                }
            ]
        )
        holding = Holding(
            symbol="AAA",
            name="Stock A",
            quantity=1000.0,
            bonus_shares=0.0,
            rights=0.0,
            value_toman=125_000.0,
            last_price_toman=125.0,
            closing_price_toman=125.0,
            pnl_toman=25_000.0,
            pnl_pct=0.25,
            avg_buy_price_toman=100.0,
            sector_description="S1",
            last_transaction_date="",
        )
        portfolio = PortfolioSnapshot(
            holdings=[holding], cash_toman=0.0, rial_per_toman=10.0, source_file="test"
        )
        factors = {"momentum": pd.DataFrame({"AAA": 0.9}, index=dates)}
        live = generate_signals(
            config=self.config,
            panels=self.panels,
            factors=factors,
            universe_meta=self.universe,
            market_df=snapshot,
            portfolio=portfolio,
            weights={"momentum": 1.0},
            benchmark=None,
            as_of=dates[-1].date(),
            persist_state=False,
            gate_passed=False,
        )
        sell_orders = [o for o in live["orders"] if o["action"] == "SELL"]
        self.assertEqual(len(sell_orders), 1)
        self.assertEqual(sell_orders[0]["reason"], "trailing_stop")
        self.assertAlmostEqual(sell_orders[0]["quantity"], 1000.0)

        # The live stop level for the last day equals the simulator stop panel value.
        panel_stop = float(self.policy.stop_panel(self.panels)["AAA"].iloc[-1])
        self.assertAlmostEqual(live["holdings"][0]["stop_level_toman"], panel_stop, places=6)
        self.assertTrue(live["holdings"][0]["stop_hit"])


if __name__ == "__main__":
    unittest.main()
