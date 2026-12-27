from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from trade_system.config import Settings, build_settings
from trade_system.portfolio import PortfolioSnapshot
from trade_system.signals import generate_signals


def make_config(root: Path) -> Settings:
    overrides = {
        "universe": {"min_history_days": 10, "min_adv_toman": 1},
        "model": {"liquidity_lookback": 5},
        "backtest": {"rebalance_every_n_weeks": 2, "trailing_stops": True},
        "risk": {"min_cash_pct": 0.10, "stop_loss_pct": 0.09, "atr_multiplier": 2.0},
    }
    return build_settings(overrides, root=root)


class SignalsIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = make_config(Path(self.tmp.name))
        self.symbols = [f"S{i}" for i in range(12)]
        self.dates = pd.bdate_range("2025-12-01", periods=300)
        n = len(self.dates)
        price_paths = {}
        for i, symbol in enumerate(self.symbols):
            base = 100.0 + i * 10.0
            price_paths[symbol] = [base * (1.0 + 0.001 * k) for k in range(n)]
        close = pd.DataFrame(price_paths, index=self.dates)
        volume = pd.DataFrame(1_000_000.0, index=self.dates, columns=self.symbols)
        self.panels = {
            "close": close,
            "open": close * 1.001,
            "high": close * 1.01,
            "low": close * 0.99,
            "volume": volume,
            "turnover": close * volume,
        }
        self.factors = {
            "momentum": pd.DataFrame(
                {symbol: (len(self.symbols) - i) / len(self.symbols) for i, symbol in enumerate(self.symbols)},
                index=self.dates,
            )
        }
        self.universe = pd.DataFrame(
            {
                "symbol": self.symbols,
                "name": [f"Stock {i}" for i in range(len(self.symbols))],
                "sector": [f"SEC{i % 4}" for i in range(len(self.symbols))],
                "is_etf": False,
                "etf_category": "",
                "eligible_for_buy": True,
            }
        )
        last_prices = close.iloc[-1]
        self.snapshot = pd.DataFrame(
            {
                "symbol": self.symbols,
                "name": [f"Stock {i}" for i in range(len(self.symbols))],
                "sector": [f"SEC{i % 4}" for i in range(len(self.symbols))],
                "last_price_rial": last_prices.values * 10.0,
                "close_price_rial": last_prices.values * 10.0,
                "prev_close_rial": last_prices.values * 10.0,
                "min_price_rial": last_prices.values * 9.0,
                "max_price_rial": last_prices.values * 11.0,
            }
        )
        self.portfolio = PortfolioSnapshot(
            holdings=[], cash_toman=400_000_000.0, rial_per_toman=10.0, source_file="test"
        )
        self.as_of = self.dates[-1].date()

    def _run(self, as_of: dt.date, persist_state: bool) -> dict:
        return generate_signals(
            config=self.config,
            panels=self.panels,
            factors=self.factors,
            universe_meta=self.universe,
            market_df=self.snapshot,
            portfolio=self.portfolio,
            weights={"momentum": 1.0},
            benchmark=None,
            as_of=as_of,
            persist_state=persist_state,
            gate_passed=True,
        )

    def test_first_tranche_buy_orders_have_limits_and_stops(self) -> None:
        result = self._run(self.as_of, persist_state=True)
        orders = result["orders"]
        self.assertTrue(orders, "initial decision should generate buy orders")
        self.assertTrue(all(o["action"] == "BUY" for o in orders))
        for order in orders:
            self.assertIsNotNone(order["price_min_toman"])
            self.assertIsNotNone(order["price_max_toman"])
            self.assertIsNotNone(order["stop_level_toman"])
            self.assertLess(order["stop_level_toman"], order["price_ref_toman"])

        # First deployment tranche is half of the investable cash (after the 10% cash floor).
        deployable = 400_000_000.0 - 0.10 * 400_000_000.0
        self.assertTrue(result["deployment_plan"]["active"])
        self.assertEqual(result["deployment_plan"]["tranche_index"], 1)
        self.assertAlmostEqual(result["deployment_plan"]["tranche_amount_toman"], deployable * 0.5, delta=1.0)
        total_bought = sum(o["estimated_value_toman"] for o in orders)
        self.assertLessEqual(total_bought, deployable * 0.5 + 1.0)
        self.assertGreater(total_bought, deployable * 0.4)
        self.assertTrue(result["decision"]["is_decision"])

        state_path = Path(self.tmp.name) / "data" / "state" / "live_state.json"
        self.assertTrue(state_path.exists())
        state = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["deployment"]["tranche_index"], 1)
        self.assertEqual(state["last_decision_date"], self.as_of.isoformat())

    def test_non_decision_day_generates_no_orders(self) -> None:
        self._run(self.as_of, persist_state=True)
        next_day = self.as_of + dt.timedelta(days=1)  # not a Wednesday (or not 2 weeks later)
        result = self._run(next_day, persist_state=False)
        self.assertFalse(result["decision"]["is_decision"])
        self.assertEqual(result["orders"], [])


if __name__ == "__main__":
    unittest.main()
