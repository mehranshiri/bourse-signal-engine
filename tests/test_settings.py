from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from trade_system.config import DEFAULTS, SettingsError, build_settings, load_config


class SettingsTests(unittest.TestCase):
    def test_defaults_and_override_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = build_settings({"costs": {"fee_buy": 0.01}}, root=Path(tmp))
        self.assertAlmostEqual(settings.costs.fee_buy, 0.01)
        self.assertAlmostEqual(settings.costs.fee_sell, DEFAULTS["costs"]["fee_sell"])
        self.assertAlmostEqual(settings.costs.slippage, DEFAULTS["costs"]["slippage"])
        self.assertEqual(settings.root, Path(tmp))

    def test_cost_factors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = build_settings(
                {"costs": {"fee_buy": 0.005, "fee_sell": 0.005, "sale_tax": 0.005, "slippage": 0.0025}},
                root=Path(tmp),
            )
        self.assertAlmostEqual(settings.costs.buy_factor, 1.0 + 0.005 + 0.0025)
        self.assertAlmostEqual(settings.costs.sell_factor, 1.0 - 0.005 - 0.005 - 0.0025)

    def test_unknown_section_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SettingsError) as ctx:
                build_settings({"risk_policy": {"stop": 0.1}}, root=Path(tmp))
        self.assertIn("risk_policy", str(ctx.exception))

    def test_unknown_nested_key_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SettingsError) as ctx:
                build_settings({"risk": {"stop_los_pct": 0.09}}, root=Path(tmp))
        self.assertIn("risk.stop_los_pct", str(ctx.exception))

    def test_moved_legacy_keys_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for legacy in (
                {"risk": {"min_hit_rate": 0.4}},
                {"backtest": {"hold_buffer_rank": 1}},
                {"goal": {"cash_benchmark_annual_return": 0.2}},
            ):
                with self.subTest(legacy=legacy):
                    with self.assertRaises(SettingsError):
                        build_settings(legacy, root=Path(tmp))

    def test_free_mapping_section_accepts_custom_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = build_settings(
                {"tsetmc": {"index_ins_codes": {"TEDPIX": "1", "CUSTOM": "2"}}},
                root=Path(tmp),
            )
        self.assertEqual(settings.tsetmc.index_ins_codes["TEDPIX"], "1")
        self.assertEqual(settings.tsetmc.index_ins_codes["CUSTOM"], "2")
        self.assertIn("TEDPIX_EW", settings.tsetmc.index_ins_codes)

    def test_section_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = build_settings(root=Path(tmp))
        # Target caps and hold buffer live in the target section.
        self.assertEqual(settings.target.max_positions, DEFAULTS["target"]["max_positions"])
        self.assertEqual(settings.target.hold_buffer_rank, DEFAULTS["target"]["hold_buffer_rank"])
        # Gate thresholds and cash benchmark live in the gate section.
        self.assertEqual(settings.gate.hard_drawdown_gate, DEFAULTS["gate"]["hard_drawdown_gate"])
        # Regime caps belong to the risk policy.
        self.assertEqual(settings.risk.regime_fast_ma, DEFAULTS["risk"]["regime_fast_ma"])
        # Liquidation timing lives in the deadline section.
        self.assertEqual(
            settings.deadline.liquidation_start_days_before,
            DEFAULTS["deadline"]["liquidation_start_days_before"],
        )

    def test_load_config_reads_repo_settings(self) -> None:
        settings = load_config()
        self.assertEqual(settings.data.provider, "tsetmc")
        self.assertEqual(settings.backtest.benchmark_symbol, "TEDPIX")
        self.assertEqual(settings.backtest.equal_weight_benchmark_symbol, "TEDPIX_EW")


if __name__ == "__main__":
    unittest.main()
