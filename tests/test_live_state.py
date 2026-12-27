from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from trade_system.config import build_settings
from trade_system.deadline import DeadlinePlan
from trade_system.live_state import LiveState, append_equity_history


class LiveStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = build_settings(root=self.root)

    def test_fresh_state_starts_protection_window(self) -> None:
        state = LiveState.load(self.config)
        self.assertTrue(state.is_fresh)
        self.assertTrue(state.protection_active(dt.date(2026, 12, 24)))
        as_of = dt.date(2026, 12, 24)
        state.ensure_started(as_of, 800_000_000.0, protection_days=14)
        self.assertEqual(state.started_at, "2026-12-24")
        self.assertEqual(state.protection_until, "2027-01-07")
        self.assertEqual(state.peak_equity, 800_000_000.0)
        self.assertTrue(state.protection_active(dt.date(2027, 1, 7)))
        self.assertFalse(state.protection_active(dt.date(2027, 1, 8)))

    def test_peak_equity_only_moves_up(self) -> None:
        state = LiveState(peak_equity=100.0)
        self.assertEqual(state.update_peak(90.0), 100.0)
        self.assertEqual(state.update_peak(110.0), 110.0)

    def test_save_and_load_round_trip(self) -> None:
        state = LiveState.load(self.config)
        state.ensure_started(dt.date(2026, 12, 24), 500.0, protection_days=14)
        state.last_decision_date = "2026-12-30"
        state.deployment = {"base_deployable_toman": 400.0, "tranche_index": 1, "last_tranche_date": "2026-12-30"}
        path = state.save(self.config)
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            saved,
            {
                "started_at": "2026-12-24",
                "protection_until": "2027-01-07",
                "peak_equity": 500.0,
                "last_decision_date": "2026-12-30",
                "deployment": {
                    "base_deployable_toman": 400.0,
                    "tranche_index": 1,
                    "last_tranche_date": "2026-12-30",
                },
            },
        )
        reloaded = LiveState.load(self.config)
        self.assertEqual(reloaded.last_decision(), dt.date(2026, 12, 30))
        self.assertEqual(reloaded.to_dict(), saved)

    def test_equity_history_appends_header_once(self) -> None:
        append_equity_history(self.config, dt.date(2026, 12, 24), 1000.0, 400.0, 600.0)
        append_equity_history(self.config, dt.date(2026, 12, 25), 1100.0, 400.0, 700.0)
        path = self.root / "data" / "state" / "equity_history.csv"
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(lines[0], "date,equity_toman,cash_toman,stocks_toman")
        self.assertEqual(len(lines), 3)


class DeadlinePlanTests(unittest.TestCase):
    def test_repayment_schedule_and_mode(self) -> None:
        config = build_settings(root=Path(tempfile.gettempdir()))
        as_of = dt.date(2027, 2, 10)
        plan = DeadlinePlan.from_settings(config, as_of)
        self.assertEqual(plan.deadline, dt.date(2027, 2, 17))
        self.assertEqual(plan.days_to_deadline, 7)
        self.assertTrue(plan.liquidation_mode)
        self.assertEqual(plan.liquidation_start, dt.date(2027, 2, 10))

        early = DeadlinePlan.from_settings(config, dt.date(2026, 12, 27))
        self.assertFalse(early.liquidation_mode)
        payload = early.to_dict(355_075_000.0)
        self.assertEqual(payload["deadline_jalali"], "1405/11/28")
        self.assertEqual(payload["need_to_raise_toman"], 400_000_000.0 - 355_075_000.0)


if __name__ == "__main__":
    unittest.main()
