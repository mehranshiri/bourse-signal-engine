from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from openpyxl import Workbook

from trade_system import cli
from trade_system.config import Settings, build_settings


class LedgerCLIBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = self.make_config()

    def make_config(self, cash_toman: float = 0.0) -> Settings:
        return build_settings(
            {"capital": {"cash_toman": cash_toman, "repay_toman": 0.0, "rial_per_toman": 10.0}},
            root=self.root,
        )

    def run_cli(self, argv: list[str], config: Settings | None = None) -> tuple[int, str]:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv, config=config or self.config)
        return rc, out.getvalue() + err.getvalue()

    def history(self, config: Settings | None = None) -> dict:
        rc, out = self.run_cli(["ledger", "history", "--json"], config)
        self.assertEqual(rc, 0, out)
        return json.loads(out)

    def write_signals_report(self, date: str, orders: list[dict]) -> None:
        reports = self.root / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        (reports / f"signals_{date}.json").write_text(
            json.dumps({"signals": {"as_of": date, "orders": orders}, "backtest": None}),
            encoding="utf-8",
        )

    def write_benchmark(self, rows: list[tuple[str, float | None, float | None]]) -> None:
        panels = self.root / "data" / "panels"
        panels.mkdir(parents=True, exist_ok=True)
        lines = ["date,TEDPIX,TEDPIX_EW"]
        for date, tedpix, tedpix_ew in rows:
            lines.append(f"{date},{'' if tedpix is None else tedpix},{'' if tedpix_ew is None else tedpix_ew}")
        (panels / "benchmark.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_portfolio(self, holdings: list[dict]) -> None:
        headers = [
            "نام نماد",
            "توضیح نماد",
            "تعداد دارایی",
            "ارزش فعلی",
            "آخرین قیمت",
            "قیمت پایانی",
            "قیمت میانگین کل خرید با لحاظ کارمزد",
            "تعداد سهام جایزه",
            "تعداد حق تقدم",
            "سود و زیان فعلی",
            "درصد سود و زیان فعلی",
            "تاریخ آخرین تراکنش و رویداد",
        ]
        wb = Workbook()
        ws = wb.active
        ws.append(headers)
        for h in holdings:
            last_price = h.get("last_price_toman")
            closing = h.get("closing_price_toman", last_price)
            avg_buy = h.get("avg_buy_toman", closing if closing is not None else last_price)
            ws.append(
                [
                    h["symbol"],
                    h.get("name", h["symbol"]),
                    h["quantity"],
                    h["value_toman"] * 10,
                    None if last_price is None else last_price * 10,
                    None if closing is None else closing * 10,
                    None if avg_buy is None else avg_buy * 10,
                    h.get("bonus_shares", 0),
                    h.get("rights", 0),
                    h.get("pnl_toman", 0.0) * 10,
                    h.get("pnl_pct", 0.0),
                    h.get("last_transaction_date", "1405/10/06"),
                ]
            )
        wb.save(self.root / "Portfolio-export.xlsx")

    def write_holdings_report(self, date: str, rows: list[dict]) -> None:
        reports = self.root / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        headers = [
            "symbol",
            "name",
            "quantity",
            "avg_buy_price_toman",
            "price_toman",
            "value_toman",
            "cost_basis_toman",
            "pnl_toman",
            "sector",
            "is_etf",
            "tmin_toman",
            "tmax_toman",
            "weight",
            "score",
            "trailing_high_toman",
            "atr_toman",
            "stop_level_toman",
            "stop_hit",
        ]
        lines = [",".join(headers)]
        for row in rows:
            record = {
                "symbol": row["symbol"],
                "name": row.get("name", row["symbol"]),
                "quantity": row["quantity"],
                "avg_buy_price_toman": row.get("avg_buy_toman", 0),
                "price_toman": row.get("last_price_toman", 0),
                "value_toman": row["value_toman"],
                "cost_basis_toman": 0,
                "pnl_toman": row.get("pnl_toman", 0),
                "sector": "S",
                "is_etf": "False",
                "tmin_toman": 0,
                "tmax_toman": 0,
                "weight": row.get("weight", 0),
                "score": 0.5,
                "trailing_high_toman": 0,
                "atr_toman": 0,
                "stop_level_toman": 0,
                "stop_hit": "False",
            }
            lines.append(",".join(str(record[h]) for h in headers))
        (reports / f"holdings_{date}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


class LedgerRecordTests(LedgerCLIBase):
    def test_record_trade_via_flags_and_read_history_json(self) -> None:
        rc, out = self.run_cli(
            [
                "ledger",
                "record",
                "--date",
                "2026-12-27",
                "--symbol",
                "AAA",
                "--side",
                "BUY",
                "--quantity",
                "100",
                "--price",
                "100",
                "--fees",
                "10",
                "--reason",
                "manual buy",
            ]
        )
        self.assertEqual(rc, 0, out)

        payload = self.history()
        self.assertEqual(payload["snapshots"], [])
        self.assertEqual(len(payload["trades"]), 1)
        trade = payload["trades"][0]
        self.assertEqual(trade["symbol"], "AAA")
        self.assertEqual(trade["side"], "BUY")
        self.assertEqual(trade["trade_date"], "2026-12-27")
        self.assertAlmostEqual(trade["quantity"], 100.0)
        self.assertAlmostEqual(trade["price_toman"], 100.0)
        self.assertAlmostEqual(trade["fees_toman"], 10.0)
        self.assertAlmostEqual(trade["gross_toman"], 10000.0)
        self.assertEqual(trade["reason"], "manual buy")

    def test_record_trade_prompts_for_missing_values(self) -> None:
        with patch("builtins.input", side_effect=["2026-12-27", "BBB", "SELL", "5", "200", "0", "manual sell"]):
            rc, out = self.run_cli(["ledger", "record"])
        self.assertEqual(rc, 0, out)

        payload = self.history()
        self.assertEqual(len(payload["trades"]), 1)
        trade = payload["trades"][0]
        self.assertEqual((trade["symbol"], trade["side"]), ("BBB", "SELL"))
        self.assertAlmostEqual(trade["quantity"], 5.0)
        self.assertAlmostEqual(trade["price_toman"], 200.0)
        self.assertAlmostEqual(trade["fees_toman"], 0.0)
        self.assertEqual(trade["reason"], "manual sell")

    def test_record_trade_auto_fills_context_from_signals_report(self) -> None:
        self.write_signals_report(
            "2026-12-27",
            [
                {
                    "symbol": "AAA",
                    "action": "BUY",
                    "reason": "target_weight_buy",
                    "score": 0.85,
                    "stop_level_toman": 90.0,
                    "price_ref_toman": 100.0,
                }
            ],
        )
        self.assertEqual(self.history()["trades"], [])

        rc, out = self.run_cli(
            [
                "ledger",
                "record",
                "--date",
                "2026-12-27",
                "--symbol",
                "AAA",
                "--side",
                "BUY",
                "--quantity",
                "10",
                "--price",
                "100",
                "--fees",
                "0",
            ]
        )
        self.assertEqual(rc, 0, out)

        payload = self.history()
        self.assertEqual(len(payload["trades"]), 1)
        trade = payload["trades"][0]
        self.assertEqual(trade["reason"], "target_weight_buy")
        self.assertAlmostEqual(trade["score"], 0.85)
        self.assertAlmostEqual(trade["stop_level_toman"], 90.0)
        self.assertEqual(trade["decision_date"], "2026-12-27")
        self.assertEqual(trade["context"]["reason"], "target_weight_buy")

    def test_record_trade_prompt_defaults_date_today_and_zero_fees(self) -> None:
        with patch("builtins.input", side_effect=["", "CCC", "BUY", "1", "50", "", ""]):
            rc, out = self.run_cli(["ledger", "record"])
        self.assertEqual(rc, 0, out)
        trade = self.history()["trades"][0]
        self.assertEqual(trade["trade_date"], dt.date.today().isoformat())
        self.assertAlmostEqual(trade["fees_toman"], 0.0)
        self.assertEqual(trade["reason"], "")

    def test_record_trade_uses_order_reference_price_as_default(self) -> None:
        self.write_signals_report(
            "2026-12-27",
            [
                {
                    "symbol": "AAA",
                    "action": "BUY",
                    "reason": "target_weight_buy",
                    "score": 0.5,
                    "stop_level_toman": 90.0,
                    "price_ref_toman": 100.0,
                }
            ],
        )
        with patch("builtins.input", side_effect=[""]):
            rc, out = self.run_cli(
                [
                    "ledger",
                    "record",
                    "--date",
                    "2026-12-27",
                    "--symbol",
                    "AAA",
                    "--side",
                    "BUY",
                    "--quantity",
                    "10",
                    "--fees",
                    "0",
                ]
            )
        self.assertEqual(rc, 0, out)
        trade = self.history()["trades"][0]
        self.assertAlmostEqual(trade["price_toman"], 100.0)
        self.assertAlmostEqual(trade["context"]["price_ref_toman"], 100.0)


class LedgerSnapshotTests(LedgerCLIBase):
    def test_portfolio_import_captures_snapshot_with_benchmark_and_replaces_same_date(self) -> None:
        self.write_benchmark(
            [
                ("2026-12-24", 100.0, 200.0),
                ("2026-12-27", 110.0, 210.0),
                ("2026-12-28", 115.0, 215.0),
            ]
        )
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 100,
                    "value_toman": 10000,
                    "last_price_toman": 100,
                    "closing_price_toman": 99,
                    "avg_buy_toman": 90,
                    "pnl_toman": 1000,
                    "pnl_pct": 11.1,
                    "bonus_shares": 5,
                    "rights": 2,
                }
            ]
        )
        config = self.make_config(cash_toman=500)

        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-27"], config)
        self.assertEqual(rc, 0, out)

        payload = self.history(config)
        self.assertEqual(len(payload["snapshots"]), 1)
        snap = payload["snapshots"][0]
        self.assertEqual(snap["date"], "2026-12-27")
        self.assertAlmostEqual(snap["cash_toman"], 500.0)
        self.assertAlmostEqual(snap["stocks_value_toman"], 10000.0)
        self.assertAlmostEqual(snap["total_toman"], 10500.0)
        self.assertFalse(snap["backfilled"])
        self.assertEqual(snap["source_file"], "Portfolio-export.xlsx")
        self.assertEqual(len(snap["source_hash"]), 64)
        self.assertTrue(snap["captured_at"])
        self.assertEqual(snap["tedpix"], 110.0)
        self.assertEqual(snap["tedpix_date"], "2026-12-27")
        self.assertEqual(snap["tedpix_ew"], 210.0)
        self.assertEqual(snap["tedpix_ew_date"], "2026-12-27")
        self.assertEqual(len(snap["holdings"]), 1)
        holding = snap["holdings"][0]
        self.assertEqual(holding["symbol"], "AAA")
        self.assertEqual(holding["name"], "Alpha")
        self.assertAlmostEqual(holding["quantity"], 100.0)
        self.assertAlmostEqual(holding["bonus_shares"], 5.0)
        self.assertAlmostEqual(holding["rights"], 2.0)
        self.assertAlmostEqual(holding["avg_buy_price_toman"], 90.0)
        self.assertAlmostEqual(holding["last_price_toman"], 100.0)
        self.assertAlmostEqual(holding["closing_price_toman"], 99.0)
        self.assertAlmostEqual(holding["value_toman"], 10000.0)
        self.assertAlmostEqual(holding["pnl_toman"], 1000.0)
        self.assertAlmostEqual(holding["weight"], 10000.0 / 10500.0)
        first_hash = snap["source_hash"]

        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 120,
                    "value_toman": 12000,
                    "last_price_toman": 100,
                    "closing_price_toman": 100,
                    "avg_buy_toman": 90,
                    "pnl_toman": 1200,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-27"], config)
        self.assertEqual(rc, 0, out)

        payload2 = self.history(config)
        self.assertEqual(len(payload2["snapshots"]), 1)
        snap2 = payload2["snapshots"][0]
        self.assertAlmostEqual(snap2["total_toman"], 12500.0)
        self.assertEqual(len(snap2["holdings"]), 1)
        self.assertAlmostEqual(snap2["holdings"][0]["quantity"], 120.0)
        self.assertNotEqual(snap2["source_hash"], first_hash)


class LedgerCashAndReconciliationTests(LedgerCLIBase):
    def test_cash_flow_flags_and_prompt(self) -> None:
        rc, out = self.run_cli(
            [
                "ledger",
                "cash",
                "--date",
                "2026-12-27",
                "--kind",
                "deposit",
                "--amount",
                "200",
                "--note",
                "cash in",
            ]
        )
        self.assertEqual(rc, 0, out)
        flows = self.history()["cash_flows"]
        self.assertEqual(len(flows), 1)
        self.assertEqual(flows[0]["kind"], "deposit")
        self.assertAlmostEqual(flows[0]["amount_toman"], 200.0)
        self.assertEqual(flows[0]["note"], "cash in")

        with patch("builtins.input", side_effect=["2026-12-28", "withdraw", "50", "nightly"]):
            rc, out = self.run_cli(["ledger", "cash"])
        self.assertEqual(rc, 0, out)
        flows = self.history()["cash_flows"]
        self.assertEqual(len(flows), 2)
        self.assertEqual(flows[1]["kind"], "withdraw")
        self.assertAlmostEqual(flows[1]["amount_toman"], 50.0)

        rc, out = self.run_cli(
            [
                "ledger",
                "cash",
                "--date",
                "2026-12-29",
                "--kind",
                "repay",
                "--amount",
                "25",
                "--note",
                "loan",
            ]
        )
        self.assertEqual(rc, 0, out)
        flows = self.history()["cash_flows"]
        self.assertEqual(len(flows), 3)
        self.assertEqual(flows[2]["kind"], "repay")
        self.assertAlmostEqual(flows[2]["amount_toman"], 25.0)

    def test_reconciliation_warns_on_quantity_and_cash_changes(self) -> None:
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 100,
                    "value_toman": 10000,
                    "last_price_toman": 100,
                    "avg_buy_toman": 90,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-24"], self.make_config(cash_toman=1000))
        self.assertEqual(rc, 0, out)

        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 150,
                    "value_toman": 15000,
                    "last_price_toman": 100,
                    "avg_buy_toman": 90,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-27"], self.make_config(cash_toman=1200))
        self.assertEqual(rc, 0, out)
        self.assertIn("quantity mismatch for AAA", out)
        self.assertIn("cash mismatch", out)

        rc, record_out = self.run_cli(
            [
                "ledger",
                "record",
                "--date",
                "2026-12-26",
                "--symbol",
                "AAA",
                "--side",
                "BUY",
                "--quantity",
                "50",
                "--price",
                "100",
                "--fees",
                "0",
                "--reason",
                "add",
            ]
        )
        self.assertEqual(rc, 0, record_out)
        rc, cash_out = self.run_cli(
            [
                "ledger",
                "cash",
                "--date",
                "2026-12-26",
                "--kind",
                "deposit",
                "--amount",
                "200",
                "--note",
                "top up",
            ]
        )
        self.assertEqual(rc, 0, cash_out)

        rc, clean_out = self.run_cli(["portfolio", "--as-of", "2026-12-27"], self.make_config(cash_toman=1200))
        self.assertEqual(rc, 0, clean_out)
        self.assertNotIn("mismatch", clean_out)

    def test_reconciliation_counts_trade_recorded_after_previous_snapshot_on_same_date(self) -> None:
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 100,
                    "value_toman": 10000,
                    "last_price_toman": 100,
                    "avg_buy_toman": 90,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-24"], self.make_config(cash_toman=0))
        self.assertEqual(rc, 0, out)
        rc, out = self.run_cli(
            [
                "ledger",
                "record",
                "--date",
                "2026-12-24",
                "--symbol",
                "AAA",
                "--side",
                "BUY",
                "--quantity",
                "10",
                "--price",
                "100",
                "--fees",
                "0",
                "--reason",
                "late",
            ]
        )
        self.assertEqual(rc, 0, out)
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 110,
                    "value_toman": 11000,
                    "last_price_toman": 100,
                    "avg_buy_toman": 90,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-27"], self.make_config(cash_toman=0))
        self.assertEqual(rc, 0, out)
        self.assertNotIn("quantity mismatch", out)


class LedgerPerformanceTests(LedgerCLIBase):
    def test_history_computes_time_weighted_return_and_benchmark_with_cash_flow(self) -> None:
        self.write_benchmark(
            [
                ("2026-12-20", 100.0, 200.0),
                ("2026-12-24", 110.0, 220.0),
            ]
        )
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 10,
                    "value_toman": 1000,
                    "last_price_toman": 100,
                    "avg_buy_toman": 90,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-20"], self.make_config(cash_toman=0))
        self.assertEqual(rc, 0, out)

        rc, out = self.run_cli(
            [
                "ledger",
                "cash",
                "--date",
                "2026-12-22",
                "--kind",
                "deposit",
                "--amount",
                "100",
                "--note",
                "top up",
            ]
        )
        self.assertEqual(rc, 0, out)

        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 10,
                    "value_toman": 1100,
                    "last_price_toman": 110,
                    "avg_buy_toman": 90,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-24"], self.make_config(cash_toman=100))
        self.assertEqual(rc, 0, out)

        perf = self.history()["performance"]
        self.assertEqual(perf["start_date"], "2026-12-20")
        self.assertEqual(perf["end_date"], "2026-12-24")
        expected_twr = 100.0 / 1050.0
        self.assertAlmostEqual(perf["twr"], expected_twr, places=9)
        self.assertAlmostEqual(perf["benchmark_return"], 0.10, places=9)
        self.assertAlmostEqual(perf["excess_return"], expected_twr - 0.10, places=9)

    def test_history_compounds_returns_across_snapshots_without_flows(self) -> None:
        self.write_benchmark(
            [
                ("2026-12-20", 100.0, 200.0),
                ("2026-12-22", 110.0, 220.0),
                ("2026-12-24", 121.0, 242.0),
            ]
        )
        for date, value in (("2026-12-20", 1000), ("2026-12-22", 1100), ("2026-12-24", 1210)):
            self.write_portfolio(
                [
                    {
                        "symbol": "AAA",
                        "name": "Alpha",
                        "quantity": 10,
                        "value_toman": value,
                        "last_price_toman": value / 10,
                        "avg_buy_toman": 90,
                    }
                ]
            )
            rc, out = self.run_cli(["portfolio", "--as-of", date], self.make_config(cash_toman=0))
            self.assertEqual(rc, 0, out)

        perf = self.history()["performance"]
        self.assertAlmostEqual(perf["twr"], 0.21, places=9)
        self.assertAlmostEqual(perf["benchmark_return"], 0.21, places=9)
        self.assertAlmostEqual(perf["excess_return"], 0.0, places=9)

    def test_trade_outcomes_average_cost_realized_open_and_benchmark(self) -> None:
        self.write_benchmark(
            [
                ("2026-12-20", 100.0, 200.0),
                ("2026-12-22", 105.0, 210.0),
                ("2026-12-24", 110.0, 220.0),
            ]
        )
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 100,
                    "value_toman": 10000,
                    "last_price_toman": 100,
                    "avg_buy_toman": 100,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-20"], self.make_config(cash_toman=0))
        self.assertEqual(rc, 0, out)

        for trade_args in (
            ["--date", "2026-12-20", "--symbol", "AAA", "--side", "BUY", "--quantity", "100", "--price", "100", "--fees", "10", "--reason", "entry"],
            ["--date", "2026-12-22", "--symbol", "AAA", "--side", "SELL", "--quantity", "40", "--price", "110", "--fees", "4", "--reason", "exit"],
        ):
            rc, out = self.run_cli(["ledger", "record", *trade_args])
            self.assertEqual(rc, 0, out)

        for date, quantity, value, price in (
            ("2026-12-22", 60, 6600, 110),
            ("2026-12-24", 60, 7200, 120),
        ):
            self.write_portfolio(
                [
                    {
                        "symbol": "AAA",
                        "name": "Alpha",
                        "quantity": quantity,
                        "value_toman": value,
                        "last_price_toman": price,
                        "avg_buy_toman": 100.1,
                    }
                ]
            )
            rc, out = self.run_cli(["portfolio", "--as-of", date], self.make_config(cash_toman=0))
            self.assertEqual(rc, 0, out)

        outcomes = self.history()["trade_outcomes"]
        self.assertEqual(len(outcomes), 2)
        realized = next(o for o in outcomes if o["status"] == "realized")
        self.assertEqual(realized["symbol"], "AAA")
        self.assertEqual(realized["entry_date"], "2026-12-20")
        self.assertEqual(realized["exit_date"], "2026-12-22")
        self.assertAlmostEqual(realized["quantity"], 40.0)
        self.assertAlmostEqual(realized["avg_cost_toman"], 100.1, places=6)
        self.assertAlmostEqual(realized["exit_price_toman"], 110.0, places=6)
        self.assertAlmostEqual(realized["pnl_toman"], 392.0, places=6)
        self.assertAlmostEqual(realized["return_pct"], 392.0 / 4004.0, places=6)
        self.assertEqual(realized["holding_days"], 2)
        self.assertAlmostEqual(realized["benchmark_return"], 0.05, places=6)

        open_outcome = next(o for o in outcomes if o["status"] == "open")
        self.assertEqual(open_outcome["symbol"], "AAA")
        self.assertEqual(open_outcome["entry_date"], "2026-12-20")
        self.assertEqual(open_outcome["exit_date"], "2026-12-24")
        self.assertAlmostEqual(open_outcome["quantity"], 60.0)
        self.assertAlmostEqual(open_outcome["avg_cost_toman"], 100.1, places=6)
        self.assertAlmostEqual(open_outcome["exit_price_toman"], 120.0, places=6)
        self.assertAlmostEqual(open_outcome["pnl_toman"], 1194.0, places=6)
        self.assertAlmostEqual(open_outcome["return_pct"], 1194.0 / 6006.0, places=6)
        self.assertEqual(open_outcome["holding_days"], 4)
        self.assertAlmostEqual(open_outcome["benchmark_return"], 0.10, places=6)

    def test_backfilled_snapshots_excluded_from_returns(self) -> None:
        self.write_benchmark(
            [
                ("2026-12-20", 100.0, 200.0),
                ("2026-12-22", 110.0, 220.0),
                ("2026-12-24", 121.0, 242.0),
            ]
        )
        self.write_holdings_report(
            "2026-12-20",
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 10,
                    "value_toman": 900,
                    "last_price_toman": 90,
                    "avg_buy_toman": 90,
                    "weight": 1.0,
                }
            ],
        )
        rc, out = self.run_cli(["ledger", "backfill"])
        self.assertEqual(rc, 0, out)
        for date, value in (("2026-12-22", 1000), ("2026-12-24", 1100)):
            self.write_portfolio(
                [
                    {
                        "symbol": "AAA",
                        "name": "Alpha",
                        "quantity": 10,
                        "value_toman": value,
                        "last_price_toman": value / 10,
                        "avg_buy_toman": 90,
                    }
                ]
            )
            rc, out = self.run_cli(["portfolio", "--as-of", date], self.make_config(cash_toman=0))
            self.assertEqual(rc, 0, out)

        payload = self.history()
        self.assertTrue(payload["snapshots"][0]["backfilled"])
        perf = payload["performance"]
        self.assertEqual(perf["start_date"], "2026-12-22")
        self.assertEqual(perf["end_date"], "2026-12-24")
        self.assertAlmostEqual(perf["twr"], 0.10, places=9)
        self.assertAlmostEqual(perf["benchmark_return"], 0.10, places=9)
        self.assertAlmostEqual(perf["excess_return"], 0.0, places=9)

    def test_multiple_buys_use_average_cost(self) -> None:
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 50,
                    "value_toman": 7000,
                    "last_price_toman": 140,
                    "avg_buy_toman": 110,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-24"], self.make_config(cash_toman=0))
        self.assertEqual(rc, 0, out)
        for date, side, quantity, price, fees in (
            ("2026-12-20", "BUY", "100", "100", "10"),
            ("2026-12-21", "BUY", "100", "120", "0"),
            ("2026-12-22", "SELL", "150", "130", "0"),
        ):
            rc, out = self.run_cli(
                [
                    "ledger",
                    "record",
                    "--date",
                    date,
                    "--symbol",
                    "AAA",
                    "--side",
                    side,
                    "--quantity",
                    quantity,
                    "--price",
                    price,
                    "--fees",
                    fees,
                    "--reason",
                    side.lower(),
                ]
            )
            self.assertEqual(rc, 0, out)

        outcomes = self.history()["trade_outcomes"]
        realized = next(o for o in outcomes if o["status"] == "realized")
        self.assertAlmostEqual(realized["quantity"], 150.0)
        self.assertAlmostEqual(realized["avg_cost_toman"], 110.05, places=6)
        self.assertAlmostEqual(realized["pnl_toman"], 2992.5, places=6)
        open_outcome = next(o for o in outcomes if o["status"] == "open")
        self.assertAlmostEqual(open_outcome["quantity"], 50.0)
        self.assertAlmostEqual(open_outcome["avg_cost_toman"], 110.05, places=6)
        self.assertAlmostEqual(open_outcome["exit_price_toman"], 140.0)

    def test_trade_outcome_benchmark_uses_panel_for_non_snapshot_trade_dates(self) -> None:
        self.write_benchmark(
            [
                ("2026-12-21", 105.0, 210.0),
                ("2026-12-22", 110.0, 220.0),
                ("2026-12-24", 121.0, 242.0),
            ]
        )
        self.write_portfolio(
            [
                {
                    "symbol": "CCC",
                    "name": "Charlie",
                    "quantity": 1,
                    "value_toman": 100,
                    "last_price_toman": 100,
                    "avg_buy_toman": 90,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-24"], self.make_config(cash_toman=0))
        self.assertEqual(rc, 0, out)
        for date, side, price in (("2026-12-21", "BUY", "100"), ("2026-12-22", "SELL", "110")):
            rc, out = self.run_cli(
                [
                    "ledger",
                    "record",
                    "--date",
                    date,
                    "--symbol",
                    "AAA",
                    "--side",
                    side,
                    "--quantity",
                    "10",
                    "--price",
                    price,
                    "--fees",
                    "0",
                    "--reason",
                    side.lower(),
                ]
            )
            self.assertEqual(rc, 0, out)

        outcomes = self.history()["trade_outcomes"]
        realized = next(o for o in outcomes if o["status"] == "realized")
        self.assertAlmostEqual(realized["benchmark_return"], 110.0 / 105.0 - 1.0, places=9)

    def test_open_position_uses_closing_price_fallback(self) -> None:
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 10,
                    "value_toman": 1200,
                    "last_price_toman": None,
                    "closing_price_toman": 120,
                    "avg_buy_toman": 100,
                }
            ]
        )
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-24"], self.make_config(cash_toman=0))
        self.assertEqual(rc, 0, out)
        rc, out = self.run_cli(
            [
                "ledger",
                "record",
                "--date",
                "2026-12-20",
                "--symbol",
                "AAA",
                "--side",
                "BUY",
                "--quantity",
                "10",
                "--price",
                "100",
                "--fees",
                "0",
                "--reason",
                "entry",
            ]
        )
        self.assertEqual(rc, 0, out)
        snapshot = self.history()["snapshots"][0]
        self.assertIsNone(snapshot["holdings"][0]["last_price_toman"])
        self.assertAlmostEqual(snapshot["holdings"][0]["closing_price_toman"], 120.0)
        outcome = self.history()["trade_outcomes"][0]
        self.assertAlmostEqual(outcome["exit_price_toman"], 120.0)


class LedgerBackfillTests(LedgerCLIBase):
    def test_backfill_imports_existing_holdings_reports_idempotently(self) -> None:
        self.write_benchmark(
            [
                ("2026-12-22", 100.0, 200.0),
                ("2026-12-24", 110.0, 220.0),
            ]
        )
        self.write_holdings_report(
            "2026-12-22",
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 100,
                    "value_toman": 10000,
                    "last_price_toman": 100,
                    "avg_buy_toman": 90,
                    "pnl_toman": 1000,
                    "weight": 0.5,
                }
            ],
        )
        self.write_holdings_report(
            "2026-12-24",
            [
                {
                    "symbol": "BBB",
                    "name": "Beta",
                    "quantity": 50,
                    "value_toman": 10500,
                    "last_price_toman": 210,
                    "avg_buy_toman": 200,
                    "pnl_toman": 500,
                    "weight": 1.0,
                }
            ],
        )

        rc, out = self.run_cli(["ledger", "backfill"])
        self.assertEqual(rc, 0, out)

        payload = self.history()
        self.assertEqual(len(payload["snapshots"]), 2)
        first = payload["snapshots"][0]
        self.assertEqual(first["date"], "2026-12-22")
        self.assertTrue(first["backfilled"])
        self.assertIsNone(first["cash_toman"])
        self.assertAlmostEqual(first["stocks_value_toman"], 10000.0)
        self.assertIsNone(first["total_toman"])
        self.assertEqual(first["tedpix"], 100.0)
        self.assertEqual(len(first["holdings"]), 1)
        holding = first["holdings"][0]
        self.assertEqual(holding["symbol"], "AAA")
        self.assertEqual(holding["name"], "Alpha")
        self.assertAlmostEqual(holding["quantity"], 100.0)
        self.assertIsNone(holding["bonus_shares"])
        self.assertIsNone(holding["rights"])
        self.assertAlmostEqual(holding["avg_buy_price_toman"], 90.0)
        self.assertAlmostEqual(holding["last_price_toman"], 100.0)
        self.assertAlmostEqual(holding["value_toman"], 10000.0)
        self.assertAlmostEqual(holding["pnl_toman"], 1000.0)
        self.assertAlmostEqual(holding["weight"], 0.5)

        rc, out = self.run_cli(["ledger", "backfill"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(self.history()["snapshots"]), 2)

    def test_backfill_does_not_overwrite_captured_snapshot(self) -> None:
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Alpha",
                    "quantity": 100,
                    "value_toman": 10000,
                    "last_price_toman": 100,
                    "avg_buy_toman": 90,
                }
            ]
        )
        config = self.make_config(cash_toman=500)
        rc, out = self.run_cli(["portfolio", "--as-of", "2026-12-22"], config)
        self.assertEqual(rc, 0, out)

        self.write_holdings_report(
            "2026-12-22",
            [
                {
                    "symbol": "ZZZ",
                    "name": "Zeta",
                    "quantity": 1,
                    "value_toman": 100,
                    "last_price_toman": 100,
                    "avg_buy_toman": 90,
                }
            ],
        )
        rc, out = self.run_cli(["ledger", "backfill"])
        self.assertEqual(rc, 0, out)

        snapshots = self.history(config)["snapshots"]
        self.assertEqual(len(snapshots), 1)
        snapshot = snapshots[0]
        self.assertFalse(snapshot["backfilled"])
        self.assertAlmostEqual(snapshot["total_toman"], 10500.0)
        self.assertEqual(snapshot["holdings"][0]["symbol"], "AAA")


class LedgerBackupTests(LedgerCLIBase):
    def test_backup_copies_ledger_and_keeps_last_30(self) -> None:
        rc, out = self.run_cli(
            [
                "ledger",
                "record",
                "--date",
                "2026-12-27",
                "--symbol",
                "AAA",
                "--side",
                "BUY",
                "--quantity",
                "1",
                "--price",
                "100",
                "--fees",
                "0",
                "--reason",
                "test",
            ]
        )
        self.assertEqual(rc, 0, out)
        backups = self.root / "data" / "backups"
        backups.mkdir(parents=True, exist_ok=True)
        start = dt.date(2020, 1, 1)
        for offset in range(30):
            name = f"ledger_{(start + dt.timedelta(days=offset)):%Y%m%d}.db"
            (backups / name).write_bytes(b"old")

        rc, out = self.run_cli(["ledger", "backup"])
        self.assertEqual(rc, 0, out)

        files = sorted(backups.glob("ledger_*.db"))
        self.assertEqual(len(files), 30)
        today_backup = backups / f"ledger_{dt.date.today():%Y%m%d}.db"
        self.assertTrue(today_backup.exists())
        self.assertFalse((backups / "ledger_20200101.db").exists())
        backup_bytes = today_backup.read_bytes()
        self.assertTrue(backup_bytes.startswith(b"SQLite format 3\x00"))
        self.assertGreater(len(backup_bytes), 1024)

    def test_daily_runner_invokes_backup_after_run(self) -> None:
        script = Path(__file__).resolve().parent.parent / "scripts" / "daily_run.sh"
        lines = [
            line.strip()
            for line in script.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        run_index = next(i for i, line in enumerate(lines) if "trade_system run" in line)
        backup_index = next(i for i, line in enumerate(lines) if "ledger backup" in line)
        self.assertLess(run_index, backup_index)


class LedgerDailyRunTests(LedgerCLIBase):
    def _write_run_fixture(self) -> pd.DatetimeIndex:
        dates = pd.bdate_range("2026-01-05", periods=70)
        symbols = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        values = {}
        for i, symbol in enumerate(symbols):
            base = 100.0 + i * 10.0
            values[symbol] = [base * (1.0 + 0.002 * k + 0.0005 * i) for k in range(len(dates))]
        close = pd.DataFrame(values, index=dates)
        panels = {
            "close": close,
            "open": close * 1.001,
            "high": close * 1.01,
            "low": close * 0.99,
            "volume": pd.DataFrame(1_000_000.0, index=dates, columns=symbols),
            "turnover": close * 1_000_000.0,
        }
        panels_dir = self.root / "data" / "panels"
        panels_dir.mkdir(parents=True, exist_ok=True)
        for name, df in panels.items():
            df.to_csv(panels_dir / f"{name}.csv", index_label="date")
        universe = pd.DataFrame(
            {
                "symbol": symbols,
                "name": [f"Stock {symbol}" for symbol in symbols],
                "sector": [f"S{i % 2}" for i in range(len(symbols))],
                "is_etf": False,
                "etf_category": "",
                "eligible_for_buy": True,
            }
        )
        universe.to_csv(panels_dir / "universe.csv", index=False, encoding="utf-8-sig")
        self.write_benchmark(
            [
                (ts.date().isoformat(), 1000.0 + i, 1000.0 + i * 0.5)
                for i, ts in enumerate(dates)
            ]
        )
        cache_dir = self.root / "data" / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, symbol in enumerate(symbols):
            price_rial = float(close[symbol].iloc[-1]) * 10
            rows.append(
                {
                    "l18": symbol,
                    "l30": f"Stock {symbol}",
                    "cs": f"S{i % 2}",
                    "pl": price_rial,
                    "pc": price_rial,
                    "py": price_rial,
                    "tmin": price_rial * 0.9,
                    "tmax": price_rial * 1.1,
                    "pmin": price_rial * 0.95,
                    "pmax": price_rial * 1.05,
                    "tval": 1_000_000_000,
                    "tvol": 1_000_000,
                    "tno": 1000,
                }
            )
        (cache_dir / "all_symbols.json").write_text(json.dumps(rows), encoding="utf-8")
        return dates

    def test_daily_run_captures_ledger_snapshot(self) -> None:
        dates = self._write_run_fixture()
        as_of = dates[-1].date().isoformat()
        self.write_portfolio(
            [
                {
                    "symbol": "AAA",
                    "name": "Stock AAA",
                    "quantity": 5,
                    "value_toman": 600,
                    "last_price_toman": 120,
                    "avg_buy_toman": 100,
                }
            ]
        )
        config = build_settings(
            {
                "capital": {"cash_toman": 1000.0, "repay_toman": 0.0, "rial_per_toman": 10.0},
                "universe": {"min_history_days": 5, "min_adv_toman": 1, "max_universe_symbols": 10},
                "model": {
                    "momentum_lookbacks": [5, 10],
                    "trend_short_ma": 5,
                    "trend_long_ma": 10,
                    "vol_lookback": 20,
                    "liquidity_lookback": 10,
                },
                "target": {"max_positions": 2, "max_position_pct": 0.5, "max_sector_pct": 1.0},
                "backtest": {
                    "start_date": dates[0].date().isoformat(),
                    "end_date": as_of,
                    "train_months": 1,
                    "test_months": 1,
                    "rebalance_every_n_weeks": 1,
                    "trailing_stops": False,
                },
            },
            root=self.root,
        )
        rc, out = self.run_cli(["run", "--skip-fetch", "--as-of", as_of], config)
        self.assertEqual(rc, 0, out)
        payload = self.history(config)
        self.assertEqual(len(payload["snapshots"]), 1)
        snapshot = payload["snapshots"][0]
        self.assertEqual(snapshot["date"], as_of)
        self.assertAlmostEqual(snapshot["cash_toman"], 1000.0)
        self.assertAlmostEqual(snapshot["stocks_value_toman"], 600.0)
        self.assertAlmostEqual(snapshot["total_toman"], 1600.0)
        self.assertEqual(snapshot["holdings"][0]["symbol"], "AAA")
        self.assertEqual(payload["trades"], [])


if __name__ == "__main__":
    unittest.main()
