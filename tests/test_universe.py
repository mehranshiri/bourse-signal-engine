from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from trade_system.config import build_settings
from trade_system.universe import classify_etf, select_universe


class EtfClassificationTests(unittest.TestCase):
    def test_leveraged_funds_are_never_buyable(self) -> None:
        leveraged = [
            {"symbol": "اهرم", "name": "صندوق س سهامی کاریزما- اهرمی", "sector": "صندوق سرمایه‌گذاری قابل معامله"},
            {"symbol": "دوایکس", "name": "صندوق س.سهامی اهرمی کیان-س", "sector": "صندوق سرمایه‌گذاری قابل معامله"},
            {"symbol": "بیدار", "name": "صندوق س سهامی بیدار-اهرمی", "sector": "صندوق سرمایه‌گذاری قابل معامله"},
        ]
        for row in leveraged:
            self.assertEqual(classify_etf(row), "leveraged")

        self.assertEqual(
            classify_etf({"symbol": "طلا", "name": "صندوق س. کالای پارسیان", "sector": ""}),
            "gold",
        )
        self.assertEqual(
            classify_etf({"symbol": "کیان", "name": "صندوق س. با درآمد ثابت کیان", "sector": ""}),
            "fixed_income",
        )
        self.assertEqual(
            classify_etf({"symbol": "همسنگ", "name": "صندوق س. شاخصی هم وزن همسنگ", "sector": ""}),
            "equity_index",
        )

    def test_select_universe_excludes_leveraged_etfs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = build_settings(root=Path(tmp))
            df = pd.DataFrame(
                [
                    {
                        "symbol": "اهرم",
                        "name": "صندوق س سهامی کاریزما- اهرمی",
                        "sector": "صندوق سرمایه‌گذاری قابل معامله",
                        "mcap_rial": 7e14,
                        "trade_value_rial": 4.6e13,
                    },
                    {
                        "symbol": "عیار",
                        "name": "صندوق طلای عیار مفید",
                        "sector": "صندوق سرمایه‌گذاری قابل معامله",
                        "mcap_rial": 3.8e15,
                        "trade_value_rial": 3.6e13,
                    },
                    {
                        "symbol": "کیان",
                        "name": "صندوق س. با درآمد ثابت کیان",
                        "sector": "صندوق سرمایه‌گذاری قابل معامله",
                        "mcap_rial": 2e14,
                        "trade_value_rial": 2.7e13,
                    },
                    {
                        "symbol": "فولاد",
                        "name": "فولاد مبارکه اصفهان",
                        "sector": "فلزات اساسی",
                        "mcap_rial": 1.1e16,
                        "trade_value_rial": 1.4e13,
                    },
                ]
            )
            universe = select_universe(df, config, holdings_symbols=[])
            symbols = set(universe["symbol"])
            self.assertNotIn("اهرم", symbols)
            self.assertEqual({"عیار", "کیان", "فولاد"}, symbols)
            self.assertNotIn("leveraged", set(universe["etf_category"]))


if __name__ == "__main__":
    unittest.main()
