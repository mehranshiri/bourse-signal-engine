from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest import mock

import pandas as pd

from trade_system.config import Settings, build_settings
from trade_system.provider import BrsApiProvider, MarketDataError, create_provider
from trade_system.tsetmc import TsetmcError, TsetmcProvider

FIXTURES = Path(__file__).parent / "fixtures" / "tsetmc"


def load_fixture(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def make_config(root: Path, overrides: dict | None = None) -> Settings:
    return build_settings(overrides or {}, root=root)


class FakeTsetmcProvider(TsetmcProvider):
    """TsetmcProvider with the HTTP layer replaced by recorded TSETMC fixtures."""

    def __init__(self, config: Settings, responses: dict[str, object]):
        super().__init__(config)
        self.responses = responses
        self.calls: list[str] = []

    def _get_json(self, path: str):
        self.calls.append(path)
        for prefix, payload in self.responses.items():
            if path.startswith(prefix):
                return deepcopy(payload)
        raise TsetmcError(f"unexpected TSETMC path: {path}")


def base_responses(day_payload: dict | None = None, today_payload: dict | None = None) -> dict[str, object]:
    if day_payload is None:
        day_payload = load_fixture("day_table.json")
    if today_payload is None:
        today_payload = {"closingPriceDailyHistoryWithInstDetails": []}
    return {
        "MarketData/GetMarketOverview/1": {
            "marketOverview": {"marketActivityDEven": 20261222, "marketState": "F"}
        },
        "ClosingPrice/GetMarketWatch": load_fixture("market_watch.json"),
        "ClosingPrice/GetInstrmentsHistoryInDay/20261222": today_payload,
        "ClosingPrice/GetInstrmentsHistoryInDay/20261221": day_payload,
        "StaticData/GetStaticData": load_fixture("static_data.json"),
        "Instrument/GetInstrumentInfo/": load_fixture("instrument_info.json"),
        "Instrument/GetInstrumentSearch/": {"instrumentSearch": []},
    }


class SnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.provider = FakeTsetmcProvider(self.config, base_responses())

    def test_fetch_all_symbols_filters_and_normalizes(self) -> None:
        df = self.provider.fetch_all_symbols()
        by_symbol = df.set_index("symbol")

        # Only stocks and funds are kept; options and bonds are filtered out.
        self.assertEqual(set(by_symbol.index), {"فولاد", "سافرون", "وبصادر", "آلا"})
        self.assertEqual(df["instrument_kind"].value_counts().to_dict(), {"stock": 2, "fund": 2})

        folad = by_symbol.loc["فولاد"]
        self.assertEqual(folad["ins_code"], "46348559193224090")
        self.assertEqual(folad["name"], "فولاد مبارکه اصفهان")  # Arabic ك normalised to Persian ک
        self.assertEqual(folad["sector"], "فلزات اساسی")
        self.assertEqual(int(folad["sector_id"]), 27)
        self.assertEqual(folad["close_price_rial"], 5860.0)
        self.assertEqual(folad["last_price_rial"], 5950.0)
        self.assertEqual(folad["prev_close_rial"], 6010.0)
        self.assertAlmostEqual(folad["trade_value_rial"], 14704938151940.0, delta=1)
        self.assertAlmostEqual(folad["trade_volume"], 2507279139.0, delta=1)
        self.assertAlmostEqual(folad["trade_count"], 36930.0, delta=1)
        self.assertEqual(folad["day_min_rial"], 5830.0)
        self.assertEqual(folad["day_max_rial"], 5970.0)
        self.assertEqual(folad["min_price_rial"], 5570.0)
        self.assertEqual(folad["max_price_rial"], 6150.0)
        self.assertEqual(folad["eps_rial"], 693.0)
        self.assertEqual(folad["pe"], 8.5)
        self.assertAlmostEqual(folad["mcap_rial"], 1935000000000.0 * 5860.0, delta=1)

        # Halted stock absent from the live market watch is recovered from the day table
        # and enriched through GetInstrumentInfo.
        sader = by_symbol.loc["وبصادر"]
        self.assertEqual(sader["sector"], "بانکها و موسسات اعتباری")
        self.assertAlmostEqual(sader["mcap_rial"], 782353972000.0 * 1375.0, delta=1)
        self.assertEqual(sader["eps_rial"], 418.0)
        self.assertAlmostEqual(sader["pe"], 1375.0 / 418.0, places=6)
        self.assertEqual(sader["min_price_rial"], 1307.0)
        self.assertEqual(sader["max_price_rial"], 1443.0)
        self.assertAlmostEqual(sader["trade_value_rial"], 4216388437469.0, delta=1)

        ala = by_symbol.loc["آلا"]
        self.assertEqual(ala["instrument_kind"], "fund")
        self.assertIn("صندوق", ala["sector"])
        self.assertTrue(pd.isna(ala["mcap_rial"]))  # funds do not need share count for the universe
        self.assertAlmostEqual(ala["trade_value_rial"], 83469240121.0, delta=1)

        safron = by_symbol.loc["سافرون"]
        self.assertEqual(safron["instrument_kind"], "fund")
        self.assertIn("صندوق", safron["sector"])

        info_calls = [c for c in self.provider.calls if c.startswith("Instrument/GetInstrumentInfo/")]
        self.assertEqual(info_calls, ["Instrument/GetInstrumentInfo/28320293733348826"])

    def test_second_call_uses_cache(self) -> None:
        self.provider.fetch_all_symbols()
        self.provider.calls.clear()
        self.provider.fetch_all_symbols()
        self.assertEqual(self.provider.calls, [])

    def test_enrichment_can_be_disabled(self) -> None:
        config = make_config(self.root, {"tsetmc": {"enrich_missing_info": False}})
        provider = FakeTsetmcProvider(config, base_responses())
        df = provider.fetch_all_symbols().set_index("symbol")
        self.assertTrue(pd.isna(df.loc["وبصادر", "mcap_rial"]))
        self.assertFalse(any(c.startswith("Instrument/GetInstrumentInfo/") for c in provider.calls))

    def test_last_session_walks_back_when_today_table_is_empty(self) -> None:
        deven, rows = self.provider._last_session_rows(force=True)
        self.assertEqual(deven, 20261221)
        self.assertGreater(len(rows), 0)
        self.assertIn("ClosingPrice/GetInstrmentsHistoryInDay/20261222", self.provider.calls)
        self.assertIn("ClosingPrice/GetInstrmentsHistoryInDay/20261221", self.provider.calls)


class CandleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.responses = base_responses()
        self.responses["ClosingPrice/GetClosingPriceDailyList/"] = {
            "closingPriceDaily": [
                {
                    "dEven": 20260101,
                    "priceFirst": 990.0,
                    "priceMax": 1010.0,
                    "priceMin": 980.0,
                    "priceYesterday": 1000.0,
                    "pClosing": 1000.0,
                    "pDrCotVal": 1000.0,
                    "qTotTran5J": 1000.0,
                },
                {
                    "dEven": 20260102,
                    "priceFirst": 1000.0,
                    "priceMax": 1030.0,
                    "priceMin": 1000.0,
                    "priceYesterday": 1000.0,
                    "pClosing": 1020.0,
                    "pDrCotVal": 1020.0,
                    "qTotTran5J": 2000.0,
                },
                {
                    "dEven": 20260103,
                    "priceFirst": 510.0,
                    "priceMax": 520.0,
                    "priceMin": 500.0,
                    "priceYesterday": 510.0,  # 50% capital increase: 510 / 1020
                    "pClosing": 510.0,
                    "pDrCotVal": 510.0,
                    "qTotTran5J": 3000.0,
                },
                {
                    "dEven": 20260104,
                    "priceFirst": 515.0,
                    "priceMax": 525.0,
                    "priceMin": 510.0,
                    "priceYesterday": 510.0,
                    "pClosing": 520.0,
                    "pDrCotVal": 520.0,
                    "qTotTran5J": 4000.0,
                },
                {
                    "dEven": 20260105,
                    "priceFirst": 0.0,
                    "priceMax": 0.0,
                    "priceMin": 0.0,
                    "priceYesterday": 520.0,
                    "pClosing": 520.0,
                    "pDrCotVal": 520.0,
                    "qTotTran5J": 0.0,
                },
            ]
        }
        self.provider = FakeTsetmcProvider(self.config, self.responses)

    def test_candles_raw_and_adjusted(self) -> None:
        raw = self.provider.fetch_candles("فولاد", adjusted=False)
        adjusted = self.provider.fetch_candles("فولاد", adjusted=True)

        # Suspension-day rows (zero volume) are dropped, like BrsApi history.
        self.assertEqual(len(raw), 4)
        self.assertEqual(len(adjusted), 4)

        # Prices are converted from Rials to Toman; no-trade rows are excluded.
        self.assertEqual(raw["close"].round(6).tolist(), [100.0, 102.0, 51.0, 52.0])
        # Older rows are back-adjusted by the 0.5 ex-date ratio; the latest row is untouched.
        self.assertEqual(adjusted["close"].round(6).tolist(), [50.0, 51.0, 51.0, 52.0])
        self.assertEqual(adjusted["open"].round(6).tolist(), [49.5, 50.0, 51.0, 51.5])
        self.assertEqual(adjusted["volume"].tolist(), [1000.0, 2000.0, 3000.0, 4000.0])
        self.assertEqual(adjusted["symbol"].unique().tolist(), ["فولاد"])
        self.assertTrue(all(isinstance(d, dt.date) for d in adjusted["date"]))
        self.assertTrue(adjusted["jalali_date"].notna().all())
        self.assertEqual(adjusted["date"].tolist(), sorted(adjusted["date"].tolist()))

    def test_adjust_factors_tolerance(self) -> None:
        flat = [
            {"dEven": 20260101, "pClosing": 1000.0, "priceYesterday": 1000.0},
            {"dEven": 20260102, "pClosing": 1000.5, "priceYesterday": 1000.5},  # 0.05% jitter
        ]
        self.assertEqual(TsetmcProvider._adjust_factors(flat), [1.0, 1.0])

        split = [
            {"dEven": 20260101, "pClosing": 1000.0, "priceYesterday": 1000.0},
            {"dEven": 20260102, "pClosing": 900.0, "priceYesterday": 900.0},
        ]
        factors = TsetmcProvider._adjust_factors(split)
        self.assertAlmostEqual(factors[0], 0.9)
        self.assertEqual(factors[1], 1.0)

    def test_unknown_symbol_raises(self) -> None:
        with self.assertRaises(TsetmcError):
            self.provider.fetch_candles("ناموجود")


class IndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        start = dt.date(2025, 1, 1)
        rows = []
        for i in range(250):
            day = start + dt.timedelta(days=i)
            rows.append(
                {
                    "insCode": "32097828799138957",
                    "dEven": int(day.strftime("%Y%m%d")),
                    "xNivInuClMresIbs": 10000.0 + i,
                    "xNivInuPbMresIbs": 9990.0 + i,
                    "xNivInuPhMresIbs": 10010.0 + i,
                }
            )
        rows = list(reversed(rows))  # TSETMC returns newest first
        rows[0]["xNivInuPbMresIbs"] = 1000.0  # slipped digit, ten times too small
        rows[0]["xNivInuPhMresIbs"] = 1000.0
        responses = base_responses()
        responses["Index/GetIndexB2History/32097828799138957"] = {"indexB2": rows}
        self.provider = FakeTsetmcProvider(self.config, responses)

    def test_index_history_and_sanity(self) -> None:
        df = self.provider.fetch_index_history()
        self.assertEqual(len(df), 250)
        self.assertEqual(df["index_name"].unique().tolist(), ["TEDPIX"])
        self.assertEqual(df["close"].iloc[-1], 10249.0)
        self.assertTrue(pd.isna(df["low"].iloc[-1]))
        self.assertTrue(pd.isna(df["high"].iloc[-1]))
        self.assertEqual(df["low"].iloc[-2], 9990.0 + 248)
        self.assertEqual(df["high"].iloc[-2], 10010.0 + 248)
        self.assertEqual(df["date"].tolist(), sorted(df["date"].tolist()))

    def test_index_aliases(self) -> None:
        self.assertEqual(self.provider._resolve_index_ins_code("TEDPIX"), "32097828799138957")
        self.assertEqual(self.provider._resolve_index_ins_code("TEDPIX_EW"), "67130298613737946")
        self.assertEqual(self.provider._resolve_index_ins_code("شاخص کل"), "32097828799138957")


class ProviderFactoryTests(unittest.TestCase):
    def test_create_provider_selects_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsInstance(create_provider(make_config(root, {"data": {"provider": "tsetmc"}})), TsetmcProvider)
            self.assertIsInstance(create_provider(make_config(root, {"data": {"provider": "brsapi"}})), BrsApiProvider)
            with self.assertRaises(MarketDataError):
                create_provider(make_config(root, {"data": {"provider": "bogus"}}))

    def test_proxy_from_env_is_applied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(Path(tmp))
            with mock.patch.dict("os.environ", {"IRAN_PROXY_URL": "http://127.0.0.1:8080"}):
                provider = TsetmcProvider(config)
            self.assertEqual(provider.session.proxies.get("http"), "http://127.0.0.1:8080")
            self.assertEqual(provider.session.proxies.get("https"), "http://127.0.0.1:8080")


if __name__ == "__main__":
    unittest.main()
