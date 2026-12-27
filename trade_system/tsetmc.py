"""Direct TSETMC (Tehran Stock Exchange) data provider.

Talks to the public ``cdn.tsetmc.com/api`` endpoints, normalises the payloads into the same
schemas the BrsApi client produces, and keeps all caches under ``tsetmc.cache_dir`` so the two
providers never mix cached files.

Key design points:

* TSETMC's market watch omits halted symbols and funds listed on the "نوین" board, so the
  snapshot is the union of the live market watch and the latest completed session table
  (``GetInstrmentsHistoryInDay``), filtered to stocks and ETFs.
* Adjusted prices are inferred from corporate-action continuity: on an ex-date the exchange's
  ``priceYesterday`` no longer equals the previous session's ``pClosing``. Older rows are
  back-adjusted by the cumulative ratio.
* Requests are rate limited and cached; an optional HTTP(S) proxy (``IRAN_PROXY_URL``) lets the
  provider work from outside Iran.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests

from .config import Settings
from .provider import MarketDataError, MarketDataProvider
from .trading_calendar import TRADING_WEEKDAYS
from .utils import ensure_dir, gregorian_to_jalali, normalize_symbol, safe_float

DEFAULT_BASE_URL = "https://cdn.tsetmc.com/api"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
MARKET_WATCH_PATH = (
    "ClosingPrice/GetMarketWatch"
    "?market=0&industrialGroup=&showTraded=false&withBestLimits=true&hEven=0&RefID=0"
)

TEDPIX_INS_CODE = "32097828799138957"
TEDPIX_EW_INS_CODE = "67130298613737946"

STOCK_BOARD_PREFIXES = ("IRO1", "IRO3", "IRO5", "IRO7")
FUND_SECTOR_NAME = "صندوق سرمایه‌گذاری قابل معامله"

CANDLE_COLUMNS = ["date", "open", "high", "low", "close", "volume", "jalali_date", "symbol"]
ADJUSTMENT_TOLERANCE = 1e-3


class TsetmcError(MarketDataError):
    """Raised on TSETMC connectivity or payload errors."""


class _RetryableError(TsetmcError):
    """Internal marker for transient TSETMC failures (429/5xx)."""


def _normalize_text(value: Any) -> str:
    text = str(value or "").strip()
    text = text.replace("ي", "ی").replace("ك", "ک")
    return " ".join(text.split())


def _sector_code(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _safe_key(value: str) -> str:
    return hashlib.md5(value.encode("utf-8")).hexdigest()[:16]


def _parse_deven(value: Any) -> dt.date | None:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value or "").strip()
    if len(text) != 8 or not text.isdigit():
        return None
    try:
        return dt.date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    except ValueError:
        return None


class TsetmcProvider(MarketDataProvider):
    name = "tsetmc"

    def __init__(self, config: Settings):
        self.config = config
        self.base_url = config.tsetmc.base_url.rstrip("/") or DEFAULT_BASE_URL
        self.timeout = config.tsetmc.timeout_seconds
        self.min_interval = config.tsetmc.min_interval_seconds
        self.max_retries = config.tsetmc.max_retries
        cache_dir = config.tsetmc.cache_dir
        self.cache_dir = ensure_dir(config.resolve_path(cache_dir))
        self._candle_dir = ensure_dir(self.cache_dir / "candles")
        self.raw_dir = ensure_dir(self.cache_dir / "raw")
        self.info_dir = ensure_dir(self.cache_dir / "instrument_info")
        self.index_dir = ensure_dir(self.cache_dir / "indices")

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": config.tsetmc.user_agent or BROWSER_USER_AGENT,
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
                "Referer": "https://www.tsetmc.com/",
            }
        )
        proxy = config.iran_proxy_url
        if proxy:
            self.session.proxies.update({"http": proxy, "https": proxy})

        self._last_request_ts = 0.0
        self._symbol_index: dict[str, str] | None = None
        self._industrial_groups: dict[str, str] | None = None

    # ------------------------------------------------------------------ plumbing
    @property
    def candle_dir(self) -> Path:
        return self._candle_dir

    def _wait_for_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

    def _get_json(self, path: str) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._wait_for_rate_limit()
            try:
                response = self.session.get(url, timeout=self.timeout)
                self._last_request_ts = time.monotonic()
                if response.status_code in {400, 403, 404}:
                    raise TsetmcError(f"HTTP {response.status_code} from {path}: {response.text[:160]}")
                if response.status_code == 429 or response.status_code >= 500:
                    raise _RetryableError(f"HTTP {response.status_code} from {path}")
                if response.status_code >= 400:
                    raise TsetmcError(f"HTTP {response.status_code} from {path}: {response.text[:160]}")
                return response.json()
            except (requests.RequestException, ValueError, _RetryableError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(8.0, 1.5 * (2 ** (attempt - 1))))
        raise TsetmcError(f"TSETMC request failed for {path}: {last_error}")

    def _cached_request(
        self,
        path: str,
        cache_path: Path,
        max_age_hours: float,
        force: bool = False,
    ) -> Any:
        if not force and cache_path.exists():
            age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
            if age_hours <= max_age_hours:
                try:
                    return json.loads(cache_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
        payload = self._get_json(path)
        ensure_dir(cache_path.parent)
        tmp_path = cache_path.with_name(cache_path.name + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(cache_path)
        return payload

    # ------------------------------------------------------------------ raw feeds
    def _market_watch_rows(self, force: bool = False) -> list[dict[str, Any]]:
        payload = self._cached_request(
            MARKET_WATCH_PATH,
            self.raw_dir / "market_watch.json",
            max_age_hours=0.25,
            force=force,
        )
        rows = payload.get("marketwatch", []) if isinstance(payload, dict) else []
        return rows if isinstance(rows, list) else []

    def _market_overview(self, force: bool = False) -> dict[str, Any]:
        payload = self._cached_request(
            "MarketData/GetMarketOverview/1",
            self.raw_dir / "market_overview.json",
            max_age_hours=0.25,
            force=force,
        )
        return payload.get("marketOverview", {}) if isinstance(payload, dict) else {}

    def _day_rows(self, deven: int, today: int, force: bool = False) -> list[dict[str, Any]]:
        payload = self._cached_request(
            f"ClosingPrice/GetInstrmentsHistoryInDay/{deven}",
            self.raw_dir / f"day_{deven}.json",
            max_age_hours=0.25 if deven >= today else 6.0,
            force=force,
        )
        rows = payload.get("closingPriceDailyHistoryWithInstDetails", []) if isinstance(payload, dict) else []
        return rows if isinstance(rows, list) else []

    def _last_session_rows(self, force: bool = False) -> tuple[int | None, list[dict[str, Any]]]:
        """Return ``(deven, rows)`` for the newest session that has traded value."""

        overview = self._market_overview(force=force)
        activity_deven = int(overview.get("marketActivityDEven") or 0)
        today = int(dt.date.today().strftime("%Y%m%d"))
        start = activity_deven or today
        try:
            start_date = dt.datetime.strptime(str(start), "%Y%m%d").date()
        except ValueError:
            start_date = dt.date.today()
        for back in range(0, 16):
            day = start_date - dt.timedelta(days=back)
            if day.weekday() not in TRADING_WEEKDAYS:
                continue
            deven = int(day.strftime("%Y%m%d"))
            rows = self._day_rows(deven, today=today, force=force)
            if rows and any((safe_float(r.get("qTotCap")) or 0.0) > 0 for r in rows):
                return deven, rows
        return None, []

    def _industrial_group_map(self, force: bool = False) -> dict[str, str]:
        if self._industrial_groups is None or force:
            payload = self._cached_request(
                "StaticData/GetStaticData",
                self.raw_dir / "static_data.json",
                max_age_hours=24.0 * 7,
                force=force,
            )
            rows = payload.get("staticData", []) if isinstance(payload, dict) else []
            groups: dict[str, str] = {}
            for row in rows:
                if str(row.get("type")) != "IndustrialGroup":
                    continue
                code = _sector_code(row.get("code"))
                if code:
                    name = _normalize_text(row.get("name"))
                    if name:
                        groups[code] = name
            self._industrial_groups = groups
        return self._industrial_groups

    def _instrument_info(self, ins_code: str) -> dict[str, Any]:
        payload = self._cached_request(
            f"Instrument/GetInstrumentInfo/{ins_code}",
            self.info_dir / f"{ins_code}.json",
            max_age_hours=24.0,
        )
        return payload.get("instrumentInfo", {}) if isinstance(payload, dict) else {}

    def _instrument_kind(self, instrument_id: Any, name: Any) -> str | None:
        iid = str(instrument_id or "").strip().upper()
        text = _normalize_text(name)
        if "صندوق" in text or iid.startswith("IRT"):
            return "fund"
        if iid[:4] in STOCK_BOARD_PREFIXES:
            return "stock"
        return None

    # ------------------------------------------------------------------ symbols
    def fetch_all_symbols(self, force: bool = False) -> pd.DataFrame:
        watch_rows = self._market_watch_rows(force=force)
        _, day_rows = self._last_session_rows(force=force)
        groups = self._industrial_group_map()

        watch_by_ins = {str(r.get("insCode")): r for r in watch_rows if r.get("insCode")}
        day_by_ins = {str(r.get("insCode")): r for r in day_rows if r.get("insCode")}

        records: list[dict[str, Any]] = []
        for ins_code, watch in watch_by_ins.items():
            kind = self._instrument_kind(watch.get("insID"), watch.get("lvc"))
            if kind is None:
                continue
            records.append(self._snapshot_record(ins_code, kind, watch, day_by_ins.get(ins_code), groups))
        for ins_code, day in day_by_ins.items():
            if ins_code in watch_by_ins:
                continue
            kind = self._instrument_kind(day.get("instrumentID"), day.get("lVal30"))
            if kind is None:
                continue
            records.append(self._snapshot_record(ins_code, kind, None, day, groups))

        if not records:
            raise TsetmcError("TSETMC returned no stock or ETF instruments")

        df = pd.DataFrame(records)
        self._enrich_missing_stock_info(df, groups)
        df = df.sort_values("trade_value_rial", ascending=False, na_position="last").reset_index(drop=True)
        self._remember_symbol_index(watch_rows, day_rows)
        return df

    def _snapshot_record(
        self,
        ins_code: str,
        kind: str,
        watch: dict[str, Any] | None,
        day: dict[str, Any] | None,
        groups: dict[str, str],
    ) -> dict[str, Any]:
        watch = watch or {}
        day = day or {}
        sector_code = _sector_code(watch.get("csv"))
        sector = groups.get(sector_code) if sector_code else None
        if not sector and kind == "fund":
            sector = FUND_SECTOR_NAME

        shares = safe_float(watch.get("ztd"))
        # Prefer the latest session table: the live market watch resets ``py`` to the current
        # session's reference price before the market opens, which is not the previous close
        # of the session we are reporting.
        close = safe_float(day.get("pClosing"))
        if close is None:
            close = safe_float(watch.get("pcl"))
        last = safe_float(day.get("pDrCotVal"))
        if last is None:
            last = safe_float(watch.get("pdv"))
        prev_close = safe_float(day.get("priceYesterday"))
        if prev_close is None:
            prev_close = safe_float(watch.get("py"))

        day_min = safe_float(day.get("priceMin"))
        if day_min is None:
            day_min = safe_float(watch.get("pmn"))
        day_max = safe_float(day.get("priceMax"))
        if day_max is None:
            day_max = safe_float(watch.get("pmx"))

        trade_value = safe_float(day.get("qTotCap"))
        if trade_value is None:
            trade_value = safe_float(watch.get("qtc"))
        trade_volume = safe_float(day.get("qTotTran5J"))
        if trade_volume is None:
            trade_volume = safe_float(watch.get("qtj"))
        trade_count = safe_float(day.get("zTotTran"))
        if trade_count is None:
            trade_count = safe_float(watch.get("ztt"))

        eps = safe_float(watch.get("eps"))
        pe = safe_float(watch.get("pe"))
        mcap = shares * close if shares and close else None
        return {
            "symbol": normalize_symbol(watch.get("lva") or day.get("lVal18AFC") or ""),
            "name": _normalize_text(watch.get("lvc") or day.get("lVal30") or ""),
            "ins_code": ins_code,
            "isin": str(watch.get("insID") or day.get("instrumentID") or ""),
            "flow": watch.get("flow"),
            "instrument_kind": kind,
            "sector_id": int(sector_code) if sector_code and sector_code.isdigit() else sector_code,
            "sector": sector,
            "shares_outstanding": shares,
            "mcap_rial": mcap,
            "eps_rial": eps,
            "pe": pe,
            "last_price_rial": last,
            "close_price_rial": close,
            "prev_close_rial": prev_close,
            "trade_value_rial": trade_value if trade_value is not None else 0.0,
            "trade_volume": trade_volume if trade_volume is not None else 0.0,
            "trade_count": trade_count if trade_count is not None else 0.0,
            "min_price_rial": safe_float(watch.get("pMin")),
            "max_price_rial": safe_float(watch.get("pMax")),
            "day_min_rial": day_min,
            "day_max_rial": day_max,
        }

    def _enrich_missing_stock_info(self, df: pd.DataFrame, groups: dict[str, str]) -> None:
        """Fill shares/sector for stocks present only in the session table (usually halted ones)."""

        if not self.config.tsetmc.enrich_missing_info:
            return
        min_value = self.config.tsetmc.enrich_min_trade_value_rial
        max_calls = self.config.tsetmc.enrich_max_instruments
        if max_calls <= 0:
            return

        mask = (
            df["instrument_kind"].eq("stock")
            & df["mcap_rial"].isna()
            & (pd.to_numeric(df["trade_value_rial"], errors="coerce").fillna(0.0) >= min_value)
        )
        candidates = df.loc[mask].sort_values("trade_value_rial", ascending=False).head(max_calls)
        for index, row in candidates.iterrows():
            try:
                info = self._instrument_info(str(row["ins_code"]))
            except TsetmcError:
                continue
            if not info:
                continue
            code = _sector_code((info.get("sector") or {}).get("cSecVal"))
            sector = _normalize_text((info.get("sector") or {}).get("lSecVal")) or (
                groups.get(code) if code else None
            )
            shares = safe_float(info.get("zTitad"))
            close = safe_float(row["close_price_rial"])
            eps_block = info.get("eps") or {}
            eps = safe_float(eps_block.get("estimatedEPS"))
            if eps is None:
                eps = safe_float(eps_block.get("epsValue"))
            thresholds = info.get("staticThreshold") or {}
            df.at[index, "sector_id"] = int(code) if code and code.isdigit() else code
            df.at[index, "sector"] = sector
            df.at[index, "shares_outstanding"] = shares
            if shares and close:
                df.at[index, "mcap_rial"] = shares * close
            if eps is not None:
                df.at[index, "eps_rial"] = eps
                if close and eps > 0:
                    df.at[index, "pe"] = close / eps
            df.at[index, "min_price_rial"] = safe_float(thresholds.get("psGelStaMin"))
            df.at[index, "max_price_rial"] = safe_float(thresholds.get("psGelStaMax"))

    # ------------------------------------------------------------------ symbol index
    def _remember_symbol_index(
        self,
        watch_rows: list[dict[str, Any]],
        day_rows: list[dict[str, Any]],
    ) -> dict[str, str]:
        day_by_ins = {str(r.get("insCode")): r for r in day_rows if r.get("insCode")}
        best: dict[str, tuple[float, int, str]] = {}

        def consider(ins_code: str, symbol: Any, kind: str | None, active: bool) -> None:
            if kind is None:
                return
            sym = normalize_symbol(symbol)
            if not sym:
                return
            value = safe_float(day_by_ins.get(ins_code, {}).get("qTotCap")) or 0.0
            score = (value, 1 if active else 0)
            current = best.get(sym)
            if current is None or score > (current[0], current[1]):
                best[sym] = (score[0], score[1], ins_code)

        watch_ins = {str(r.get("insCode") or "") for r in watch_rows}
        for row in watch_rows:
            ins_code = str(row.get("insCode") or "")
            if ins_code:
                consider(ins_code, row.get("lva"), self._instrument_kind(row.get("insID"), row.get("lvc")), True)
        for row in day_rows:
            ins_code = str(row.get("insCode") or "")
            if ins_code and ins_code not in watch_ins:
                consider(
                    ins_code,
                    row.get("lVal18AFC"),
                    self._instrument_kind(row.get("instrumentID"), row.get("lVal30")),
                    False,
                )

        index = {sym: payload[2] for sym, payload in best.items()}
        self._symbol_index = index
        path = self.cache_dir / "symbol_index.json"
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(path)
        return index

    def _get_symbol_index(self, force: bool = False) -> dict[str, str]:
        if self._symbol_index is not None and not force:
            return self._symbol_index
        path = self.cache_dir / "symbol_index.json"
        if not force and path.exists():
            age_hours = (time.time() - path.stat().st_mtime) / 3600.0
            if age_hours <= 12.0:
                try:
                    cached = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(cached, dict) and cached:
                        self._symbol_index = cached
                        return cached
                except (OSError, ValueError):
                    pass
        watch_rows = self._market_watch_rows(force=force)
        _, day_rows = self._last_session_rows(force=force)
        return self._remember_symbol_index(watch_rows, day_rows)

    def _resolve_ins_code(self, symbol: str) -> str | None:
        sym = normalize_symbol(symbol)
        if not sym:
            return None
        index = self._get_symbol_index()
        if sym in index:
            return index[sym]

        query = quote(str(symbol).strip())
        payload = self._cached_request(
            f"Instrument/GetInstrumentSearch/{query}",
            self.raw_dir / f"search_{_safe_key(sym)}.json",
            max_age_hours=24.0,
        )
        rows = payload.get("instrumentSearch", []) if isinstance(payload, dict) else []
        matches = [r for r in rows if normalize_symbol(r.get("lVal18AFC")) == sym]
        if not matches:
            return None
        flow_priority = {1: 0, 2: 1, 4: 2, 7: 3}
        matches.sort(key=lambda r: (flow_priority.get(r.get("flow"), 9), str(r.get("insCode"))))
        return str(matches[0].get("insCode"))

    # ------------------------------------------------------------------ candles
    def fetch_candles(
        self,
        symbol: str,
        adjusted: bool = True,
        force: bool = False,
        max_age_hours: float = 12.0,
    ) -> pd.DataFrame:
        ins_code = self._resolve_ins_code(symbol)
        if not ins_code:
            raise TsetmcError(f"TSETMC symbol not found: {symbol!r}")
        payload = self._cached_request(
            f"ClosingPrice/GetClosingPriceDailyList/{ins_code}/0",
            self.candle_dir / f"{ins_code}_daily.json",
            max_age_hours=max_age_hours,
            force=force,
        )
        rows = payload.get("closingPriceDaily", []) if isinstance(payload, dict) else []
        return self._candles_frame(rows, symbol=symbol, adjusted=adjusted)

    @staticmethod
    def _adjust_factors(ordered: list[dict[str, Any]], tolerance: float = ADJUSTMENT_TOLERANCE) -> list[float]:
        factors = [1.0] * len(ordered)
        running = 1.0
        for i in range(len(ordered) - 1, 0, -1):
            factors[i] = running
            prev_close = safe_float(ordered[i - 1].get("pClosing"))
            base = safe_float(ordered[i].get("priceYesterday"))
            if prev_close and base and abs(base / prev_close - 1.0) > tolerance:
                running *= base / prev_close
        factors[0] = running
        return factors

    def _candles_frame(self, rows: list[dict[str, Any]], symbol: str, adjusted: bool = True) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(columns=CANDLE_COLUMNS)

        ordered = sorted((r for r in rows if r.get("dEven")), key=lambda r: int(r["dEven"]))
        # TSETMC keeps suspension days with zero volume; price history only includes traded days.
        ordered = [
            r
            for r in ordered
            if (safe_float(r.get("qTotTran5J")) or 0.0) > 0 and (safe_float(r.get("pClosing")) or 0.0) > 0
        ]
        if not ordered:
            return pd.DataFrame(columns=CANDLE_COLUMNS)

        factors = self._adjust_factors(ordered) if adjusted else [1.0] * len(ordered)
        rial_per_toman = self.config.capital.rial_per_toman
        records: list[dict[str, Any]] = []
        for row, factor in zip(ordered, factors):
            date = _parse_deven(row.get("dEven"))
            close = (safe_float(row.get("pClosing")) or 0.0) * factor
            if date is None or close <= 0:
                continue
            open_ = safe_float(row.get("priceFirst")) or 0.0
            high = safe_float(row.get("priceMax")) or 0.0
            low = safe_float(row.get("priceMin")) or 0.0
            open_ = open_ * factor if open_ > 0 else close
            high = high * factor if high > 0 else max(open_, close)
            low = low * factor if low > 0 else min(open_, close)
            high = max(high, open_, close)
            low = min(low, open_, close)
            records.append(
                {
                    "date": date,
                    "open": open_ / rial_per_toman,
                    "high": high / rial_per_toman,
                    "low": low / rial_per_toman,
                    "close": close / rial_per_toman,
                    "volume": safe_float(row.get("qTotTran5J")) or 0.0,
                    "jalali_date": gregorian_to_jalali(date).replace("/", "-"),
                    "symbol": normalize_symbol(symbol),
                }
            )
        df = pd.DataFrame(records, columns=CANDLE_COLUMNS)
        if df.empty:
            return df
        return (
            df.dropna(subset=["date", "close"])
            .sort_values("date")
            .drop_duplicates(subset=["date"], keep="last")
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------ indices
    def _resolve_index_ins_code(self, name: str) -> str | None:
        key = str(name or "").strip()
        if not key:
            return None
        mapping = self.config.tsetmc.index_ins_codes or {}
        for map_key, code in mapping.items():
            if normalize_symbol(map_key) == normalize_symbol(key):
                return str(code)
        if key.upper() == "TEDPIX":
            return TEDPIX_INS_CODE
        if key.upper() == "TEDPIX_EW":
            return TEDPIX_EW_INS_CODE
        norm = normalize_symbol(key)
        if norm == normalize_symbol("شاخص کل"):
            return TEDPIX_INS_CODE
        if norm in {normalize_symbol("شاخص کل (هم وزن)"), normalize_symbol("شاخص کل هم وزن")}:
            return TEDPIX_EW_INS_CODE
        payload = self._cached_request(
            "Index/GetIndexB1LastAll/All/1",
            self.raw_dir / "index_list.json",
            max_age_hours=24.0,
        )
        rows = payload.get("indexB1", []) if isinstance(payload, dict) else []
        for row in rows:
            if normalize_symbol(row.get("lVal30")) == norm:
                return str(row.get("insCode"))
        return None

    @staticmethod
    def _index_frame(rows: list[dict[str, Any]], index_name: str) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        for row in rows:
            date = _parse_deven(row.get("dEven"))
            close = safe_float(row.get("xNivInuClMresIbs"))
            if date is None or close is None or close <= 0:
                continue
            # TSETMC occasionally publishes low/high with a slipped digit (e.g. one tenth of the
            # index level). Widen valid ranges to include the close and drop implausible ones.
            tolerance = 0.2 * close
            low = safe_float(row.get("xNivInuPbMresIbs"))
            high = safe_float(row.get("xNivInuPhMresIbs"))
            low = min(low, close) if low is not None and abs(close - low) <= tolerance else None
            high = max(high, close) if high is not None and abs(high - close) <= tolerance else None
            records.append(
                {
                    "date": date,
                    "close": close,
                    "low": low,
                    "high": high,
                    "index_name": index_name,
                }
            )
        df = pd.DataFrame(records, columns=["date", "close", "low", "high", "index_name"])
        if df.empty:
            return df
        return df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    def fetch_index_history(
        self,
        names: list[str] | None = None,
        adjusted: bool = True,
    ) -> pd.DataFrame:
        requested = list(names) if names else ["TEDPIX"]
        errors: list[str] = []
        for name in requested:
            ins_code = self._resolve_index_ins_code(name)
            if not ins_code:
                errors.append(f"{name}: not found")
                continue
            payload = self._cached_request(
                f"Index/GetIndexB2History/{ins_code}",
                self.index_dir / f"{ins_code}.json",
                max_age_hours=12.0,
            )
            rows = payload.get("indexB2", []) if isinstance(payload, dict) else []
            df = self._index_frame(rows, index_name=name)
            if len(df) > 200:
                return df
            errors.append(f"{name}: only {len(df)} rows")
        raise TsetmcError("TSETMC index history unavailable (" + "; ".join(errors) + ")")

    # ------------------------------------------------------------------ doctor
    def doctor(self) -> list[tuple[str, str]]:
        results: list[tuple[str, str]] = [
            ("TSETMC base URL", self.base_url),
            ("IRAN_PROXY_URL", "set" if self.config.iran_proxy_url else "not set (direct connection)"),
        ]
        try:
            payload = self._cached_request(
                "MarketData/GetMarketOverview/1",
                self.raw_dir / "market_overview.json",
                max_age_hours=0.25,
                force=True,
            )
            overview = payload.get("marketOverview", {}) if isinstance(payload, dict) else {}
            results.append(
                (
                    "TSETMC market overview",
                    f"ok (session={overview.get('marketActivityDEven')}, state={overview.get('marketState')})",
                )
            )
        except TsetmcError as exc:
            results.append(("TSETMC market overview", f"FAILED ({exc})"))

        try:
            payload = self._get_json(f"Instrument/GetInstrumentSearch/{quote('فولاد')}")
            count = len(payload.get("instrumentSearch", [])) if isinstance(payload, dict) else 0
            results.append(("TSETMC symbol search", f"ok ({count} matches for فولاد)"))
        except TsetmcError as exc:
            results.append(("TSETMC symbol search", f"FAILED ({exc})"))
        return results
