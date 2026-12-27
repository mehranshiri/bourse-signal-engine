from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import Settings
from .utils import ensure_dir, jalali_to_gregorian, normalize_symbol, parse_jalali_datetime, safe_float


class BrsApiError(RuntimeError):
    pass


class BrsApiClient:
    """Thin client for BrsApi (TSETMC data) with local caching and polite rate limiting."""

    def __init__(self, config: Settings):
        self.config = config
        self.base_url = config.brsapi.base_url.rstrip("/")
        self.timeout = config.brsapi.timeout_seconds
        self.min_interval = config.brsapi.min_interval_seconds
        self.max_retries = config.brsapi.max_retries
        self.cache_dir = ensure_dir(config.resolve_path(config.brsapi.cache_dir))
        self.candle_dir = ensure_dir(self.cache_dir / "candles")
        self.key = config.brsapi_key
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "trade-system/0.1 (personal research)"})
        self._last_request_ts = 0.0

    def require_key(self) -> str:
        if not self.key:
            raise BrsApiError(
                "BRSAPI_KEY is missing. Register at https://brsapi.ir/tsetmc-exchange-free-bourse-api-key-request/ "
                "and put BRSAPI_KEY=... in the local .env file."
            )
        return self.key

    def _wait_for_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

    def _request(self, endpoint: str, params: dict[str, Any]) -> Any:
        key = self.require_key()
        request_params = {"key": key, **params}
        url = f"{self.base_url}/{endpoint}"
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._wait_for_rate_limit()
            try:
                response = self.session.get(url, params=request_params, timeout=self.timeout)
                self._last_request_ts = time.monotonic()
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise BrsApiError(f"HTTP {response.status_code} from {endpoint}: {response.text[:200]}")
                if response.status_code >= 400:
                    try:
                        detail = response.json()
                    except ValueError:
                        detail = response.text[:200]
                    raise BrsApiError(f"HTTP {response.status_code} from {endpoint}: {detail}")
                payload = response.json()
                if isinstance(payload, dict) and payload.get("successful") is False:
                    raise BrsApiError(f"BrsApi error from {endpoint}: {payload.get('message_error') or payload}")
                return payload
            except (requests.RequestException, ValueError, BrsApiError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(8.0, 1.5 * (2 ** (attempt - 1))))
        raise BrsApiError(f"BrsApi request failed for {endpoint}: {last_error}")

    # ------------------------------------------------------------------ symbols
    def fetch_all_symbols(self, force: bool = False) -> pd.DataFrame:
        cache_path = self.cache_dir / "all_symbols.json"
        fresh = cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 15 * 60
        if force or not fresh:
            payload = self._request("AllSymbols.php", {"type": 1})
            cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        else:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("data", [])
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        rename = {
            "l18": "symbol",
            "l30": "name",
            "cs": "sector",
            "cs_id": "sector_id",
            "mv": "mcap_rial",
            "pl": "last_price_rial",
            "pc": "close_price_rial",
            "py": "prev_close_rial",
            "tval": "trade_value_rial",
            "tvol": "trade_volume",
            "tno": "trade_count",
            "eps": "eps_rial",
            "pe": "pe",
            "g_pe": "group_pe",
            "ps": "ps",
            "ff": "free_float_pct",
            "tmin": "min_price_rial",
            "tmax": "max_price_rial",
            "pmin": "day_min_rial",
            "pmax": "day_max_rial",
            "state": "state",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        df["symbol"] = df["symbol"].map(normalize_symbol)
        for col in [
            "mcap_rial",
            "last_price_rial",
            "close_price_rial",
            "prev_close_rial",
            "trade_value_rial",
            "trade_volume",
            "eps_rial",
            "pe",
            "group_pe",
            "ps",
            "free_float_pct",
            "min_price_rial",
            "max_price_rial",
            "day_min_rial",
            "day_max_rial",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def fetch_symbol_detail(self, symbol: str) -> dict[str, Any]:
        payload = self._request("Symbol.php", {"l18": symbol})
        return payload if isinstance(payload, dict) else {}

    def fetch_index_snapshot(self) -> dict[str, Any]:
        payload = self._request("Index.php", {"type": 1})
        if isinstance(payload, list):
            return payload[0] if payload else {}
        return payload if isinstance(payload, dict) else {}

    # ----------------------------------------------------------------- candles
    def _candle_cache_path(self, symbol: str, adjusted: bool) -> Path:
        kind = "adj" if adjusted else "raw"
        safe = normalize_symbol(symbol).replace("/", "_")
        return self.candle_dir / f"{safe}_{kind}.json"

    def fetch_candles(self, symbol: str, adjusted: bool = True, force: bool = False, max_age_hours: float = 12.0) -> pd.DataFrame:
        cache_path = self._candle_cache_path(symbol, adjusted)
        fresh = cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < max_age_hours * 3600
        if force or not fresh:
            payload = self._request(
                "Candlestick.php",
                {"type": 3 if adjusted else 2, "l18": symbol},
            )
            cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        else:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))

        if isinstance(payload, dict):
            rows_key = "candle_daily_adjusted" if adjusted else "candle_daily"
            rows = payload.get(rows_key) or payload.get("candle_daily") or []
        else:
            rows = []
        if not rows:
            return pd.DataFrame(columns=["date", "jalali_date", "open", "high", "low", "close", "volume", "symbol"])
        df = pd.DataFrame(rows)
        df["jalali_date"] = df["date"].astype(str)
        df["date"] = df["jalali_date"].map(parse_jalali_datetime)
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        # Candlestick prices are in Rials; convert prices to Toman for consistency.
        rial_per_toman = self.config.capital.rial_per_toman
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = df[col] / rial_per_toman
        df["symbol"] = normalize_symbol(symbol)
        df = df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
        return df.reset_index(drop=True)

    def fetch_history_price(self, symbol: str) -> pd.DataFrame:
        """Daily transaction history (price/volume/value) from History.php."""
        payload = self._request("History.php", {"type": 0, "l18": symbol})
        rows = payload if isinstance(payload, list) else payload.get("data", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        if "date" in df.columns:
            df["jalali_date"] = df["date"].astype(str)
            df["date"] = df["jalali_date"].map(parse_jalali_datetime)
        for col in ["tno", "tvol", "tval", "pmin", "pmax", "py", "pf", "pl", "plc", "plp", "pc", "pcc", "pcp"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.sort_values("date").reset_index(drop=True)

    # ------------------------------------------------------------------- indices
    def fetch_index_history(self, names: list[str] | None = None, adjusted: bool = True) -> pd.DataFrame:
        """Best-effort historical index series via BrsApi candlestick endpoint."""
        candidates = names or ["شاخص کل", "شاخص کل (هم‌وزن)", "شاخص کل هم وزن", "TEDPIX"]
        for name in candidates:
            try:
                df = self.fetch_candles(name, adjusted=adjusted, force=False)
                if not df.empty and len(df) > 200:
                    df["index_name"] = name
                    return df
            except BrsApiError:
                continue
        raise BrsApiError(
            "Historical index data is not available from BrsApi Candlestick for the tried names. "
            "Use an in-Iran proxy with iran-bourse-mcp index_history, or provide index CSV data."
        )

    # ----------------------------------------------------------------- utilities
    @staticmethod
    def to_gregorian_or_none(value: Any) -> dt.date | None:
        try:
            return jalali_to_gregorian(str(value))
        except Exception:
            return None
