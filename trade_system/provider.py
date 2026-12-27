"""Market data provider abstraction.

The rest of the trading system only needs three operations from a data source:

* ``fetch_all_symbols``: one row per tradeable stock/ETF for the latest session.
* ``fetch_candles``: adjusted/unadjusted daily OHLCV history per symbol.
* ``fetch_index_history``: daily history for a benchmark index.

Both the BrsApi client and the direct TSETMC collector implement this contract, so the
pipeline can switch between them with ``data.provider`` in ``config/settings.json``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
import requests

from .brsapi import BrsApiClient, BrsApiError
from .config import Settings


class MarketDataError(RuntimeError):
    """Raised when a provider cannot serve a request."""


class MarketDataProvider(ABC):
    """Contract consumed by ``data_store`` and ``cli``."""

    name: str = "provider"

    @property
    @abstractmethod
    def candle_dir(self) -> Path:
        """Directory where per-symbol candle caches are stored."""

    @abstractmethod
    def fetch_all_symbols(self, force: bool = False) -> pd.DataFrame: ...

    @abstractmethod
    def fetch_candles(
        self,
        symbol: str,
        adjusted: bool = True,
        force: bool = False,
        max_age_hours: float = 12.0,
    ) -> pd.DataFrame: ...

    @abstractmethod
    def fetch_index_history(
        self,
        names: list[str] | None = None,
        adjusted: bool = True,
    ) -> pd.DataFrame: ...

    def doctor(self) -> list[tuple[str, str]]:
        """Return ``(label, status)`` connectivity checks for the ``doctor`` command."""
        return []


class BrsApiProvider(MarketDataProvider):
    """Adapter that exposes :class:`~trade_system.brsapi.BrsApiClient` behind the provider API."""

    name = "brsapi"

    def __init__(self, config: Settings):
        self.config = config
        self._client = BrsApiClient(config)

    @property
    def candle_dir(self) -> Path:
        return self._client.candle_dir

    def fetch_all_symbols(self, force: bool = False) -> pd.DataFrame:
        try:
            return self._client.fetch_all_symbols(force=force)
        except BrsApiError as exc:
            raise MarketDataError(str(exc)) from exc

    def fetch_candles(
        self,
        symbol: str,
        adjusted: bool = True,
        force: bool = False,
        max_age_hours: float = 12.0,
    ) -> pd.DataFrame:
        try:
            return self._client.fetch_candles(
                symbol,
                adjusted=adjusted,
                force=force,
                max_age_hours=max_age_hours,
            )
        except BrsApiError as exc:
            raise MarketDataError(str(exc)) from exc

    def fetch_index_history(
        self,
        names: list[str] | None = None,
        adjusted: bool = True,
    ) -> pd.DataFrame:
        try:
            return self._client.fetch_index_history(names=names, adjusted=adjusted)
        except BrsApiError as exc:
            raise MarketDataError(str(exc)) from exc

    def doctor(self) -> list[tuple[str, str]]:
        results: list[tuple[str, str]] = [
            ("BRSAPI_KEY", "set" if self.config.brsapi_key else "MISSING (put it in .env)"),
        ]
        try:
            response = requests.get(f"{self._client.base_url}/Index.php", params={"type": 1}, timeout=15)
            results.append(("BrsApi reachability", f"HTTP {response.status_code}"))
        except requests.RequestException as exc:
            results.append(("BrsApi reachability", f"FAILED ({exc})"))
        return results


def create_provider(config: Settings) -> MarketDataProvider:
    """Instantiate the provider selected by ``data.provider`` in the config."""

    name = config.data.provider.strip().lower()
    if name in {"brsapi", "brsapi.ir"}:
        return BrsApiProvider(config)
    if name in {"tsetmc", "tsetmc.com", "cdn.tsetmc"}:
        from .tsetmc import TsetmcProvider

        return TsetmcProvider(config)
    raise MarketDataError(f"Unknown data.provider {name!r}; expected 'brsapi' or 'tsetmc'")
