from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import Settings
from .provider import MarketDataError, MarketDataProvider
from .utils import ensure_dir, normalize_symbol


def candle_csv_path(client: MarketDataProvider, symbol: str, adjusted: bool = True) -> Path:
    kind = "adj" if adjusted else "raw"
    safe = normalize_symbol(symbol).replace("/", "_")
    return ensure_dir(client.candle_dir) / f"{safe}_{kind}.csv"


def get_candles(
    client: MarketDataProvider,
    symbol: str,
    adjusted: bool = True,
    force: bool = False,
    max_age_hours: float = 12.0,
) -> pd.DataFrame:
    csv_path = candle_csv_path(client, symbol, adjusted=adjusted)
    if csv_path.exists() and not force:
        age_hours = (time.time() - csv_path.stat().st_mtime) / 3600.0
        if age_hours <= max_age_hours:
            df = pd.read_csv(csv_path)
            if "date" in df.columns and not df.empty:
                df["date"] = pd.to_datetime(df["date"]).dt.date
                return df
    df = client.fetch_candles(symbol, adjusted=adjusted, force=force, max_age_hours=max_age_hours)
    if not df.empty:
        df.to_csv(csv_path, index=False)
    return df


def download_candles(
    client: MarketDataProvider,
    symbols: Iterable[str],
    adjusted: bool = True,
    force: bool = False,
    progress: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    data: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}
    symbols_list = list(dict.fromkeys(normalize_symbol(s) for s in symbols if normalize_symbol(s)))
    for i, symbol in enumerate(symbols_list, start=1):
        try:
            df = get_candles(client, symbol, adjusted=adjusted, force=force)
            if df.empty:
                errors[symbol] = "empty"
            else:
                data[symbol] = df
        except Exception as exc:  # noqa: BLE001
            errors[symbol] = str(exc)
        if progress and (i % 20 == 0 or i == len(symbols_list)):
            print(f"  candles {i}/{len(symbols_list)} downloaded, errors={len(errors)}", flush=True)
    return data, errors


def _panel_from_candles(data: dict[str, pd.DataFrame], field: str) -> pd.DataFrame:
    series: dict[str, pd.Series] = {}
    for symbol, df in data.items():
        if df.empty or field not in df.columns:
            continue
        s = pd.Series(pd.to_numeric(df[field], errors="coerce").values, index=pd.to_datetime(df["date"]), name=symbol)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        series[symbol] = s
    if not series:
        return pd.DataFrame()
    panel = pd.DataFrame(series).sort_index()
    panel.index.name = "date"
    return panel


def build_market_panels(
    config: Settings,
    candles: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    close = _panel_from_candles(candles, "close")
    open_ = _panel_from_candles(candles, "open").reindex(close.index)
    high = _panel_from_candles(candles, "high").reindex(close.index)
    low = _panel_from_candles(candles, "low").reindex(close.index)
    volume = _panel_from_candles(candles, "volume").reindex(close.index)
    turnover = close.mul(volume, fill_value=0.0)  # approximate daily traded value in Toman
    return {
        "close": close,
        "open": open_,
        "high": high,
        "low": low,
        "volume": volume,
        "turnover": turnover,
    }


def save_panels(config: Settings, panels: dict[str, pd.DataFrame]) -> Path:
    out_dir = ensure_dir(config.resolve_path("data/panels"))
    for name, df in panels.items():
        if not df.empty:
            df.to_csv(out_dir / f"{name}.csv", index_label="date")
    return out_dir


def load_panels(config: Settings) -> dict[str, pd.DataFrame]:
    in_dir = config.resolve_path("data/panels")
    panels: dict[str, pd.DataFrame] = {}
    for name in ["close", "open", "high", "low", "volume", "turnover"]:
        path = in_dir / f"{name}.csv"
        if path.exists():
            df = pd.read_csv(path, index_col="date", parse_dates=["date"])
            panels[name] = df
    return panels


def build_benchmarks(
    config: Settings,
    client: MarketDataProvider,
    close_panel: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return benchmark series normalized to 1, plus source metadata.

    When primary index history is unavailable the primary column stays empty and the
    equal-weight proxy is written only to the secondary column; the proxy never stands in
    for the primary benchmark.
    """
    info: dict[str, str] = {}
    idx = close_panel.index
    primary_name = config.backtest.benchmark_symbol
    secondary_name = config.backtest.equal_weight_benchmark_symbol
    empty = pd.Series(np.nan, index=idx, dtype=float)
    equal_weight = empty
    if not close_panel.empty:
        daily_returns = close_panel.pct_change(fill_method=None)
        ew_ret = daily_returns.mean(axis=1, skipna=True).fillna(0.0)
        ew = (1.0 + ew_ret).cumprod()
        equal_weight = ew / ew.iloc[0]

    primary = empty
    try:
        idx_df = client.fetch_index_history()
        if not idx_df.empty:
            idx_df["date"] = pd.to_datetime(idx_df["date"])
            s = pd.Series(idx_df["close"].values, index=idx_df["date"]).sort_index()
            s = s[~s.index.duplicated(keep="last")].reindex(idx).ffill()
            if s.notna().any():
                primary = s / s.dropna().iloc[0]
            provider_label = {"brsapi": "BrsApi", "tsetmc": "TSETMC"}.get(client.name, client.name)
            info["primary_source"] = f"{provider_label} index: {idx_df['index_name'].iloc[0]}"
    except MarketDataError as exc:
        info["primary_source_error"] = str(exc)

    if primary.dropna().empty:
        primary = empty
        info["primary_fallback"] = (
            f"{primary_name} history unavailable; {primary_name} left empty and "
            f"{secondary_name} carries the equal-weight proxy"
        )
    bench = pd.DataFrame({primary_name: primary, secondary_name: equal_weight})
    info["primary_column"] = primary_name
    info["secondary_column"] = secondary_name
    return bench, info


def get_current_snapshot(client: MarketDataProvider, force: bool = False) -> pd.DataFrame:
    return client.fetch_all_symbols(force=force)
