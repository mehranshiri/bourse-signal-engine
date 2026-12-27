from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import Settings


def _rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True)


def compute_raw_factors(panels: dict[str, pd.DataFrame], config: Settings) -> dict[str, pd.DataFrame]:
    close = panels["close"].astype(float)
    turnover = panels.get("turnover", close * 0.0).astype(float)
    lookbacks = config.model.momentum_lookbacks
    short_ma = config.model.trend_short_ma
    long_ma = config.model.trend_long_ma
    vol_lb = config.model.vol_lookback
    liq_lb = config.model.liquidity_lookback

    daily_returns = close.pct_change(fill_method=None)
    vol = daily_returns.rolling(vol_lb, min_periods=max(20, vol_lb // 2)).std() * np.sqrt(252)

    momentum_ranks = []
    for lb in lookbacks:
        ret = close.pct_change(int(lb), fill_method=None)
        momentum_ranks.append(_rank_pct(ret))
    momentum_raw = sum(momentum_ranks) / max(1, len(momentum_ranks))

    trend_short = close / close.rolling(short_ma, min_periods=short_ma // 2).mean() - 1.0
    trend_long = close / close.rolling(long_ma, min_periods=long_ma // 2).mean() - 1.0
    trend_raw = (_rank_pct(trend_short) + _rank_pct(trend_long)) / 2.0

    ret_medium = close.pct_change(int(lookbacks[1]) if len(lookbacks) > 1 else 126, fill_method=None)
    vol_mom_raw = _rank_pct(ret_medium / vol.replace(0, np.nan))

    liquidity_raw = _rank_pct(turnover.rolling(liq_lb, min_periods=max(5, liq_lb // 2)).median())
    low_vol_raw = _rank_pct(-vol)

    return {
        "momentum": momentum_raw,
        "trend": trend_raw,
        "vol_mom": vol_mom_raw,
        "liquidity": liquidity_raw,
        "low_vol": low_vol_raw,
        "vol": vol,
    }


def composite_scores(factors: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    components = []
    total_weight = 0.0
    for name, weight in weights.items():
        weight = float(weight)
        if weight <= 0 or name not in factors:
            continue
        components.append(factors[name].astype(float) * weight)
        total_weight += weight
    if not components or total_weight <= 0:
        return pd.DataFrame()
    score = sum(components) / total_weight
    return score


def factor_snapshot(
    factors: dict[str, pd.DataFrame],
    weights: dict[str, float],
    date: pd.Timestamp | None = None,
) -> pd.Series:
    scores = composite_scores(factors, weights)
    if scores.empty:
        return pd.Series(dtype=float)
    if date is not None:
        eligible_dates = scores.index[scores.index <= pd.Timestamp(date)]
        if len(eligible_dates) == 0:
            return pd.Series(dtype=float)
        row = scores.loc[eligible_dates[-1]]
    else:
        row = scores.iloc[-1]
    return row.dropna().sort_values(ascending=False)
