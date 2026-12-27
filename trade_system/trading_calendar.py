"""Trading session calendar helpers shared by live signals and the simulator."""

from __future__ import annotations

import datetime as dt

import pandas as pd

TRADING_WEEKDAYS = {5, 6, 0, 1, 2}  # Saturday..Wednesday (Python weekday: Mon=0)


def previous_trading_day(day: dt.date, n: int = 1) -> dt.date:
    current = day
    remaining = n
    while remaining > 0:
        current -= dt.timedelta(days=1)
        if current.weekday() in TRADING_WEEKDAYS:
            remaining -= 1
    return current


def next_trading_day(day: dt.date, n: int = 1) -> dt.date:
    current = day
    remaining = n
    while remaining > 0:
        current += dt.timedelta(days=1)
        if current.weekday() in TRADING_WEEKDAYS:
            remaining -= 1
    return current


def sessions_between(
    index: pd.DatetimeIndex,
    start: dt.date | pd.Timestamp,
    end: dt.date | pd.Timestamp,
) -> int:
    """Number of sessions in `index` strictly after start and up to and including end."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    return int(((index > start_ts) & (index <= end_ts)).sum())


def decision_sessions_between(
    index: pd.DatetimeIndex,
    start: dt.date | pd.Timestamp,
    end: dt.date | pd.Timestamp,
    decision_weekday: int,
) -> int:
    """Decision-weekday sessions strictly after start and up to and including end."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    window = index[(index > start_ts) & (index <= end_ts)]
    return int((window.day_of_week == decision_weekday).sum())
