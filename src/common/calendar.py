from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")
MARKET_CLOSE_HOUR_ET = 16


@dataclass(frozen=True)
class T0Resolution:
    event_dt_used_et: pd.Timestamp
    t0_trading_date: pd.Timestamp


def to_et(ts: pd.Timestamp | datetime | str) -> pd.Timestamp:
    value = pd.Timestamp(ts)
    if value.tzinfo is None:
        value = value.tz_localize(UTC)
    return value.tz_convert(ET)


def get_nyse_schedule(start_date: str | pd.Timestamp, end_date: str | pd.Timestamp) -> pd.DataFrame:
    nyse = mcal.get_calendar("NYSE")
    return nyse.schedule(start_date=start_date, end_date=end_date)


def get_trading_days(start_date: str | pd.Timestamp, end_date: str | pd.Timestamp) -> pd.DatetimeIndex:
    schedule = get_nyse_schedule(start_date=start_date, end_date=end_date)
    return pd.DatetimeIndex(schedule.index.tz_localize(None))


def is_trading_day(day: pd.Timestamp, trading_days: pd.DatetimeIndex) -> bool:
    return pd.Timestamp(day).normalize() in trading_days


def next_trading_day(day: pd.Timestamp, trading_days: pd.DatetimeIndex) -> pd.Timestamp:
    day = pd.Timestamp(day).normalize()
    future_days = trading_days[trading_days >= day]
    if len(future_days) == 0:
        raise ValueError(f"No trading day found after {day}")
    if future_days[0] == day:
        if len(future_days) < 2:
            raise ValueError(f"No next trading day found after {day}")
        return pd.Timestamp(future_days[1]).normalize()
    return pd.Timestamp(future_days[0]).normalize()


def resolve_t0_trading_date(event_dt_used: pd.Timestamp | datetime | str, trading_days: pd.DatetimeIndex) -> T0Resolution:
    event_et = to_et(event_dt_used)
    event_date = event_et.normalize().tz_localize(None)

    if not is_trading_day(event_date, trading_days):
        t0 = next_trading_day(event_date, trading_days)
        return T0Resolution(event_dt_used_et=event_et, t0_trading_date=t0)

    if event_et.hour >= MARKET_CLOSE_HOUR_ET:
        t0 = next_trading_day(event_date, trading_days)
    else:
        t0 = event_date

    return T0Resolution(event_dt_used_et=event_et, t0_trading_date=t0)
