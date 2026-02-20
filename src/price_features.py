from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _log_return(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return np.nan
    return float(np.log(a / b))


def _safe_mean(values: pd.Series) -> float:
    clean = values.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return np.nan
    return float(clean.mean())


def _safe_std(values: pd.Series) -> float:
    clean = values.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 2:
        return np.nan
    return float(clean.std(ddof=1))


def _window(df: pd.DataFrame, end_idx: int, width: int) -> pd.DataFrame:
    start_idx = end_idx - width + 1
    if start_idx < 0:
        return pd.DataFrame(columns=df.columns)
    return df.iloc[start_idx : end_idx + 1]


def compute_price_features_for_event(ticker_prices: pd.DataFrame, t0_date: pd.Timestamp) -> dict[str, Any]:
    df = ticker_prices.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)

    t0_date = pd.Timestamp(t0_date).normalize()
    t0_idx_match = df.index[df["date"] == t0_date]
    if len(t0_idx_match) == 0:
        return {}

    t0_idx = int(t0_idx_match[0])
    if t0_idx < 21:
        return {}

    pre_end = t0_idx - 1

    close_series = df["close"]
    open_series = df["open"]
    volume_series = df["volume"]

    pre_mom_1d = _log_return(close_series.iloc[pre_end], close_series.iloc[pre_end - 1])
    pre_mom_5d = _log_return(close_series.iloc[pre_end], close_series.iloc[pre_end - 5])
    pre_mom_20d = _log_return(close_series.iloc[pre_end], close_series.iloc[pre_end - 20])

    returns = np.log(close_series / close_series.shift(1))
    rv_20_window = _window(returns.to_frame("r"), pre_end, 20)["r"]
    rv_5_window = _window(returns.to_frame("r"), pre_end, 5)["r"]
    pre_rv_20 = _safe_std(rv_20_window)
    pre_rv_5 = _safe_std(rv_5_window)
    pre_vol_compression_5v20 = np.nan
    if pd.notna(pre_rv_5) and pd.notna(pre_rv_20) and pre_rv_20 != 0:
        pre_vol_compression_5v20 = float(pre_rv_5 / pre_rv_20)

    volume_5 = volume_series.iloc[pre_end - 4 : pre_end + 1]
    volume_20 = volume_series.iloc[pre_end - 19 : pre_end + 1]
    volume_5_mean = _safe_mean(volume_5)
    volume_20_mean = _safe_mean(volume_20)
    pre_volume_spike = np.nan
    if pd.notna(volume_5_mean) and pd.notna(volume_20_mean) and volume_20_mean != 0:
        pre_volume_spike = float(volume_5_mean / volume_20_mean)

    liquidity_window = df.iloc[pre_end - 19 : pre_end + 1].copy()
    liq_ratio = (liquidity_window["close"] - liquidity_window["open"]).abs() / liquidity_window["close"].replace(0, np.nan)
    pre_liquidity_gap_proxy = _safe_mean(liq_ratio)

    event_gap = np.nan
    prev_close = close_series.iloc[t0_idx - 1]
    if prev_close and prev_close != 0:
        event_gap = float(abs(open_series.iloc[t0_idx] - prev_close) / prev_close)

    return {
        "pre_mom_1d": pre_mom_1d,
        "pre_mom_5d": pre_mom_5d,
        "pre_mom_20d": pre_mom_20d,
        "pre_rv_20": pre_rv_20,
        "pre_rv_5": pre_rv_5,
        "pre_vol_compression_5v20": pre_vol_compression_5v20,
        "pre_volume_spike": pre_volume_spike,
        "pre_liquidity_gap_proxy": pre_liquidity_gap_proxy,
        "event_gap": event_gap,
        "feature_window_start": str(df.iloc[pre_end - 19]["date"].date()),
        "feature_window_end": str(df.iloc[pre_end]["date"].date()),
    }


def compute_targets_for_event(
    ticker_prices: pd.DataFrame,
    t0_date: pd.Timestamp,
    horizons: list[int],
) -> dict[str, Any]:
    df = ticker_prices.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)

    t0_date = pd.Timestamp(t0_date).normalize()
    idx_match = df.index[df["date"] == t0_date]
    if len(idx_match) == 0:
        return {}

    t0_idx = int(idx_match[0])
    t0_close = df.iloc[t0_idx]["close"]
    if t0_close <= 0:
        return {}

    out: dict[str, Any] = {}
    for horizon in horizons:
        target_idx = t0_idx + horizon
        if target_idx >= len(df):
            out[f"target_ret_{horizon}d"] = np.nan
            out[f"target_dir_{horizon}d"] = np.nan
            out[f"label_date_{horizon}d"] = None
            continue

        fut_close = df.iloc[target_idx]["close"]
        ret = _log_return(fut_close, t0_close)
        out[f"target_ret_{horizon}d"] = ret
        out[f"target_dir_{horizon}d"] = int(ret > 0) if pd.notna(ret) else np.nan
        out[f"label_date_{horizon}d"] = str(df.iloc[target_idx]["date"].date())

    return out
