from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from src.common.io import write_csv
from src.config import PipelineConfig


def download_prices(config: PipelineConfig, events_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if events_df is None:
        events_df = pd.read_csv(config.paths.events_csv)

    if events_df.empty:
        return pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"])

    min_event = pd.to_datetime(events_df["t0_trading_date"]).min()
    max_event = pd.to_datetime(events_df["t0_trading_date"]).max()

    start_dt = (min_event - pd.Timedelta(days=config.lookback_days)).date()
    end_dt = (max_event + pd.Timedelta(days=max(config.label_horizons_days) + 30)).date()

    all_rows: list[pd.DataFrame] = []

    for ticker in config.tickers:
        hist = yf.Ticker(ticker).history(
            start=start_dt.isoformat(),
            end=(end_dt + timedelta(days=1)).isoformat(),
            auto_adjust=False,
            interval="1d",
        )
        if hist.empty:
            continue

        hist = hist.reset_index().rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        for col in ["open", "high", "low", "close", "adj_close", "volume"]:
            hist[col] = pd.to_numeric(hist[col], errors="coerce")
        hist = hist.dropna(subset=["date", "open", "high", "low", "close", "adj_close", "volume"])
        hist["date"] = pd.to_datetime(hist["date"]).dt.date.astype(str)
        hist["ticker"] = ticker

        all_rows.append(hist[["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]])

    if not all_rows:
        return pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"])

    prices_df = pd.concat(all_rows, ignore_index=True)
    prices_df = prices_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    return prices_df


def run(config: PipelineConfig, events_df: pd.DataFrame | None = None) -> pd.DataFrame:
    prices_df = download_prices(config=config, events_df=events_df)
    write_csv(prices_df, config.paths.prices_csv)
    return prices_df


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config("config/pipeline.yaml")
    result = run(cfg)
    print(f"Saved prices: {len(result)} -> {cfg.paths.prices_csv}")
