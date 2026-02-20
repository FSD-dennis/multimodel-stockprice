from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.io import write_csv
from src.config import PipelineConfig
from src.price_features import compute_price_features_for_event, compute_targets_for_event
from src.text_signal import extract_text_features

TEXT_TYPES = ["prepared", "qa", "8k", "mda", "risk"]


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def _build_text_feature_rows(
    events_df: pd.DataFrame,
    text_index_df: pd.DataFrame,
    config: PipelineConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    grouped = text_index_df.groupby("event_id") if not text_index_df.empty else None

    for event in events_df.itertuples(index=False):
        event_id = event.event_id
        event_paths = pd.DataFrame()
        if grouped is not None and event_id in grouped.groups:
            event_paths = grouped.get_group(event_id)

        by_type: dict[str, list[str]] = {text_type: [] for text_type in TEXT_TYPES}
        for item in event_paths.itertuples(index=False):
            if item.text_type in by_type:
                by_type[item.text_type].append(str(item.path))

        for text_type in config.text.join_text_types_for_scoring:
            by_type.setdefault(text_type, [])

        combined_text_chunks: list[str] = []
        for text_type in config.text.join_text_types_for_scoring:
            for rel_path in by_type.get(text_type, []):
                combined_text_chunks.append(_read_text(config.root_dir / rel_path))

        combined_text = "\n\n".join(chunk for chunk in combined_text_chunks if chunk)
        text_features = extract_text_features(combined_text)
        if int(text_features.get("text_token_count", 0)) < config.text.min_token_count_for_scoring:
            text_features.update(
                {
                    "sentiment_score": 0.0,
                    "uncertainty_score": 0.0,
                    "confidence_score": 0.0,
                    "forward_guidance_score": 0.0,
                    "positive_rate": 0.0,
                    "negative_rate": 0.0,
                }
            )

        row = {
            "event_id": event_id,
            "ticker": event.ticker,
            **text_features,
        }
        for text_type in TEXT_TYPES:
            row[f"has_text_{text_type}"] = int(len(by_type.get(text_type, [])) > 0)

        rows.append(row)

    return pd.DataFrame(rows)


def _build_price_and_target_rows(
    events_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    config: PipelineConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for event in events_df.itertuples(index=False):
        ticker_prices = prices_df[prices_df["ticker"] == event.ticker].copy()
        price_features = compute_price_features_for_event(ticker_prices, pd.Timestamp(event.t0_trading_date))
        targets = compute_targets_for_event(
            ticker_prices=ticker_prices,
            t0_date=pd.Timestamp(event.t0_trading_date),
            horizons=config.label_horizons_days,
        )

        merged = {
            "event_id": event.event_id,
            "ticker": event.ticker,
            "t0_trading_date": str(pd.Timestamp(event.t0_trading_date).date()),
            **price_features,
            **targets,
        }
        rows.append(merged)

    return pd.DataFrame(rows)


def run_leakage_checks(features_df: pd.DataFrame, horizons: list[int]) -> dict[str, Any]:
    checks: dict[str, Any] = {"rows_checked": int(len(features_df)), "feature_check_pass": True, "label_check_pass": True}

    if "feature_window_end" in features_df.columns:
        mask = pd.to_datetime(features_df["feature_window_end"], errors="coerce") < pd.to_datetime(
            features_df["t0_trading_date"], errors="coerce"
        )
        checks["feature_check_pass"] = bool(mask.fillna(False).all())

    for horizon in horizons:
        label_col = f"label_date_{horizon}d"
        if label_col not in features_df.columns:
            continue
        label_ok = pd.to_datetime(features_df[label_col], errors="coerce") > pd.to_datetime(
            features_df["t0_trading_date"], errors="coerce"
        )
        if not bool(label_ok.fillna(False).all()):
            checks["label_check_pass"] = False

    checks["leakage_check_pass"] = checks["feature_check_pass"] and checks["label_check_pass"]
    return checks


def build_features_dataset(
    config: PipelineConfig,
    events_df: pd.DataFrame | None = None,
    text_index_df: pd.DataFrame | None = None,
    prices_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if events_df is None:
        events_df = pd.read_csv(config.paths.events_csv)
    if text_index_df is None:
        text_index_df = pd.read_csv(config.paths.text_index_csv) if config.paths.text_index_csv.exists() else pd.DataFrame()
    if prices_df is None:
        prices_df = pd.read_csv(config.paths.prices_csv)

    text_features_df = _build_text_feature_rows(events_df, text_index_df, config=config)
    market_df = _build_price_and_target_rows(events_df=events_df, prices_df=prices_df, config=config)

    base_keys = events_df[
        [
            "event_id",
            "ticker",
            "sec_8k_filed_dt",
            "event_dt_used",
            "event_dt_source",
            "t0_trading_date",
            "quarter",
            "fiscal_year",
        ]
    ].copy()

    features_df = base_keys.merge(text_features_df, on=["event_id", "ticker"], how="left").merge(
        market_df, on=["event_id", "ticker", "t0_trading_date"], how="left"
    )

    leakage = run_leakage_checks(features_df, horizons=config.label_horizons_days)
    return features_df, leakage


def run(
    config: PipelineConfig,
    events_df: pd.DataFrame | None = None,
    text_index_df: pd.DataFrame | None = None,
    prices_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    features_df, leakage = build_features_dataset(
        config=config,
        events_df=events_df,
        text_index_df=text_index_df,
        prices_df=prices_df,
    )
    write_csv(features_df, config.paths.features_csv)
    return features_df, leakage


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config("config/pipeline.yaml")
    dataset, leakage_result = run(cfg)
    print(f"Saved features: {len(dataset)} -> {cfg.paths.features_csv}")
    print(leakage_result)
