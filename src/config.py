from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path
    texts_dir: Path
    events_csv: Path
    prices_csv: Path
    text_index_csv: Path
    features_csv: Path
    model_dir: Path
    report_dir: Path


@dataclass(frozen=True)
class SecConfig:
    user_agent: str
    timeout_seconds: int
    max_recent_filings_scan: int
    earnings_keyword_filter: bool


@dataclass(frozen=True)
class TextConfig:
    enable_transcript_best_effort: bool
    include_optional_sections: bool
    max_chars_per_document: int
    join_text_types_for_scoring: list[str]
    min_token_count_for_scoring: int
    extractor: str
    llm_enabled: bool


@dataclass(frozen=True)
class ModelConfig:
    test_fraction: float
    random_state: int
    max_iter_logreg: int
    top_n_failure_cases: int


@dataclass(frozen=True)
class PipelineConfig:
    root_dir: Path
    tickers: list[str]
    num_events_per_ticker: int
    lookback_days: int
    price_feature_window_days: int
    label_horizons_days: list[int]
    paths: PathsConfig
    sec: SecConfig
    text: TextConfig
    model: ModelConfig


def _to_paths(root_dir: Path, raw_paths: dict[str, Any]) -> PathsConfig:
    return PathsConfig(
        data_dir=root_dir / raw_paths["data_dir"],
        texts_dir=root_dir / raw_paths["texts_dir"],
        events_csv=root_dir / raw_paths["events_csv"],
        prices_csv=root_dir / raw_paths["prices_csv"],
        text_index_csv=root_dir / raw_paths["text_index_csv"],
        features_csv=root_dir / raw_paths["features_csv"],
        model_dir=root_dir / raw_paths["model_dir"],
        report_dir=root_dir / raw_paths["report_dir"],
    )


def load_config(config_path: str | Path) -> PipelineConfig:
    config_path = Path(config_path).resolve()
    root_dir = config_path.parent.parent

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    paths = _to_paths(root_dir, raw["paths"])
    sec = SecConfig(**raw["sec"])
    text = TextConfig(**raw["text"])
    model = ModelConfig(**raw["model"])

    return PipelineConfig(
        root_dir=root_dir,
        tickers=[ticker.upper() for ticker in raw["tickers"]],
        num_events_per_ticker=int(raw["num_events_per_ticker"]),
        lookback_days=int(raw["lookback_days"]),
        price_feature_window_days=int(raw["price_feature_window_days"]),
        label_horizons_days=[int(day) for day in raw["label_horizons_days"]],
        paths=paths,
        sec=sec,
        text=text,
        model=model,
    )
