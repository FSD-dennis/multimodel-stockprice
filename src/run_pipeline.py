from __future__ import annotations

import argparse

from src.build_dataset import run as run_build_dataset
from src.config import load_config
from src.eval_report import run as run_eval_report
from src.ingest_events import run as run_ingest_events
from src.ingest_prices import run as run_ingest_prices
from src.ingest_text import run as run_ingest_text
from src.modeling import run_modeling


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal earnings fusion prototype pipeline")
    parser.add_argument("--config", default="config/pipeline.yaml", help="Path to YAML pipeline config")
    args = parser.parse_args()

    config = load_config(args.config)

    config.paths.data_dir.mkdir(parents=True, exist_ok=True)
    config.paths.model_dir.mkdir(parents=True, exist_ok=True)
    config.paths.report_dir.mkdir(parents=True, exist_ok=True)
    config.paths.texts_dir.mkdir(parents=True, exist_ok=True)

    events_df = run_ingest_events(config)
    text_index_df = run_ingest_text(config, events_df=events_df)
    prices_df = run_ingest_prices(config, events_df=events_df)
    features_df, leakage = run_build_dataset(
        config,
        events_df=events_df,
        text_index_df=text_index_df,
        prices_df=prices_df,
    )

    model_outputs = run_modeling(features_df=features_df, config=config)
    report_path = run_eval_report(
        config=config,
        events_df=events_df,
        text_index_df=text_index_df,
        prices_df=prices_df,
        features_df=features_df,
        leakage=leakage,
        model_outputs=model_outputs,
    )

    print("Pipeline completed")
    print(f"events: {config.paths.events_csv}")
    print(f"text index: {config.paths.text_index_csv}")
    print(f"prices: {config.paths.prices_csv}")
    print(f"features: {config.paths.features_csv}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
