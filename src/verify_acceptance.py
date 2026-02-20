from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.build_dataset import run_leakage_checks
from src.config import load_config


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root / "config/pipeline.yaml")

    paths = {
        "events": cfg.paths.events_csv,
        "prices": cfg.paths.prices_csv,
        "text_index": cfg.paths.text_index_csv,
        "features": cfg.paths.features_csv,
        "report": cfg.paths.report_dir / "evaluation_report.md",
        "classification_metrics": cfg.paths.model_dir / "classification_metrics.csv",
        "regression_metrics": cfg.paths.model_dir / "regression_metrics.csv",
        "coefficients": cfg.paths.model_dir / "coefficients.csv",
        "failure_cases": cfg.paths.model_dir / "failure_cases.csv",
    }

    file_exists = {name: path.exists() for name, path in paths.items()}

    features = pd.read_csv(cfg.paths.features_csv)
    events = pd.read_csv(cfg.paths.events_csv)
    prices = pd.read_csv(cfg.paths.prices_csv)
    text_index = pd.read_csv(cfg.paths.text_index_csv) if cfg.paths.text_index_csv.exists() else pd.DataFrame()

    required_rows = len(cfg.tickers) * cfg.num_events_per_ticker
    keys_ok = features[["event_id", "ticker", "t0_trading_date"]].notna().all().all()
    leakage = run_leakage_checks(features, cfg.label_horizons_days)

    metrics_rows: dict[str, int] = {}
    for name in ["classification_metrics", "regression_metrics", "coefficients", "failure_cases"]:
        path = paths[name]
        if path.exists():
            metrics_rows[name] = int(len(pd.read_csv(path)))
        else:
            metrics_rows[name] = 0

    result = {
        "file_exists": file_exists,
        "counts": {
            "num_tickers": len(cfg.tickers),
            "num_events_per_ticker": cfg.num_events_per_ticker,
            "required_min_rows": required_rows,
            "features_rows": int(len(features)),
            "events_rows": int(len(events)),
            "text_index_rows": int(len(text_index)),
            "prices_rows": int(len(prices)),
        },
        "acceptance": {
            "rows_ok": bool(len(features) >= required_rows),
            "keys_ok": bool(keys_ok),
            "leakage": leakage,
        },
        "metrics_rows": metrics_rows,
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
