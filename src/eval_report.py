from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PipelineConfig


def _table_or_placeholder(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "(no rows)"
    return df.head(max_rows).to_markdown(index=False)


def build_report(
    config: PipelineConfig,
    events_df: pd.DataFrame,
    text_index_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    features_df: pd.DataFrame,
    leakage: dict[str, Any],
    model_outputs: dict[str, Any],
) -> str:
    cls_df = model_outputs["classification"]
    reg_df = model_outputs["regression"]
    coef_df = model_outputs["coefficients"]
    fail_df = model_outputs["failures"]

    required_keys_ok = features_df[["event_id", "ticker", "t0_trading_date"]].notna().all().all() if not features_df.empty else False

    lines = [
        "# Multimodal Earnings Fusion Evaluation",
        "",
        "## Run Summary",
        f"- Tickers: {', '.join(config.tickers)}",
        f"- Requested events per ticker: {config.num_events_per_ticker}",
        f"- Events captured: {len(events_df)}",
        f"- Text documents captured: {len(text_index_df)}",
        f"- Price rows captured: {len(prices_df)}",
        f"- Event-level feature rows: {len(features_df)}",
        "",
        "## Acceptance Checks",
        f"- Minimum row target met (>= tickers*events): {len(features_df) >= len(config.tickers) * config.num_events_per_ticker}",
        f"- Required keys non-missing: {required_keys_ok}",
        f"- Leakage check pass: {leakage.get('leakage_check_pass', False)}",
        f"- Leakage detail: {leakage}",
        "",
        "## Classification Metrics",
        _table_or_placeholder(cls_df),
        "",
        "## Regression Metrics",
        _table_or_placeholder(reg_df),
        "",
        "## Top Coefficients (standardized)",
        _table_or_placeholder(coef_df.sort_values("abs_coefficient", ascending=False) if not coef_df.empty else coef_df),
        "",
        "## Failure Cases (largest absolute errors)",
        _table_or_placeholder(fail_df.sort_values("abs_error", ascending=False) if not fail_df.empty else fail_df),
        "",
        "## Notes",
        "- SEC-first ingestion can include non-earnings 8-Ks despite keyword filtering.",
        "- Event timing is anchored to SEC filing timestamp and 16:00 ET t0 rule.",
        "- Text features are deterministic lexicon/rule scores for CPU-only reproducibility.",
    ]

    return "\n".join(lines)


def run(
    config: PipelineConfig,
    events_df: pd.DataFrame,
    text_index_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    features_df: pd.DataFrame,
    leakage: dict[str, Any],
    model_outputs: dict[str, Any],
) -> Path:
    config.paths.report_dir.mkdir(parents=True, exist_ok=True)
    content = build_report(
        config=config,
        events_df=events_df,
        text_index_df=text_index_df,
        prices_df=prices_df,
        features_df=features_df,
        leakage=leakage,
        model_outputs=model_outputs,
    )

    report_path = config.paths.report_dir / "evaluation_report.md"
    report_path.write_text(content, encoding="utf-8")
    return report_path


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config("config/pipeline.yaml")
    print(f"Report path: {cfg.paths.report_dir / 'evaluation_report.md'}")
