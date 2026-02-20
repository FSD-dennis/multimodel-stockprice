from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PipelineConfig

META_COLUMNS = {
    "event_id",
    "ticker",
    "sec_8k_filed_dt",
    "event_dt_used",
    "event_dt_source",
    "t0_trading_date",
    "quarter",
    "fiscal_year",
}

TARGET_PREFIXES = ("target_ret_", "target_dir_", "label_date_")


def _feature_columns(df: pd.DataFrame) -> list[str]:
    cols: list[str] = []
    for col in df.columns:
        if col in META_COLUMNS:
            continue
        if col.startswith(TARGET_PREFIXES):
            continue
        if col in {"feature_window_start", "feature_window_end"}:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def _time_split(df: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values(["t0_trading_date", "ticker", "event_id"]).reset_index(drop=True)
    split_idx = max(int(len(ordered) * (1.0 - test_fraction)), 1)
    split_idx = min(split_idx, len(ordered) - 1)
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def _build_clf(max_iter: int, random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def _build_reg() -> Pipeline:
    return Pipeline(steps=[("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])


def _coef_table(model: Pipeline, feature_names: list[str], target_name: str, model_type: str) -> pd.DataFrame:
    coef = model.named_steps["model"].coef_
    coef_arr = coef.flatten() if hasattr(coef, "flatten") else np.array(coef)
    return pd.DataFrame(
        {
            "target": target_name,
            "model_type": model_type,
            "feature": feature_names,
            "coefficient": coef_arr,
            "abs_coefficient": np.abs(coef_arr),
        }
    ).sort_values("abs_coefficient", ascending=False)


def run_modeling(features_df: pd.DataFrame, config: PipelineConfig) -> dict[str, Any]:
    model_dir = config.paths.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    all_feature_cols = _feature_columns(features_df)
    horizons = config.label_horizons_days

    classification_metrics: list[dict[str, Any]] = []
    regression_metrics: list[dict[str, Any]] = []
    coef_tables: list[pd.DataFrame] = []
    failure_cases: list[pd.DataFrame] = []

    for horizon in horizons:
        ret_col = f"target_ret_{horizon}d"
        dir_col = f"target_dir_{horizon}d"

        model_df = features_df.dropna(subset=[ret_col, dir_col]).copy()
        if model_df.empty or len(model_df) < 4:
            continue

        model_df[all_feature_cols] = model_df[all_feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        train_df, test_df = _time_split(model_df, test_fraction=config.model.test_fraction)
        if train_df.empty or test_df.empty:
            continue

        x_train = train_df[all_feature_cols]
        x_test = test_df[all_feature_cols]

        y_train_clf = train_df[dir_col].astype(int)
        y_test_clf = test_df[dir_col].astype(int)
        if y_train_clf.nunique() > 1 and y_test_clf.nunique() > 0:
            clf = _build_clf(max_iter=config.model.max_iter_logreg, random_state=config.model.random_state)
            clf.fit(x_train, y_train_clf)
            y_pred = clf.predict(x_test)

            cm = confusion_matrix(y_test_clf, y_pred, labels=[0, 1])
            classification_metrics.append(
                {
                    "target": dir_col,
                    "accuracy": float(accuracy_score(y_test_clf, y_pred)),
                    "precision": float(precision_score(y_test_clf, y_pred, zero_division=0)),
                    "recall": float(recall_score(y_test_clf, y_pred, zero_division=0)),
                    "tn": int(cm[0, 0]),
                    "fp": int(cm[0, 1]),
                    "fn": int(cm[1, 0]),
                    "tp": int(cm[1, 1]),
                    "n_train": int(len(train_df)),
                    "n_test": int(len(test_df)),
                }
            )
            coef_tables.append(_coef_table(clf, all_feature_cols, dir_col, "classification"))

        y_train_reg = train_df[ret_col].astype(float)
        y_test_reg = test_df[ret_col].astype(float)

        reg = _build_reg()
        reg.fit(x_train, y_train_reg)
        y_pred_reg = reg.predict(x_test)

        regression_metrics.append(
            {
                "target": ret_col,
                "mae": float(mean_absolute_error(y_test_reg, y_pred_reg)),
                "rmse": float(np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))),
                "r2": float(r2_score(y_test_reg, y_pred_reg)),
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
            }
        )
        coef_tables.append(_coef_table(reg, all_feature_cols, ret_col, "regression"))

        pred_df = test_df[["event_id", "ticker", "t0_trading_date", ret_col]].copy()
        pred_df["y_pred"] = y_pred_reg
        pred_df["abs_error"] = (pred_df[ret_col] - pred_df["y_pred"]).abs()
        pred_df["target"] = ret_col
        failure_cases.append(pred_df.sort_values("abs_error", ascending=False).head(config.model.top_n_failure_cases))

    cls_df = pd.DataFrame(classification_metrics)
    reg_df = pd.DataFrame(regression_metrics)
    coef_df = pd.concat(coef_tables, ignore_index=True) if coef_tables else pd.DataFrame()
    fail_df = pd.concat(failure_cases, ignore_index=True) if failure_cases else pd.DataFrame()

    cls_path = model_dir / "classification_metrics.csv"
    reg_path = model_dir / "regression_metrics.csv"
    coef_path = model_dir / "coefficients.csv"
    fail_path = model_dir / "failure_cases.csv"

    cls_df.to_csv(cls_path, index=False)
    reg_df.to_csv(reg_path, index=False)
    coef_df.to_csv(coef_path, index=False)
    fail_df.to_csv(fail_path, index=False)

    summary = {
        "classification_metrics_path": str(cls_path),
        "regression_metrics_path": str(reg_path),
        "coefficients_path": str(coef_path),
        "failure_cases_path": str(fail_path),
        "classification_targets": cls_df.get("target", pd.Series(dtype=str)).tolist(),
        "regression_targets": reg_df.get("target", pd.Series(dtype=str)).tolist(),
    }

    with (model_dir / "model_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return {
        "classification": cls_df,
        "regression": reg_df,
        "coefficients": coef_df,
        "failures": fail_df,
        "summary": summary,
    }


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config("config/pipeline.yaml")
    feats = pd.read_csv(cfg.paths.features_csv)
    outputs = run_modeling(feats, cfg)
    print(outputs["summary"])
