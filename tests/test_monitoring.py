"""Unit tests for MLOps drift detection and outcome tracking."""

from __future__ import annotations

import pandas as pd

from src.monitoring.mlops import (
    compute_feature_drift,
    compute_prediction_distribution,
    evaluate_observed_outcomes,
)


def test_drift_refuses_insufficient_samples(synthetic_raw_dataframe: pd.DataFrame) -> None:
    small_cur = synthetic_raw_dataframe.head(10)
    report = compute_feature_drift(synthetic_raw_dataframe, small_cur)
    assert report.sufficient_data is False
    assert report.overall_status == "Insufficient Data"


def test_drift_detects_stable_and_shifted(synthetic_raw_dataframe: pd.DataFrame) -> None:
    stable_report = compute_feature_drift(
        synthetic_raw_dataframe.iloc[:120],
        synthetic_raw_dataframe.iloc[120:],
    )
    assert stable_report.sufficient_data is True
    assert "Origin_Congestion_Index" in stable_report.numeric_drift

    shifted = synthetic_raw_dataframe.iloc[120:].copy()
    shifted["Rainfall_mm"] = shifted["Rainfall_mm"] + 80.0
    shifted["Origin_Congestion_Index"] = 99.0
    shifted_report = compute_feature_drift(synthetic_raw_dataframe.iloc[:120], shifted)
    assert shifted_report.sufficient_data is True
    assert shifted_report.overall_status == "Drift Detected"


def test_outcome_tracking_requires_min_samples() -> None:
    df = pd.DataFrame(
        {
            "predicted_delay": [1, 0, 1],
            "delay_probability": [0.8, 0.2, 0.7],
            "risk_category": ["High", "Low", "Elevated"],
            "actual_outcome": [1, 0, None],
        }
    )
    dist = compute_prediction_distribution(df)
    assert dist["total_predictions"] == 3
    eval_res = evaluate_observed_outcomes(df)
    assert eval_res["sufficient_data"] is False
