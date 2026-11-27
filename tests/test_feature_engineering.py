"""Unit tests for leakage-safe feature engineering and preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.engineering import (
    FeatureEngineer,
    build_preprocessing_pipeline,
    extract_feature_names,
    sanitize_model_inputs,
)


def test_sanitize_removes_leakage_and_identifiers(synthetic_raw_dataframe: pd.DataFrame) -> None:
    cleaned = sanitize_model_inputs(synthetic_raw_dataframe)
    assert "Departure_Delay" not in cleaned.columns
    assert "Delay_Target" not in cleaned.columns
    assert "Flight_Number" not in cleaned.columns


def test_feature_engineer_cyclical_and_route_freq(synthetic_raw_dataframe: pd.DataFrame) -> None:
    train_df = synthetic_raw_dataframe.iloc[:180].copy()
    test_df = synthetic_raw_dataframe.iloc[180:].copy()

    # Inject an unseen route into test_df to ensure graceful fallback
    test_df.iloc[0, test_df.columns.get_loc("Origin_Airport")] = "GOI"
    test_df.iloc[0, test_df.columns.get_loc("Destination_Airport")] = "IXC"

    fe = FeatureEngineer().fit(train_df)
    transformed = fe.transform(test_df)

    assert "Route_Frequency" in transformed.columns
    assert transformed["Route_Frequency"].isna().sum() == 0
    assert transformed.iloc[0]["Route_Frequency"] == fe.default_route_freq_

    rad_norm = transformed["Departure_Time_Sin"] ** 2 + transformed["Departure_Time_Cos"] ** 2
    assert np.allclose(rad_norm, 1.0, atol=1e-5)

    for col in (
        "Scheduled_Departure_Time",
        "Departure_Time_Bucket",
        "Is_Morning_Flight",
        "Is_Afternoon_Flight",
        "Is_Evening_Flight",
        "Is_Night_Flight",
        "Weekend_Indicator",
        "Seasonal_Indicator",
        "Weather_Severity",
        "Visibility_Category",
        "Congestion_Category",
        "Previous_Delay_Category",
    ):
        assert col in transformed.columns


def test_preprocessing_pipeline_train_inference_consistency(
    synthetic_raw_dataframe: pd.DataFrame,
    sample_flight_record: dict,
) -> None:
    pipe = build_preprocessing_pipeline()
    X_train = synthetic_raw_dataframe.iloc[:200]
    pipe.fit(X_train)

    feature_names = extract_feature_names(pipe)
    assert len(feature_names) > 20
    assert not any("Departure_Delay" in name for name in feature_names)
    assert not any("Delay_Target" in name for name in feature_names)

    single_df = pd.DataFrame([sample_flight_record])
    batch_df = pd.DataFrame([sample_flight_record, sample_flight_record])

    X_single = pipe.transform(single_df)
    X_batch = pipe.transform(batch_df)

    assert X_single.shape == (1, len(feature_names))
    assert X_batch.shape == (2, len(feature_names))
    assert np.allclose(X_single[0], X_batch[0], atol=1e-6)
