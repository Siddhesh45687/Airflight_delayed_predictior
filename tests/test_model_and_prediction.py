"""Unit and integration tests for model training, prediction engine, and SHAP."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config.settings import Settings
from src.database.db_manager import DatabaseManager
from src.inference.predictor import FlightDelayPredictor
from src.models.train import run_training_pipeline


@pytest.fixture(scope="module")
def trained_predictor_env(tmp_path_factory):
    """Train a fast synthetic pipeline in an isolated temporary workspace."""
    from tests.conftest import synthetic_raw_dataframe

    tmp_dir = tmp_path_factory.mktemp("aero_ml")
    # Build synthetic dataset directly (calling fixture logic)
    import numpy as np

    rng = np.random.default_rng(123)
    n = 360
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    airlines = rng.choice(["IndiGo", "Air India", "Vistara", "SpiceJet"], size=n)
    origins = rng.choice(["DEL", "BOM", "BLR", "HYD", "CCU"], size=n)
    dests = np.where(origins == "DEL", "BOM", "DEL")
    hours = rng.integers(5, 24, size=n)
    minutes = rng.integers(0, 60, size=n)
    weather = rng.choice(["Clear/Partly Cloudy", "Rain", "Heavy Rain"], size=n, p=[0.7, 0.2, 0.1])
    congestion = np.clip(rng.normal(68, 18, size=n), 10, 100)
    prev_delay = np.clip(rng.exponential(7, size=n), 0, 90).round(0)
    turnaround = np.clip(18 + 0.35 * congestion + 0.5 * prev_delay + rng.normal(0, 4, size=n), 0, 100)
    rainfall = np.where(weather == "Clear/Partly Cloudy", 0.0, rng.uniform(2, 15, size=n))
    visibility = np.clip(11.5 - 0.15 * rainfall + rng.normal(0, 0.6, size=n), 5.0, 15.0)
    logit = -1.5 + 0.04 * congestion + 0.06 * prev_delay + 0.1 * rainfall
    prob = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.uniform(0, 1, size=n) < prob).astype(int)
    dep_delay = np.where(target == 1, rng.integers(20, 90, size=n), 0)

    df = pd.DataFrame(
        {
            "Flight_Date": dates.strftime("%Y-%m-%d"),
            "Airline": airlines,
            "Flight_Number": [f"FL{2000 + i}" for i in range(n)],
            "Origin_Airport": origins,
            "Destination_Airport": dests,
            "Scheduled_Departure_Hour": hours,
            "Scheduled_Departure_Minute": minutes,
            "Day_of_Week": dates.day_of_week,
            "Month": dates.month,
            "Is_Weekend": (dates.day_of_week >= 5).astype(int),
            "Peak_Hour": np.isin(hours, [7, 8, 9, 10, 17, 18, 19, 20, 21]).astype(int),
            "Weather": weather,
            "Temperature_C": np.round(rng.uniform(16, 38, size=n), 1),
            "Humidity_pct": np.round(rng.uniform(35, 90, size=n), 1),
            "Wind_Speed_kmh": np.round(rng.uniform(1, 22, size=n), 1),
            "Visibility_km": np.round(visibility, 1),
            "Rainfall_mm": np.round(rainfall, 1),
            "Cloud_Cover_pct": np.round(rng.uniform(0, 90, size=n), 1),
            "Origin_Congestion_Index": np.round(congestion, 1),
            "Previous_Flight_Delay_Minutes": prev_delay,
            "Turnaround_Risk_Index": np.round(turnaround, 1),
            "Departure_Delay": dep_delay,
            "Delay_Target": target,
        }
    )

    csv_path = tmp_dir / "synthetic.csv"
    df.to_csv(csv_path, index=False)

    cfg = Settings(
        project_root=tmp_dir,
        data_raw_path=csv_path,
        data_processed_dir=tmp_dir / "processed",
        artifacts_dir=tmp_dir / "artifacts",
        eda_dir=tmp_dir / "artifacts" / "eda",
        models_dir=tmp_dir / "artifacts" / "models",
        evaluation_dir=tmp_dir / "artifacts" / "evaluation",
        samples_dir=tmp_dir / "artifacts" / "samples",
        logs_dir=tmp_dir / "logs",
        docs_dir=tmp_dir / "docs",
        db_path=tmp_dir / "test.db",
    )
    cfg.ensure_directories()

    metadata = run_training_pipeline(csv_path=csv_path, fast_mode=True, settings=cfg)
    predictor = FlightDelayPredictor(
        bundle_path=cfg.models_dir / "model_bundle.joblib",
        db_manager=DatabaseManager(db_path=cfg.db_path, settings=cfg),
        settings=cfg,
    )
    return cfg, metadata, predictor


def test_training_pipeline_outputs_and_no_leakage(trained_predictor_env) -> None:
    cfg, metadata, predictor = trained_predictor_env
    assert (cfg.models_dir / "model_bundle.joblib").exists()
    assert (cfg.models_dir / "best_model.joblib").exists()
    assert (cfg.models_dir / "preprocessing_pipeline.joblib").exists()
    assert (cfg.evaluation_dir / "model_comparison.csv").exists()
    assert not any("Departure_Delay" in f for f in predictor.feature_names)
    assert not any("Delay_Target" in f for f in predictor.feature_names)
    assert metadata["feature_count"] == len(predictor.feature_names)


def test_single_prediction_reproducible_and_persisted(
    trained_predictor_env,
    sample_flight_record: dict,
) -> None:
    cfg, _, predictor = trained_predictor_env
    res1 = predictor.predict_single(sample_flight_record, persist=True, estimated_fields=["Turnaround_Risk_Index"])
    res2 = predictor.predict_single(sample_flight_record, persist=False)

    assert 0.0 <= res1.delay_probability <= 1.0
    assert res1.delay_probability == res2.delay_probability
    assert res1.predicted_delay in (0, 1)
    assert res1.prediction_label in ("Delayed", "Not Delayed")
    assert len(res1.explanation["top_drivers"]) > 0
    assert "Turnaround_Risk_Index" in res1.estimated_fields

    hist = predictor.db_manager.fetch_prediction_history()
    assert len(hist) == 1
    assert hist.iloc[0]["prediction_id"] == res1.prediction_id


def test_invalid_prediction_input_rejected(trained_predictor_env, sample_flight_record: dict) -> None:
    _, _, predictor = trained_predictor_env
    bad = {**sample_flight_record, "Destination_Airport": sample_flight_record["Origin_Airport"]}
    with pytest.raises(ValueError, match="Invalid prediction input"):
        predictor.predict_single(bad, persist=False)


def test_batch_prediction_ignores_leakage_columns(
    trained_predictor_env,
    sample_flight_record: dict,
) -> None:
    _, _, predictor = trained_predictor_env
    batch_df = pd.DataFrame(
        [
            {**sample_flight_record, "Departure_Delay": 95, "Delay_Target": 1},
            {**sample_flight_record, "Origin_Airport": "DEL", "Destination_Airport": "BOM", "Departure_Delay": 0, "Delay_Target": 0},
        ]
    )
    scored, report = predictor.predict_batch(batch_df, persist=True)
    assert len(scored) == 2
    assert "Departure_Delay" not in scored.columns
    assert "Delay_Target" not in scored.columns
    assert "Delay_Probability" in scored.columns
    assert any("prevent target leakage" in w for w in report.warnings)
