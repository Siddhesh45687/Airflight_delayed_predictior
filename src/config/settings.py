"""Central configuration settings, paths, and dataset schemas for AeroPredict AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable application settings with relative project paths."""

    project_root: Path = PROJECT_ROOT
    data_raw_path: Path = PROJECT_ROOT / "data" / "raw" / "india_flight_delay_model_input.csv"
    data_processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    eda_dir: Path = PROJECT_ROOT / "artifacts" / "eda"
    models_dir: Path = PROJECT_ROOT / "artifacts" / "models"
    evaluation_dir: Path = PROJECT_ROOT / "artifacts" / "evaluation"
    samples_dir: Path = PROJECT_ROOT / "artifacts" / "samples"
    logs_dir: Path = PROJECT_ROOT / "logs"
    docs_dir: Path = PROJECT_ROOT / "docs"
    db_path: Path = Path(
        os.getenv("AEROPREDICT_DB_PATH", str(PROJECT_ROOT / "data" / "aeropredict.db"))
    )

    # Model & inference configuration
    random_state: int = int(os.getenv("AEROPREDICT_RANDOM_STATE", "42"))
    default_threshold: float = float(os.getenv("AEROPREDICT_DECISION_THRESHOLD", "0.50"))
    temporal_holdout_fraction: float = float(
        os.getenv("AEROPREDICT_TEMPORAL_HOLDOUT_FRACTION", "0.20")
    )
    stratified_test_size: float = float(os.getenv("AEROPREDICT_TEST_SIZE", "0.20"))
    cv_folds: int = int(os.getenv("AEROPREDICT_CV_FOLDS", "5"))
    model_version: str = os.getenv("AEROPREDICT_MODEL_VERSION", "1.0.0")

    # Target and forbidden leakage / identifier columns
    target_column: str = "Delay_Target"
    leakage_columns: Tuple[str, ...] = ("Departure_Delay",)
    identifier_columns: Tuple[str, ...] = ("Flight_Number",)

    # Expected raw schema columns (23 columns)
    expected_columns: Tuple[str, ...] = (
        "Flight_Date",
        "Airline",
        "Flight_Number",
        "Origin_Airport",
        "Destination_Airport",
        "Scheduled_Departure_Hour",
        "Scheduled_Departure_Minute",
        "Day_of_Week",
        "Month",
        "Is_Weekend",
        "Peak_Hour",
        "Weather",
        "Temperature_C",
        "Humidity_pct",
        "Wind_Speed_kmh",
        "Visibility_km",
        "Rainfall_mm",
        "Cloud_Cover_pct",
        "Origin_Congestion_Index",
        "Previous_Flight_Delay_Minutes",
        "Turnaround_Risk_Index",
        "Departure_Delay",
        "Delay_Target",
    )

    # Prediction input columns required from users / batch CSVs (excludes target & leakage)
    prediction_required_columns: Tuple[str, ...] = (
        "Airline",
        "Origin_Airport",
        "Destination_Airport",
        "Flight_Date",
        "Scheduled_Departure_Hour",
        "Scheduled_Departure_Minute",
        "Day_of_Week",
        "Month",
        "Is_Weekend",
        "Peak_Hour",
        "Weather",
        "Temperature_C",
        "Humidity_pct",
        "Wind_Speed_kmh",
        "Visibility_km",
        "Rainfall_mm",
        "Cloud_Cover_pct",
        "Origin_Congestion_Index",
        "Previous_Flight_Delay_Minutes",
        "Turnaround_Risk_Index",
    )

    # Numeric feature bounds for sanity checks (soft warnings / strict schema bounds)
    numeric_bounds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "Scheduled_Departure_Hour": (0.0, 23.0),
            "Scheduled_Departure_Minute": (0.0, 59.0),
            "Day_of_Week": (0.0, 6.0),
            "Month": (1.0, 12.0),
            "Is_Weekend": (0.0, 1.0),
            "Peak_Hour": (0.0, 1.0),
            "Temperature_C": (-20.0, 60.0),
            "Humidity_pct": (0.0, 100.0),
            "Wind_Speed_kmh": (0.0, 200.0),
            "Visibility_km": (0.0, 50.0),
            "Rainfall_mm": (0.0, 500.0),
            "Cloud_Cover_pct": (0.0, 100.0),
            "Origin_Congestion_Index": (0.0, 100.0),
            "Previous_Flight_Delay_Minutes": (0.0, 1440.0),
            "Turnaround_Risk_Index": (0.0, 100.0),
        }
    )

    # Risk stratification bands based on predicted probability
    risk_bands: List[Tuple[str, float, float, str]] = field(
        default_factory=lambda: [
            ("Low Risk", 0.0, 0.30, "#10B981"),
            ("Moderate Risk", 0.30, 0.55, "#F59E0B"),
            ("Elevated Risk", 0.55, 0.75, "#F97316"),
            ("High / Critical Risk", 0.75, 1.01, "#EF4444"),
        ]
    )

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_processed_dir,
            self.artifacts_dir,
            self.eda_dir,
            self.models_dir,
            self.evaluation_dir,
            self.samples_dir,
            self.logs_dir,
            self.docs_dir,
            self.db_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return configured Settings instance and ensure directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
