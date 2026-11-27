"""Reusable leakage-safe feature engineering and preprocessing transformers."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config.settings import Settings, get_settings

WEATHER_SEVERITY_WEIGHTS: Dict[str, float] = {
    "Clear/Partly Cloudy": 0.0,
    "Cloudy": 10.0,
    "Rain": 25.0,
    "Heavy Rain": 50.0,
    "Fog": 45.0,
    "Thunderstorm": 60.0,
}

NUMERIC_FEATURES: Tuple[str, ...] = (
    "Scheduled_Departure_Hour",
    "Scheduled_Departure_Minute",
    "Scheduled_Departure_Time",
    "Day_of_Week",
    "Month",
    "Weekend_Indicator",
    "Peak_Hour",
    "Is_Morning_Flight",
    "Is_Afternoon_Flight",
    "Is_Evening_Flight",
    "Is_Night_Flight",
    "Temperature_C",
    "Humidity_pct",
    "Wind_Speed_kmh",
    "Visibility_km",
    "Rainfall_mm",
    "Cloud_Cover_pct",
    "Origin_Congestion_Index",
    "Previous_Flight_Delay_Minutes",
    "Turnaround_Risk_Index",
    "Weather_Severity",
    "Route_Frequency",
    "Origin_Traffic_Share",
    "Destination_Traffic_Share",
    "Departure_Time_Sin",
    "Departure_Time_Cos",
    "Month_Sin",
    "Month_Cos",
    "Day_of_Week_Sin",
    "Day_of_Week_Cos",
    "Congestion_x_Turnaround",
    "Peak_x_Congestion",
    "Inbound_Delay_Ratio",
)

CATEGORICAL_FEATURES: Tuple[str, ...] = (
    "Airline",
    "Origin_Airport",
    "Destination_Airport",
    "Weather",
    "Departure_Time_Bucket",
    "Seasonal_Indicator",
    "Visibility_Category",
    "Congestion_Category",
    "Previous_Delay_Category",
)


def sanitize_model_inputs(
    df: pd.DataFrame,
    settings: Optional[Settings] = None,
) -> pd.DataFrame:
    """Drop target, post-departure leakage, and identifier columns before modeling."""
    cfg = settings or get_settings()
    drop_cols = [
        col
        for col in (*cfg.leakage_columns, *cfg.identifier_columns, cfg.target_column)
        if col in df.columns
    ]
    return df.drop(columns=drop_cols).copy()


def _map_season(month: int) -> str:
    """Map calendar month (1-12) to Indian meteorological season."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post_Monsoon"


def _map_time_bucket(hour: float) -> str:
    """Map 24-hour departure hour into operational time bucket."""
    if hour < 6:
        return "Early_Morning"
    if hour < 12:
        return "Morning"
    if hour < 17:
        return "Afternoon"
    if hour < 21:
        return "Evening"
    return "Night"


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates domain, cyclical, and training-only route frequency features.

    Strictly avoids target leakage and post-departure features. Unsupervised
    traffic/route frequencies are learned exclusively during ``fit(X_train)``.
    """

    def __init__(self) -> None:
        self.route_freq_map_: Dict[str, float] = {}
        self.origin_share_map_: Dict[str, float] = {}
        self.dest_share_map_: Dict[str, float] = {}
        self.default_route_freq_: float = 0.0
        self.default_airport_share_: float = 0.0

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FeatureEngineer":
        """Learn route and airport traffic shares strictly from training features."""
        df = sanitize_model_inputs(X)
        n_rows = max(len(df), 1)
        routes = df["Origin_Airport"].astype(str).str.strip() + "_" + df["Destination_Airport"].astype(str).str.strip()
        self.route_freq_map_ = (routes.value_counts() / n_rows).to_dict()
        self.origin_share_map_ = (df["Origin_Airport"].astype(str).str.strip().value_counts() / n_rows).to_dict()
        self.dest_share_map_ = (df["Destination_Airport"].astype(str).str.strip().value_counts() / n_rows).to_dict()
        self.default_route_freq_ = float(1.0 / (n_rows + 1.0))
        self.default_airport_share_ = float(1.0 / (n_rows + 1.0))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw pre-departure flight fields into engineered features."""
        df = sanitize_model_inputs(X)

        # Clean core string categoricals
        for col in ("Airline", "Origin_Airport", "Destination_Airport", "Weather"):
            if col in df.columns:
                df[col] = df[col].fillna("Unknown").astype(str).str.strip()

        # Derive calendar features consistently if Flight_Date is supplied
        if "Flight_Date" in df.columns:
            parsed_dates = pd.to_datetime(df["Flight_Date"], errors="coerce")
            if "Month" not in df.columns or df["Month"].isna().any():
                df["Month"] = parsed_dates.dt.month.fillna(1).astype(int)
            if "Day_of_Week" not in df.columns or df["Day_of_Week"].isna().any():
                df["Day_of_Week"] = parsed_dates.dt.day_of_week.fillna(0).astype(int)

        hour = pd.to_numeric(df["Scheduled_Departure_Hour"], errors="coerce").fillna(12.0).clip(0, 23)
        minute = pd.to_numeric(df["Scheduled_Departure_Minute"], errors="coerce").fillna(0.0).clip(0, 59)
        month = pd.to_numeric(df["Month"], errors="coerce").fillna(6.0).clip(1, 12)
        dow = pd.to_numeric(df["Day_of_Week"], errors="coerce").fillna(2.0).clip(0, 6)

        df["Scheduled_Departure_Hour"] = hour
        df["Scheduled_Departure_Minute"] = minute
        df["Scheduled_Departure_Time"] = hour + (minute / 60.0)
        df["Month"] = month
        df["Day_of_Week"] = dow

        # Time-of-day operational indicators
        df["Departure_Time_Bucket"] = hour.map(_map_time_bucket)
        df["Is_Morning_Flight"] = ((hour >= 6) & (hour < 12)).astype(np.float32)
        df["Is_Afternoon_Flight"] = ((hour >= 12) & (hour < 17)).astype(np.float32)
        df["Is_Evening_Flight"] = ((hour >= 17) & (hour < 21)).astype(np.float32)
        df["Is_Night_Flight"] = ((hour >= 21) | (hour < 6)).astype(np.float32)

        if "Is_Weekend" in df.columns:
            weekend_vals = pd.to_numeric(df["Is_Weekend"], errors="coerce")
            df["Weekend_Indicator"] = weekend_vals.fillna((dow >= 5).astype(float)).astype(np.float32)
        else:
            df["Weekend_Indicator"] = (dow >= 5).astype(np.float32)

        df["Seasonal_Indicator"] = month.astype(int).map(_map_season)

        # Cyclical encodings
        dep_rad = 2.0 * np.pi * (df["Scheduled_Departure_Time"] / 24.0)
        month_rad = 2.0 * np.pi * ((month - 1.0) / 12.0)
        dow_rad = 2.0 * np.pi * (dow / 7.0)

        df["Departure_Time_Sin"] = np.sin(dep_rad).astype(np.float32)
        df["Departure_Time_Cos"] = np.cos(dep_rad).astype(np.float32)
        df["Month_Sin"] = np.sin(month_rad).astype(np.float32)
        df["Month_Cos"] = np.cos(month_rad).astype(np.float32)
        df["Day_of_Week_Sin"] = np.sin(dow_rad).astype(np.float32)
        df["Day_of_Week_Cos"] = np.cos(dow_rad).astype(np.float32)

        # Weather severity and categorical tiers
        rain = pd.to_numeric(df["Rainfall_mm"], errors="coerce").fillna(0.0).clip(lower=0.0)
        vis = pd.to_numeric(df["Visibility_km"], errors="coerce").fillna(10.0).clip(lower=0.0)
        wind = pd.to_numeric(df["Wind_Speed_kmh"], errors="coerce").fillna(5.0).clip(lower=0.0)
        cloud = pd.to_numeric(df["Cloud_Cover_pct"], errors="coerce").fillna(25.0).clip(0.0, 100.0)
        weather_weight = df["Weather"].map(WEATHER_SEVERITY_WEIGHTS).fillna(15.0)

        df["Weather_Severity"] = (
            weather_weight
            + np.clip(rain * 2.5, 0.0, 35.0)
            + np.clip((12.0 - vis) * 3.0, 0.0, 25.0)
            + np.clip(wind * 0.6, 0.0, 15.0)
            + (cloud * 0.1)
        ).astype(np.float32)

        df["Visibility_Category"] = pd.cut(
            vis,
            bins=[-0.01, 8.5, 10.5, 12.0, 100.0],
            labels=["Low", "Moderate", "Good", "High"],
        ).astype(str)

        congestion = pd.to_numeric(df["Origin_Congestion_Index"], errors="coerce").fillna(70.0).clip(0.0, 100.0)
        df["Congestion_Category"] = pd.cut(
            congestion,
            bins=[-0.01, 40.0, 70.0, 85.0, 100.1],
            labels=["Low", "Moderate", "High", "Critical"],
        ).astype(str)

        prev_delay = pd.to_numeric(df["Previous_Flight_Delay_Minutes"], errors="coerce").fillna(0.0).clip(lower=0.0)
        df["Previous_Delay_Category"] = pd.cut(
            prev_delay,
            bins=[-0.01, 0.0, 15.0, 30.0, 2000.0],
            labels=["None", "Minor", "Moderate", "Severe"],
        ).astype(str)

        turnaround = pd.to_numeric(df["Turnaround_Risk_Index"], errors="coerce").fillna(35.0).clip(0.0, 100.0)
        peak_hr = pd.to_numeric(df["Peak_Hour"], errors="coerce").fillna(0.0)

        # Training-fitted route & airport volume shares
        routes = df["Origin_Airport"] + "_" + df["Destination_Airport"]
        df["Route_Frequency"] = routes.map(self.route_freq_map_).fillna(self.default_route_freq_).astype(np.float32)
        df["Origin_Traffic_Share"] = df["Origin_Airport"].map(self.origin_share_map_).fillna(self.default_airport_share_).astype(np.float32)
        df["Destination_Traffic_Share"] = df["Destination_Airport"].map(self.dest_share_map_).fillna(self.default_airport_share_).astype(np.float32)

        # Pre-departure interaction terms
        df["Congestion_x_Turnaround"] = ((congestion / 100.0) * (turnaround / 100.0)).astype(np.float32)
        df["Peak_x_Congestion"] = (peak_hr * congestion).astype(np.float32)
        df["Inbound_Delay_Ratio"] = (prev_delay / (turnaround + 1.0)).astype(np.float32)

        selected_cols = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
        return df[selected_cols]


def build_preprocessing_pipeline() -> Pipeline:
    """Build complete sklearn Pipeline: FeatureEngineer -> ColumnTransformer."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(NUMERIC_FEATURES)),
            ("cat", categorical_transformer, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline(
        steps=[
            ("feature_engineer", FeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def extract_feature_names(preprocessing_pipeline: Pipeline) -> List[str]:
    """Extract clean human-readable output feature names from fitted pipeline."""
    ct: ColumnTransformer = preprocessing_pipeline.named_steps["column_transformer"]
    raw_names = ct.get_feature_names_out()
    clean_names = []
    for name in raw_names:
        if name.startswith("num__"):
            clean_names.append(name[5:])
        elif name.startswith("cat__"):
            clean_names.append(name[5:])
        else:
            clean_names.append(str(name))
    return clean_names
