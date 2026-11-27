"""Cached data, model, and artifact loaders plus shared analytics filters for Streamlit."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.config.settings import Settings, get_settings
from src.data.loader import load_raw_dataset
from src.database.db_manager import DatabaseManager
from src.inference.predictor import FlightDelayPredictor
from src.utils.io_helpers import load_json


@st.cache_data(show_spinner="Loading Indian aviation dataset...")
def load_cached_dataset() -> Optional[pd.DataFrame]:
    """Load and cache the historical dataset, returning None if missing."""
    cfg = get_settings()
    if not cfg.data_raw_path.exists():
        return None
    return load_raw_dataset(cfg.data_raw_path, settings=cfg)


@st.cache_resource(show_spinner="Loading trained prediction engine & SHAP explainer...")
def load_cached_predictor() -> Optional[FlightDelayPredictor]:
    """Load and cache FlightDelayPredictor, returning None if not trained yet."""
    cfg = get_settings()
    bundle_path = cfg.models_dir / "model_bundle.joblib"
    if not bundle_path.exists():
        return None
    return FlightDelayPredictor(bundle_path=bundle_path, settings=cfg)


@st.cache_data(show_spinner=False)
def load_cached_json(path_str: str) -> Optional[Any]:
    """Safely load a cached JSON artifact if present."""
    p = Path(path_str)
    if not p.exists():
        return None
    return load_json(p)


@st.cache_data(show_spinner=False)
def load_cached_csv(path_str: str) -> Optional[pd.DataFrame]:
    """Safely load a cached CSV artifact if present."""
    p = Path(path_str)
    if not p.exists():
        return None
    return pd.read_csv(p)


def get_db_manager() -> DatabaseManager:
    """Return a SQLite DatabaseManager instance for current settings."""
    return DatabaseManager(settings=get_settings())


def render_missing_data_callout() -> None:
    """Display friendly setup instructions when raw dataset is missing."""
    cfg = get_settings()
    st.error("Historical flight dataset not found.")
    st.info(
        f"Place `india_flight_delay_model_input.csv` at `{cfg.data_raw_path}` and refresh the dashboard."
    )


def render_missing_model_callout() -> None:
    """Display friendly setup instructions when trained model artifacts are absent."""
    st.warning("Trained ML model bundle not found yet.")
    st.code("python -m src.models.train", language="bash")
    st.info(
        "Run the training command above to tune, validate, and save the production model, "
        "evaluation reports, and SHAP explainability artifacts."
    )


def apply_analytics_filters(
    df: pd.DataFrame,
    key_prefix: str,
) -> pd.DataFrame:
    """Render standardized date, airline, origin, destination, weather, and delay filters."""
    with st.expander("Filter Historical Flight Records", expanded=True):
        c1, c2, c3 = st.columns(3)

        min_date = df["Flight_Date"].min().date()
        max_date = df["Flight_Date"].max().date()
        with c1:
            date_range = st.date_input(
                "Flight Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key=f"{key_prefix}_date",
            )
            airlines = sorted(df["Airline"].unique().tolist())
            sel_airlines = st.multiselect(
                "Airlines",
                options=airlines,
                default=[],
                placeholder="All airlines",
                key=f"{key_prefix}_airlines",
            )

        with c2:
            origins = sorted(df["Origin_Airport"].unique().tolist())
            sel_origins = st.multiselect(
                "Origin Airports",
                options=origins,
                default=[],
                placeholder="All origin airports",
                key=f"{key_prefix}_origins",
            )
            dests = sorted(df["Destination_Airport"].unique().tolist())
            sel_dests = st.multiselect(
                "Destination Airports",
                options=dests,
                default=[],
                placeholder="All destination airports",
                key=f"{key_prefix}_dests",
            )

        with c3:
            weathers = sorted(df["Weather"].unique().tolist())
            sel_weather = st.multiselect(
                "Weather Conditions",
                options=weathers,
                default=[],
                placeholder="All weather categories",
                key=f"{key_prefix}_weather",
            )
            delay_status = st.selectbox(
                "Observed Delay Status",
                options=["All Flights", "Delayed Only (1)", "On-Time Only (0)"],
                key=f"{key_prefix}_status",
            )

    mask = pd.Series(True, index=df.index)
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        mask &= (df["Flight_Date"] >= start_d) & (df["Flight_Date"] <= end_d)
    if sel_airlines:
        mask &= df["Airline"].isin(sel_airlines)
    if sel_origins:
        mask &= df["Origin_Airport"].isin(sel_origins)
    if sel_dests:
        mask &= df["Destination_Airport"].isin(sel_dests)
    if sel_weather:
        mask &= df["Weather"].isin(sel_weather)
    if delay_status == "Delayed Only (1)":
        mask &= df["Delay_Target"] == 1
    elif delay_status == "On-Time Only (0)":
        mask &= df["Delay_Target"] == 0

    return df.loc[mask]
