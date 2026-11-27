"""Shared pytest fixtures for AeroPredict AI unit and integration tests."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_flight_record() -> Dict[str, object]:
    """Return a realistic valid pre-departure flight dictionary."""
    return {
        "Flight_Date": "2025-11-15",
        "Airline": "IndiGo",
        "Flight_Number": "IN1234",
        "Origin_Airport": "BOM",
        "Destination_Airport": "DEL",
        "Scheduled_Departure_Hour": 19,
        "Scheduled_Departure_Minute": 30,
        "Day_of_Week": 5,
        "Month": 11,
        "Is_Weekend": 1,
        "Peak_Hour": 1,
        "Weather": "Rain",
        "Temperature_C": 27.5,
        "Humidity_pct": 78.0,
        "Wind_Speed_kmh": 14.2,
        "Visibility_km": 6.5,
        "Rainfall_mm": 4.8,
        "Cloud_Cover_pct": 70.0,
        "Origin_Congestion_Index": 82.0,
        "Previous_Flight_Delay_Minutes": 18.0,
        "Turnaround_Risk_Index": 48.0,
    }


@pytest.fixture
def synthetic_raw_dataframe() -> pd.DataFrame:
    """Create a deterministic synthetic dataset mirroring all 23 schema columns."""
    rng = np.random.default_rng(42)
    n = 240
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    airlines = rng.choice(["IndiGo", "Air India", "Vistara", "SpiceJet", "Akasa Air"], size=n)
    origins = rng.choice(["DEL", "BOM", "BLR", "HYD", "CCU", "MAA"], size=n)
    dests = np.where(origins == "DEL", "BOM", "DEL")
    hours = rng.integers(5, 24, size=n)
    minutes = rng.integers(0, 60, size=n)
    weather = rng.choice(["Clear/Partly Cloudy", "Rain", "Fog", "Thunderstorm"], size=n, p=[0.6, 0.2, 0.1, 0.1])
    congestion = np.clip(rng.normal(60, 20, size=n), 5, 100)
    prev_delay = np.clip(rng.exponential(8, size=n), 0, 120).round(0)
    turnaround = np.clip(20 + 0.4 * congestion + 0.5 * prev_delay + rng.normal(0, 5, size=n), 0, 100)
    rainfall = np.where(weather == "Rain", rng.uniform(2, 18, size=n), rng.uniform(0, 1.5, size=n))
    visibility = np.where(weather == "Fog", rng.uniform(0.5, 2.5, size=n), rng.uniform(7, 15, size=n))

    logit = -2.2 + 0.03 * congestion + 0.05 * prev_delay + 0.15 * rainfall - 0.1 * visibility
    prob = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.uniform(0, 1, size=n) < prob).astype(int)
    dep_delay = np.where(target == 1, rng.integers(16, 95, size=n), rng.integers(0, 14, size=n))

    return pd.DataFrame(
        {
            "Flight_Date": dates.strftime("%Y-%m-%d"),
            "Airline": airlines,
            "Flight_Number": [f"FL{1000 + i}" for i in range(n)],
            "Origin_Airport": origins,
            "Destination_Airport": dests,
            "Scheduled_Departure_Hour": hours,
            "Scheduled_Departure_Minute": minutes,
            "Day_of_Week": dates.day_of_week,
            "Month": dates.month,
            "Is_Weekend": (dates.day_of_week >= 5).astype(int),
            "Peak_Hour": np.isin(hours, [7, 8, 9, 17, 18, 19, 20]).astype(int),
            "Weather": weather,
            "Temperature_C": np.round(rng.uniform(14, 38, size=n), 1),
            "Humidity_pct": np.round(rng.uniform(30, 95, size=n), 1),
            "Wind_Speed_kmh": np.round(rng.uniform(1, 25, size=n), 1),
            "Visibility_km": np.round(visibility, 1),
            "Rainfall_mm": np.round(rainfall, 1),
            "Cloud_Cover_pct": np.round(rng.uniform(0, 100, size=n), 1),
            "Origin_Congestion_Index": np.round(congestion, 1),
            "Previous_Flight_Delay_Minutes": prev_delay,
            "Turnaround_Risk_Index": np.round(turnaround, 1),
            "Departure_Delay": dep_delay,
            "Delay_Target": target,
        }
    )
