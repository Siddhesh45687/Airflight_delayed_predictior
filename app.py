"""AeroPredict AI – Intelligent Flight Operations Dashboard Entry Point."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import get_settings
from src.ui.pages import (
    airline_intelligence,
    airport_intelligence,
    data_explorer,
    executive_dashboard,
    flight_analytics,
    flight_prediction,
    model_intelligence,
    prediction_history,
    settings_page,
    weather_impact,
)
from src.ui.styles import inject_custom_css

PAGES = {
    "Executive Dashboard": executive_dashboard,
    "Flight Delay Prediction": flight_prediction,
    "Flight Analytics": flight_analytics,
    "Airport Intelligence": airport_intelligence,
    "Airline Intelligence": airline_intelligence,
    "Weather Impact Analysis": weather_impact,
    "Model Intelligence": model_intelligence,
    "Prediction History": prediction_history,
    "Data Explorer": data_explorer,
    "Settings": settings_page,
}


def main() -> None:
    """Configure Streamlit app shell, sidebar navigation, and render active page."""
    st.set_page_config(
        page_title="AeroPredict AI – Intelligent Flight Operations Dashboard",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    get_settings()
    inject_custom_css()

    with st.sidebar:
        st.markdown("## ✈️ AeroPredict AI")
        st.caption("Indian Aviation Analytics & Delay Risk Control Center")
        st.markdown("---")
        selected_page = st.radio(
            "Operations Navigation",
            options=list(PAGES.keys()),
            index=0,
        )
        st.markdown("---")
        st.caption(
            "Pre-departure inference strictly excludes post-departure telemetry (`Departure_Delay`)."
        )

    PAGES[selected_page].render()


if __name__ == "__main__":
    main()
