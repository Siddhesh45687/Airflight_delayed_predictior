"""Page 6: Weather Impact Analysis (Historical & Model Sensitivity)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.eda.visualizations import EDAVisualizer, NAVY, RED, SKY, _apply_aero_layout
from src.features.engineering import sanitize_model_inputs
from src.ui.data_service import (
    load_cached_dataset,
    load_cached_predictor,
    render_missing_data_callout,
)
from src.ui.styles import render_page_banner, render_section_header


def render() -> None:
    """Render weather variable analysis across historical delays and trained model sensitivity."""
    render_page_banner(
        title="Weather Impact Intelligence",
        subtitle="Meteorological Risk Patterns Across Rainfall, Visibility, Wind, Temperature, Humidity & Cloud Cover",
        badge="METEOROLOGICAL ANALYTICS",
    )

    df = load_cached_dataset()
    if df is None:
        render_missing_data_callout()
        return

    st.markdown(
        """
        <div class="info-callout">
            <strong>Correlation vs. Causation Notice:</strong> Weather patterns shown below reflect historical associations
            in the dataset and learned model sensitivities. High airport congestion and turnaround cascading often co-occur
            during severe weather; statistical correlation alone does not prove isolated direct causation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_header("Weather Category, Rainfall & Visibility Impact")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(EDAVisualizer.plot_10_weather_impact(df), use_container_width=True)
    with c2:
        st.plotly_chart(EDAVisualizer.plot_11_rainfall_vs_delay(df), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(EDAVisualizer.plot_12_visibility_vs_delay(df), use_container_width=True)
    with c4:
        st.plotly_chart(EDAVisualizer.plot_14_wind_speed_vs_delay(df), use_container_width=True)

    render_section_header("Humidity, Temperature & Cloud Cover Profiles")
    c5, c6 = st.columns(2)
    with c5:
        st.plotly_chart(EDAVisualizer.plot_13_humidity_vs_delay(df), use_container_width=True)
    with c6:
        temp_fig = EDAVisualizer._binned_delay_chart(
            df,
            col="Temperature_C",
            bins=[0, 18, 24, 30, 36, 60],
            labels=["<=18°C", "18–24°C", "24–30°C", "30–36°C", ">36°C"],
            title="Ambient Temperature vs. Delay Percentage",
            x_title="Temperature Bin (°C)",
            bar_color="#F59E0B",
        )
        st.plotly_chart(temp_fig, use_container_width=True)

    cloud_fig = EDAVisualizer._binned_delay_chart(
        df,
        col="Cloud_Cover_pct",
        bins=[-0.01, 15, 30, 50, 75, 100.1],
        labels=["0–15%", "15–30%", "30–50%", "50–75%", "75–100%"],
        title="Cloud Cover Percentage vs. Delay Percentage",
        x_title="Cloud Cover Bin (%)",
        bar_color="#1D4E89",
    )
    st.plotly_chart(cloud_fig, use_container_width=True)

    # Model prediction sensitivity to weather (when trained model is available)
    predictor = load_cached_predictor()
    if predictor is not None:
        render_section_header("Trained Model Weather Sensitivity Curve (Partial-Dependence Style Sweep)")
        meta = predictor.metadata
        defaults = meta.get("numeric_defaults", {})
        s1, s2 = st.columns(2)
        with s1:
            sweep_airline = st.selectbox("Reference Airline", options=meta.get("airlines", ["IndiGo"]), index=0, key="w_air")
        with s2:
            sweep_origin = st.selectbox(
                "Reference Origin Airport",
                options=meta.get("origin_airports", ["BOM"]),
                index=meta.get("origin_airports", ["BOM"]).index("BOM") if "BOM" in meta.get("origin_airports", []) else 0,
                key="w_orig",
            )

        rain_grid = np.linspace(0.0, 25.0, 26)
        base_row = {
            "Flight_Date": "2025-07-15",
            "Airline": sweep_airline,
            "Origin_Airport": sweep_origin,
            "Destination_Airport": "DEL" if sweep_origin != "DEL" else "BOM",
            "Scheduled_Departure_Hour": 18,
            "Scheduled_Departure_Minute": 30,
            "Day_of_Week": 1,
            "Month": 7,
            "Is_Weekend": 0,
            "Peak_Hour": 1,
            "Weather": "Rain",
            "Temperature_C": float(defaults.get("Temperature_C", 27.0)),
            "Humidity_pct": float(defaults.get("Humidity_pct", 70.0)),
            "Wind_Speed_kmh": float(defaults.get("Wind_Speed_kmh", 8.0)),
            "Visibility_km": float(defaults.get("Visibility_km", 9.5)),
            "Rainfall_mm": 0.0,
            "Cloud_Cover_pct": float(defaults.get("Cloud_Cover_pct", 45.0)),
            "Origin_Congestion_Index": float(defaults.get("Origin_Congestion_Index", 72.0)),
            "Previous_Flight_Delay_Minutes": float(defaults.get("Previous_Flight_Delay_Minutes", 4.0)),
            "Turnaround_Risk_Index": float(defaults.get("Turnaround_Risk_Index", 35.7)),
        }
        sweep_df = pd.DataFrame([{**base_row, "Rainfall_mm": float(r), "Weather": "Clear/Partly Cloudy" if r == 0 else ("Heavy Rain" if r >= 10 else "Rain")} for r in rain_grid])
        X_sweep = predictor.preprocessor.transform(sanitize_model_inputs(sweep_df))
        probs = predictor.model.predict_proba(X_sweep)[:, 1] * 100.0

        sens_fig = go.Figure(
            go.Scatter(
                x=rain_grid,
                y=probs,
                mode="lines+markers",
                line=dict(color=RED, width=3),
                marker=dict(color=NAVY, size=6),
                hovertemplate="Rainfall: %{x:.1f} mm<br>Predicted Delay Prob: %{y:.2f}%<extra></extra>",
            )
        )
        sens_fig.update_xaxes(title_text="Simulated Rainfall (mm), Other Features Held Constant")
        sens_fig.update_yaxes(title_text="Predicted Delay Probability (%)")
        _apply_aero_layout(sens_fig, f"Model Sensitivity to Rainfall ({sweep_airline}, Origin={sweep_origin}, Peak Bank)")
        st.plotly_chart(sens_fig, use_container_width=True)
