"""Page 2: Live Flight Delay Prediction & Batch Scoring."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config.settings import get_settings
from src.data.validator import DatasetValidator
from src.models.explain import FlightDelayExplainer
from src.ui.data_service import (
    load_cached_dataset,
    load_cached_predictor,
    render_missing_model_callout,
)
from src.ui.styles import NAVY_PRIMARY, render_kpi_card, render_page_banner, render_section_header


def _build_probability_gauge(probability: float, threshold: float, color: str) -> go.Figure:
    """Create a clean aviation probability gauge indicator."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(probability * 100.0, 1),
            number={"suffix": "%", "font": {"size": 34, "color": NAVY_PRIMARY}},
            delta={"reference": round(threshold * 100.0, 1), "suffix": "% vs threshold"},
            title={"text": "Predicted Delay Probability", "font": {"size": 15, "color": NAVY_PRIMARY}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 30], "color": "#ECFDF5"},
                    {"range": [30, 55], "color": "#FFFBEB"},
                    {"range": [55, 75], "color": "#FFF7ED"},
                    {"range": [75, 100], "color": "#FEF2F2"},
                ],
                "threshold": {
                    "line": {"color": NAVY_PRIMARY, "width": 3},
                    "thickness": 0.85,
                    "value": round(threshold * 100.0, 1),
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=45, b=10), paper_bgcolor="#FFFFFF")
    return fig


def render() -> None:
    """Render single-flight prediction form with SHAP and batch CSV scoring."""
    render_page_banner(
        title="Flight Delay Prediction Engine",
        subtitle="Real-Time Pre-Departure Risk Scoring, SHAP Explanations & Batch Dispatch Scoring",
        badge="LIVE ML INFERENCE",
    )

    predictor = load_cached_predictor()
    if predictor is None:
        render_missing_model_callout()
        return

    meta = predictor.metadata
    defaults = meta.get("numeric_defaults", {})
    airlines = meta.get("airlines", ["IndiGo", "Air India", "Vistara", "SpiceJet", "Akasa Air"])
    origins = meta.get("origin_airports", ["DEL", "BOM", "BLR", "HYD", "MAA", "CCU"])
    dests = meta.get("destination_airports", ["BOM", "DEL", "BLR", "HYD", "MAA", "CCU"])
    weathers = meta.get("weather_categories", ["Clear/Partly Cloudy", "Rain", "Heavy Rain", "Cloudy"])

    tab_single, tab_batch = st.tabs(["Single Flight Prediction", "Batch CSV Prediction"])

    with tab_single:
        st.markdown(
            """
            <div class="info-callout">
                <strong>Pre-Departure Inference Integrity:</strong> Observed post-departure delay is never used as an input.
                If tactical turnaround metrics (<em>Previous Flight Delay</em> or <em>Turnaround Risk Index</em>) are not yet
                available at schedule time, mark them as <strong>Estimated</strong> below.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Operational estimate toggles outside submit so values update reactively
        est_col1, est_col2, est_col3 = st.columns(3)
        with est_col1:
            est_prev_delay = st.checkbox(
                "Previous Flight Delay unavailable (use estimate)",
                value=False,
                help="Check when predicting >3h ahead before inbound aircraft departure.",
            )
        with est_col2:
            est_turnaround = st.checkbox(
                "Turnaround Risk Index unavailable (use estimate)",
                value=False,
                help="Check when tactical turnaround telemetry is unavailable.",
            )
        with est_col3:
            threshold = st.slider(
                "Decision Threshold",
                min_value=0.10,
                max_value=0.90,
                value=float(predictor.default_threshold),
                step=0.01,
                help="Defaults to out-of-fold validation optimal threshold.",
            )

        with st.form("flight_prediction_form"):
            render_section_header("1. Flight & Route Schedule")
            r1c1, r1c2, r1c3, r1c4 = st.columns(4)
            with r1c1:
                airline = st.selectbox("Airline", options=airlines, index=0)
            with r1c2:
                flight_number = st.text_input("Flight Number (Optional ID)", value="IN8723")
            with r1c3:
                origin = st.selectbox("Origin Airport", options=origins, index=origins.index("BOM") if "BOM" in origins else 0)
            with r1c4:
                dest_default = dests.index("DEL") if "DEL" in dests else (1 if len(dests) > 1 else 0)
                destination = st.selectbox("Destination Airport", options=dests, index=dest_default)

            r2c1, r2c2, r2c3, r2c4 = st.columns(4)
            with r2c1:
                flight_date = st.date_input("Flight Date", value=date(2025, 11, 20))
            with r2c2:
                dep_hour = st.number_input("Departure Hour (0–23)", min_value=0, max_value=23, value=19, step=1)
            with r2c3:
                dep_minute = st.number_input("Departure Minute (0–59)", min_value=0, max_value=59, value=30, step=1)
            with r2c4:
                derived_dow = flight_date.weekday()
                day_of_week = st.selectbox(
                    "Day of Week (0=Mon .. 6=Sun)",
                    options=list(range(7)),
                    index=derived_dow,
                    format_func=lambda d: f"{d} ({['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][d]})",
                )

            r3c1, r3c2, r3c3 = st.columns(3)
            with r3c1:
                month = st.number_input("Month (1–12)", min_value=1, max_value=12, value=flight_date.month, step=1)
            with r3c2:
                is_weekend = st.selectbox(
                    "Weekend Indicator",
                    options=[0, 1],
                    index=1 if day_of_week >= 5 else 0,
                    format_func=lambda v: "1 – Weekend" if v == 1 else "0 – Weekday",
                )
            with r3c3:
                default_peak = 1 if dep_hour in {7, 8, 9, 10, 17, 18, 19, 20, 21} else 0
                peak_hour = st.selectbox(
                    "Peak-Hour Indicator",
                    options=[0, 1],
                    index=default_peak,
                    format_func=lambda v: "1 – Peak Traffic Bank" if v == 1 else "0 – Off-Peak",
                )

            render_section_header("2. Meteorological & Runway Visibility Conditions")
            w1, w2, w3, w4 = st.columns(4)
            with w1:
                weather = st.selectbox("Weather Category", options=weathers, index=0)
            with w2:
                temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=55.0, value=float(defaults.get("Temperature_C", 27.0)), step=0.5)
            with w3:
                humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=float(defaults.get("Humidity_pct", 56.0)), step=1.0)
            with w4:
                wind_speed = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=150.0, value=float(defaults.get("Wind_Speed_kmh", 6.0)), step=0.5)

            w5, w6, w7 = st.columns(3)
            with w5:
                visibility = st.number_input("Visibility (km)", min_value=0.1, max_value=30.0, value=float(defaults.get("Visibility_km", 10.9)), step=0.2)
            with w6:
                rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=250.0, value=float(defaults.get("Rainfall_mm", 0.6)), step=0.5)
            with w7:
                cloud_cover = st.number_input("Cloud Cover (%)", min_value=0.0, max_value=100.0, value=float(defaults.get("Cloud_Cover_pct", 25.0)), step=1.0)

            render_section_header("3. Airport Congestion & Turnaround Operations")
            o1, o2, o3 = st.columns(3)
            with o1:
                congestion_index = st.slider(
                    "Origin Airport Congestion Index (0–100)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(defaults.get("Origin_Congestion_Index", 72.7)),
                    step=0.5,
                )
            with o2:
                prev_label = "Previous Flight Delay (min) [ESTIMATED]" if est_prev_delay else "Previous Flight Delay (min)"
                prev_delay_default = float(defaults.get("Previous_Flight_Delay_Minutes", 4.0))
                previous_delay = st.number_input(
                    prev_label,
                    min_value=0.0,
                    max_value=600.0,
                    value=prev_delay_default,
                    step=1.0,
                )
            with o3:
                turn_label = "Turnaround Risk Index (0–100) [ESTIMATED]" if est_turnaround else "Turnaround Risk Index (0–100)"
                turn_default = float(defaults.get("Turnaround_Risk_Index", 35.7))
                turnaround_risk = st.number_input(
                    turn_label,
                    min_value=0.0,
                    max_value=100.0,
                    value=turn_default,
                    step=0.5,
                )

            save_to_history = st.checkbox("Log prediction to SQLite Prediction History", value=True)
            submitted = st.form_submit_button("PREDICT FLIGHT DELAY", type="primary", use_container_width=True)

        if submitted:
            if origin == destination:
                st.error("Validation Error: Origin Airport and Destination Airport cannot be the same.")
                return

            estimated_fields: List[str] = []
            if est_prev_delay:
                estimated_fields.append("Previous_Flight_Delay_Minutes")
            if est_turnaround:
                estimated_fields.append("Turnaround_Risk_Index")

            payload: Dict[str, Any] = {
                "Flight_Date": flight_date.strftime("%Y-%m-%d"),
                "Airline": airline,
                "Flight_Number": flight_number.strip() or "N/A",
                "Origin_Airport": origin,
                "Destination_Airport": destination,
                "Scheduled_Departure_Hour": int(dep_hour),
                "Scheduled_Departure_Minute": int(dep_minute),
                "Day_of_Week": int(day_of_week),
                "Month": int(month),
                "Is_Weekend": int(is_weekend),
                "Peak_Hour": int(peak_hour),
                "Weather": weather,
                "Temperature_C": float(temperature),
                "Humidity_pct": float(humidity),
                "Wind_Speed_kmh": float(wind_speed),
                "Visibility_km": float(visibility),
                "Rainfall_mm": float(rainfall),
                "Cloud_Cover_pct": float(cloud_cover),
                "Origin_Congestion_Index": float(congestion_index),
                "Previous_Flight_Delay_Minutes": float(previous_delay),
                "Turnaround_Risk_Index": float(turnaround_risk),
            }

            try:
                with st.spinner("Running preprocessing pipeline, model inference, and SHAP attribution..."):
                    result = predictor.predict_single(
                        payload,
                        threshold=threshold,
                        persist=save_to_history,
                        estimated_fields=estimated_fields,
                    )
            except ValueError as exc:
                st.error(f"Input validation failed: {exc}")
                return

            st.success(
                f"Prediction completed (ID: `{result.prediction_id[:8]}...`) using {result.model_name} v{result.model_version}."
            )
            if result.estimated_fields:
                st.warning(
                    f"Estimated operational inputs used: {', '.join(result.estimated_fields)}. "
                    "Re-score when real-time tail/turnaround telemetry becomes available."
                )

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                accent = "red" if result.predicted_delay == 1 else "green"
                render_kpi_card("Predicted Class", result.prediction_label, f"Threshold >= {result.decision_threshold:.2f}", accent)
            with k2:
                render_kpi_card("Delay Probability", f"{result.delay_probability * 100:.1f}%", f"Model {result.model_name}", "sky")
            with k3:
                render_kpi_card("Risk Category", result.risk_category, "Stratified risk tier", "amber")
            with k4:
                render_kpi_card("Confidence Margin", result.confidence_level, "Relative to decision cutoff", "")

            g_col, info_col = st.columns((1.0, 1.3))
            with g_col:
                st.plotly_chart(
                    _build_probability_gauge(result.delay_probability, result.decision_threshold, result.risk_color),
                    use_container_width=True,
                )
            with info_col:
                st.markdown("#### Qualified Model Confidence & Domain Impact")
                st.info(result.confidence_note)
                exp = result.explanation
                st.write(f"- **Weather Effect:** {exp['weather_narrative']}")
                st.write(f"- **Airport Congestion Effect:** {exp['congestion_narrative']}")
                st.write(f"- **Previous Operational Delays:** {exp['operational_narrative']}")

            render_section_header("SHAP Local Feature Explanation (Model Attribution)")
            st.caption(exp["disclaimer"])
            st.plotly_chart(
                FlightDelayExplainer.plot_local_waterfall_plotly(
                    exp,
                    top_n=12,
                    title=f"Top Feature Contributions – {airline} {origin} → {destination}",
                ),
                use_container_width=True,
            )

            d_inc, d_dec = st.columns(2)
            with d_inc:
                st.markdown("**Features Increasing Delay Risk**")
                inc_df = pd.DataFrame(exp["increasing_drivers"])
                if inc_df.empty:
                    st.write("No positive risk-increasing contributions.")
                else:
                    st.dataframe(inc_df[["feature", "shap_value", "domain"]], use_container_width=True, hide_index=True)
            with d_dec:
                st.markdown("**Features Reducing Delay Risk**")
                dec_df = pd.DataFrame(exp["reducing_drivers"])
                if dec_df.empty:
                    st.write("No negative risk-reducing contributions.")
                else:
                    st.dataframe(dec_df[["feature", "shap_value", "domain"]], use_container_width=True, hide_index=True)

            render_section_header("Suggested Operational Considerations")
            for note in result.operational_considerations:
                st.markdown(f"- {note}")

    with tab_batch:
        st.markdown("Upload a pre-departure CSV matching the required flight schema for bulk delay scoring.")
        raw_df = load_cached_dataset()
        cfg = get_settings()
        if raw_df is not None:
            template_cols = ["Flight_Number"] + list(cfg.prediction_required_columns)
            sample_template = raw_df[template_cols].head(10)
            st.download_button(
                label="Download Sample Batch Input CSV (10 Rows, No Leakage Columns)",
                data=sample_template.to_csv(index=False).encode("utf-8"),
                file_name="aeropredict_batch_template.csv",
                mime="text/csv",
            )

        uploaded = st.file_uploader("Upload Batch Flights CSV", type=["csv"])
        batch_thr = st.slider(
            "Batch Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(predictor.default_threshold),
            step=0.01,
            key="batch_threshold",
        )
        persist_batch = st.checkbox("Save batch predictions to SQLite Prediction History", value=False)

        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                val_report = DatasetValidator(settings=cfg).validate_inference_dataframe(batch_df)
                if val_report.warnings:
                    for w in val_report.warnings:
                        st.warning(w)
                if not val_report.passed:
                    st.error(f"Batch CSV validation failed: {'; '.join(val_report.errors)}")
                else:
                    with st.spinner(f"Scoring {len(batch_df):,} flights..."):
                        scored_df, _ = predictor.predict_batch(
                            batch_df,
                            threshold=batch_thr,
                            persist=persist_batch,
                        )
                    st.success(f"Successfully scored {len(scored_df):,} flights.")
                    b1, b2, b3 = st.columns(3)
                    with b1:
                        render_kpi_card("Batch Flights", f"{len(scored_df):,}")
                    with b2:
                        delayed_n = int(scored_df["Predicted_Delay_Class"].sum())
                        render_kpi_card("Predicted Delayed", f"{delayed_n:,}", f"{delayed_n / max(len(scored_df), 1):.1%}", "red")
                    with b3:
                        mean_p = float(scored_df["Delay_Probability"].mean())
                        render_kpi_card("Mean Delay Probability", f"{mean_p:.1%}", "Across uploaded batch", "sky")

                    st.dataframe(scored_df.head(200), use_container_width=True)
                    st.download_button(
                        label="Download Scored Predictions CSV",
                        data=scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="aeropredict_batch_predictions.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Error processing batch CSV: {exc}")
