"""Page 8: Prediction History, Outcome Tracking & SQLite Governance."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.eda.visualizations import _apply_aero_layout
from src.monitoring.mlops import compute_prediction_distribution, evaluate_observed_outcomes
from src.ui.data_service import get_db_manager
from src.ui.styles import render_kpi_card, render_page_banner, render_section_header


def render() -> None:
    """Render SQLite Prediction History with search, filtering, outcome recording & delete."""
    render_page_banner(
        title="Prediction History & Outcome Ledger",
        subtitle="Audit Pre-Departure Model Predictions, Record Actual Outcomes & Manage SQLite History",
        badge="SQLITE PREDICTION LEDGER",
    )

    st.markdown(
        """
        <div class="info-callout">
            <strong>Predictions vs. Actual Outcomes:</strong> Columns <code>predicted_delay</code> and
            <code>delay_probability</code> capture pre-departure model estimates at inference time.
            The <code>actual_outcome</code> column remains empty until post-departure ground truth is explicitly recorded below.
        </div>
        """,
        unsafe_allow_html=True,
    )

    db = get_db_manager()
    all_hist = db.fetch_prediction_history(limit=2000)

    if all_hist.empty:
        st.info(
            "No predictions recorded in SQLite yet. Run a prediction on the *Flight Delay Prediction* page to populate this ledger."
        )
        return

    dist_stats = compute_prediction_distribution(all_hist)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Logged Predictions", f"{dist_stats['total_predictions']:,}")
    with k2:
        render_kpi_card("Predicted Delayed", f"{dist_stats['predicted_delayed_count']:,}", f"{dist_stats['predicted_delayed_pct']:.1f}%", "red")
    with k3:
        mean_p = dist_stats["mean_probability"] or 0.0
        render_kpi_card("Mean Delay Probability", f"{mean_p * 100:.1f}%", "Across logged predictions", "sky")
    with k4:
        obs_eval = evaluate_observed_outcomes(all_hist)
        render_kpi_card("Actual Outcomes Recorded", f"{obs_eval['labeled_count']:,}", "Post-departure feedback", "green")

    render_section_header("Search & Filter Logged Predictions")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        search_txt = st.text_input("Search (ID, Flight #, Airline, Airport)", value="")
    with f2:
        airlines = ["All"] + sorted(all_hist["airline"].dropna().unique().tolist())
        sel_air = st.selectbox("Airline", options=airlines)
    with f3:
        origins = ["All"] + sorted(all_hist["origin_airport"].dropna().unique().tolist())
        sel_orig = st.selectbox("Origin Airport", options=origins)
    with f4:
        pred_opt = st.selectbox("Predicted Class", options=["All", "Delayed (1)", "Not Delayed (0)"])

    pred_val = 1 if pred_opt == "Delayed (1)" else (0 if pred_opt == "Not Delayed (0)" else None)
    filtered = db.fetch_prediction_history(
        airline=sel_air,
        origin_airport=sel_orig,
        predicted_delay=pred_val,
        search_text=search_txt,
        limit=1000,
    )

    display_cols = [
        "prediction_id",
        "prediction_timestamp",
        "flight_number",
        "airline",
        "origin_airport",
        "destination_airport",
        "flight_date",
        "scheduled_departure_time",
        "predicted_delay",
        "delay_probability",
        "risk_category",
        "model_version",
        "actual_outcome",
        "outcome_recorded_at",
    ]
    avail_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(filtered[avail_cols], use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Filtered Prediction History CSV",
        data=filtered[avail_cols].to_csv(index=False).encode("utf-8"),
        file_name="aeropredict_prediction_history.csv",
        mime="text/csv",
    )

    if len(filtered) >= 2:
        render_section_header("Logged Prediction Probability Distribution")
        hist_fig = px.histogram(
            filtered,
            x="delay_probability",
            color="risk_category",
            nbins=20,
            labels={"delay_probability": "Predicted Delay Probability", "risk_category": "Risk Tier"},
        )
        _apply_aero_layout(hist_fig, "Distribution of Logged Delay Probabilities", height=360)
        st.plotly_chart(hist_fig, use_container_width=True)

    render_section_header("Record Observed Actual Outcome (Post-Departure Feedback)")
    with st.form("record_outcome_form"):
        oc1, oc2 = st.columns(2)
        with oc1:
            pid_choice = st.selectbox(
                "Prediction ID",
                options=all_hist["prediction_id"].tolist(),
                format_func=lambda pid: f"{pid[:8]}... | "
                f"{all_hist.loc[all_hist['prediction_id']==pid, 'airline'].values[0]} "
                f"{all_hist.loc[all_hist['prediction_id']==pid, 'origin_airport'].values[0]}→"
                f"{all_hist.loc[all_hist['prediction_id']==pid, 'destination_airport'].values[0]}",
            )
        with oc2:
            actual_cls = st.selectbox(
                "Actual Observed Departure Status",
                options=[1, 0],
                format_func=lambda v: "1 – Delayed" if v == 1 else "0 – On-Time / Not Delayed",
            )
        if st.form_submit_button("Save Observed Outcome"):
            if db.record_actual_outcome(pid_choice, int(actual_cls)):
                st.success(f"Updated observed outcome for `{pid_choice[:8]}...`.")
                st.rerun()
            else:
                st.error("Failed to update prediction record.")

    if not obs_eval["sufficient_data"]:
        st.info(obs_eval["message"])
    else:
        st.success(obs_eval["message"])
        st.json(obs_eval)

    render_section_header("Delete Prediction History")
    with st.expander("Danger Zone – Clear SQLite Prediction History"):
        confirm_del = st.checkbox("I confirm I want to permanently delete all stored prediction history records.")
        if st.button("Delete All Prediction History", disabled=not confirm_del):
            removed = db.delete_predictions(None)
            st.warning(f"Deleted {removed} prediction records from SQLite.")
            st.rerun()
