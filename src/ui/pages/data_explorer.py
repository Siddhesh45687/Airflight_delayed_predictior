"""Page 9: Interactive Data Explorer & Compatible CSV Validator."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config.settings import get_settings
from src.data.validator import DatasetValidator
from src.ui.data_service import (
    apply_analytics_filters,
    load_cached_dataset,
    render_missing_data_callout,
)
from src.ui.styles import render_kpi_card, render_page_banner, render_section_header


def render() -> None:
    """Render dataset preview, search, descriptive stats, downloads & CSV validation."""
    render_page_banner(
        title="Aviation Data Explorer & Validator",
        subtitle="Filter Historical Records, Search Flight Numbers, Inspect Statistics & Validate External CSVs",
        badge="DATA EXPLORATION & SCHEMA AUDIT",
    )

    df = load_cached_dataset()
    if df is None:
        render_missing_data_callout()
        return

    tab_explore, tab_upload = st.tabs(["Explore Historical Dataset", "Upload & Validate External CSV"])

    with tab_explore:
        filtered = apply_analytics_filters(df, key_prefix="explorer")
        search_flight = st.text_input("Search Flight Number or Airport Code (exact or partial)", value="")
        if search_flight.strip():
            q = search_flight.strip().upper()
            filtered = filtered[
                filtered["Flight_Number"].astype(str).str.upper().str.contains(q, na=False)
                | filtered["Origin_Airport"].astype(str).str.upper().str.contains(q, na=False)
                | filtered["Destination_Airport"].astype(str).str.upper().str.contains(q, na=False)
            ]

        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("Matching Rows", f"{len(filtered):,}", f"of {len(df):,} total")
        with k2:
            rate = float(filtered["Delay_Target"].mean() * 100.0) if not filtered.empty else 0.0
            render_kpi_card("Subset Delay Rate", f"{rate:.2f}%", accent="red")
        with k3:
            mean_d = float(filtered["Departure_Delay"].mean()) if not filtered.empty else 0.0
            render_kpi_card("Subset Mean Observed Delay", f"{mean_d:.1f} min", accent="amber")

        if filtered.empty:
            st.warning("No records match your search/filters.")
        else:
            render_section_header("Dataset Preview (Top 250 Rows)")
            preview_n = st.slider("Rows to display", min_value=20, max_value=500, value=100, step=20)
            st.dataframe(filtered.head(preview_n), use_container_width=True, hide_index=True)

            st.download_button(
                label="Download Filtered Dataset CSV (capped at 50,000 rows for browser export)",
                data=filtered.head(50000).to_csv(index=False).encode("utf-8"),
                file_name="aeropredict_filtered_flights.csv",
                mime="text/csv",
            )

            render_section_header("Descriptive Statistics")
            st.dataframe(filtered.describe().T.round(3), use_container_width=True)

    with tab_upload:
        st.info(
            "Upload a compatible CSV to validate schema, data types, bounds, and descriptive stats. "
            "Uploading data here never automatically retrains the production model."
        )
        uploaded = st.file_uploader("Upload Compatible Flight CSV", type=["csv"], key="explorer_upload")
        if uploaded is not None:
            try:
                ext_df = pd.read_csv(uploaded)
                cfg = get_settings()
                validator = DatasetValidator(settings=cfg)
                if set(cfg.expected_columns).issubset(ext_df.columns):
                    report = validator.validate_raw_dataset(ext_df)
                    mode_label = "Full 23-Column Schema Validation"
                else:
                    report = validator.validate_inference_dataframe(ext_df)
                    mode_label = "Pre-Departure Prediction Schema Validation"

                st.subheader(mode_label)
                if report.passed:
                    st.success(f"Validation PASSED for {report.row_count:,} rows and {report.column_count} columns.")
                else:
                    st.error("Validation FAILED:")
                    for err in report.errors:
                        st.markdown(f"- {err}")
                for w in report.warnings:
                    st.warning(w)

                st.dataframe(ext_df.head(100), use_container_width=True)
                st.dataframe(ext_df.describe().T.round(3), use_container_width=True)
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV: {exc}")
