"""Page 3: Interactive Flight Analytics."""

from __future__ import annotations

import streamlit as st

from src.eda.visualizations import EDAVisualizer
from src.ui.data_service import (
    apply_analytics_filters,
    load_cached_dataset,
    render_missing_data_callout,
)
from src.ui.styles import render_kpi_card, render_page_banner, render_section_header


def render() -> None:
    """Render interactive multi-dimensional historical flight analytics."""
    render_page_banner(
        title="Flight Operations Analytics",
        subtitle="Filterable Route, Temporal, Carrier, and Origin-Destination Delay Exploration",
        badge="INTERACTIVE ANALYTICS",
    )

    df = load_cached_dataset()
    if df is None:
        render_missing_data_callout()
        return

    filtered = apply_analytics_filters(df, key_prefix="analytics")
    if filtered.empty:
        st.warning("No records match your current filter selection. Broaden your filter criteria.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Filtered Flights", f"{len(filtered):,}")
    with c2:
        render_kpi_card("Delay Rate", f"{filtered['Delay_Target'].mean() * 100:.2f}%", accent="red")
    with c3:
        render_kpi_card("Avg Observed Delay", f"{filtered['Departure_Delay'].mean():.1f} min", accent="amber")
    with c4:
        render_kpi_card("Unique Routes", f"{(filtered['Origin_Airport'] + '-' + filtered['Destination_Airport']).nunique():,}", accent="sky")

    render_section_header("Airline & Origin Airport Performance")
    r1a, r1b = st.columns(2)
    with r1a:
        st.plotly_chart(EDAVisualizer.plot_03_airline_delay_rate(filtered), use_container_width=True)
    with r1b:
        st.plotly_chart(EDAVisualizer.plot_04_airport_delay_rate(filtered, top_n=18), use_container_width=True)

    render_section_header("Route-Level & Origin-Destination Analysis")
    r2a, r2b = st.columns(2)
    with r2a:
        st.plotly_chart(EDAVisualizer.plot_20_route_delay_distribution(filtered, top_n=20), use_container_width=True)
    with r2b:
        st.plotly_chart(EDAVisualizer.plot_05_origin_vs_destination_heatmap(filtered, top_airports=12), use_container_width=True)

    render_section_header("Monthly, Weekly & Departure-Hour Trends")
    r3a, r3b = st.columns(2)
    with r3a:
        st.plotly_chart(EDAVisualizer.plot_06_monthly_delay_trends(filtered), use_container_width=True)
    with r3b:
        st.plotly_chart(EDAVisualizer.plot_07_day_of_week_analysis(filtered), use_container_width=True)

    r4a, r4b = st.columns(2)
    with r4a:
        st.plotly_chart(EDAVisualizer.plot_08_departure_hour_analysis(filtered), use_container_width=True)
    with r4b:
        st.plotly_chart(EDAVisualizer.plot_09_peak_vs_nonpeak(filtered), use_container_width=True)
