"""Page 1: Executive Operations Dashboard (Historical Overview)."""

from __future__ import annotations

import streamlit as st

from src.eda.visualizations import EDAVisualizer
from src.ui.data_service import load_cached_dataset, render_missing_data_callout
from src.ui.styles import render_kpi_card, render_page_banner, render_section_header


def render() -> None:
    """Render Executive Dashboard displaying historical aviation KPIs and trends."""
    render_page_banner(
        title="Executive Operations Dashboard",
        subtitle="Historical Indian Domestic Flight Delay Overview (2023–2025) & Carrier/Hub Benchmarks",
        badge="HISTORICAL TELEMETRY OVERVIEW",
    )

    df = load_cached_dataset()
    if df is None:
        render_missing_data_callout()
        return

    st.markdown(
        """
        <div class="info-callout">
            <strong>Historical Telemetry vs. Model Predictions:</strong> All metrics and charts on this page reflect
            <strong>observed historical dataset records</strong> (150,000 flights). Live pre-departure model
            inference and SHAP attribution are available on the <em>Flight Delay Prediction</em> page.
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_flights = len(df)
    delayed_pct = float(df["Delay_Target"].mean() * 100.0)
    nondelayed_pct = 100.0 - delayed_pct
    n_airlines = int(df["Airline"].nunique())
    n_origins = int(df["Origin_Airport"].nunique())
    avg_dep_delay = float(df["Departure_Delay"].mean())

    airline_rates = df.groupby("Airline")["Delay_Target"].agg(["count", "mean"])
    top_delayed_airline = str(airline_rates["mean"].idxmax())
    top_delayed_airline_rate = float(airline_rates["mean"].max() * 100.0)

    airport_rates = df.groupby("Origin_Airport")["Delay_Target"].agg(["count", "mean"])
    top_delayed_airport = str(airport_rates["mean"].idxmax())
    top_delayed_airport_rate = float(airport_rates["mean"].max() * 100.0)
    top_delayed_airport_cnt = int(airport_rates.loc[top_delayed_airport, "count"])

    row1 = st.columns(4)
    with row1[0]:
        render_kpi_card("Total Historical Flights", f"{total_flights:,}", "Full dataset span", "")
    with row1[1]:
        render_kpi_card("Historical Delayed Share", f"{delayed_pct:.2f}%", f"{int(df['Delay_Target'].sum()):,} delayed flights", "red")
    with row1[2]:
        render_kpi_card("Historical Non-Delayed Share", f"{nondelayed_pct:.2f}%", f"{int((df['Delay_Target'] == 0).sum()):,} on-time flights", "green")
    with row1[3]:
        render_kpi_card("Avg Observed Departure Delay", f"{avg_dep_delay:.1f} min", "Across all recorded departures", "amber")

    st.write("")
    row2 = st.columns(4)
    with row2[0]:
        render_kpi_card("Airlines Tracked", f"{n_airlines}", "Domestic Indian carriers", "sky")
    with row2[1]:
        render_kpi_card("Origin Airports", f"{n_origins}", "Metro & regional stations", "sky")
    with row2[2]:
        render_kpi_card("Most Frequently Delayed Airline", top_delayed_airline, f"{top_delayed_airline_rate:.2f}% historical delay rate", "red")
    with row2[3]:
        render_kpi_card(
            "Highest-Delay Origin Airport",
            top_delayed_airport,
            f"{top_delayed_airport_rate:.2f}% across {top_delayed_airport_cnt:,} flights",
            "red",
        )

    render_section_header("Overall Delay Distribution & Class Balance")
    c1, c2 = st.columns((1.4, 1.0))
    with c1:
        st.plotly_chart(EDAVisualizer.plot_01_departure_delay_distribution(df), use_container_width=True)
    with c2:
        st.plotly_chart(EDAVisualizer.plot_02_delayed_vs_nondelayed(df), use_container_width=True)

    render_section_header("Monthly Delay Trends & Departure Time Patterns")
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(EDAVisualizer.plot_06_monthly_delay_trends(df), use_container_width=True)
    with c4:
        st.plotly_chart(EDAVisualizer.plot_08_departure_hour_analysis(df), use_container_width=True)

    render_section_header("Airline & Origin Airport Performance")
    c5, c6 = st.columns(2)
    with c5:
        st.plotly_chart(EDAVisualizer.plot_03_airline_delay_rate(df), use_container_width=True)
    with c6:
        st.plotly_chart(EDAVisualizer.plot_04_airport_delay_rate(df, top_n=15), use_container_width=True)
