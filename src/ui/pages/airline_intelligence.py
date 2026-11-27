"""Page 5: Airline Intelligence & Carrier Benchmarking."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.eda.visualizations import EDAVisualizer, _apply_aero_layout
from src.ui.data_service import load_cached_dataset, render_missing_data_callout
from src.ui.styles import PLOTLY_COLORS, render_kpi_card, render_page_banner, render_section_header


def render() -> None:
    """Render Airline comparison, delay rates, average delay, and market volume."""
    render_page_banner(
        title="Airline Intelligence & Carrier Performance",
        subtitle="Carrier-Wise Delay Benchmarking, Observed Departure Delays & Fleet Schedule Distribution",
        badge="CARRIER PERFORMANCE",
    )

    df = load_cached_dataset()
    if df is None:
        render_missing_data_callout()
        return

    agg = (
        df.groupby("Airline", as_index=False)
        .agg(
            flights=("Delay_Target", "count"),
            delayed_flights=("Delay_Target", "sum"),
            delay_rate=("Delay_Target", "mean"),
            avg_dep_delay=("Departure_Delay", "mean"),
            median_dep_delay=("Departure_Delay", "median"),
            avg_turnaround_risk=("Turnaround_Risk_Index", "mean"),
            avg_prev_delay=("Previous_Flight_Delay_Minutes", "mean"),
        )
        .sort_values("delay_rate", ascending=False)
        .reset_index(drop=True)
    )
    agg["delay_pct"] = (agg["delay_rate"] * 100.0).round(2)
    agg["flight_share_pct"] = (100.0 * agg["flights"] / len(df)).round(2)
    agg.index = agg.index + 1

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        top_vol = agg.sort_values("flights", ascending=False).iloc[0]
        render_kpi_card("Largest Carrier by Volume", str(top_vol["Airline"]), f"{int(top_vol['flights']):,} flights ({top_vol['flight_share_pct']:.1f}%)", "sky")
    with c2:
        worst = agg.iloc[0]
        render_kpi_card("Highest Delay Rate Carrier", str(worst["Airline"]), f"{worst['delay_pct']:.2f}% delayed", "red")
    with c3:
        best = agg.iloc[-1]
        render_kpi_card("Lowest Delay Rate Carrier", str(best["Airline"]), f"{best['delay_pct']:.2f}% delayed", "green")
    with c4:
        worst_min = agg.sort_values("avg_dep_delay", ascending=False).iloc[0]
        render_kpi_card("Highest Avg Delay (min)", str(worst_min["Airline"]), f"{worst_min['avg_dep_delay']:.1f} min mean delay", "amber")

    render_section_header("Airline Delay Rate & Flight Distribution")
    r1a, r1b = st.columns(2)
    with r1a:
        st.plotly_chart(EDAVisualizer.plot_03_airline_delay_rate(df), use_container_width=True)
    with r1b:
        dist_fig = px.pie(
            agg,
            names="Airline",
            values="flights",
            hole=0.48,
            color_discrete_sequence=PLOTLY_COLORS,
        )
        dist_fig.update_traces(textinfo="label+percent")
        _apply_aero_layout(dist_fig, "Historical Flight Volume Distribution Across Carriers")
        st.plotly_chart(dist_fig, use_container_width=True)

    render_section_header("Historical Average Delay & Peak-Hour Exposure")
    r2a, r2b = st.columns(2)
    with r2a:
        avg_bar = px.bar(
            agg.sort_values("avg_dep_delay", ascending=True),
            x="avg_dep_delay",
            y="Airline",
            orientation="h",
            color="avg_dep_delay",
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            text=agg.sort_values("avg_dep_delay", ascending=True)["avg_dep_delay"].map(lambda v: f"{v:.1f} min"),
            labels={"avg_dep_delay": "Average Observed Departure Delay (min)", "Airline": "Airline"},
        )
        avg_bar.update_coloraxes(showscale=False)
        _apply_aero_layout(avg_bar, "Historical Average Observed Departure Delay by Airline")
        st.plotly_chart(avg_bar, use_container_width=True)
    with r2b:
        pk_df = (
            df.groupby(["Airline", "Peak_Hour"], as_index=False)["Delay_Target"]
            .mean()
            .assign(Delay_Pct=lambda d: (d["Delay_Target"] * 100.0).round(2))
        )
        pk_df["Bank"] = pk_df["Peak_Hour"].map({0: "Off-Peak", 1: "Peak Hour"})
        pk_fig = px.bar(
            pk_df,
            x="Airline",
            y="Delay_Pct",
            color="Bank",
            barmode="group",
            color_discrete_map={"Off-Peak": "#0077B6", "Peak Hour": "#EF4444"},
            labels={"Delay_Pct": "Delay Percentage (%)"},
        )
        _apply_aero_layout(pk_fig, "Airline Delay Rate: Peak vs. Off-Peak Banks")
        st.plotly_chart(pk_fig, use_container_width=True)

    render_section_header("Airline Performance Ranking Table")
    st.dataframe(
        agg[["Airline", "flights", "flight_share_pct", "delay_pct", "avg_dep_delay", "median_dep_delay", "avg_turnaround_risk", "avg_prev_delay"]].round(2),
        use_container_width=True,
    )
