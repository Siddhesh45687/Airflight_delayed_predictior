"""Page 4: Airport Intelligence & Congestion Analytics."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.eda.visualizations import EDAVisualizer, _apply_aero_layout
from src.ui.data_service import load_cached_dataset, render_missing_data_callout
from src.ui.styles import render_kpi_card, render_page_banner, render_section_header


def render() -> None:
    """Render Airport Intelligence comparison, congestion, and weather impact."""
    render_page_banner(
        title="Airport Intelligence & Station Congestion",
        subtitle="Hub vs. Regional Delay Benchmarking, Congestion Correlation & Station Weather Sensitivity",
        badge="STATION INTELLIGENCE",
    )

    df = load_cached_dataset()
    if df is None:
        render_missing_data_callout()
        return

    min_flights = st.slider(
        "Minimum Origin Departures Filter (for Airport Ranking)",
        min_value=100,
        max_value=5000,
        value=300,
        step=100,
    )

    agg = (
        df.groupby("Origin_Airport", as_index=False)
        .agg(
            flights=("Delay_Target", "count"),
            delay_rate=("Delay_Target", "mean"),
            avg_dep_delay=("Departure_Delay", "mean"),
            avg_congestion=("Origin_Congestion_Index", "mean"),
            avg_turnaround=("Turnaround_Risk_Index", "mean"),
            peak_share=("Peak_Hour", "mean"),
        )
    )
    agg["delay_pct"] = (agg["delay_rate"] * 100.0).round(2)
    agg["peak_pct"] = (agg["peak_share"] * 100.0).round(1)
    agg["station_tier"] = agg["flights"].apply(lambda c: "Metro Hub (>=5,000)" if c >= 5000 else "Regional (<5,000)")
    filtered_agg = agg[agg["flights"] >= min_flights].sort_values("delay_pct", ascending=False).reset_index(drop=True)
    filtered_agg.index = filtered_agg.index + 1

    if filtered_agg.empty:
        st.warning("No origin airports meet the minimum departures threshold.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Qualifying Airports", f"{len(filtered_agg)}", f"Of {len(agg)} total origin airports")
    with c2:
        top_row = filtered_agg.iloc[0]
        render_kpi_card("Highest Delay Airport", str(top_row["Origin_Airport"]), f"{top_row['delay_pct']:.2f}% delay rate", "red")
    with c3:
        low_row = filtered_agg.iloc[-1]
        render_kpi_card("Lowest Delay Airport", str(low_row["Origin_Airport"]), f"{low_row['delay_pct']:.2f}% delay rate", "green")
    with c4:
        metro_rate = df[df["Origin_Airport"].isin(agg[agg["flights"] >= 5000]["Origin_Airport"])]["Delay_Target"].mean() * 100.0
        render_kpi_card("Metro Hub Delay Rate", f"{metro_rate:.2f}%", "8 high-volume hubs", "amber")

    render_section_header("Origin Airport Delay & Congestion Comparison")
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(EDAVisualizer.plot_04_airport_delay_rate(df, top_n=20), use_container_width=True)
    with col_b:
        scatter_fig = px.scatter(
            filtered_agg,
            x="avg_congestion",
            y="delay_pct",
            size="flights",
            color="station_tier",
            hover_name="Origin_Airport",
            color_discrete_map={"Metro Hub (>=5,000)": "#EF4444", "Regional (<5,000)": "#0077B6"},
            labels={
                "avg_congestion": "Average Origin Congestion Index",
                "delay_pct": "Historical Delay Rate (%)",
                "station_tier": "Airport Tier",
            },
        )
        _apply_aero_layout(scatter_fig, "Airport Congestion Index vs. Delay Percentage (Size = Flight Volume)")
        st.plotly_chart(scatter_fig, use_container_width=True)

    render_section_header("Congestion Tier Breakdown & Airport Ranking Table")
    c_left, c_right = st.columns((1.0, 1.3))
    with c_left:
        st.plotly_chart(EDAVisualizer.plot_15_congestion_vs_delay(df), use_container_width=True)
    with c_right:
        display_cols = [
            "Origin_Airport",
            "station_tier",
            "flights",
            "delay_pct",
            "avg_dep_delay",
            "avg_congestion",
            "avg_turnaround",
            "peak_pct",
        ]
        st.dataframe(
            filtered_agg[display_cols].round({"avg_dep_delay": 1, "avg_congestion": 1, "avg_turnaround": 1}),
            use_container_width=True,
            height=430,
        )

    render_section_header("Airport-Specific Weather Impact Drilldown")
    all_origins = sorted(df["Origin_Airport"].unique().tolist())
    sel_airport = st.selectbox(
        "Select Origin Airport for Station Weather Analysis",
        options=all_origins,
        index=all_origins.index("BOM") if "BOM" in all_origins else 0,
    )
    sub_ap = df[df["Origin_Airport"] == sel_airport]
    w1, w2 = st.columns(2)
    with w1:
        st.plotly_chart(EDAVisualizer.plot_10_weather_impact(sub_ap), use_container_width=True)
    with w2:
        st.plotly_chart(EDAVisualizer.plot_11_rainfall_vs_delay(sub_ap), use_container_width=True)
