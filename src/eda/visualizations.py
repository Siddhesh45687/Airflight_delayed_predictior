"""Complete 20-chart EDA pipeline and reusable Plotly visualizations for AeroPredict AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

from src.config.settings import Settings, get_settings
from src.data.loader import load_raw_dataset
from src.utils.io_helpers import save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)

NAVY = "#0B2545"
BLUE = "#1D4E89"
SKY = "#0077B6"
TEAL = "#00B4D8"
AMBER = "#F59E0B"
RED = "#EF4444"
GREEN = "#10B981"
SLATE = "#486581"

DAY_NAMES = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


def _apply_aero_layout(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    """Apply consistent navy-and-white control-center styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=NAVY, family="Inter, sans-serif")),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F9FBFD",
        font=dict(color="#102A43", family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=55, r=30, t=60, b=55),
        hoverlabel=dict(bgcolor=NAVY, font_color="#FFFFFF", font_size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", linecolor="#CBD5E1")
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", linecolor="#CBD5E1")
    return fig


def _empty_figure(title: str, message: str = "No records match the current filters.") -> go.Figure:
    """Return a clean placeholder figure for empty filtered slices."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color=SLATE),
    )
    return _apply_aero_layout(fig, title)


class EDAVisualizer:
    """Generates all 20 standardized interactive EDA visualizations."""

    @staticmethod
    def plot_01_departure_delay_distribution(df: pd.DataFrame) -> go.Figure:
        """1. Flight delay distribution (observed Departure_Delay minutes)."""
        title = "Observed Departure Delay Distribution (Minutes)"
        if df.empty or "Departure_Delay" not in df.columns:
            return _empty_figure(title)
        fig = go.Figure()
        if "Delay_Target" in df.columns:
            for cls_val, label, color in [(0, "On-Time (0)", SKY), (1, "Delayed (1)", RED)]:
                sub = df.loc[df["Delay_Target"] == cls_val, "Departure_Delay"].dropna()
                if sub.empty:
                    continue
                counts, edges = np.histogram(sub, bins=40, range=(float(df["Departure_Delay"].min()), float(df["Departure_Delay"].max())))
                centers = 0.5 * (edges[:-1] + edges[1:])
                fig.add_trace(
                    go.Bar(
                        x=centers,
                        y=counts,
                        name=label,
                        marker_color=color,
                        opacity=0.78,
                        hovertemplate="%{x:.1f} min<br>Flights: %{y:,}<extra></extra>",
                    )
                )
            fig.update_layout(barmode="overlay")
        else:
            vals = df["Departure_Delay"].dropna()
            counts, edges = np.histogram(vals, bins=40)
            centers = 0.5 * (edges[:-1] + edges[1:])
            fig.add_trace(go.Bar(x=centers, y=counts, name="Flights", marker_color=SKY))
        fig.update_xaxes(title_text="Observed Departure Delay (Minutes)")
        fig.update_yaxes(title_text="Flight Count")
        return _apply_aero_layout(fig, title)

    @staticmethod
    def plot_02_delayed_vs_nondelayed(df: pd.DataFrame) -> go.Figure:
        """2. Delayed versus non-delayed flights breakdown."""
        title = "Delayed vs. Non-Delayed Flight Share"
        if df.empty or "Delay_Target" not in df.columns:
            return _empty_figure(title)
        counts = df["Delay_Target"].value_counts().sort_index()
        labels = ["On-Time / Non-Delayed (0)" if k == 0 else "Delayed (1)" for k in counts.index]
        colors = [GREEN if k == 0 else RED for k in counts.index]
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=counts.values,
                    hole=0.55,
                    marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                    textinfo="label+percent+value",
                    hovertemplate="%{label}<br>Flights: %{value:,}<br>Share: %{percent}<extra></extra>",
                )
            ]
        )
        return _apply_aero_layout(fig, title)

    @staticmethod
    def plot_03_airline_delay_rate(df: pd.DataFrame) -> go.Figure:
        """3. Airline-wise delay percentage and flight volume."""
        title = "Airline-Wise Historical Delay Percentage"
        if df.empty:
            return _empty_figure(title)
        agg = (
            df.groupby("Airline", as_index=False)
            .agg(
                flights=("Delay_Target", "count"),
                delay_rate=("Delay_Target", "mean"),
                avg_delay=("Departure_Delay", "mean") if "Departure_Delay" in df.columns else ("Delay_Target", "mean"),
            )
            .sort_values("delay_rate", ascending=True)
        )
        agg["delay_pct"] = agg["delay_rate"] * 100.0
        fig = px.bar(
            agg,
            x="delay_pct",
            y="Airline",
            orientation="h",
            color="delay_pct",
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            custom_data=["flights", "avg_delay"],
            labels={"delay_pct": "Delay Percentage (%)", "Airline": "Airline"},
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{y}</b><br>Delay Rate: %{x:.2f}%<br>"
                "Flights: %{customdata[0]:,}<br>Avg Observed Delay: %{customdata[1]:.1f} min<extra></extra>"
            )
        )
        fig.update_coloraxes(showscale=False)
        return _apply_aero_layout(fig, title)

    @staticmethod
    def plot_04_airport_delay_rate(df: pd.DataFrame, top_n: int = 18) -> go.Figure:
        """4. Origin airport-wise delay percentage (top airports by flight volume)."""
        title = f"Origin Airport Delay Percentage (Top {top_n} Airports by Volume)"
        if df.empty:
            return _empty_figure(title)
        agg = (
            df.groupby("Origin_Airport", as_index=False)
            .agg(
                flights=("Delay_Target", "count"),
                delay_rate=("Delay_Target", "mean"),
                avg_congestion=("Origin_Congestion_Index", "mean"),
            )
            .sort_values("flights", ascending=False)
            .head(top_n)
            .sort_values("delay_rate", ascending=False)
        )
        agg["delay_pct"] = agg["delay_rate"] * 100.0
        fig = px.bar(
            agg,
            x="Origin_Airport",
            y="delay_pct",
            color="avg_congestion",
            color_continuous_scale="Blues",
            custom_data=["flights", "avg_congestion"],
            labels={
                "Origin_Airport": "Origin Airport",
                "delay_pct": "Delay Percentage (%)",
                "avg_congestion": "Avg Congestion",
            },
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{x}</b><br>Delay Rate: %{y:.2f}%<br>"
                "Flights: %{customdata[0]:,}<br>Avg Congestion: %{customdata[1]:.1f}<extra></extra>"
            )
        )
        return _apply_aero_layout(fig, title)

    @staticmethod
    def plot_05_origin_vs_destination_heatmap(df: pd.DataFrame, top_airports: int = 12) -> go.Figure:
        """5. Origin versus destination delay rate matrix for busiest hubs."""
        title = f"Origin vs. Destination Delay Rate Matrix (%) – Top {top_airports} Hubs"
        if df.empty:
            return _empty_figure(title)
        top_orig = df["Origin_Airport"].value_counts().head(top_airports).index
        top_dest = df["Destination_Airport"].value_counts().head(top_airports).index
        sub = df[df["Origin_Airport"].isin(top_orig) & df["Destination_Airport"].isin(top_dest)]
        if sub.empty:
            return _empty_figure(title)
        pivot = (sub.pivot_table(index="Origin_Airport", columns="Destination_Airport", values="Delay_Target", aggfunc="mean") * 100.0).round(1)
        fig = px.imshow(
            pivot,
            color_continuous_scale="YlOrRd",
            aspect="auto",
            text_auto=".1f",
            labels={"x": "Destination Airport", "y": "Origin Airport", "color": "Delay %"},
        )
        return _apply_aero_layout(fig, title, height=500)

    @staticmethod
    def plot_06_monthly_delay_trends(df: pd.DataFrame) -> go.Figure:
        """6. Monthly delay trends (chronological Year-Month & calendar month)."""
        title = "Monthly Delay Percentage & Flight Volume Trend"
        if df.empty:
            return _empty_figure(title)
        if "Flight_Date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["Flight_Date"]):
            temp = df.dropna(subset=["Flight_Date"]).copy()
            temp["Year_Month"] = temp["Flight_Date"].dt.to_period("M").astype(str)
            grp = (
                temp.groupby("Year_Month", as_index=False)
                .agg(flights=("Delay_Target", "count"), delay_rate=("Delay_Target", "mean"))
                .sort_values("Year_Month")
            )
            x_col = "Year_Month"
            x_label = "Year-Month"
        else:
            grp = (
                df.groupby("Month", as_index=False)
                .agg(flights=("Delay_Target", "count"), delay_rate=("Delay_Target", "mean"))
                .sort_values("Month")
            )
            grp["Month_Name"] = grp["Month"].map(MONTH_NAMES).fillna(grp["Month"].astype(str))
            x_col = "Month_Name"
            x_label = "Month"

        grp["delay_pct"] = grp["delay_rate"] * 100.0
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Bar(
                x=grp[x_col],
                y=grp["flights"],
                name="Flight Volume",
                marker_color="rgba(29, 78, 137, 0.25)",
                hovertemplate="%{x}<br>Flights: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=grp[x_col],
                y=grp["delay_pct"],
                name="Delay Rate (%)",
                mode="lines+markers",
                line=dict(color=RED, width=3),
                marker=dict(size=7, color=NAVY),
                hovertemplate="%{x}<br>Delay Rate: %{y:.2f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig.update_xaxes(title_text=x_label)
        fig.update_yaxes(title_text="Flight Count", secondary_y=False)
        fig.update_yaxes(title_text="Delay Rate (%)", secondary_y=True)
        return _apply_aero_layout(fig, title)

    @staticmethod
    def plot_07_day_of_week_analysis(df: pd.DataFrame) -> go.Figure:
        """7. Day-of-week delay rate and flight volume."""
        title = "Day-of-Week Delay Percentage & Volume"
        if df.empty:
            return _empty_figure(title)
        grp = (
            df.groupby("Day_of_Week", as_index=False)
            .agg(flights=("Delay_Target", "count"), delay_rate=("Delay_Target", "mean"))
            .sort_values("Day_of_Week")
        )
        grp["Day"] = grp["Day_of_Week"].map(DAY_NAMES).fillna(grp["Day_of_Week"].astype(str))
        grp["delay_pct"] = grp["delay_rate"] * 100.0
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Bar(x=grp["Day"], y=grp["flights"], name="Flights", marker_color="#90E0EF"),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=grp["Day"],
                y=grp["delay_pct"],
                name="Delay Rate (%)",
                mode="lines+markers",
                line=dict(color=NAVY, width=3),
                marker=dict(size=8, color=AMBER),
            ),
            secondary_y=True,
        )
        fig.update_xaxes(title_text="Day of Week")
        fig.update_yaxes(title_text="Flight Volume", secondary_y=False)
        fig.update_yaxes(title_text="Delay Rate (%)", secondary_y=True)
        return _apply_aero_layout(fig, title)

    @staticmethod
    def plot_08_departure_hour_analysis(df: pd.DataFrame) -> go.Figure:
        """8. Scheduled departure hour delay rate & volume."""
        title = "Delay Percentage by Scheduled Departure Hour"
        if df.empty:
            return _empty_figure(title)
        grp = (
            df.groupby("Scheduled_Departure_Hour", as_index=False)
            .agg(flights=("Delay_Target", "count"), delay_rate=("Delay_Target", "mean"))
            .sort_values("Scheduled_Departure_Hour")
        )
        grp["delay_pct"] = grp["delay_rate"] * 100.0
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Bar(
                x=grp["Scheduled_Departure_Hour"],
                y=grp["flights"],
                name="Flights",
                marker_color="rgba(0, 119, 182, 0.30)",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=grp["Scheduled_Departure_Hour"],
                y=grp["delay_pct"],
                name="Delay Rate (%)",
                mode="lines+markers",
                line=dict(color=RED, width=3),
                marker=dict(size=7, color=NAVY),
            ),
            secondary_y=True,
        )
        fig.update_xaxes(title_text="Scheduled Departure Hour (0–23)", dtick=2)
        fig.update_yaxes(title_text="Flight Count", secondary_y=False)
        fig.update_yaxes(title_text="Delay Rate (%)", secondary_y=True)
        return _apply_aero_layout(fig, title)

    @staticmethod
    def plot_09_peak_vs_nonpeak(df: pd.DataFrame) -> go.Figure:
        """9. Peak-hour versus non-peak-hour comparison."""
        title = "Peak-Hour vs. Non-Peak-Hour Delay Comparison"
        if df.empty:
            return _empty_figure(title)
        grp = df.groupby("Peak_Hour", as_index=False).agg(
            flights=("Delay_Target", "count"),
            delay_rate=("Delay_Target", "mean"),
            avg_congestion=("Origin_Congestion_Index", "mean"),
        )
        grp["Period"] = grp["Peak_Hour"].map({0: "Non-Peak Hour", 1: "Peak Hour"})
        grp["delay_pct"] = grp["delay_rate"] * 100.0
        fig = px.bar(
            grp,
            x="Period",
            y="delay_pct",
            color="Period",
            text=grp["delay_pct"].map(lambda v: f"{v:.1f}%"),
            custom_data=["flights", "avg_congestion"],
            color_discrete_map={"Non-Peak Hour": SKY, "Peak Hour": RED},
            labels={"delay_pct": "Delay Percentage (%)"},
        )
        fig.update_traces(
            textposition="outside",
            hovertemplate="%{x}<br>Delay Rate: %{y:.2f}%<br>Flights: %{customdata[0]:,}<br>Avg Congestion: %{customdata[1]:.1f}<extra></extra>",
        )
        return _apply_aero_layout(fig, title)

    @staticmethod
    def plot_10_weather_impact(df: pd.DataFrame) -> go.Figure:
        """10. Weather category impact on historical delay rate and volume."""
        title = "Delay Percentage by Weather Category"
        if df.empty:
            return _empty_figure(title)
        grp = (
            df.groupby("Weather", as_index=False)
            .agg(flights=("Delay_Target", "count"), delay_rate=("Delay_Target", "mean"))
            .sort_values("delay_rate", ascending=False)
        )
        grp["delay_pct"] = grp["delay_rate"] * 100.0
        fig = px.bar(
            grp,
            x="Weather",
            y="delay_pct",
            color="delay_pct",
            text=grp["delay_pct"].map(lambda v: f"{v:.1f}%"),
            custom_data=["flights"],
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            labels={"Weather": "Weather Condition", "delay_pct": "Delay Percentage (%)"},
        )
        fig.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Delay Rate: %{y:.2f}%<br>Flights: %{customdata[0]:,}<extra></extra>",
        )
        fig.update_coloraxes(showscale=False)
        return _apply_aero_layout(fig, title)

    @staticmethod
    def _binned_delay_chart(
        df: pd.DataFrame,
        col: str,
        bins: List[float],
        labels: List[str],
        title: str,
        x_title: str,
        bar_color: str = BLUE,
    ) -> go.Figure:
        """Shared helper to avoid duplicated binned continuous-variable delay plots."""
        if df.empty or col not in df.columns:
            return _empty_figure(title)
        temp = df[[col, "Delay_Target"]].dropna().copy()
        if temp.empty:
            return _empty_figure(title)
        temp["bin"] = pd.cut(temp[col], bins=bins, labels=labels, include_lowest=True)
        grp = temp.groupby("bin", observed=False, as_index=False).agg(
            flights=("Delay_Target", "count"),
            delay_rate=("Delay_Target", "mean"),
        )
        grp["delay_pct"] = grp["delay_rate"] * 100.0
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Bar(
                x=grp["bin"].astype(str),
                y=grp["delay_pct"],
                name="Delay Rate (%)",
                marker_color=bar_color,
                text=grp["delay_pct"].map(lambda v: f"{v:.1f}%" if pd.notna(v) else "N/A"),
                textposition="outside",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=grp["bin"].astype(str),
                y=grp["flights"],
                name="Flights",
                mode="lines+markers",
                line=dict(color=AMBER, width=2.5),
            ),
            secondary_y=True,
        )
        fig.update_xaxes(title_text=x_title)
        fig.update_yaxes(title_text="Delay Rate (%)", secondary_y=False)
        fig.update_yaxes(title_text="Flight Count", secondary_y=True)
        return _apply_aero_layout(fig, title)

    @classmethod
    def plot_11_rainfall_vs_delay(cls, df: pd.DataFrame) -> go.Figure:
        """11. Rainfall intensity vs delay percentage."""
        return cls._binned_delay_chart(
            df,
            col="Rainfall_mm",
            bins=[-0.01, 0.0, 2.0, 5.0, 10.0, 1000.0],
            labels=["0 mm (Dry)", "0.1–2 mm", "2.1–5 mm", "5.1–10 mm", ">10 mm"],
            title="Rainfall Intensity vs. Delay Percentage",
            x_title="Rainfall Bin (mm)",
            bar_color=SKY,
        )

    @classmethod
    def plot_12_visibility_vs_delay(cls, df: pd.DataFrame) -> go.Figure:
        """12. Visibility distance vs delay percentage."""
        return cls._binned_delay_chart(
            df,
            col="Visibility_km",
            bins=[-0.01, 8.0, 10.0, 11.0, 12.0, 100.0],
            labels=["<=8 km (Low)", "8–10 km (Moderate)", "10–11 km", "11–12 km", ">12 km (High)"],
            title="Visibility Range vs. Delay Percentage",
            x_title="Visibility Bin (km)",
            bar_color=NAVY,
        )

    @classmethod
    def plot_13_humidity_vs_delay(cls, df: pd.DataFrame) -> go.Figure:
        """13. Humidity percentage vs delay percentage."""
        return cls._binned_delay_chart(
            df,
            col="Humidity_pct",
            bins=[0, 35, 50, 65, 80, 100.1],
            labels=["<=35%", "35–50%", "50–65%", "65–80%", ">80%"],
            title="Relative Humidity vs. Delay Percentage",
            x_title="Humidity Bin (%)",
            bar_color=TEAL,
        )

    @classmethod
    def plot_14_wind_speed_vs_delay(cls, df: pd.DataFrame) -> go.Figure:
        """14. Wind speed vs delay percentage."""
        return cls._binned_delay_chart(
            df,
            col="Wind_Speed_kmh",
            bins=[-0.01, 5, 10, 15, 25, 300],
            labels=["<=5 km/h", "5–10 km/h", "10–15 km/h", "15–25 km/h", ">25 km/h"],
            title="Wind Speed vs. Delay Percentage",
            x_title="Wind Speed Bin (km/h)",
            bar_color=BLUE,
        )

    @classmethod
    def plot_15_congestion_vs_delay(cls, df: pd.DataFrame) -> go.Figure:
        """15. Origin airport congestion index vs delay percentage."""
        return cls._binned_delay_chart(
            df,
            col="Origin_Congestion_Index",
            bins=[0, 30, 50, 70, 85, 100.1],
            labels=["0–30 (Low)", "30–50", "50–70", "70–85 (High)", "85–100 (Severe)"],
            title="Origin Airport Congestion Index vs. Delay Percentage",
            x_title="Congestion Index Tier",
            bar_color=RED,
        )

    @classmethod
    def plot_16_previous_delay_vs_delay(cls, df: pd.DataFrame) -> go.Figure:
        """16. Previous flight delay minutes vs delay percentage."""
        return cls._binned_delay_chart(
            df,
            col="Previous_Flight_Delay_Minutes",
            bins=[-0.01, 0.0, 10.0, 20.0, 40.0, 2000.0],
            labels=["0 min", "1–10 min", "11–20 min", "21–40 min", ">40 min"],
            title="Inbound Previous Flight Delay vs. Delay Percentage",
            x_title="Previous Flight Delay Bin (min)",
            bar_color=AMBER,
        )

    @classmethod
    def plot_17_turnaround_risk_vs_delay(cls, df: pd.DataFrame) -> go.Figure:
        """17. Turnaround risk index vs delay percentage."""
        return cls._binned_delay_chart(
            df,
            col="Turnaround_Risk_Index",
            bins=[0, 20, 35, 50, 70, 100.1],
            labels=["0–20", "20–35", "35–50", "50–70", ">70"],
            title="Turnaround Risk Index vs. Delay Percentage",
            x_title="Turnaround Risk Tier",
            bar_color=NAVY,
        )

    @staticmethod
    def plot_18_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
        """18. Numeric feature correlation heatmap."""
        title = "Numerical Feature Correlation Matrix"
        if df.empty:
            return _empty_figure(title)
        num_df = df.select_dtypes(include=[np.number])
        if num_df.empty:
            return _empty_figure(title)
        corr = num_df.corr().round(2)
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        return _apply_aero_layout(fig, title, height=580)

    @staticmethod
    def plot_19_pairwise_relationships(df: pd.DataFrame, sample_size: int = 2500) -> go.Figure:
        """19. Pairwise scatter matrix of top operational & weather drivers."""
        title = "Pairwise Relationships of Key Operational & Weather Drivers"
        cols = [
            "Origin_Congestion_Index",
            "Turnaround_Risk_Index",
            "Previous_Flight_Delay_Minutes",
            "Visibility_km",
            "Rainfall_mm",
        ]
        avail = [c for c in cols if c in df.columns]
        if df.empty or len(avail) < 2:
            return _empty_figure(title)
        sub = df[avail + (["Delay_Target"] if "Delay_Target" in df.columns else [])].dropna()
        if len(sub) > sample_size:
            sub = sub.sample(sample_size, random_state=42)
        if "Delay_Target" in sub.columns:
            sub["Status"] = sub["Delay_Target"].map({0: "On-Time", 1: "Delayed"})
        fig = px.scatter_matrix(
            sub,
            dimensions=avail,
            color="Status" if "Status" in sub.columns else None,
            color_discrete_map={"On-Time": SKY, "Delayed": RED},
            opacity=0.45,
        )
        fig.update_traces(diagonal_visible=False, marker=dict(size=3))
        return _apply_aero_layout(fig, title, height=660)

    @staticmethod
    def plot_20_route_delay_distribution(df: pd.DataFrame, top_n: int = 20) -> go.Figure:
        """20. Delay distribution across busiest Origin->Destination routes."""
        title = f"Delay Rate Across Top {top_n} Busiest Routes"
        if df.empty:
            return _empty_figure(title)
        temp = df.assign(Route=df["Origin_Airport"].astype(str) + " → " + df["Destination_Airport"].astype(str))
        grp = (
            temp.groupby("Route", as_index=False)
            .agg(
                flights=("Delay_Target", "count"),
                delay_rate=("Delay_Target", "mean"),
                avg_congestion=("Origin_Congestion_Index", "mean"),
            )
            .sort_values("flights", ascending=False)
            .head(top_n)
            .sort_values("delay_rate", ascending=True)
        )
        grp["delay_pct"] = grp["delay_rate"] * 100.0
        fig = px.bar(
            grp,
            x="delay_pct",
            y="Route",
            orientation="h",
            color="delay_pct",
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            custom_data=["flights", "avg_congestion"],
            labels={"delay_pct": "Delay Percentage (%)", "Route": "Route"},
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{y}</b><br>Delay Rate: %{x:.2f}%<br>"
                "Flights: %{customdata[0]:,}<br>Avg Congestion: %{customdata[1]:.1f}<extra></extra>"
            )
        )
        fig.update_coloraxes(showscale=False)
        return _apply_aero_layout(fig, title, height=540)


def _save_static_summary_figures(df: pd.DataFrame, output_dir: Path) -> List[str]:
    """Generate clean Matplotlib/Seaborn static PNG summary charts alongside HTML plots."""
    saved: List[str] = []
    sns.set_theme(style="whitegrid")

    # 1. Overview multi-panel PNG
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("AeroPredict AI – Indian Aviation Delay Summary", fontsize=15, fontweight="bold", color=NAVY)

    # Panel A: Target share
    counts = df["Delay_Target"].value_counts().sort_index()
    axes[0, 0].bar(["On-Time (0)", "Delayed (1)"], counts.values, color=[GREEN, RED])
    axes[0, 0].set_title("Class Distribution (Delay_Target)")
    axes[0, 0].set_ylabel("Flight Count")

    # Panel B: Airline delay %
    airline_rates = df.groupby("Airline")["Delay_Target"].mean().sort_values() * 100.0
    airline_rates.plot(kind="barh", ax=axes[0, 1], color=BLUE)
    axes[0, 1].set_title("Delay Rate by Airline (%)")
    axes[0, 1].set_xlabel("Delay Rate (%)")

    # Panel C: Hourly delay %
    hourly = df.groupby("Scheduled_Departure_Hour")["Delay_Target"].mean() * 100.0
    axes[1, 0].plot(hourly.index, hourly.values, marker="o", color=RED, linewidth=2)
    axes[1, 0].set_title("Delay Rate by Departure Hour")
    axes[1, 0].set_xlabel("Scheduled Departure Hour")
    axes[1, 0].set_ylabel("Delay Rate (%)")

    # Panel D: Congestion vs Delay
    sns.boxplot(data=df.sample(min(len(df), 20000), random_state=42), x="Delay_Target", y="Origin_Congestion_Index", hue="Delay_Target", palette={0: SKY, 1: RED}, legend=False, ax=axes[1, 1])
    axes[1, 1].set_title("Origin Congestion Index by Delay Status")
    axes[1, 1].set_xlabel("Delay_Target (0=On-Time, 1=Delayed)")
    axes[1, 1].set_ylabel("Origin Congestion Index")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    overview_png = output_dir / "eda_executive_summary.png"
    fig.savefig(overview_png, dpi=150)
    plt.close(fig)
    saved.append(str(overview_png.name))

    # 2. Correlation heatmap PNG
    fig2, ax2 = plt.subplots(figsize=(12, 9))
    num_corr = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(num_corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax2, annot_kws={"size": 8})
    ax2.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", color=NAVY)
    plt.tight_layout()
    corr_png = output_dir / "eda_correlation_heatmap.png"
    fig2.savefig(corr_png, dpi=150)
    plt.close(fig2)
    saved.append(str(corr_png.name))

    return saved


def run_eda_pipeline(
    csv_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Execute the full 20-chart EDA pipeline and persist outputs in artifacts/eda."""
    cfg = settings or get_settings()
    df = load_raw_dataset(csv_path=csv_path, settings=cfg)
    out_dir = cfg.eda_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    chart_builders: List[Tuple[str, Callable[[pd.DataFrame], go.Figure]]] = [
        ("01_departure_delay_distribution", EDAVisualizer.plot_01_departure_delay_distribution),
        ("02_delayed_vs_nondelayed", EDAVisualizer.plot_02_delayed_vs_nondelayed),
        ("03_airline_delay_rate", EDAVisualizer.plot_03_airline_delay_rate),
        ("04_airport_delay_rate", EDAVisualizer.plot_04_airport_delay_rate),
        ("05_origin_vs_destination_heatmap", EDAVisualizer.plot_05_origin_vs_destination_heatmap),
        ("06_monthly_delay_trends", EDAVisualizer.plot_06_monthly_delay_trends),
        ("07_day_of_week_analysis", EDAVisualizer.plot_07_day_of_week_analysis),
        ("08_departure_hour_analysis", EDAVisualizer.plot_08_departure_hour_analysis),
        ("09_peak_vs_nonpeak", EDAVisualizer.plot_09_peak_vs_nonpeak),
        ("10_weather_impact", EDAVisualizer.plot_10_weather_impact),
        ("11_rainfall_vs_delay", EDAVisualizer.plot_11_rainfall_vs_delay),
        ("12_visibility_vs_delay", EDAVisualizer.plot_12_visibility_vs_delay),
        ("13_humidity_vs_delay", EDAVisualizer.plot_13_humidity_vs_delay),
        ("14_wind_speed_vs_delay", EDAVisualizer.plot_14_wind_speed_vs_delay),
        ("15_congestion_vs_delay", EDAVisualizer.plot_15_congestion_vs_delay),
        ("16_previous_delay_vs_delay", EDAVisualizer.plot_16_previous_delay_vs_delay),
        ("17_turnaround_risk_vs_delay", EDAVisualizer.plot_17_turnaround_risk_vs_delay),
        ("18_correlation_heatmap", EDAVisualizer.plot_18_correlation_heatmap),
        ("19_pairwise_relationships", EDAVisualizer.plot_19_pairwise_relationships),
        ("20_route_delay_distribution", EDAVisualizer.plot_20_route_delay_distribution),
    ]

    generated_html: List[str] = []
    for name, builder in chart_builders:
        fig = builder(df)
        html_path = out_dir / f"{name}.html"
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        generated_html.append(html_path.name)
        logger.info("Generated EDA chart %s", html_path.name)

    generated_png = _save_static_summary_figures(df, out_dir)

    summary = {
        "row_count": int(len(df)),
        "delayed_pct": round(float(df["Delay_Target"].mean()) * 100.0, 2),
        "airlines_count": int(df["Airline"].nunique()),
        "origin_airports_count": int(df["Origin_Airport"].nunique()),
        "destination_airports_count": int(df["Destination_Airport"].nunique()),
        "html_charts": generated_html,
        "png_charts": generated_png,
    }
    save_json(summary, out_dir / "eda_manifest.json")
    logger.info("EDA pipeline complete: %d HTML charts and %d PNG summaries.", len(generated_html), len(generated_png))
    return summary


if __name__ == "__main__":
    run_eda_pipeline()
