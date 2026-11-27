"""Custom CSS styling and reusable aviation control-center UI components."""

from __future__ import annotations

from typing import Optional

import streamlit as st

NAVY_PRIMARY = "#0B2545"
NAVY_SECONDARY = "#13315C"
NAVY_ACCENT = "#1D4E89"
SKY_ACCENT = "#0077B6"
SURFACE_WHITE = "#FFFFFF"
SURFACE_BG = "#F4F7FB"
BORDER_SUBTLE = "#D9E2EC"
TEXT_PRIMARY = "#102A43"
TEXT_MUTED = "#486581"

PLOTLY_COLORS = [
    "#0B2545",
    "#1D4E89",
    "#0077B6",
    "#00B4D8",
    "#F59E0B",
    "#EF4444",
    "#10B981",
    "#6366F1",
]


def inject_custom_css() -> None:
    """Inject premium navy-blue and white aviation control-center CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #102A43;
        }

        .stApp {
            background-color: #F4F7FB;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #071A33 0%, #0B2545 55%, #13315C 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        section[data-testid="stSidebar"] * {
            color: #E6EEF8 !important;
        }

        section[data-testid="stSidebar"] .stRadio label {
            padding: 6px 10px;
            border-radius: 8px;
            transition: background 0.15s ease;
        }

        section[data-testid="stSidebar"] .stRadio label:hover {
            background: rgba(255, 255, 255, 0.08);
        }

        .aero-banner {
            background: linear-gradient(125deg, #071A33 0%, #0B2545 52%, #1D4E89 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(11, 37, 69, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }

        .aero-banner h1 {
            color: #FFFFFF !important;
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }

        .aero-banner p {
            color: #CBD5E1 !important;
            font-size: 0.96rem;
            margin: 0;
        }

        .aero-badge {
            display: inline-block;
            background: rgba(0, 180, 216, 0.18);
            border: 1px solid rgba(0, 180, 216, 0.45);
            color: #90E0EF;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }

        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #D9E2EC;
            border-top: 4px solid #0B2545;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(16, 42, 67, 0.05);
            height: 100%;
        }

        .kpi-card.accent-sky { border-top-color: #0077B6; }
        .kpi-card.accent-amber { border-top-color: #F59E0B; }
        .kpi-card.accent-red { border-top-color: #EF4444; }
        .kpi-card.accent-green { border-top-color: #10B981; }

        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #486581;
            margin-bottom: 0.35rem;
        }

        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0B2545;
            line-height: 1.2;
            font-family: 'JetBrains Mono', 'Inter', monospace;
        }

        .kpi-delta {
            font-size: 0.80rem;
            color: #627D98;
            margin-top: 0.3rem;
        }

        .section-header {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0B2545;
            border-left: 4px solid #0077B6;
            padding-left: 0.65rem;
            margin: 1.2rem 0 0.75rem 0;
        }

        .info-callout {
            background: #FFFFFF;
            border: 1px solid #BCCCDC;
            border-left: 4px solid #1D4E89;
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            font-size: 0.9rem;
            color: #243B53;
            margin-bottom: 1rem;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0B2545 0%, #1D4E89 100%);
            color: #FFFFFF;
            border: none;
            font-weight: 600;
            letter-spacing: 0.03em;
            border-radius: 10px;
            padding: 0.65rem 1.25rem;
            box-shadow: 0 4px 12px rgba(11, 37, 69, 0.22);
        }

        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #13315C 0%, #0077B6 100%);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_banner(title: str, subtitle: str, badge: str = "AEROPREDICT AI OPERATIONS") -> None:
    """Render a consistent navy header banner across dashboard pages."""
    st.markdown(
        f"""
        <div class="aero-banner">
            <div class="aero-badge">{badge}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: Optional[str] = None,
    accent: str = "",
) -> None:
    """Render a styled white KPI card with navy typography and optional accent."""
    accent_cls = f"accent-{accent}" if accent else ""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card {accent_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(text: str) -> None:
    """Render a styled section heading."""
    st.markdown(f'<div class="section-header">{text}</div>', unsafe_allow_html=True)
