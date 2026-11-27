"""Page 7: Model Intelligence, Evaluation Curves, SHAP & MLOps Monitoring."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.config.settings import get_settings
from src.eda.visualizations import NAVY, SKY, _apply_aero_layout
from src.monitoring.mlops import compute_feature_drift
from src.ui.data_service import (
    get_db_manager,
    load_cached_csv,
    load_cached_dataset,
    load_cached_json,
    load_cached_predictor,
    render_missing_model_callout,
)
from src.ui.styles import render_kpi_card, render_page_banner, render_section_header


def _embed_html_chart(html_path: Path, height: int = 470) -> None:
    """Safely render a saved Plotly HTML artifact inside Streamlit."""
    if html_path.exists():
        components.html(html_path.read_text(encoding="utf-8"), height=height, scrolling=False)
    else:
        st.info(f"Artifact `{html_path.name}` has not been generated yet.")


def render() -> None:
    """Render Model Intelligence, evaluation metrics, SHAP summary, and drift checks."""
    render_page_banner(
        title="Model Intelligence & Explainable AI",
        subtitle="Algorithm Comparison, Stratified & Temporal Holdout Evaluation, SHAP Global Drivers & Drift Monitoring",
        badge="MODEL GOVERNANCE & XAI",
    )

    cfg = get_settings()
    predictor = load_cached_predictor()
    meta = load_cached_json(str(cfg.models_dir / "model_metadata.json"))
    comp_df = load_cached_csv(str(cfg.evaluation_dir / "model_comparison.csv"))

    if predictor is None or meta is None:
        render_missing_model_callout()
        return

    opt_m = meta["stratified_test_metrics_optimal_threshold"]
    temp_m = meta["temporal_holdout_metrics"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Selected Production Model", meta["selected_model"], f"v{meta['model_version']} | {meta['model_class']}", "")
    with k2:
        render_kpi_card("Stratified Test ROC-AUC", f"{opt_m['roc_auc']:.4f}", f"Temporal Holdout: {temp_m['roc_auc']:.4f}", "sky")
    with k3:
        render_kpi_card("PR-AUC (Delayed / On-Time)", f"{opt_m['pr_auc']:.3f} / {opt_m['pr_auc_class0']:.3f}", f"Bal Acc: {opt_m['balanced_accuracy']:.4f}", "amber")
    with k4:
        render_kpi_card("MCC / Brier Score", f"{opt_m['mcc']:.4f} / {opt_m['brier_score']:.4f}", f"Threshold: {meta['decision_threshold']}", "green")

    st.caption(
        f"Training Date (UTC): `{meta['training_date']}` | Train: `{meta['train_rows']:,}` | "
        f"Stratified Test: `{meta['stratified_test_rows']:,}` | Temporal Holdout: `{meta['temporal_holdout_rows']:,}` "
        f"({meta['temporal_holdout_date_range']}) | Engineered Features: `{meta['feature_count']}`"
    )

    if comp_df is not None and not comp_df.empty:
        render_section_header("Multi-Algorithm Benchmark Comparison (6 Models)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    render_section_header("Airport-Tier Generalization (Temporal Holdout)")
    sub = meta.get("airport_tier_generalization", {})
    if sub:
        sub_df = pd.DataFrame(
            [
                {"Tier": "Metro Hubs (>=5,000 flights)", **sub.get("metro_hubs", {})},
                {"Tier": "Regional Airports (<5,000 flights)", **sub.get("regional_airports", {})},
            ]
        )
        st.dataframe(sub_df, use_container_width=True, hide_index=True)

    render_section_header("Evaluation Curves & Confusion Matrix")
    t_cm, t_roc, t_pr, t_cal, t_lc = st.tabs(
        ["Confusion Matrix", "ROC Curves", "Precision-Recall Curves", "Calibration Curves", "Learning Curve"]
    )
    with t_cm:
        _embed_html_chart(cfg.evaluation_dir / "confusion_matrix.html", height=430)
    with t_roc:
        _embed_html_chart(cfg.evaluation_dir / "roc_curves.html", height=480)
    with t_pr:
        _embed_html_chart(cfg.evaluation_dir / "pr_curves.html", height=480)
    with t_cal:
        _embed_html_chart(cfg.evaluation_dir / "calibration_curves.html", height=470)
    with t_lc:
        _embed_html_chart(cfg.evaluation_dir / "learning_curve.html", height=450)

    render_section_header("Global Feature Importance & SHAP Explainability")
    shap_tab1, shap_tab2, shap_tab3 = st.tabs(
        ["SHAP Global Importance", "SHAP Beeswarm & Dependence", "Permutation Feature Importance"]
    )
    with shap_tab1:
        _embed_html_chart(cfg.evaluation_dir / "shap_global_importance.html", height=560)
    with shap_tab2:
        summary_png = cfg.evaluation_dir / "shap_summary.png"
        if summary_png.exists():
            st.image(str(summary_png), caption="SHAP Summary Plot (Global Feature Attribution)", use_container_width=True)
        dep_pngs = sorted(cfg.evaluation_dir.glob("shap_dependence_*.png"))
        if dep_pngs:
            cols = st.columns(len(dep_pngs))
            for idx, p in enumerate(dep_pngs):
                with cols[idx]:
                    st.image(str(p), caption=p.stem, use_container_width=True)
    with shap_tab3:
        _embed_html_chart(cfg.evaluation_dir / "permutation_importance.html", height=560)

    render_section_header("MLOps Data Drift & Feature Distribution Check")
    raw_df = load_cached_dataset()
    db = get_db_manager()
    hist_df = db.fetch_prediction_history(limit=2000)

    drift_mode = st.radio(
        "Select Target Window for Drift Comparison Against Training Reference",
        options=["Temporal Holdout (Latest 30,000 Dataset Rows)", "Recent Logged Live Predictions (SQLite)"],
        horizontal=True,
    )
    if drift_mode.startswith("Temporal") and raw_df is not None:
        ordered = raw_df.sort_values("Flight_Date")
        cur_window = ordered.tail(min(len(ordered), 30000))
    else:
        if hist_df.empty or "input_payload_json" not in hist_df.columns:
            cur_window = pd.DataFrame()
        else:
            import json
            payloads = []
            for raw_json in hist_df["input_payload_json"].dropna():
                try:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, dict) and parsed:
                        payloads.append(parsed)
                except json.JSONDecodeError:
                    continue
            cur_window = pd.DataFrame(payloads)

    drift_rep = compute_feature_drift(predictor.reference_df, cur_window)
    if not drift_rep.sufficient_data:
        st.info(drift_rep.message)
    else:
        st.write(f"**Drift Status:** `{drift_rep.overall_status}` — {drift_rep.message}")
        num_drift_df = pd.DataFrame.from_dict(drift_rep.numeric_drift, orient="index").reset_index().rename(columns={"index": "Feature"})
        st.dataframe(num_drift_df, use_container_width=True, hide_index=True)
