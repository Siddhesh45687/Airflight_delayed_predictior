"""Page 10: System Settings, Artifact Health, Controlled Retraining & About."""

from __future__ import annotations

import platform
import sys

import streamlit as st

from src import __version__ as app_version
from src.config.settings import get_settings
from src.models.train import run_training_pipeline
from src.ui.data_service import get_db_manager, load_cached_json
from src.ui.styles import render_kpi_card, render_page_banner, render_section_header


def render() -> None:
    """Render Settings, artifact readiness, dataset/model metadata & controlled retrain."""
    render_page_banner(
        title="System Settings & MLOps Governance",
        subtitle="Artifact Health, Model Registry, Dataset Validation Lineage & Controlled Retraining",
        badge="PLATFORM SETTINGS",
    )

    cfg = get_settings()
    profile = load_cached_json(str(cfg.artifacts_dir / "dataset_profile.json"))
    meta = load_cached_json(str(cfg.models_dir / "model_metadata.json"))
    eda_manifest = load_cached_json(str(cfg.eda_dir / "eda_manifest.json"))

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("AeroPredict Version", f"v{app_version}", f"Python {sys.version.split()[0]}")
    with k2:
        val_ok = bool(profile and profile.get("validation", {}).get("passed"))
        render_kpi_card("Data Validation", "PASSED" if val_ok else "PENDING", f"{profile['validation']['row_count']:,} rows" if profile else "Run profiler", "green" if val_ok else "amber")
    with k3:
        bundle_ok = (cfg.models_dir / "model_bundle.joblib").exists()
        render_kpi_card("Model Artifact", "READY" if bundle_ok else "MISSING", meta["selected_model"] if meta else "Not trained", "green" if bundle_ok else "red")
    with k4:
        db_ok = cfg.db_path.exists()
        render_kpi_card("SQLite Database", "CONNECTED" if db_ok else "INITIALIZED", cfg.db_path.name, "sky")

    render_section_header("Artifact & File Readiness Status")
    checks = [
        ("Raw Dataset CSV", cfg.data_raw_path),
        ("Dataset Profile JSON", cfg.artifacts_dir / "dataset_profile.json"),
        ("EDA Manifest JSON", cfg.eda_dir / "eda_manifest.json"),
        ("Trained Model Bundle", cfg.models_dir / "model_bundle.joblib"),
        ("Preprocessing Pipeline", cfg.models_dir / "preprocessing_pipeline.joblib"),
        ("Best Estimator Joblib", cfg.models_dir / "best_model.joblib"),
        ("Model Metadata JSON", cfg.models_dir / "model_metadata.json"),
        ("Model Comparison CSV", cfg.evaluation_dir / "model_comparison.csv"),
        ("SQLite Database", cfg.db_path),
    ]
    status_rows = [
        {
            "Artifact": label,
            "Exists": "Yes" if p.exists() else "No",
            "Size (KB)": round(p.stat().st_size / 1024.0, 2) if p.exists() else 0.0,
            "Path": str(p),
        }
        for label, p in checks
    ]
    st.dataframe(status_rows, use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        render_section_header("Model & Dataset Information")
        if meta:
            st.json(
                {
                    "selected_model": meta.get("selected_model"),
                    "model_version": meta.get("model_version"),
                    "training_date": meta.get("training_date"),
                    "decision_threshold": meta.get("decision_threshold"),
                    "feature_count": meta.get("feature_count"),
                    "dataset_sha256": meta.get("dataset_sha256"),
                    "train_rows": meta.get("train_rows"),
                    "stratified_test_rows": meta.get("stratified_test_rows"),
                    "temporal_holdout_rows": meta.get("temporal_holdout_rows"),
                }
            )
        else:
            st.info("Train models to populate model metadata.")

    with c_right:
        render_section_header("SQLite Model Registry")
        db = get_db_manager()
        reg_df = db.fetch_model_registry()
        if reg_df.empty:
            st.info("No models registered in SQLite model_registry yet.")
        else:
            st.dataframe(reg_df, use_container_width=True, hide_index=True)

    render_section_header("Controlled Model Retraining (Manual Only)")
    st.markdown(
        "The application never retrains automatically on startup or CSV upload. "
        "Run controlled retraining via CLI (`python -m src.models.train`) or explicitly confirm below:"
    )
    st.code("python -m src.models.train", language="bash")
    with st.expander("Trigger Controlled Retraining from UI"):
        fast_opt = st.checkbox("Use Fast Mode (reduced CV/Optuna budget for verification)", value=True)
        confirm_retrain = st.checkbox("I confirm I want to re-run the training pipeline on data/raw/india_flight_delay_model_input.csv.")
        if st.button("Run Controlled Training Pipeline", disabled=not confirm_retrain):
            with st.spinner("Executing controlled training, evaluation & SHAP generation..."):
                run_training_pipeline(fast_mode=fast_opt, settings=cfg)
            st.cache_resource.clear()
            st.cache_data.clear()
            st.success("Training pipeline completed and cached artifacts refreshed.")

    render_section_header("About AeroPredict AI")
    st.markdown(
        f"""
        **AeroPredict AI** is an end-to-end Indian Flight Delay Prediction & Aviation Analytics Platform built on
        Scikit-learn, XGBoost, LightGBM, SHAP, Plotly, SQLite, and Streamlit ({platform.system()} / Python {sys.version.split()[0]}).

        - **Leakage Controls**: Excludes post-departure `Departure_Delay` and raw `Flight_Number` identifiers.
        - **Validation Rigor**: Evaluates models on Stratified K-Fold CV, Stratified Holdout, Chronological Temporal Holdout, and Metro vs. Regional airport subgroups.
        - **Methodological Transparency**: Distinguishes historical correlation from causation and qualifies confidence relative to dataset scope.
        """
    )
    if eda_manifest:
        st.caption(f"EDA Manifest: {len(eda_manifest.get('html_charts', []))} interactive charts & {len(eda_manifest.get('png_charts', []))} summary plots generated.")
