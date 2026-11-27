"""Automated training, CV, hyperparameter tuning, model selection, and artifact saving."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config.settings import Settings, get_settings
from src.data.loader import load_raw_dataset
from src.data.validator import DatasetValidator
from src.database.db_manager import DatabaseManager
from src.features.engineering import build_preprocessing_pipeline, extract_feature_names
from src.models.evaluate import (
    compute_and_save_learning_curve,
    compute_classification_metrics,
    find_optimal_threshold,
    save_evaluation_artifacts,
    write_evaluation_markdown_reports,
)
from src.models.explain import FlightDelayExplainer
from src.utils.io_helpers import save_json
from src.utils.logger import get_logger

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

logger = get_logger(__name__)


def _compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 checksum of dataset file for lineage tracking."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _temporal_and_stratified_split(
    df: pd.DataFrame,
    temporal_fraction: float,
    stratified_test_size: float,
    target_col: str,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronologically reserve temporal holdout, then stratified split dev data."""
    ordered = df.sort_values(
        ["Flight_Date", "Scheduled_Departure_Hour", "Scheduled_Departure_Minute"]
    ).reset_index(drop=True)

    split_idx = int(len(ordered) * (1.0 - temporal_fraction))
    dev_df = ordered.iloc[:split_idx].copy()
    temporal_df = ordered.iloc[split_idx:].copy()

    train_df, strat_test_df = train_test_split(
        dev_df,
        test_size=stratified_test_size,
        stratify=dev_df[target_col],
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        strat_test_df.reset_index(drop=True),
        temporal_df.reset_index(drop=True),
    )


def _tune_models_with_optuna_and_random_search(
    X_train_t: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    n_optuna_trials: int = 12,
    fast_mode: bool = False,
) -> Dict[str, Tuple[Any, Dict[str, Any]]]:
    """Tune all 6 candidate algorithms on training data using Stratified CV."""
    # Use stratified subset for HPO speed on 96k rows while preserving exact distribution
    max_hpo_rows = min(len(y_train), 8000 if fast_mode else 25000)
    if len(y_train) > max_hpo_rows:
        X_hpo, _, y_hpo, _ = train_test_split(
            X_train_t,
            y_train,
            train_size=max_hpo_rows,
            stratify=y_train,
            random_state=random_state,
        )
    else:
        X_hpo, y_hpo = X_train_t, y_train

    hpo_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    candidates: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    # 1. Logistic Regression (RandomizedSearchCV)
    logger.info("Tuning Logistic Regression...")
    lr_search = RandomizedSearchCV(
        LogisticRegression(max_iter=600, random_state=random_state),
        param_distributions={
            "C": [0.05, 0.25, 1.0, 2.5, 5.0],
            "class_weight": [None, "balanced"],
        },
        n_iter=5 if not fast_mode else 2,
        scoring="roc_auc",
        cv=hpo_cv,
        random_state=random_state,
        n_jobs=-1,
    )
    lr_search.fit(X_hpo, y_hpo)
    candidates["Logistic Regression"] = (lr_search.best_estimator_, lr_search.best_params_)

    # 2. Decision Tree (RandomizedSearchCV)
    logger.info("Tuning Decision Tree...")
    dt_search = RandomizedSearchCV(
        DecisionTreeClassifier(random_state=random_state),
        param_distributions={
            "max_depth": [5, 7, 9, 12, 15],
            "min_samples_leaf": [20, 50, 100, 200],
            "class_weight": [None, "balanced"],
        },
        n_iter=6 if not fast_mode else 2,
        scoring="roc_auc",
        cv=hpo_cv,
        random_state=random_state,
        n_jobs=-1,
    )
    dt_search.fit(X_hpo, y_hpo)
    candidates["Decision Tree"] = (dt_search.best_estimator_, dt_search.best_params_)

    # 3. Random Forest (RandomizedSearchCV)
    logger.info("Tuning Random Forest...")
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(max_samples=0.6, random_state=random_state, n_jobs=-1),
        param_distributions={
            "n_estimators": [80, 120] if not fast_mode else [40],
            "max_depth": [10, 14],
            "min_samples_leaf": [15, 35, 60],
            "class_weight": [None, "balanced_subsample"],
        },
        n_iter=3 if not fast_mode else 2,
        scoring="roc_auc",
        cv=hpo_cv,
        random_state=random_state,
        n_jobs=1,
    )
    rf_search.fit(X_hpo, y_hpo)
    candidates["Random Forest"] = (rf_search.best_estimator_, rf_search.best_params_)

    # 4. Gradient Boosting (RandomizedSearchCV)
    logger.info("Tuning Gradient Boosting...")
    gb_search = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=random_state),
        param_distributions={
            "n_estimators": [60, 85] if not fast_mode else [30],
            "learning_rate": [0.06, 0.10, 0.14],
            "max_depth": [3, 4],
            "max_features": ["sqrt", 0.35],
            "subsample": [0.5, 0.7],
        },
        n_iter=4 if not fast_mode else 2,
        scoring="roc_auc",
        cv=hpo_cv,
        random_state=random_state,
        n_jobs=-1,
    )
    gb_search.fit(X_hpo, y_hpo)
    candidates["Gradient Boosting"] = (gb_search.best_estimator_, gb_search.best_params_)

    # 5. XGBoost (Optuna)
    logger.info("Tuning XGBoost with Optuna (%d trials)...", n_optuna_trials)

    def xgb_objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80 if fast_mode else 150, 120 if fast_mode else 320),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.18, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 3, 25),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
            "tree_method": "hist",
            "eval_metric": "logloss",
            "random_state": random_state,
            "n_jobs": -1,
        }
        scores = []
        for tr_idx, va_idx in hpo_cv.split(X_hpo, y_hpo):
            clf = XGBClassifier(**params)
            clf.fit(X_hpo[tr_idx], y_hpo[tr_idx])
            preds = clf.predict_proba(X_hpo[va_idx])[:, 1]
            scores.append(float(roc_auc_score(y_hpo[va_idx], preds)))
        return float(np.mean(scores))

    xgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    xgb_study.optimize(xgb_objective, n_trials=n_optuna_trials)
    best_xgb_params = {
        **xgb_study.best_params,
        "tree_method": "hist",
        "eval_metric": "logloss",
        "random_state": random_state,
        "n_jobs": -1,
    }
    candidates["XGBoost"] = (XGBClassifier(**best_xgb_params), xgb_study.best_params)

    # 6. LightGBM (Optuna)
    logger.info("Tuning LightGBM with Optuna (%d trials)...", n_optuna_trials)

    def lgbm_objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80 if fast_mode else 160, 120 if fast_mode else 360),
            "num_leaves": trial.suggest_int("num_leaves", 20, 80),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.16, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 5.0),
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        scores = []
        for tr_idx, va_idx in hpo_cv.split(X_hpo, y_hpo):
            clf = LGBMClassifier(**params)
            clf.fit(X_hpo[tr_idx], y_hpo[tr_idx])
            preds = clf.predict_proba(X_hpo[va_idx])[:, 1]
            scores.append(float(roc_auc_score(y_hpo[va_idx], preds)))
        return float(np.mean(scores))

    lgbm_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    lgbm_study.optimize(lgbm_objective, n_trials=n_optuna_trials)
    best_lgbm_params = {
        **lgbm_study.best_params,
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
    }
    candidates["LightGBM"] = (LGBMClassifier(**best_lgbm_params), lgbm_study.best_params)

    return candidates


def _prepare_leakage_free_cv_folds(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    n_splits: int,
    random_state: int,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute leakage-free CV folds (each fold preprocessor fit strictly on fold train)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in skf.split(train_df, y_train):
        fold_prep = build_preprocessing_pipeline()
        X_f_tr = fold_prep.fit_transform(train_df.iloc[tr_idx])
        X_f_va = fold_prep.transform(train_df.iloc[va_idx])
        folds.append((tr_idx, va_idx, X_f_tr, X_f_va))
    return folds


def _compute_leakage_free_cv_oof(
    folds: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    y_train: np.ndarray,
    estimator: Any,
) -> Tuple[np.ndarray, float, float]:
    """Evaluate estimator across precomputed leakage-free Stratified K-Folds."""
    oof_probs = np.zeros(len(y_train), dtype=float)
    fold_aucs: List[float] = []

    for tr_idx, va_idx, X_f_tr, X_f_va in folds:
        fold_clf = clone(estimator)
        fold_clf.fit(X_f_tr, y_train[tr_idx])
        probs = fold_clf.predict_proba(X_f_va)[:, 1]
        oof_probs[va_idx] = probs
        fold_aucs.append(compute_classification_metrics(y_train[va_idx], probs)["roc_auc"])

    return oof_probs, round(float(np.mean(fold_aucs)), 4), round(float(np.std(fold_aucs)), 4)


def _extract_model_feature_importance(model: Any, feature_names: List[str]) -> pd.DataFrame:
    """Extract intrinsic feature importance or |coef| from fitted estimator."""
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        vals = np.zeros(len(feature_names), dtype=float)

    total = float(np.sum(vals))
    if total > 0:
        vals = vals / total
    return pd.DataFrame({"feature": feature_names, "importance": np.round(vals, 6)}).sort_values(
        "importance", ascending=False
    )


def _select_best_model(comparison_df: pd.DataFrame) -> str:
    """Select best model balancing CV/Temporal ROC-AUC, minority PR-AUC, Brier, and parsimony."""
    df = comparison_df.copy()
    # Composite ranking score on validation/temporal generalization + calibration
    df["composite_score"] = (
        0.35 * df["cv_roc_auc"]
        + 0.25 * df["temporal_roc_auc"]
        + 0.20 * df["test_pr_auc_class0"]
        + 0.15 * df["test_balanced_accuracy"]
        - 0.25 * df["test_brier_score"]
    )
    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    top_score = float(df.loc[0, "composite_score"])
    # Parsimony check: prefer Logistic Regression or Decision Tree if within 0.002 composite score
    simpler = df[df["model_name"].isin(["Logistic Regression", "Decision Tree"])]
    if not simpler.empty and float(simpler.iloc[0]["composite_score"]) >= top_score - 0.002:
        return str(simpler.iloc[0]["model_name"])
    return str(df.loc[0, "model_name"])


def run_training_pipeline(
    csv_path: Optional[Path] = None,
    fast_mode: bool = False,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Execute full model training, CV, evaluation, SHAP, and registry persistence."""
    cfg = settings or get_settings()
    train_log = get_logger("aeropredict.training", log_file=cfg.logs_dir / "training.log")
    data_path = csv_path or cfg.data_raw_path

    train_log.info("Starting AeroPredict AI training pipeline (fast_mode=%s)", fast_mode)
    df = load_raw_dataset(csv_path=data_path, settings=cfg)

    validator = DatasetValidator(settings=cfg)
    val_report = validator.validate_raw_dataset(df)
    if not val_report.passed:
        raise ValueError(f"Dataset validation failed: {val_report.errors}")

    train_df, strat_test_df, temporal_df = _temporal_and_stratified_split(
        df=df,
        temporal_fraction=cfg.temporal_holdout_fraction,
        stratified_test_size=cfg.stratified_test_size,
        target_col=cfg.target_column,
        random_state=cfg.random_state,
    )
    y_train = train_df[cfg.target_column].to_numpy(dtype=int)
    y_strat_test = strat_test_df[cfg.target_column].to_numpy(dtype=int)
    y_temporal = temporal_df[cfg.target_column].to_numpy(dtype=int)

    train_log.info(
        "Splits created | train=%d | strat_test=%d | temporal_holdout=%d",
        len(train_df),
        len(strat_test_df),
        len(temporal_df),
    )

    # Fit preprocessing strictly on training split
    preprocessor = build_preprocessing_pipeline()
    X_train_t = preprocessor.fit_transform(train_df)
    X_test_t = preprocessor.transform(strat_test_df)
    X_temp_t = preprocessor.transform(temporal_df)
    feature_names = extract_feature_names(preprocessor)
    train_log.info("Transformed feature matrix shape: %s (%d features)", X_train_t.shape, len(feature_names))

    # Tune all 6 candidate algorithms
    candidates = _tune_models_with_optuna_and_random_search(
        X_train_t=X_train_t,
        y_train=y_train,
        random_state=cfg.random_state,
        n_optuna_trials=3 if fast_mode else 8,
        fast_mode=fast_mode,
    )

    cv_folds = 3 if fast_mode else cfg.cv_folds
    train_log.info("Preparing %d leakage-free Stratified CV folds...", cv_folds)
    cv_fold_cache = _prepare_leakage_free_cv_folds(
        train_df=train_df,
        y_train=y_train,
        n_splits=cv_folds,
        random_state=cfg.random_state,
    )
    comparison_rows: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}
    test_probas: Dict[str, np.ndarray] = {}
    temporal_probas: Dict[str, np.ndarray] = {}
    optimal_thresholds: Dict[str, float] = {}
    tuned_params_map: Dict[str, Dict[str, Any]] = {}

    for model_name, (base_est, best_params) in candidates.items():
        train_log.info("Running %d-fold CV and holdout evaluation for %s", cv_folds, model_name)
        oof_probs, cv_auc_mean, cv_auc_std = _compute_leakage_free_cv_oof(
            folds=cv_fold_cache,
            y_train=y_train,
            estimator=base_est,
        )
        opt_thresh, oof_bal_acc = find_optimal_threshold(y_train, oof_probs, criterion="balanced_accuracy")
        optimal_thresholds[model_name] = opt_thresh

        final_est = clone(base_est)
        final_est.fit(X_train_t, y_train)
        fitted_models[model_name] = final_est
        tuned_params_map[model_name] = best_params

        probs_test = final_est.predict_proba(X_test_t)[:, 1]
        probs_temp = final_est.predict_proba(X_temp_t)[:, 1]
        test_probas[model_name] = probs_test
        temporal_probas[model_name] = probs_temp

        m_test_opt = compute_classification_metrics(y_strat_test, probs_test, threshold=opt_thresh)
        m_test_def = compute_classification_metrics(y_strat_test, probs_test, threshold=0.50)
        m_temp_opt = compute_classification_metrics(y_temporal, probs_temp, threshold=opt_thresh)

        comparison_rows.append(
            {
                "model_name": model_name,
                "cv_roc_auc": cv_auc_mean,
                "cv_roc_auc_std": cv_auc_std,
                "optimal_threshold": opt_thresh,
                "oof_balanced_accuracy": oof_bal_acc,
                "test_accuracy": m_test_opt["accuracy"],
                "test_balanced_accuracy": m_test_opt["balanced_accuracy"],
                "test_precision": m_test_opt["precision"],
                "test_recall": m_test_opt["recall"],
                "test_f1": m_test_opt["f1"],
                "test_precision_class0": m_test_opt["precision_class0"],
                "test_recall_class0": m_test_opt["recall_class0"],
                "test_f1_class0": m_test_opt["f1_class0"],
                "test_macro_f1": m_test_opt["macro_f1"],
                "test_roc_auc": m_test_opt["roc_auc"],
                "test_pr_auc": m_test_opt["pr_auc"],
                "test_pr_auc_class0": m_test_opt["pr_auc_class0"],
                "test_mcc": m_test_opt["mcc"],
                "test_brier_score": m_test_opt["brier_score"],
                "test_default05_bal_acc": m_test_def["balanced_accuracy"],
                "test_default05_mcc": m_test_def["mcc"],
                "temporal_roc_auc": m_temp_opt["roc_auc"],
                "temporal_pr_auc": m_temp_opt["pr_auc"],
                "temporal_balanced_accuracy": m_temp_opt["balanced_accuracy"],
                "temporal_mcc": m_temp_opt["mcc"],
                "temporal_brier_score": m_temp_opt["brier_score"],
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    selected_name = _select_best_model(comparison_df)
    selected_model = fitted_models[selected_name]
    selected_threshold = optimal_thresholds[selected_name]
    train_log.info("Selected best model: %s (optimal_threshold=%.3f)", selected_name, selected_threshold)

    best_test_metrics_opt = compute_classification_metrics(
        y_strat_test, test_probas[selected_name], threshold=selected_threshold
    )
    best_test_metrics_def = compute_classification_metrics(
        y_strat_test, test_probas[selected_name], threshold=0.50
    )
    best_temp_metrics = compute_classification_metrics(
        y_temporal, temporal_probas[selected_name], threshold=selected_threshold
    )

    # Subgroup airport-tier generalization on Temporal Holdout
    origin_counts = train_df["Origin_Airport"].value_counts()
    metro_airports = set(origin_counts[origin_counts >= 5000].index)
    is_metro = temporal_df["Origin_Airport"].isin(metro_airports).to_numpy()

    def _subgroup_stats(mask: np.ndarray) -> Dict[str, Any]:
        if mask.sum() == 0 or len(np.unique(y_temporal[mask])) < 2:
            return {"n": int(mask.sum()), "delay_rate_pct": 0.0, "roc_auc": 0.0, "balanced_accuracy": 0.0}
        m = compute_classification_metrics(
            y_temporal[mask], temporal_probas[selected_name][mask], threshold=selected_threshold
        )
        return {
            "n": int(mask.sum()),
            "delay_rate_pct": round(float(y_temporal[mask].mean()) * 100.0, 2),
            "roc_auc": m["roc_auc"],
            "pr_auc_class0": m["pr_auc_class0"],
            "balanced_accuracy": m["balanced_accuracy"],
            "mcc": m["mcc"],
        }

    subgroup_metrics = {
        "metro_hubs": _subgroup_stats(is_metro),
        "regional_airports": _subgroup_stats(~is_metro),
    }

    # Persist evaluation comparison tables and plots
    comparison_df.to_csv(cfg.evaluation_dir / "model_comparison.csv", index=False)
    save_json(comparison_df.to_dict(orient="records"), cfg.evaluation_dir / "model_comparison.json")

    fi_df = _extract_model_feature_importance(selected_model, feature_names)
    fi_df.to_csv(cfg.evaluation_dir / "feature_importance.csv", index=False)

    save_evaluation_artifacts(
        y_test=y_strat_test,
        model_probas=test_probas,
        best_model_name=selected_name,
        best_metrics=best_test_metrics_opt,
        feature_importance_df=fi_df,
        out_dir=cfg.evaluation_dir,
    )
    learning_curve_data = compute_and_save_learning_curve(
        estimator=clone(selected_model),
        X=X_train_t,
        y=y_train,
        out_dir=cfg.evaluation_dir,
        model_name=selected_name,
        random_state=cfg.random_state,
    )

    # SHAP explainability global summary & sample waterfall
    bg_size = min(len(X_train_t), 300)
    rng = np.random.default_rng(cfg.random_state)
    bg_idx = rng.choice(len(X_train_t), size=bg_size, replace=False)
    background_sample = X_train_t[bg_idx]

    explainer = FlightDelayExplainer(
        model=selected_model,
        feature_names=feature_names,
        background_X=background_sample,
    )
    shap_sample_n = min(len(X_test_t), 1500)
    shap_global = explainer.compute_global_summary(
        X_sample=X_test_t[:shap_sample_n],
        y_sample=y_strat_test[:shap_sample_n],
        out_dir=cfg.evaluation_dir,
        random_state=cfg.random_state,
    )
    sample_shap_vals, sample_base = explainer.compute_shap_values(X_test_t[:1])
    FlightDelayExplainer.save_local_waterfall_png(
        shap_row=sample_shap_vals[0],
        base_value=sample_base,
        feature_names=feature_names,
        X_row=X_test_t[:1],
        out_path=cfg.evaluation_dir / "shap_sample_waterfall.png",
    )

    # Reference feature medians & distribution snapshot for UI defaults & drift monitoring
    reference_snapshot = train_df[
        [
            "Airline",
            "Origin_Airport",
            "Destination_Airport",
            "Weather",
            "Temperature_C",
            "Humidity_pct",
            "Wind_Speed_kmh",
            "Visibility_km",
            "Rainfall_mm",
            "Cloud_Cover_pct",
            "Origin_Congestion_Index",
            "Previous_Flight_Delay_Minutes",
            "Turnaround_Risk_Index",
        ]
    ].sample(min(len(train_df), 5000), random_state=cfg.random_state)

    numeric_defaults = {
        col: round(float(train_df[col].median()), 2)
        for col in (
            "Temperature_C",
            "Humidity_pct",
            "Wind_Speed_kmh",
            "Visibility_km",
            "Rainfall_mm",
            "Cloud_Cover_pct",
            "Origin_Congestion_Index",
            "Previous_Flight_Delay_Minutes",
            "Turnaround_Risk_Index",
        )
    }

    training_ts = datetime.now(timezone.utc).isoformat()
    dataset_sha = _compute_file_sha256(data_path) if data_path.exists() else "synthetic"
    metadata: Dict[str, Any] = {
        "selected_model": selected_name,
        "model_class": type(selected_model).__name__,
        "model_version": cfg.model_version,
        "training_date": training_ts,
        "dataset_path": str(data_path),
        "dataset_sha256": dataset_sha,
        "total_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "stratified_test_rows": int(len(strat_test_df)),
        "temporal_holdout_rows": int(len(temporal_df)),
        "temporal_holdout_date_range": (
            f"{temporal_df['Flight_Date'].min().strftime('%Y-%m-%d')} to "
            f"{temporal_df['Flight_Date'].max().strftime('%Y-%m-%d')}"
        ),
        "feature_count": int(len(feature_names)),
        "feature_names": feature_names,
        "decision_threshold": selected_threshold,
        "tuned_hyperparameters": tuned_params_map[selected_name],
        "stratified_test_metrics_optimal_threshold": best_test_metrics_opt,
        "stratified_test_metrics_default_threshold": best_test_metrics_def,
        "temporal_holdout_metrics": best_temp_metrics,
        "airport_tier_generalization": subgroup_metrics,
        "learning_curve": learning_curve_data,
        "shap_global_top25": shap_global["global_importance"],
        "permutation_importance_top25": shap_global["permutation_importance"],
        "airlines": sorted(df["Airline"].astype(str).unique().tolist()),
        "origin_airports": sorted(df["Origin_Airport"].astype(str).unique().tolist()),
        "destination_airports": sorted(df["Destination_Airport"].astype(str).unique().tolist()),
        "weather_categories": sorted(df["Weather"].astype(str).unique().tolist()),
        "numeric_defaults": numeric_defaults,
    }

    # Save model artifacts
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, cfg.models_dir / "preprocessing_pipeline.joblib", compress=3)
    joblib.dump(selected_model, cfg.models_dir / "best_model.joblib", compress=3)
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": selected_model,
            "feature_names": feature_names,
            "background_X": background_sample,
            "reference_df": reference_snapshot,
            "metadata": metadata,
        },
        cfg.models_dir / "model_bundle.joblib",
        compress=3,
    )
    save_json(metadata, cfg.models_dir / "model_metadata.json")
    reference_snapshot.to_csv(cfg.data_processed_dir / "reference_sample.csv", index=False)

    # Write Markdown evaluation & comparison reports
    write_evaluation_markdown_reports(
        comparison_df=comparison_df,
        temporal_metrics=best_temp_metrics,
        subgroup_metrics=subgroup_metrics,
        metadata=metadata,
        docs_dir=cfg.docs_dir,
    )

    # Register model in SQLite model_registry
    db = DatabaseManager(settings=cfg)
    db.register_model(
        model_name=selected_name,
        model_version=cfg.model_version,
        training_date=training_ts,
        evaluation_metrics={
            "test_roc_auc": best_test_metrics_opt["roc_auc"],
            "test_pr_auc": best_test_metrics_opt["pr_auc"],
            "test_pr_auc_class0": best_test_metrics_opt["pr_auc_class0"],
            "test_balanced_accuracy": best_test_metrics_opt["balanced_accuracy"],
            "test_mcc": best_test_metrics_opt["mcc"],
            "test_brier_score": best_test_metrics_opt["brier_score"],
            "temporal_roc_auc": best_temp_metrics["roc_auc"],
        },
        model_path=str(cfg.models_dir / "model_bundle.joblib"),
    )

    train_log.info("Training pipeline finished cleanly. Artifacts saved in %s", cfg.artifacts_dir)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate AeroPredict AI models.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run reduced CV/HPO trials for quick local testing.",
    )
    args = parser.parse_args()
    run_training_pipeline(fast_mode=args.fast)


if __name__ == "__main__":
    main()
