"""Data drift detection, prediction monitoring, and outcome evaluation utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)

MIN_DRIFT_SAMPLE_SIZE = 30
MIN_OUTCOME_SAMPLE_SIZE = 20


@dataclass
class DriftReport:
    """Structured result of feature distribution and drift monitoring."""

    sufficient_data: bool
    reference_size: int
    current_size: int
    message: str
    numeric_drift: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    categorical_drift: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    overall_status: str = "Insufficient Data"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using reference quantile edges."""
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, 1.0)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 4)


def compute_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_columns: Optional[List[str]] = None,
    categorical_columns: Optional[List[str]] = None,
    min_samples: int = MIN_DRIFT_SAMPLE_SIZE,
) -> DriftReport:
    """Compare feature distributions between training reference and live/current samples.

    Refuses to declare drift when current_df has fewer than ``min_samples`` rows.
    """
    ref_n = len(reference_df)
    cur_n = len(current_df)

    if cur_n < min_samples or ref_n < min_samples:
        return DriftReport(
            sufficient_data=False,
            reference_size=ref_n,
            current_size=cur_n,
            overall_status="Insufficient Data",
            message=(
                f"Need at least {min_samples} records in both reference ({ref_n}) and "
                f"current ({cur_n}) windows before claiming distribution drift."
            ),
        )

    num_cols = numeric_columns or [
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
    cat_cols = categorical_columns or [
        "Airline",
        "Origin_Airport",
        "Destination_Airport",
        "Weather",
    ]

    numeric_drift: Dict[str, Dict[str, Any]] = {}
    drift_alerts = 0
    moderate_alerts = 0

    for col in num_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()
        if len(ref_vals) < min_samples or len(cur_vals) < min_samples:
            continue

        psi = _compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        if psi >= 0.25:
            status = "Significant Shift"
            drift_alerts += 1
        elif psi >= 0.10:
            status = "Moderate Shift"
            moderate_alerts += 1
        else:
            status = "Stable"

        numeric_drift[col] = {
            "psi": psi,
            "ks_statistic": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 6),
            "ref_mean": round(float(np.mean(ref_vals)), 3),
            "cur_mean": round(float(np.mean(cur_vals)), 3),
            "ref_std": round(float(np.std(ref_vals)), 3),
            "cur_std": round(float(np.std(cur_vals)), 3),
            "status": status,
        }

    categorical_drift: Dict[str, Dict[str, Any]] = {}
    for col in cat_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_dist = reference_df[col].astype(str).value_counts(normalize=True)
        cur_dist = current_df[col].astype(str).value_counts(normalize=True)
        all_cats = sorted(set(ref_dist.index) | set(cur_dist.index))
        tvd = 0.5 * sum(abs(float(ref_dist.get(c, 0.0)) - float(cur_dist.get(c, 0.0))) for c in all_cats)
        unseen = sorted(set(cur_dist.index) - set(ref_dist.index))
        if tvd >= 0.20 or unseen:
            status = "Shift / Unseen Categories" if unseen else "Significant Shift"
            drift_alerts += 1
        elif tvd >= 0.10:
            status = "Moderate Shift"
            moderate_alerts += 1
        else:
            status = "Stable"

        categorical_drift[col] = {
            "total_variation_distance": round(float(tvd), 4),
            "unseen_categories": unseen,
            "status": status,
        }

    if drift_alerts > 0:
        overall = "Drift Detected"
    elif moderate_alerts > 0:
        overall = "Minor Shift Observed"
    else:
        overall = "Stable"

    return DriftReport(
        sufficient_data=True,
        reference_size=ref_n,
        current_size=cur_n,
        overall_status=overall,
        message=f"Evaluated {len(numeric_drift)} numeric and {len(categorical_drift)} categorical features.",
        numeric_drift=numeric_drift,
        categorical_drift=categorical_drift,
    )


def compute_prediction_distribution(history_df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize stored model predictions and risk category mix."""
    if history_df.empty:
        return {
            "total_predictions": 0,
            "predicted_delayed_count": 0,
            "predicted_delayed_pct": 0.0,
            "mean_probability": None,
            "risk_breakdown": {},
        }

    probs = pd.to_numeric(history_df["delay_probability"], errors="coerce").dropna()
    preds = pd.to_numeric(history_df["predicted_delay"], errors="coerce").dropna()
    risk_counts = (
        history_df["risk_category"].fillna("Unknown").value_counts().to_dict()
        if "risk_category" in history_df.columns
        else {}
    )
    return {
        "total_predictions": int(len(history_df)),
        "predicted_delayed_count": int((preds == 1).sum()),
        "predicted_delayed_pct": round(100.0 * float((preds == 1).mean()), 2) if len(preds) else 0.0,
        "mean_probability": round(float(probs.mean()), 4) if len(probs) else None,
        "median_probability": round(float(probs.median()), 4) if len(probs) else None,
        "risk_breakdown": {str(k): int(v) for k, v in risk_counts.items()},
    }


def evaluate_observed_outcomes(
    history_df: pd.DataFrame,
    min_labeled: int = MIN_OUTCOME_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Evaluate realized model performance once actual post-departure outcomes are recorded."""
    if history_df.empty or "actual_outcome" not in history_df.columns:
        return {
            "sufficient_data": False,
            "labeled_count": 0,
            "message": "No actual outcomes recorded yet.",
        }

    labeled = history_df.dropna(subset=["actual_outcome", "predicted_delay", "delay_probability"]).copy()
    n_labeled = len(labeled)
    if n_labeled < min_labeled:
        return {
            "sufficient_data": False,
            "labeled_count": int(n_labeled),
            "message": (
                f"Only {n_labeled} predictions have recorded actual outcomes "
                f"(minimum {min_labeled} required before evaluating degradation)."
            ),
        }

    y_true = labeled["actual_outcome"].astype(int).to_numpy()
    y_pred = labeled["predicted_delay"].astype(int).to_numpy()
    y_prob = labeled["delay_probability"].astype(float).to_numpy()

    return {
        "sufficient_data": True,
        "labeled_count": int(n_labeled),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "message": f"Evaluated across {n_labeled} flights with observed actual outcomes.",
    }
