"""Model evaluation metrics, curves, calibration, and report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

from src.eda.visualizations import BLUE, GREEN, NAVY, RED, SKY, _apply_aero_layout
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute comprehensive imbalanced binary classification evaluation metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    cls_report = classification_report(
        y_true_arr,
        y_pred,
        target_names=["On-Time (0)", "Delayed (1)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, pos_label=1, zero_division=0)), 4),
        "precision_class0": round(float(precision_score(y_true_arr, y_pred, pos_label=0, zero_division=0)), 4),
        "recall_class0": round(float(recall_score(y_true_arr, y_pred, pos_label=0, zero_division=0)), 4),
        "f1_class0": round(float(f1_score(y_true_arr, y_pred, pos_label=0, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "pr_auc_class0": round(float(average_precision_score(1 - y_true_arr, 1.0 - y_prob_arr)), 4),
        "mcc": round(float(matthews_corrcoef(y_true_arr, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "classification_report": cls_report,
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    criterion: str = "balanced_accuracy",
) -> Tuple[float, float]:
    """Find probability threshold maximizing balanced_accuracy, macro_f1, or mcc."""
    best_thresh = 0.50
    best_score = -1.0
    for thresh in np.linspace(0.15, 0.90, 76):
        y_pred = (y_prob >= thresh).astype(int)
        if criterion == "mcc":
            score = float(matthews_corrcoef(y_true, y_pred))
        elif criterion == "macro_f1":
            score = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        else:
            score = float(balanced_accuracy_score(y_true, y_pred))
        if score > best_score:
            best_score = score
            best_thresh = float(thresh)
    return round(best_thresh, 3), round(best_score, 4)


def plot_confusion_matrix_plotly(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    title: str = "Confusion Matrix (Selected Model)",
) -> go.Figure:
    """Create an annotated interactive Plotly confusion matrix heatmap."""
    z = [[tn, fp], [fn, tp]]
    total = max(tn + fp + fn + tp, 1)
    text = [
        [f"TN: {tn:,}<br>({tn / total:.1%})", f"FP: {fp:,}<br>({fp / total:.1%})"],
        [f"FN: {fn:,}<br>({fn / total:.1%})", f"TP: {tp:,}<br>({tp / total:.1%})"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted On-Time (0)", "Predicted Delayed (1)"],
            y=["Actual On-Time (0)", "Actual Delayed (1)"],
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_aero_layout(fig, title, height=400)


def plot_roc_curves_plotly(
    y_true: np.ndarray,
    model_probas: Dict[str, np.ndarray],
    title: str = "ROC Curves Comparison",
) -> go.Figure:
    """Create multi-model ROC curve comparison figure."""
    fig = go.Figure()
    palette = [NAVY, SKY, GREEN, "#F59E0B", RED, "#6366F1"]
    for idx, (name, probs) in enumerate(model_probas.items()):
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc_val = roc_auc_score(y_true, probs)
        # Downsample curve points for responsive browser rendering
        step = max(1, len(fpr) // 300)
        fig.add_trace(
            go.Scatter(
                x=fpr[::step],
                y=tpr[::step],
                mode="lines",
                name=f"{name} (AUC = {auc_val:.4f})",
                line=dict(width=2.5, color=palette[idx % len(palette)]),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (0.50)",
            line=dict(dash="dash", color="#94A3B8", width=1.5),
        )
    )
    fig.update_xaxes(title_text="False Positive Rate (1 - Specificity)")
    fig.update_yaxes(title_text="True Positive Rate (Recall)")
    return _apply_aero_layout(fig, title, height=450)


def plot_pr_curves_plotly(
    y_true: np.ndarray,
    model_probas: Dict[str, np.ndarray],
    title: str = "Precision-Recall Curves (Delayed Class & Minority On-Time Reference)",
) -> go.Figure:
    """Create multi-model Precision-Recall curve figure."""
    fig = go.Figure()
    palette = [NAVY, SKY, GREEN, "#F59E0B", RED, "#6366F1"]
    for idx, (name, probs) in enumerate(model_probas.items()):
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap_val = average_precision_score(y_true, probs)
        step = max(1, len(rec) // 300)
        fig.add_trace(
            go.Scatter(
                x=rec[::step],
                y=prec[::step],
                mode="lines",
                name=f"{name} (PR-AUC = {ap_val:.4f})",
                line=dict(width=2.5, color=palette[idx % len(palette)]),
            )
        )
    baseline = float(np.mean(y_true))
    fig.add_hline(
        y=baseline,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text=f"Positive Prevalence ({baseline:.2%})",
    )
    fig.update_xaxes(title_text="Recall")
    fig.update_yaxes(title_text="Precision")
    return _apply_aero_layout(fig, title, height=450)


def plot_calibration_curves_plotly(
    y_true: np.ndarray,
    model_probas: Dict[str, np.ndarray],
    title: str = "Probability Calibration Curves (Reliability Diagram)",
) -> go.Figure:
    """Create calibration reliability diagram across candidate models."""
    fig = go.Figure()
    palette = [NAVY, SKY, GREEN, "#F59E0B", RED, "#6366F1"]
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(dash="dash", color="#94A3B8", width=1.5),
        )
    )
    for idx, (name, probs) in enumerate(model_probas.items()):
        prob_true, prob_pred = calibration_curve(y_true, np.clip(probs, 0.0, 1.0), n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_true, probs)
        fig.add_trace(
            go.Scatter(
                x=prob_pred,
                y=prob_true,
                mode="lines+markers",
                name=f"{name} (Brier = {brier:.4f})",
                line=dict(width=2.3, color=palette[idx % len(palette)]),
            )
        )
    fig.update_xaxes(title_text="Mean Predicted Probability")
    fig.update_yaxes(title_text="Observed Fraction Delayed")
    return _apply_aero_layout(fig, title, height=440)


def compute_and_save_learning_curve(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    out_dir: Path,
    model_name: str,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute stratified learning curve and save Plotly HTML and PNG artifacts."""
    # Sample up to 35,000 rows so learning curve computation remains tractable & representative
    if len(y) > 35000:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(y), size=35000, replace=False)
        X_sub, y_sub = X[idx], y[idx]
    else:
        X_sub, y_sub = X, y

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    train_sizes, train_scores, val_scores = learning_curve(
        estimator,
        X_sub,
        y_sub,
        cv=cv,
        scoring="roc_auc",
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=-1,
    )
    tr_mean = train_scores.mean(axis=1)
    tr_std = train_scores.std(axis=1)
    va_mean = val_scores.mean(axis=1)
    va_std = val_scores.std(axis=1)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=train_sizes,
            y=tr_mean,
            mode="lines+markers",
            name="Training ROC-AUC",
            line=dict(color=NAVY, width=2.5),
            error_y=dict(type="data", array=tr_std, visible=True),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=train_sizes,
            y=va_mean,
            mode="lines+markers",
            name="Cross-Validation ROC-AUC",
            line=dict(color=RED, width=2.5),
            error_y=dict(type="data", array=va_std, visible=True),
        )
    )
    fig.update_xaxes(title_text="Training Sample Size")
    fig.update_yaxes(title_text="ROC-AUC Score")
    _apply_aero_layout(fig, f"Learning Curve – {model_name}", height=420)
    fig.write_html(str(out_dir / "learning_curve.html"), include_plotlyjs="cdn")

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, tr_mean, "o-", color=NAVY, label="Train ROC-AUC")
    plt.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std, alpha=0.15, color=NAVY)
    plt.plot(train_sizes, va_mean, "o-", color=RED, label="CV ROC-AUC")
    plt.fill_between(train_sizes, va_mean - va_std, va_mean + va_std, alpha=0.15, color=RED)
    plt.title(f"Learning Curve – {model_name}")
    plt.xlabel("Training Samples")
    plt.ylabel("ROC-AUC")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "learning_curve.png", dpi=150)
    plt.close()

    return {
        "train_sizes": train_sizes.tolist(),
        "train_auc_mean": np.round(tr_mean, 4).tolist(),
        "val_auc_mean": np.round(va_mean, 4).tolist(),
    }


def save_evaluation_artifacts(
    y_test: np.ndarray,
    model_probas: Dict[str, np.ndarray],
    best_model_name: str,
    best_metrics: Dict[str, Any],
    feature_importance_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Persist all evaluation plots (HTML + PNG) under artifacts/evaluation/."""
    out_dir.mkdir(parents=True, exist_ok=True)

    cm_fig = plot_confusion_matrix_plotly(
        best_metrics["tn"],
        best_metrics["fp"],
        best_metrics["fn"],
        best_metrics["tp"],
        title=f"Confusion Matrix – {best_model_name} (Threshold {best_metrics['threshold']:.2f})",
    )
    cm_fig.write_html(str(out_dir / "confusion_matrix.html"), include_plotlyjs="cdn")

    roc_fig = plot_roc_curves_plotly(y_test, model_probas)
    roc_fig.write_html(str(out_dir / "roc_curves.html"), include_plotlyjs="cdn")

    pr_fig = plot_pr_curves_plotly(y_test, model_probas)
    pr_fig.write_html(str(out_dir / "pr_curves.html"), include_plotlyjs="cdn")

    cal_fig = plot_calibration_curves_plotly(y_test, model_probas)
    cal_fig.write_html(str(out_dir / "calibration_curves.html"), include_plotlyjs="cdn")

    # Feature importance chart
    top_fi = feature_importance_df.head(20).sort_values("importance", ascending=True)
    fi_fig = go.Figure(
        go.Bar(
            x=top_fi["importance"],
            y=top_fi["feature"],
            orientation="h",
            marker_color=BLUE,
        )
    )
    fi_fig.update_xaxes(title_text="Importance Score")
    fi_fig.update_yaxes(title_text="Feature")
    _apply_aero_layout(fi_fig, f"Top 20 Feature Importances – {best_model_name}", height=540)
    fi_fig.write_html(str(out_dir / "feature_importance.html"), include_plotlyjs="cdn")

    # Static PNG suite for reports
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for name, probs in model_probas.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        axes[0, 0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, probs):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, probs)
        axes[0, 1].plot(rec, prec, label=f"{name} ({average_precision_score(y_test, probs):.3f})")
        pt, pp = calibration_curve(y_test, np.clip(probs, 0.0, 1.0), n_bins=10, strategy="quantile")
        axes[1, 0].plot(pp, pt, "o-", label=name)

    axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0, 0].set_title("ROC Curves")
    axes[0, 0].set_xlabel("False Positive Rate")
    axes[0, 0].set_ylabel("True Positive Rate")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].set_title("Precision-Recall Curves")
    axes[0, 1].set_xlabel("Recall")
    axes[0, 1].set_ylabel("Precision")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1, 0].set_title("Calibration Curves")
    axes[1, 0].set_xlabel("Predicted Probability")
    axes[1, 0].set_ylabel("Observed Fraction Delayed")
    axes[1, 0].legend(fontsize=8)

    cm_mat = np.array([[best_metrics["tn"], best_metrics["fp"]], [best_metrics["fn"], best_metrics["tp"]]])
    axes[1, 1].imshow(cm_mat, cmap="Blues")
    axes[1, 1].set_title(f"Confusion Matrix ({best_model_name})")
    axes[1, 1].set_xticks([0, 1], ["Pred 0", "Pred 1"])
    axes[1, 1].set_yticks([0, 1], ["True 0", "True 1"])
    for i in range(2):
        for j in range(2):
            axes[1, 1].text(j, i, f"{cm_mat[i, j]:,}", ha="center", va="center", color="black", fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "evaluation_dashboard_summary.png", dpi=150)
    plt.close(fig)

    # Feature importance PNG
    plt.figure(figsize=(10, 7))
    plt.barh(top_fi["feature"], top_fi["importance"], color=NAVY)
    plt.title(f"Top 20 Feature Importances – {best_model_name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close()


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without extra deps."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    separator = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = [str(row[c]) for c in df.columns]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def write_evaluation_markdown_reports(
    comparison_df: pd.DataFrame,
    temporal_metrics: Dict[str, Any],
    subgroup_metrics: Dict[str, Any],
    metadata: Dict[str, Any],
    docs_dir: Path,
) -> None:
    """Write model comparison and detailed evaluation Markdown reports."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    comp_table = _df_to_markdown(comparison_df)

    comp_md = "\n".join(
        [
            "# AeroPredict AI – Model Comparison Report",
            "",
            f"- **Selected Model**: {metadata['selected_model']}",
            f"- **Model Version**: {metadata['model_version']}",
            f"- **Training Timestamp**: {metadata['training_date']}",
            f"- **Decision Threshold**: {metadata['decision_threshold']} (optimized via out-of-fold validation; default 0.50 metrics also tracked)",
            f"- **Selection Criterion**: Stratified & temporal ROC-AUC, PR-AUC (including minority class 0 PR-AUC), Balanced Accuracy, MCC, and Brier calibration.",
            "",
            "## Candidate Model Comparison (Stratified Holdout Test Set)",
            "",
            comp_table,
            "",
            "## Key Takeaways",
            "- Target class imbalance is **86.62% Delayed (1)** vs **13.38% On-Time (0)**, so raw accuracy alone is misleading (a trivial all-delay baseline achieves 86.62% accuracy with 0.00 Balanced Accuracy / 0.00 MCC).",
            "- Models are evaluated primarily on **ROC-AUC**, **PR-AUC (both positive and minority class 0)**, **Balanced Accuracy**, **MCC**, and **Brier Score**.",
            "- All models strictly exclude `Departure_Delay` (post-departure leakage) and `Flight_Number` (high-cardinality identifier).",
            "",
        ]
    )
    (docs_dir / "model_comparison_report.md").write_text(comp_md, encoding="utf-8")

    best_test = metadata["stratified_test_metrics_optimal_threshold"]
    best_default = metadata["stratified_test_metrics_default_threshold"]
    eval_md = "\n".join(
        [
            "# AeroPredict AI – Detailed Model Evaluation Report",
            "",
            f"## 1. Selected Production Model: {metadata['selected_model']} (v{metadata['model_version']})",
            f"- **Training Samples**: {metadata['train_rows']:,}",
            f"- **Stratified Test Samples**: {metadata['stratified_test_rows']:,}",
            f"- **Temporal Holdout Samples**: {metadata['temporal_holdout_rows']:,} ({metadata['temporal_holdout_date_range']})",
            "",
            "## 2. Stratified Test Set Performance",
            "### Optimal Decision Threshold (`threshold = " + str(metadata["decision_threshold"]) + "`)",
            f"- **Accuracy**: {best_test['accuracy']:.4f}",
            f"- **Balanced Accuracy**: {best_test['balanced_accuracy']:.4f}",
            f"- **ROC-AUC**: {best_test['roc_auc']:.4f}",
            f"- **PR-AUC (Delayed=1)**: {best_test['pr_auc']:.4f}",
            f"- **PR-AUC (On-Time=0 minority)**: {best_test['pr_auc_class0']:.4f}",
            f"- **Precision / Recall / F1 (Delayed=1)**: {best_test['precision']:.4f} / {best_test['recall']:.4f} / {best_test['f1']:.4f}",
            f"- **Precision / Recall / F1 (On-Time=0)**: {best_test['precision_class0']:.4f} / {best_test['recall_class0']:.4f} / {best_test['f1_class0']:.4f}",
            f"- **Matthews Correlation Coefficient (MCC)**: {best_test['mcc']:.4f}",
            f"- **Brier Score**: {best_test['brier_score']:.4f}",
            f"- **Confusion Matrix**: TN={best_test['tn']:,}, FP={best_test['fp']:,}, FN={best_test['fn']:,}, TP={best_test['tp']:,}",
            "",
            "### Standard `0.50` Threshold Reference",
            f"- **Accuracy**: {best_default['accuracy']:.4f} | **Balanced Accuracy**: {best_default['balanced_accuracy']:.4f} | **MCC**: {best_default['mcc']:.4f}",
            "",
            "## 3. Temporal Holdout Evaluation (Chronological Future Window)",
            f"- **ROC-AUC**: {temporal_metrics['roc_auc']:.4f}",
            f"- **PR-AUC (Delayed=1)**: {temporal_metrics['pr_auc']:.4f}",
            f"- **PR-AUC (On-Time=0)**: {temporal_metrics['pr_auc_class0']:.4f}",
            f"- **Balanced Accuracy**: {temporal_metrics['balanced_accuracy']:.4f}",
            f"- **MCC**: {temporal_metrics['mcc']:.4f}",
            f"- **Brier Score**: {temporal_metrics['brier_score']:.4f}",
            "",
            "## 4. Airport-Tier Generalization Analysis (Temporal Holdout)",
            f"- **Metro Hubs (>=5,000 flights)**: n={subgroup_metrics['metro_hubs']['n']:,}, Delay Rate={subgroup_metrics['metro_hubs']['delay_rate_pct']:.2f}%, ROC-AUC={subgroup_metrics['metro_hubs']['roc_auc']:.4f}, Balanced Accuracy={subgroup_metrics['metro_hubs']['balanced_accuracy']:.4f}",
            f"- **Regional Airports (<5,000 flights)**: n={subgroup_metrics['regional_airports']['n']:,}, Delay Rate={subgroup_metrics['regional_airports']['delay_rate_pct']:.2f}%, ROC-AUC={subgroup_metrics['regional_airports']['roc_auc']:.4f}, Balanced Accuracy={subgroup_metrics['regional_airports']['balanced_accuracy']:.4f}",
            "",
            "## 5. Leakage & Operational Availability Caveats",
            "- `Departure_Delay` is excluded everywhere because it is observed post-departure.",
            "- `Previous_Flight_Delay_Minutes` and `Turnaround_Risk_Index` are short-horizon tactical dispatch indicators (available T-3h to T-45m before departure); long-range schedule queries require explicit user estimates.",
            "- High historical delayed rate (~86.6%) reflects the provided dataset distribution and should not be extrapolated as raw live DGCA operational delay prevalence without live feed calibration.",
            "",
        ]
    )
    (docs_dir / "model_evaluation_report.md").write_text(eval_md, encoding="utf-8")
