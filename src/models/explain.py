"""SHAP and Permutation Feature Importance explainability for AeroPredict AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from sklearn.inspection import permutation_importance

from src.eda.visualizations import GREEN, NAVY, RED, SKY, _apply_aero_layout
from src.utils.logger import get_logger

logger = get_logger(__name__)

WEATHER_PREFIXES = (
    "Weather_",
    "Temperature_C",
    "Humidity_pct",
    "Wind_Speed_kmh",
    "Visibility_",
    "Rainfall_mm",
    "Cloud_Cover_pct",
    "Weather_Severity",
)

CONGESTION_PREFIXES = (
    "Origin_Congestion_Index",
    "Congestion_",
    "Peak_Hour",
    "Peak_x_Congestion",
    "Origin_Airport_",
    "Origin_Traffic_Share",
    "Route_Frequency",
)

OPERATIONAL_PREFIXES = (
    "Previous_Flight_Delay_Minutes",
    "Previous_Delay_",
    "Turnaround_Risk_Index",
    "Congestion_x_Turnaround",
    "Inbound_Delay_Ratio",
)


def _normalize_shap_output(
    raw_shap: Any,
    expected_val: Any,
) -> Tuple[np.ndarray, float]:
    """Normalize SHAP output across TreeExplainer/LinearExplainer variants to class-1 2D array."""
    if isinstance(raw_shap, shap.Explanation):
        vals = np.asarray(raw_shap.values)
        base = raw_shap.base_values
        if vals.ndim == 3:
            vals = vals[:, :, 1]
        base_arr = np.asarray(base)
        if base_arr.ndim >= 2:
            base_scalar = float(np.mean(base_arr[:, 1]))
        elif base_arr.ndim == 1 and base_arr.size == 2:
            base_scalar = float(base_arr[1])
        else:
            base_scalar = float(np.mean(base_arr))
        return vals, base_scalar

    if isinstance(raw_shap, list):
        vals = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0])
    else:
        vals = np.asarray(raw_shap)
        if vals.ndim == 3:
            vals = vals[:, :, 1]

    exp_arr = np.asarray(expected_val)
    if exp_arr.ndim >= 1 and exp_arr.size >= 2:
        base_scalar = float(exp_arr.ravel()[1])
    else:
        base_scalar = float(exp_arr.ravel()[0])
    return vals, base_scalar


def _categorize_driver(feature_name: str) -> str:
    """Group transformed feature name into aviation operational domain."""
    if feature_name.startswith(WEATHER_PREFIXES):
        return "Weather"
    if feature_name.startswith(CONGESTION_PREFIXES):
        return "Airport Congestion"
    if feature_name.startswith(OPERATIONAL_PREFIXES):
        return "Previous Operational Delays"
    if feature_name.startswith("Airline_"):
        return "Airline Carrier"
    if feature_name.startswith(("Destination_Airport_", "Destination_Traffic_Share")):
        return "Destination Route"
    return "Schedule & Calendar"


class FlightDelayExplainer:
    """Computes global and local SHAP explanations and domain-grouped risk drivers."""

    def __init__(
        self,
        model: Any,
        feature_names: List[str],
        background_X: Optional[np.ndarray] = None,
    ) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.background_X = background_X
        self.explainer = self._build_explainer(model, background_X)

    @staticmethod
    def _build_explainer(model: Any, background_X: Optional[np.ndarray]) -> Any:
        """Select optimal SHAP explainer for the fitted classifier."""
        model_cls = type(model).__name__
        if model_cls in {
            "LGBMClassifier",
            "XGBClassifier",
            "RandomForestClassifier",
            "DecisionTreeClassifier",
            "GradientBoostingClassifier",
            "HistGradientBoostingClassifier",
        }:
            return shap.TreeExplainer(model)
        if model_cls == "LogisticRegression" and background_X is not None:
            return shap.LinearExplainer(model, background_X)
        if background_X is not None:
            bg = background_X[: min(len(background_X), 100)]
            return shap.KernelExplainer(lambda x: model.predict_proba(x)[:, 1], bg)
        raise ValueError(f"Cannot build SHAP explainer for {model_cls} without background_X.")

    def compute_shap_values(self, X: np.ndarray) -> Tuple[np.ndarray, float]:
        """Compute class-1 SHAP matrix and scalar base value for transformed array X."""
        raw_vals = self.explainer.shap_values(X)
        exp_val = getattr(self.explainer, "expected_value", 0.0)
        vals, base = _normalize_shap_output(raw_vals, exp_val)
        if vals.ndim == 1:
            vals = vals.reshape(1, -1)
        return vals, base

    def compute_global_summary(
        self,
        X_sample: np.ndarray,
        y_sample: Optional[np.ndarray] = None,
        out_dir: Optional[Path] = None,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Compute global SHAP importance, permutation importance, and save plots."""
        shap_matrix, base_val = self.compute_shap_values(X_sample)
        mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)

        global_df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "mean_abs_shap": np.round(mean_abs_shap, 6),
                "domain": [_categorize_driver(f) for f in self.feature_names],
            }
        ).sort_values("mean_abs_shap", ascending=False)

        perm_df = pd.DataFrame()
        if y_sample is not None:
            n_perm = min(len(y_sample), 3000)
            perm_res = permutation_importance(
                self.model,
                X_sample[:n_perm],
                y_sample[:n_perm],
                scoring="roc_auc",
                n_repeats=5,
                random_state=random_state,
                n_jobs=-1,
            )
            perm_df = pd.DataFrame(
                {
                    "feature": self.feature_names,
                    "perm_importance_mean": np.round(perm_res.importances_mean, 6),
                    "perm_importance_std": np.round(perm_res.importances_std, 6),
                }
            ).sort_values("perm_importance_mean", ascending=False)

        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            global_df.to_csv(out_dir / "shap_global_importance.csv", index=False)
            if not perm_df.empty:
                perm_df.to_csv(out_dir / "permutation_importance.csv", index=False)
            self._save_global_plots(shap_matrix, X_sample, global_df, perm_df, out_dir)

        return {
            "base_value": base_val,
            "global_importance": global_df.head(25).to_dict(orient="records"),
            "permutation_importance": perm_df.head(25).to_dict(orient="records") if not perm_df.empty else [],
        }

    def _save_global_plots(
        self,
        shap_matrix: np.ndarray,
        X_sample: np.ndarray,
        global_df: pd.DataFrame,
        perm_df: pd.DataFrame,
        out_dir: Path,
    ) -> None:
        """Save SHAP summary beeswarm, dependence plots, and Plotly global charts."""
        # 1. SHAP summary beeswarm PNG
        plt.figure(figsize=(10, 7))
        shap.summary_plot(
            shap_matrix,
            X_sample,
            feature_names=self.feature_names,
            max_display=20,
            show=False,
        )
        plt.title("SHAP Summary Plot (Impact on Delay Log-Odds / Probability)", fontsize=13, color=NAVY)
        plt.tight_layout()
        plt.savefig(out_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()

        # 2. Top-3 SHAP dependence plots
        top_feats = global_df["feature"].head(3).tolist()
        for idx, feat in enumerate(top_feats, start=1):
            if feat not in self.feature_names:
                continue
            feat_idx = self.feature_names.index(feat)
            plt.figure(figsize=(8, 5))
            shap.dependence_plot(
                feat_idx,
                shap_matrix,
                X_sample,
                feature_names=self.feature_names,
                show=False,
            )
            plt.title(f"SHAP Dependence Plot – {feat}", color=NAVY)
            plt.tight_layout()
            plt.savefig(out_dir / f"shap_dependence_{idx}_{feat}.png", dpi=140, bbox_inches="tight")
            plt.close()

        # 3. Interactive Plotly SHAP Global Importance Bar
        top20 = global_df.head(20).sort_values("mean_abs_shap", ascending=True)
        fig = go.Figure(
            go.Bar(
                x=top20["mean_abs_shap"],
                y=top20["feature"],
                orientation="h",
                marker_color=SKY,
                customdata=top20["domain"],
                hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<br>Domain: %{customdata}<extra></extra>",
            )
        )
        fig.update_xaxes(title_text="Mean |SHAP Value| (Model Feature Attribution)")
        fig.update_yaxes(title_text="Feature")
        _apply_aero_layout(fig, "Global SHAP Feature Importance (Top 20)", height=540)
        fig.write_html(str(out_dir / "shap_global_importance.html"), include_plotlyjs="cdn")

        # 4. Permutation importance Plotly chart
        if not perm_df.empty:
            top_p = perm_df.head(20).sort_values("perm_importance_mean", ascending=True)
            pfig = go.Figure(
                go.Bar(
                    x=top_p["perm_importance_mean"],
                    y=top_p["feature"],
                    orientation="h",
                    marker_color=NAVY,
                    error_x=dict(type="data", array=top_p["perm_importance_std"], visible=True),
                )
            )
            pfig.update_xaxes(title_text="Mean ROC-AUC Drop on Permutation")
            pfig.update_yaxes(title_text="Feature")
            _apply_aero_layout(pfig, "Permutation Feature Importance (Top 20)", height=540)
            pfig.write_html(str(out_dir / "permutation_importance.html"), include_plotlyjs="cdn")

    def explain_instance(
        self,
        X_row_transformed: np.ndarray,
        raw_features_row: Optional[Dict[str, Any]] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Explain one flight prediction with SHAP attributions and domain summaries."""
        if X_row_transformed.ndim == 1:
            X_row_transformed = X_row_transformed.reshape(1, -1)

        shap_vals, base_val = self.compute_shap_values(X_row_transformed)
        row_shap = shap_vals[0]

        contributions = []
        for fname, sval in zip(self.feature_names, row_shap):
            contributions.append(
                {
                    "feature": fname,
                    "shap_value": round(float(sval), 5),
                    "abs_shap": round(abs(float(sval)), 5),
                    "direction": "Increases Delay Risk" if sval >= 0 else "Reduces Delay Risk",
                    "domain": _categorize_driver(fname),
                }
            )

        contrib_df = pd.DataFrame(contributions)
        increasing = (
            contrib_df[contrib_df["shap_value"] > 0]
            .sort_values("shap_value", ascending=False)
            .head(top_k)
            .to_dict(orient="records")
        )
        reducing = (
            contrib_df[contrib_df["shap_value"] < 0]
            .sort_values("shap_value", ascending=True)
            .head(top_k)
            .to_dict(orient="records")
        )
        top_overall = (
            contrib_df.sort_values("abs_shap", ascending=False)
            .head(top_k)
            .to_dict(orient="records")
        )

        # Aggregate attribution by operational domain
        domain_sums = (
            contrib_df.groupby("domain", as_index=False)["shap_value"]
            .sum()
            .sort_values("shap_value", ascending=False)
        )
        domain_effects = {
            row["domain"]: round(float(row["shap_value"]), 5)
            for _, row in domain_sums.iterrows()
        }

        def _describe_domain(domain_key: str, context_note: str) -> str:
            val = domain_effects.get(domain_key, 0.0)
            if val > 0.05:
                return f"{domain_key} features increased predicted delay score (+{val:.3f} log-odds/margin). {context_note}"
            if val < -0.05:
                return f"{domain_key} features reduced predicted delay score ({val:.3f} log-odds/margin). {context_note}"
            return f"{domain_key} features had minimal net impact ({val:+.3f}) on this prediction. {context_note}"

        weather_note = ""
        congestion_note = ""
        ops_note = ""
        if raw_features_row:
            weather_note = (
                f"Observed inputs: {raw_features_row.get('Weather', 'N/A')}, "
                f"Rain={raw_features_row.get('Rainfall_mm', 'N/A')} mm, "
                f"Visibility={raw_features_row.get('Visibility_km', 'N/A')} km."
            )
            congestion_note = (
                f"Origin={raw_features_row.get('Origin_Airport', 'N/A')}, "
                f"Congestion={raw_features_row.get('Origin_Congestion_Index', 'N/A')}, "
                f"Peak_Hour={raw_features_row.get('Peak_Hour', 'N/A')}."
            )
            ops_note = (
                f"Inbound Delay={raw_features_row.get('Previous_Flight_Delay_Minutes', 'N/A')} min, "
                f"Turnaround Risk={raw_features_row.get('Turnaround_Risk_Index', 'N/A')}."
            )

        return {
            "base_value": round(float(base_val), 5),
            "total_shap_sum": round(float(np.sum(row_shap)), 5),
            "increasing_drivers": increasing,
            "reducing_drivers": reducing,
            "top_drivers": top_overall,
            "domain_effects": domain_effects,
            "weather_narrative": _describe_domain("Weather", weather_note),
            "congestion_narrative": _describe_domain("Airport Congestion", congestion_note),
            "operational_narrative": _describe_domain("Previous Operational Delays", ops_note),
            "disclaimer": (
                "SHAP values quantify statistical feature attributions within the trained model "
                "relative to the training baseline and do not establish causal proof."
            ),
        }

    @staticmethod
    def plot_local_waterfall_plotly(
        explanation: Dict[str, Any],
        top_n: int = 12,
        title: str = "Local SHAP Feature Contribution Breakdown",
    ) -> go.Figure:
        """Render an interactive Plotly waterfall/bar attribution chart for one flight."""
        drivers = explanation.get("top_drivers", [])[:top_n]
        if not drivers:
            return go.Figure()
        df_d = pd.DataFrame(drivers).iloc[::-1]
        colors = [RED if v >= 0 else GREEN for v in df_d["shap_value"]]
        fig = go.Figure(
            go.Bar(
                x=df_d["shap_value"],
                y=df_d["feature"],
                orientation="h",
                marker_color=colors,
                text=df_d["shap_value"].map(lambda v: f"{v:+.3f}"),
                textposition="outside",
                customdata=df_d["domain"],
                hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:+.4f}<br>Domain: %{customdata}<extra></extra>",
            )
        )
        fig.add_vline(x=0.0, line_color=NAVY, line_width=1.5)
        fig.update_xaxes(title_text="SHAP Contribution (+ Increases Delay Risk | - Reduces Risk)")
        fig.update_yaxes(title_text="Engineered Feature")
        return _apply_aero_layout(fig, title, height=430)

    @staticmethod
    def save_local_waterfall_png(
        shap_row: np.ndarray,
        base_value: float,
        feature_names: List[str],
        X_row: np.ndarray,
        out_path: Path,
    ) -> Path:
        """Save a native SHAP waterfall PNG for documentation or reporting."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        exp = shap.Explanation(
            values=shap_row,
            base_values=base_value,
            data=X_row[0] if X_row.ndim == 2 else X_row,
            feature_names=feature_names,
        )
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(exp, max_display=12, show=False)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        return out_path
