"""Automated dataset profiling report generator for Phase 1 inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.config.settings import Settings, get_settings
from src.data.loader import load_raw_dataset
from src.data.validator import DatasetValidator
from src.utils.io_helpers import save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _summarize_categoricals(df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
    """Compute cardinality, top values, and class delay rates for categorical columns."""
    cat_cols = [c for c in df.select_dtypes(include=["object", "string", "category"]).columns]
    summaries: Dict[str, Any] = {}
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False)
        top_10 = {str(k): int(v) for k, v in vc.head(10).items()}
        entry: Dict[str, Any] = {
            "unique_count": int(df[col].nunique(dropna=False)),
            "top_values": top_10,
        }
        if target_col in df.columns and df[col].nunique() <= 100:
            rates = (
                df.groupby(col)[target_col]
                .agg(["count", "mean"])
                .sort_values("mean", ascending=False)
            )
            entry["delay_rate_by_category"] = {
                str(idx): {
                    "count": int(row["count"]),
                    "delay_rate_pct": round(float(row["mean"]) * 100.0, 2),
                }
                for idx, row in rates.head(20).iterrows()
            }
        summaries[col] = entry
    return summaries


def _summarize_numericals(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute descriptive statistics and skewness for all numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    summaries: Dict[str, Dict[str, float]] = {}
    for col in num_df.columns:
        s = num_df[col].dropna()
        summaries[col] = {
            "count": int(s.count()),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "p25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "p75": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
            "skew": round(float(s.skew()), 4),
        }
    return summaries


def _compute_correlations(df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
    """Compute Pearson correlation matrix and top correlations with Delay_Target."""
    num_df = df.select_dtypes(include=[np.number])
    corr_matrix = num_df.corr().round(4)
    target_corrs = {}
    if target_col in corr_matrix.columns:
        sorted_corrs = corr_matrix[target_col].drop(labels=[target_col], errors="ignore")
        sorted_corrs = sorted_corrs.reindex(
            sorted_corrs.abs().sort_values(ascending=False).index
        )
        target_corrs = {col: float(val) for col, val in sorted_corrs.items()}

    return {
        "target_correlations": target_corrs,
        "matrix": {
            row: {col: float(corr_matrix.loc[row, col]) for col in corr_matrix.columns}
            for row in corr_matrix.index
        },
    }


def _render_markdown_profile(profile: Dict[str, Any]) -> str:
    """Render a concise Markdown summary from the structured profiling JSON."""
    val = profile["validation"]
    target = val["target_audit"]
    leak = val["leakage_audit"]
    corrs = profile["correlations"]["target_correlations"]

    lines = [
        "# AeroPredict AI – Automated Dataset Profiling Report",
        "",
        "## 1. Overview & Validation Status",
        f"- **Rows**: {val['row_count']:,}",
        f"- **Columns**: {val['column_count']}",
        f"- **Validation Passed**: {val['passed']}",
        f"- **Exact Duplicate Rows**: {val['duplicate_rows']:,}",
        f"- **Duplicate Flight Schedule Keys**: {val['exact_flight_key_duplicates']:,}",
        f"- **Date Span**: {leak.get('date_min', 'N/A')} to {leak.get('date_max', 'N/A')} ({leak.get('unique_dates', 'N/A')} unique dates)",
        "",
        "## 2. Target Distribution & `Departure_Delay` Relationship",
        f"- **Delayed (`Delay_Target=1`)**: {target.get('class_counts', {}).get('1', 0):,} ({target.get('delayed_rate_pct', 0):.2f}%)",
        f"- **Non-Delayed (`Delay_Target=0`)**: {target.get('class_counts', {}).get('0', 0):,} ({target.get('non_delayed_rate_pct', 0):.2f}%)",
        f"- **Match Rate (`Departure_Delay >= 15`)**: {target.get('match_rate_ge_15', 'N/A')}",
        f"- **Match Rate (`Departure_Delay > 15`)**: {target.get('match_rate_gt_15', 'N/A')}",
        f"- **Match Rate (`Departure_Delay >= 30`)**: {target.get('match_rate_ge_30', 'N/A')}",
        "",
        "## 3. Leakage, Identifier & Operational Availability Audit",
        "- **Forbidden Post-Departure Feature**: `Departure_Delay` (never used for training or inference).",
        f"- **Identifier Column**: `Flight_Number` has {leak.get('flight_number_unique_count', 'N/A'):,} unique values (uniqueness ratio {leak.get('flight_number_uniqueness_ratio', 'N/A')}) — excluded as raw ID.",
        f"- **`Previous_Flight_Delay_Minutes` correlation with target**: {leak.get('Previous_Flight_Delay_Minutes_corr_with_target', 'N/A')}",
        f"- **`Turnaround_Risk_Index` correlation with target**: {leak.get('Turnaround_Risk_Index_corr_with_target', 'N/A')}",
        f"- **`Origin_Congestion_Index` correlation with target**: {leak.get('Origin_Congestion_Index_corr_with_target', 'N/A')}",
        "",
        "## 4. Top Numerical Correlations with `Delay_Target` (incl. leakage reference)",
    ]
    for feat, corr_val in list(corrs.items())[:15]:
        tag = " *(POST-DEPARTURE LEAKAGE - EXCLUDED)*" if feat == "Departure_Delay" else ""
        lines.append(f"- `{feat}`: {corr_val:+.4f}{tag}")

    lines.extend(["", "## 5. Categorical Cardinality"])
    for col, info in profile["categorical_summary"].items():
        lines.append(f"- `{col}`: {info['unique_count']} unique values")

    if val["warnings"]:
        lines.extend(["", "## 6. Validation Warnings"])
        for w in val["warnings"]:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"


def generate_dataset_profile(
    csv_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Run full Phase 1 validation & profiling and persist JSON/Markdown reports."""
    cfg = settings or get_settings()
    df = load_raw_dataset(csv_path=csv_path, settings=cfg)
    validator = DatasetValidator(settings=cfg)
    validation_report = validator.validate_raw_dataset(df)

    profile: Dict[str, Any] = {
        "dataset_path": str(csv_path or cfg.data_raw_path),
        "validation": validation_report.to_dict(),
        "categorical_summary": _summarize_categoricals(df, cfg.target_column),
        "numerical_summary": _summarize_numericals(df),
        "correlations": _compute_correlations(df, cfg.target_column),
    }

    json_out = save_json(profile, cfg.artifacts_dir / "dataset_profile.json")
    md_out = cfg.artifacts_dir / "dataset_profile.md"
    md_out.write_text(_render_markdown_profile(profile), encoding="utf-8")

    logger.info("Saved dataset profiling reports to %s and %s", json_out, md_out)
    return profile


if __name__ == "__main__":
    generate_dataset_profile()
