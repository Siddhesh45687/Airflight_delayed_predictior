"""Schema, data quality, outlier, and leakage validation for flight delay data."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config.settings import Settings, get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    """Structured result of dataset schema, quality, and leakage checks."""

    passed: bool
    row_count: int
    column_count: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    missing_columns: List[str] = field(default_factory=list)
    unexpected_columns: List[str] = field(default_factory=list)
    dtype_summary: Dict[str, str] = field(default_factory=dict)
    missing_values: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    duplicate_rows: int = 0
    exact_flight_key_duplicates: int = 0
    out_of_bounds_counts: Dict[str, int] = field(default_factory=dict)
    outlier_summary: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    target_audit: Dict[str, Any] = field(default_factory=dict)
    leakage_audit: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert validation report to JSON-serializable dictionary."""
        return asdict(self)


class DatasetValidator:
    """Validates raw training datasets and incoming inference payloads."""

    NUMERIC_COLUMNS = (
        "Scheduled_Departure_Hour",
        "Scheduled_Departure_Minute",
        "Day_of_Week",
        "Month",
        "Is_Weekend",
        "Peak_Hour",
        "Temperature_C",
        "Humidity_pct",
        "Wind_Speed_kmh",
        "Visibility_km",
        "Rainfall_mm",
        "Cloud_Cover_pct",
        "Origin_Congestion_Index",
        "Previous_Flight_Delay_Minutes",
        "Turnaround_Risk_Index",
        "Departure_Delay",
        "Delay_Target",
    )

    CATEGORICAL_COLUMNS = (
        "Airline",
        "Flight_Number",
        "Origin_Airport",
        "Destination_Airport",
        "Weather",
    )

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def validate_raw_dataset(self, df: pd.DataFrame) -> ValidationReport:
        """Perform comprehensive validation on the full raw training dataset."""
        errors: List[str] = []
        warnings: List[str] = []

        expected_set = set(self.settings.expected_columns)
        actual_set = set(df.columns)
        missing_cols = sorted(expected_set - actual_set)
        unexpected_cols = sorted(actual_set - expected_set)

        if missing_cols:
            errors.append(f"Missing expected columns: {missing_cols}")
        if unexpected_cols:
            warnings.append(f"Unexpected extra columns present: {unexpected_cols}")

        dtype_summary = {col: str(dtype) for col, dtype in df.dtypes.items()}

        # Verify numeric columns can be interpreted numerically
        for col in self.NUMERIC_COLUMNS:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                errors.append(f"Column '{col}' must be numeric, found '{df[col].dtype}'.")

        # Verify Flight_Date validity
        if "Flight_Date" in df.columns:
            parsed_dates = pd.to_datetime(df["Flight_Date"], errors="coerce")
            invalid_dates = int(parsed_dates.isna().sum())
            if invalid_dates > 0:
                errors.append(f"Column 'Flight_Date' has {invalid_dates} unparseable values.")

        # Missing value analysis
        missing_values: Dict[str, Dict[str, Any]] = {}
        for col in df.columns:
            miss_cnt = int(df[col].isna().sum())
            missing_values[col] = {
                "count": miss_cnt,
                "pct": round(100.0 * miss_cnt / max(len(df), 1), 4),
            }
            if miss_cnt > 0:
                warnings.append(f"Column '{col}' contains {miss_cnt} missing values.")

        # Duplicate detection
        duplicate_rows = int(df.duplicated().sum())
        flight_key_cols = [
            c
            for c in (
                "Flight_Date",
                "Airline",
                "Flight_Number",
                "Origin_Airport",
                "Destination_Airport",
                "Scheduled_Departure_Hour",
                "Scheduled_Departure_Minute",
            )
            if c in df.columns
        ]
        exact_key_dups = int(df.duplicated(subset=flight_key_cols).sum()) if flight_key_cols else 0
        if duplicate_rows > 0:
            warnings.append(f"Found {duplicate_rows} exact duplicate rows.")
        if exact_key_dups > 0:
            warnings.append(
                f"Found {exact_key_dups} duplicate flight schedule keys "
                "(Date+Airline+Flight_Number+Route+Time)."
            )

        # Range & domain checks
        out_of_bounds: Dict[str, int] = {}
        for col, (low, high) in self.settings.numeric_bounds.items():
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                oob_cnt = int(((df[col] < low) | (df[col] > high)).sum())
                out_of_bounds[col] = oob_cnt
                if oob_cnt > 0:
                    warnings.append(
                        f"Column '{col}' has {oob_cnt} values outside [{low}, {high}]."
                    )

        # IQR outlier analysis on continuous numeric predictors
        outlier_summary = self._compute_iqr_outliers(df)

        # Target & Departure_Delay relationship audit
        target_audit = self._audit_target_relationship(df)
        if target_audit.get("binary_valid") is False:
            errors.append("Target column 'Delay_Target' is not strictly binary {0, 1}.")

        # Leakage & temporal/identifier audit
        leakage_audit = self._audit_leakage_risks(df)

        passed = len(errors) == 0
        report = ValidationReport(
            passed=passed,
            row_count=len(df),
            column_count=int(df.shape[1]),
            errors=errors,
            warnings=warnings,
            missing_columns=missing_cols,
            unexpected_columns=unexpected_cols,
            dtype_summary=dtype_summary,
            missing_values=missing_values,
            duplicate_rows=duplicate_rows,
            exact_flight_key_duplicates=exact_key_dups,
            out_of_bounds_counts=out_of_bounds,
            outlier_summary=outlier_summary,
            target_audit=target_audit,
            leakage_audit=leakage_audit,
        )
        logger.info(
            "Raw dataset validation completed: passed=%s, rows=%d, warnings=%d, errors=%d",
            report.passed,
            report.row_count,
            len(report.warnings),
            len(report.errors),
        )
        return report

    def validate_inference_dataframe(
        self,
        df: pd.DataFrame,
        allow_optional_flight_number: bool = True,
    ) -> ValidationReport:
        """Validate user/batch inference inputs and flag any forbidden leakage columns."""
        errors: List[str] = []
        warnings: List[str] = []

        if df.empty:
            errors.append("Input DataFrame is empty.")

        required = set(self.settings.prediction_required_columns)
        present = set(df.columns)
        missing_cols = sorted(required - present)
        if missing_cols:
            errors.append(f"Missing required prediction input columns: {missing_cols}")

        if not allow_optional_flight_number and "Flight_Number" not in present:
            errors.append("Missing Flight_Number column.")

        # Warn if target or post-departure columns are supplied; predictor must drop them
        forbidden_present = [
            col
            for col in (*self.settings.leakage_columns, self.settings.target_column)
            if col in df.columns
        ]
        if forbidden_present:
            warnings.append(
                f"Post-departure/target columns {forbidden_present} detected in input and "
                "will be ignored to prevent target leakage."
            )

        out_of_bounds: Dict[str, int] = {}
        missing_values: Dict[str, Dict[str, Any]] = {}
        for col in self.settings.prediction_required_columns:
            if col not in df.columns:
                continue
            miss_cnt = int(df[col].isna().sum())
            if miss_cnt > 0:
                missing_values[col] = {
                    "count": miss_cnt,
                    "pct": round(100.0 * miss_cnt / max(len(df), 1), 4),
                }
                warnings.append(f"Input column '{col}' contains {miss_cnt} missing values.")

            if col in self.settings.numeric_bounds:
                numeric_series = pd.to_numeric(df[col], errors="coerce")
                non_numeric = int(numeric_series.isna().sum() - df[col].isna().sum())
                if non_numeric > 0:
                    errors.append(
                        f"Input column '{col}' contains {non_numeric} non-numeric entries."
                    )
                low, high = self.settings.numeric_bounds[col]
                oob = int(((numeric_series < low) | (numeric_series > high)).sum())
                if oob > 0:
                    out_of_bounds[col] = oob
                    warnings.append(
                        f"Input column '{col}' has {oob} values outside expected range [{low}, {high}]."
                    )

        if "Origin_Airport" in df.columns and "Destination_Airport" in df.columns:
            same_airport = int(
                (
                    df["Origin_Airport"].astype(str).str.strip().str.upper()
                    == df["Destination_Airport"].astype(str).str.strip().str.upper()
                ).sum()
            )
            if same_airport > 0:
                errors.append(
                    f"Found {same_airport} rows where Origin_Airport equals Destination_Airport."
                )

        if "Flight_Date" in df.columns:
            parsed = pd.to_datetime(df["Flight_Date"], errors="coerce")
            bad_dates = int(parsed.isna().sum())
            if bad_dates > 0:
                errors.append(f"Column 'Flight_Date' contains {bad_dates} invalid dates.")

        return ValidationReport(
            passed=len(errors) == 0,
            row_count=len(df),
            column_count=int(df.shape[1]),
            errors=errors,
            warnings=warnings,
            missing_columns=missing_cols,
            dtype_summary={c: str(dt) for c, dt in df.dtypes.items()},
            missing_values=missing_values,
            out_of_bounds_counts=out_of_bounds,
        )

    def _compute_iqr_outliers(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Compute IQR-based outlier statistics for continuous numeric columns."""
        summary: Dict[str, Dict[str, Any]] = {}
        continuous_cols = (
            "Temperature_C",
            "Humidity_pct",
            "Wind_Speed_kmh",
            "Visibility_km",
            "Rainfall_mm",
            "Cloud_Cover_pct",
            "Origin_Congestion_Index",
            "Previous_Flight_Delay_Minutes",
            "Turnaround_Risk_Index",
            "Departure_Delay",
        )
        for col in continuous_cols:
            if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            series = df[col].dropna()
            if series.empty:
                continue
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_cnt = int(((series < lower) | (series > upper)).sum())
            summary[col] = {
                "q1": round(q1, 4),
                "median": round(float(series.median()), 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_fence": round(lower, 4),
                "upper_fence": round(upper, 4),
                "outlier_count": outlier_cnt,
                "outlier_pct": round(100.0 * outlier_cnt / len(series), 3),
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
            }
        return summary

    def _audit_target_relationship(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Investigate Delay_Target distribution and exact relationship to Departure_Delay."""
        audit: Dict[str, Any] = {}
        target = self.settings.target_column
        if target not in df.columns:
            return {"present": False}

        unique_vals = sorted(df[target].dropna().unique().tolist())
        binary_valid = set(unique_vals).issubset({0, 1})
        counts = df[target].value_counts(dropna=False).to_dict()
        delayed_rate = float(df[target].mean()) if binary_valid else float("nan")

        audit["present"] = True
        audit["unique_values"] = unique_vals
        audit["binary_valid"] = binary_valid
        audit["class_counts"] = {str(k): int(v) for k, v in counts.items()}
        audit["delayed_rate_pct"] = round(delayed_rate * 100.0, 4)
        audit["non_delayed_rate_pct"] = round((1.0 - delayed_rate) * 100.0, 4)

        if "Departure_Delay" in df.columns:
            grp = df.groupby(target)["Departure_Delay"].agg(
                ["count", "min", "median", "mean", "max"]
            )
            audit["departure_delay_by_target"] = {
                str(idx): {k: round(float(v), 4) for k, v in row.items()}
                for idx, row in grp.iterrows()
            }
            for threshold in (15, 30, 45):
                exact_ge = int(((df["Departure_Delay"] >= threshold).astype(int) == df[target]).sum())
                exact_gt = int(((df["Departure_Delay"] > threshold).astype(int) == df[target]).sum())
                audit[f"match_rate_ge_{threshold}"] = round(exact_ge / len(df), 6)
                audit[f"match_rate_gt_{threshold}"] = round(exact_gt / len(df), 6)
        return audit

    def _audit_leakage_risks(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Audit potential data leakage, identifier cardinality, and temporal span."""
        audit: Dict[str, Any] = {
            "forbidden_post_departure_columns": list(self.settings.leakage_columns),
            "identifier_columns": list(self.settings.identifier_columns),
        }

        if "Flight_Number" in df.columns:
            n_unique = int(df["Flight_Number"].nunique())
            audit["flight_number_unique_count"] = n_unique
            audit["flight_number_uniqueness_ratio"] = round(n_unique / max(len(df), 1), 4)

        if "Flight_Date" in df.columns:
            dates = pd.to_datetime(df["Flight_Date"], errors="coerce").dropna()
            if not dates.empty:
                audit["date_min"] = dates.min().strftime("%Y-%m-%d")
                audit["date_max"] = dates.max().strftime("%Y-%m-%d")
                audit["unique_dates"] = int(dates.nunique())
                monthly_delay = (
                    df.assign(_ym=dates.dt.to_period("M").astype(str))
                    .groupby("_ym")[self.settings.target_column]
                    .mean()
                    .round(4)
                    .to_dict()
                    if self.settings.target_column in df.columns
                    else {}
                )
                audit["monthly_target_rate_span"] = {
                    "min": min(monthly_delay.values()) if monthly_delay else None,
                    "max": max(monthly_delay.values()) if monthly_delay else None,
                    "num_months": len(monthly_delay),
                }

        # Check operational pre-departure predictors
        for col in ("Previous_Flight_Delay_Minutes", "Turnaround_Risk_Index", "Origin_Congestion_Index"):
            if col in df.columns and self.settings.target_column in df.columns:
                corr = float(df[col].corr(df[self.settings.target_column]))
                audit[f"{col}_corr_with_target"] = round(corr, 4)

        # Consistency checks for derived calendar indicators
        if {"Flight_Date", "Day_of_Week", "Month", "Is_Weekend"}.issubset(df.columns):
            dates = pd.to_datetime(df["Flight_Date"], errors="coerce")
            dow_match = float((dates.dt.day_of_week == df["Day_of_Week"]).mean())
            month_match = float((dates.dt.month == df["Month"]).mean())
            weekend_match = float(((dates.dt.day_of_week >= 5).astype(int) == df["Is_Weekend"]).mean())
            audit["calendar_consistency"] = {
                "day_of_week_match_rate": round(dow_match, 6),
                "month_match_rate": round(month_match, 6),
                "is_weekend_match_rate": round(weekend_match, 6),
            }

        return audit
