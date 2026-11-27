"""Reusable FlightDelayPredictor service for single-flight and batch inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

import joblib
import numpy as np
import pandas as pd

from src.config.settings import Settings, get_settings
from src.data.validator import DatasetValidator, ValidationReport
from src.database.db_manager import DatabaseManager
from src.features.engineering import sanitize_model_inputs
from src.models.explain import FlightDelayExplainer
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PredictionResult:
    """Structured single-flight prediction output with explainability & risk context."""

    prediction_id: str
    predicted_delay: int
    prediction_label: str
    delay_probability: float
    decision_threshold: float
    risk_category: str
    risk_color: str
    confidence_level: str
    confidence_note: str
    model_name: str
    model_version: str
    explanation: Dict[str, Any]
    operational_considerations: List[str]
    warnings: List[str] = field(default_factory=list)
    estimated_fields: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable representation."""
        return asdict(self)


class FlightDelayPredictor:
    """Production prediction service encapsulating preprocessing, scoring, SHAP, and DB logging."""

    def __init__(
        self,
        bundle_path: Optional[Path] = None,
        db_manager: Optional[DatabaseManager] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.bundle_path = Path(bundle_path) if bundle_path is not None else (self.settings.models_dir / "model_bundle.joblib")
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                f"Trained model bundle not found at '{self.bundle_path}'. "
                "Run `python -m src.models.train` first."
            )

        bundle = joblib.load(self.bundle_path)
        self.preprocessor = bundle["preprocessor"]
        self.model = bundle["model"]
        self.feature_names: List[str] = list(bundle["feature_names"])
        self.background_X: np.ndarray = bundle["background_X"]
        self.reference_df: pd.DataFrame = bundle["reference_df"]
        self.metadata: Dict[str, Any] = dict(bundle["metadata"])
        self.default_threshold: float = float(
            self.metadata.get("decision_threshold", self.settings.default_threshold)
        )
        self.model_name: str = str(self.metadata.get("selected_model", type(self.model).__name__))
        self.model_version: str = str(self.metadata.get("model_version", self.settings.model_version))

        self.validator = DatasetValidator(settings=self.settings)
        self.explainer = FlightDelayExplainer(
            model=self.model,
            feature_names=self.feature_names,
            background_X=self.background_X,
        )
        self.db_manager = db_manager or DatabaseManager(settings=self.settings)
        self.pred_log = get_logger("aeropredict.predictions", log_file=self.settings.logs_dir / "predictions.log")

    def classify_risk(self, probability: float) -> Tuple[str, str]:
        """Map predicted probability to risk band label and hex color."""
        p = float(np.clip(probability, 0.0, 1.0))
        for label, low, high, color in self.settings.risk_bands:
            if low <= p < high:
                return label, color
        return "High / Critical Risk", "#EF4444"

    @staticmethod
    def assess_confidence(probability: float, threshold: float, has_estimates: bool) -> Tuple[str, str]:
        """Return qualified confidence tier based on margin from decision threshold."""
        margin = abs(float(probability) - float(threshold))
        if margin >= 0.25:
            tier = "High Separation"
        elif margin >= 0.12:
            tier = "Moderate Separation"
        else:
            tier = "Borderline / Low Margin"

        qualifiers = [
            f"Probability {probability:.1%} sits {margin:.1%} away from the {threshold:.0%} decision threshold.",
            "Trained on historical benchmark data; does not incorporate live ATC/NOTAM feeds.",
        ]
        if has_estimates:
            qualifiers.append("Contains user-estimated operational fields, reducing real-time certainty.")
        return tier, " ".join(qualifiers)

    @staticmethod
    def build_operational_considerations(
        flight_data: Dict[str, Any],
        probability: float,
        threshold: float,
    ) -> List[str]:
        """Generate context-aware dispatch & passenger advisory notes."""
        notes: List[str] = []
        cong = float(flight_data.get("Origin_Congestion_Index", 0) or 0)
        turn = float(flight_data.get("Turnaround_Risk_Index", 0) or 0)
        prev = float(flight_data.get("Previous_Flight_Delay_Minutes", 0) or 0)
        rain = float(flight_data.get("Rainfall_mm", 0) or 0)
        vis = float(flight_data.get("Visibility_km", 12) or 12)
        wind = float(flight_data.get("Wind_Speed_kmh", 0) or 0)

        if probability >= threshold:
            notes.append(
                "Elevated departure delay likelihood: evaluate slot buffer and proactive passenger/crew schedule notifications."
            )
        else:
            notes.append(
                "Flight currently scores below the delay alert threshold; maintain standard pre-departure dispatch cadence."
            )

        if cong >= 75.0 or int(flight_data.get("Peak_Hour", 0) or 0) == 1:
            notes.append(
                f"High origin congestion ({cong:.1f}/100) / peak bank window: monitor pushback clearance and taxi-out queues early."
            )
        if prev >= 15.0 or turn >= 50.0:
            notes.append(
                f"Inbound propagation / turnaround pressure (Inbound={prev:.0f} min, Turnaround Risk={turn:.1f}): prioritize gate turnaround readiness or tail swap review."
            )
        if rain >= 3.0 or vis <= 8.5 or wind >= 18.0:
            notes.append(
                f"Adverse weather parameters (Rain={rain:.1f} mm, Visibility={vis:.1f} km, Wind={wind:.1f} km/h): review weather briefing and ATC flow programs."
            )
        return notes

    def predict_single(
        self,
        flight_record: Dict[str, Any],
        threshold: Optional[float] = None,
        persist: bool = True,
        estimated_fields: Optional[List[str]] = None,
    ) -> PredictionResult:
        """Validate, score, explain, and optionally persist one flight prediction."""
        eff_threshold = float(self.default_threshold if threshold is None else threshold)
        if not 0.0 < eff_threshold < 1.0:
            raise ValueError(f"Decision threshold must be in (0, 1), got {eff_threshold}.")

        raw_df = pd.DataFrame([flight_record])
        validation = self.validator.validate_inference_dataframe(raw_df)
        if not validation.passed:
            raise ValueError(f"Invalid prediction input: {'; '.join(validation.errors)}")

        clean_df = sanitize_model_inputs(raw_df, settings=self.settings)
        X_t = self.preprocessor.transform(clean_df)
        prob = float(np.clip(self.model.predict_proba(X_t)[0, 1], 0.0, 1.0))
        pred_cls = int(prob >= eff_threshold)
        pred_label = "Delayed" if pred_cls == 1 else "Not Delayed"

        risk_cat, risk_color = self.classify_risk(prob)
        est_fields = list(estimated_fields or [])
        conf_level, conf_note = self.assess_confidence(prob, eff_threshold, bool(est_fields))

        explanation = self.explainer.explain_instance(
            X_row_transformed=X_t,
            raw_features_row=flight_record,
            top_k=10,
        )
        ops_notes = self.build_operational_considerations(flight_record, prob, eff_threshold)

        pid = str(uuid.uuid4())
        dep_time_str = f"{int(flight_record['Scheduled_Departure_Hour']):02d}:{int(flight_record['Scheduled_Departure_Minute']):02d}"
        flight_date_str = str(flight_record.get("Flight_Date", ""))

        if persist:
            self.db_manager.insert_prediction(
                prediction_id=pid,
                airline=str(flight_record["Airline"]),
                origin_airport=str(flight_record["Origin_Airport"]),
                destination_airport=str(flight_record["Destination_Airport"]),
                predicted_delay=pred_cls,
                delay_probability=prob,
                model_version=self.model_version,
                flight_number=str(flight_record.get("Flight_Number") or "N/A"),
                flight_date=flight_date_str,
                scheduled_departure_time=dep_time_str,
                risk_category=risk_cat,
                decision_threshold=eff_threshold,
                input_payload={**flight_record, "estimated_fields": est_fields},
                top_drivers=explanation.get("top_drivers", [])[:5],
            )

        self.pred_log.info(
            "Prediction %s | %s %s->%s | prob=%.4f | pred=%s | thr=%.3f",
            pid,
            flight_record.get("Airline"),
            flight_record.get("Origin_Airport"),
            flight_record.get("Destination_Airport"),
            prob,
            pred_label,
            eff_threshold,
        )

        return PredictionResult(
            prediction_id=pid,
            predicted_delay=pred_cls,
            prediction_label=pred_label,
            delay_probability=round(prob, 4),
            decision_threshold=round(eff_threshold, 3),
            risk_category=risk_cat,
            risk_color=risk_color,
            confidence_level=conf_level,
            confidence_note=conf_note,
            model_name=self.model_name,
            model_version=self.model_version,
            explanation=explanation,
            operational_considerations=ops_notes,
            warnings=validation.warnings,
            estimated_fields=est_fields,
        )

    def predict_batch(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None,
        persist: bool = False,
    ) -> Tuple[pd.DataFrame, ValidationReport]:
        """Validate and score a batch DataFrame (ignoring any target/leakage columns)."""
        eff_threshold = float(self.default_threshold if threshold is None else threshold)
        validation = self.validator.validate_inference_dataframe(df)
        if not validation.passed:
            raise ValueError(f"Batch input validation failed: {'; '.join(validation.errors)}")

        clean_df = sanitize_model_inputs(df, settings=self.settings)
        X_t = self.preprocessor.transform(clean_df)
        probs = np.clip(self.model.predict_proba(X_t)[:, 1], 0.0, 1.0)
        preds = (probs >= eff_threshold).astype(int)

        out_df = clean_df.copy()
        if "Flight_Number" in df.columns:
            out_df["Flight_Number"] = df["Flight_Number"].values
        out_df["Predicted_Delay_Class"] = preds
        out_df["Prediction_Label"] = np.where(preds == 1, "Delayed", "Not Delayed")
        out_df["Delay_Probability"] = np.round(probs, 4)
        out_df["Risk_Category"] = [self.classify_risk(p)[0] for p in probs]
        out_df["Decision_Threshold"] = round(eff_threshold, 3)
        out_df["Model_Version"] = self.model_version

        if persist and len(out_df) > 0:
            batch_records = []
            for idx, row in out_df.iterrows():
                batch_records.append(
                    {
                        "airline": str(row["Airline"]),
                        "origin_airport": str(row["Origin_Airport"]),
                        "destination_airport": str(row["Destination_Airport"]),
                        "flight_number": str(row.get("Flight_Number") or "N/A"),
                        "flight_date": str(row.get("Flight_Date") or ""),
                        "scheduled_departure_time": f"{int(row['Scheduled_Departure_Hour']):02d}:{int(row['Scheduled_Departure_Minute']):02d}",
                        "predicted_delay": int(row["Predicted_Delay_Class"]),
                        "delay_probability": float(row["Delay_Probability"]),
                        "risk_category": str(row["Risk_Category"]),
                        "decision_threshold": eff_threshold,
                        "model_version": self.model_version,
                    }
                )
            self.db_manager.insert_predictions_batch(batch_records)

        logger.info("Batch scored %d flights (delayed=%d)", len(out_df), int(preds.sum()))
        return out_df, validation
