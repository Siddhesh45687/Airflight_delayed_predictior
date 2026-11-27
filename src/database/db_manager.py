"""SQLite database manager for AeroPredict AI prediction history and model registry."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
import uuid

import pandas as pd

from src.config.settings import Settings, get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DatabaseManager:
    """Manages SQLite persistence using parameterized queries and safe connections."""

    def __init__(self, db_path: Optional[Path] = None, settings: Optional[Settings] = None) -> None:
        cfg = settings or get_settings()
        self.db_path = Path(db_path) if db_path is not None else cfg.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a transactional SQLite connection with row factory enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            logger.exception("SQLite transaction error on %s: %s", self.db_path, exc)
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create prediction_history and model_registry tables if absent."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    prediction_id TEXT PRIMARY KEY,
                    prediction_timestamp TEXT NOT NULL,
                    flight_number TEXT,
                    airline TEXT NOT NULL,
                    origin_airport TEXT NOT NULL,
                    destination_airport TEXT NOT NULL,
                    flight_date TEXT,
                    scheduled_departure_time TEXT,
                    predicted_delay INTEGER NOT NULL,
                    delay_probability REAL NOT NULL,
                    risk_category TEXT,
                    decision_threshold REAL,
                    model_version TEXT NOT NULL,
                    actual_outcome INTEGER,
                    outcome_recorded_at TEXT,
                    input_payload_json TEXT,
                    top_drivers_json TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_pred_hist_ts
                ON prediction_history (prediction_timestamp DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_pred_hist_route
                ON prediction_history (airline, origin_airport, destination_airport)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_registry (
                    model_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    training_date TEXT NOT NULL,
                    evaluation_metrics TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                )
                """
            )

    def insert_prediction(
        self,
        *,
        airline: str,
        origin_airport: str,
        destination_airport: str,
        predicted_delay: int,
        delay_probability: float,
        model_version: str,
        flight_number: Optional[str] = None,
        flight_date: Optional[str] = None,
        scheduled_departure_time: Optional[str] = None,
        risk_category: Optional[str] = None,
        decision_threshold: float = 0.50,
        input_payload: Optional[Dict[str, Any]] = None,
        top_drivers: Optional[List[Dict[str, Any]]] = None,
        prediction_id: Optional[str] = None,
        prediction_timestamp: Optional[str] = None,
    ) -> str:
        """Insert one flight prediction record and return its prediction_id."""
        pid = prediction_id or str(uuid.uuid4())
        ts = prediction_timestamp or datetime.now(timezone.utc).isoformat()
        payload_str = json.dumps(input_payload or {}, default=str)
        drivers_str = json.dumps(top_drivers or [], default=str)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_history (
                    prediction_id,
                    prediction_timestamp,
                    flight_number,
                    airline,
                    origin_airport,
                    destination_airport,
                    flight_date,
                    scheduled_departure_time,
                    predicted_delay,
                    delay_probability,
                    risk_category,
                    decision_threshold,
                    model_version,
                    input_payload_json,
                    top_drivers_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    ts,
                    flight_number or "N/A",
                    airline,
                    origin_airport,
                    destination_airport,
                    flight_date,
                    scheduled_departure_time,
                    int(predicted_delay),
                    float(delay_probability),
                    risk_category,
                    float(decision_threshold),
                    model_version,
                    payload_str,
                    drivers_str,
                ),
            )
        return pid

    def insert_predictions_batch(self, records: List[Dict[str, Any]]) -> int:
        """Insert a batch of prediction dictionaries inside one transaction."""
        if not records:
            return 0
        now_ts = datetime.now(timezone.utc).isoformat()
        rows = []
        for rec in records:
            rows.append(
                (
                    rec.get("prediction_id") or str(uuid.uuid4()),
                    rec.get("prediction_timestamp") or now_ts,
                    rec.get("flight_number") or "N/A",
                    rec["airline"],
                    rec["origin_airport"],
                    rec["destination_airport"],
                    rec.get("flight_date"),
                    rec.get("scheduled_departure_time"),
                    int(rec["predicted_delay"]),
                    float(rec["delay_probability"]),
                    rec.get("risk_category"),
                    float(rec.get("decision_threshold", 0.50)),
                    rec["model_version"],
                    json.dumps(rec.get("input_payload") or {}, default=str),
                    json.dumps(rec.get("top_drivers") or [], default=str),
                )
            )

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO prediction_history (
                    prediction_id,
                    prediction_timestamp,
                    flight_number,
                    airline,
                    origin_airport,
                    destination_airport,
                    flight_date,
                    scheduled_departure_time,
                    predicted_delay,
                    delay_probability,
                    risk_category,
                    decision_threshold,
                    model_version,
                    input_payload_json,
                    top_drivers_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def fetch_prediction_history(
        self,
        *,
        airline: Optional[str] = None,
        origin_airport: Optional[str] = None,
        destination_airport: Optional[str] = None,
        predicted_delay: Optional[int] = None,
        search_text: Optional[str] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Query prediction history with parameterized optional filters."""
        clauses: List[str] = []
        params: List[Any] = []

        if airline and airline != "All":
            clauses.append("airline = ?")
            params.append(airline)
        if origin_airport and origin_airport != "All":
            clauses.append("origin_airport = ?")
            params.append(origin_airport)
        if destination_airport and destination_airport != "All":
            clauses.append("destination_airport = ?")
            params.append(destination_airport)
        if predicted_delay is not None:
            clauses.append("predicted_delay = ?")
            params.append(int(predicted_delay))
        if search_text:
            like = f"%{search_text.strip()}%"
            clauses.append(
                "(prediction_id LIKE ? OR flight_number LIKE ? OR airline LIKE ? "
                "OR origin_airport LIKE ? OR destination_airport LIKE ?)"
            )
            params.extend([like, like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                prediction_id,
                prediction_timestamp,
                flight_number,
                airline,
                origin_airport,
                destination_airport,
                flight_date,
                scheduled_departure_time,
                predicted_delay,
                delay_probability,
                risk_category,
                decision_threshold,
                model_version,
                actual_outcome,
                outcome_recorded_at,
                input_payload_json,
                top_drivers_json
            FROM prediction_history
            {where_sql}
            ORDER BY prediction_timestamp DESC
            LIMIT ?
        """
        params.append(int(limit))

        with self._connect() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        return df

    def record_actual_outcome(self, prediction_id: str, actual_outcome: int) -> bool:
        """Record an observed post-departure outcome (0 or 1) for monitoring."""
        if actual_outcome not in (0, 1):
            raise ValueError("actual_outcome must be 0 or 1.")
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE prediction_history
                SET actual_outcome = ?, outcome_recorded_at = ?
                WHERE prediction_id = ?
                """,
                (int(actual_outcome), ts, prediction_id),
            )
            return cur.rowcount > 0

    def delete_predictions(self, prediction_ids: Optional[List[str]] = None) -> int:
        """Delete specified prediction IDs, or all history if prediction_ids is None."""
        with self._connect() as conn:
            if prediction_ids is None:
                cur = conn.execute("DELETE FROM prediction_history")
                return cur.rowcount
            if not prediction_ids:
                return 0
            placeholders = ",".join("?" for _ in prediction_ids)
            cur = conn.execute(
                f"DELETE FROM prediction_history WHERE prediction_id IN ({placeholders})",
                list(prediction_ids),
            )
            return cur.rowcount

    def register_model(
        self,
        *,
        model_name: str,
        model_version: str,
        training_date: str,
        evaluation_metrics: Dict[str, Any],
        model_path: str,
        model_id: Optional[str] = None,
        set_active: bool = True,
    ) -> str:
        """Register a trained model version in model_registry."""
        mid = model_id or f"{model_name}_{model_version}_{uuid.uuid4().hex[:8]}"
        metrics_json = json.dumps(evaluation_metrics, default=str)
        with self._connect() as conn:
            if set_active:
                conn.execute("UPDATE model_registry SET is_active = 0")
            conn.execute(
                """
                INSERT INTO model_registry (
                    model_id,
                    model_name,
                    model_version,
                    training_date,
                    evaluation_metrics,
                    model_path,
                    is_active
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    model_name,
                    model_version,
                    training_date,
                    metrics_json,
                    model_path,
                    1 if set_active else 0,
                ),
            )
        return mid

    def fetch_model_registry(self) -> pd.DataFrame:
        """Return registered models ordered by most recent training date."""
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT
                    model_id,
                    model_name,
                    model_version,
                    training_date,
                    evaluation_metrics,
                    model_path,
                    is_active
                FROM model_registry
                ORDER BY training_date DESC
                """,
                conn,
            )
