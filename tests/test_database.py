"""Unit tests for SQLite DatabaseManager."""

from __future__ import annotations

from src.database.db_manager import DatabaseManager


def test_database_insert_query_outcome_and_delete(tmp_path) -> None:
    db_file = tmp_path / "test_aero.db"
    db = DatabaseManager(db_path=db_file)

    pid1 = db.insert_prediction(
        airline="IndiGo",
        origin_airport="BOM",
        destination_airport="DEL",
        predicted_delay=1,
        delay_probability=0.81,
        model_version="1.0.0",
        flight_number="IN101",
        risk_category="High / Critical Risk",
        input_payload={"Origin_Congestion_Index": 90.0},
        top_drivers=[{"feature": "Origin_Congestion_Index", "shap_value": 0.42}],
    )
    pid2 = db.insert_prediction(
        airline="Vistara",
        origin_airport="BLR",
        destination_airport="HYD",
        predicted_delay=0,
        delay_probability=0.19,
        model_version="1.0.0",
        flight_number="VI202",
        risk_category="Low Risk",
    )

    all_rows = db.fetch_prediction_history()
    assert len(all_rows) == 2

    filtered = db.fetch_prediction_history(airline="IndiGo", predicted_delay=1)
    assert len(filtered) == 1
    assert filtered.iloc[0]["prediction_id"] == pid1

    updated = db.record_actual_outcome(pid1, 1)
    assert updated is True
    after_update = db.fetch_prediction_history(search_text=pid1)
    assert int(after_update.iloc[0]["actual_outcome"]) == 1

    deleted = db.delete_predictions([pid2])
    assert deleted == 1
    assert len(db.fetch_prediction_history()) == 1

    deleted_all = db.delete_predictions(None)
    assert deleted_all == 1
    assert db.fetch_prediction_history().empty


def test_model_registry_insert_and_fetch(tmp_path) -> None:
    db = DatabaseManager(db_path=tmp_path / "registry.db")
    mid = db.register_model(
        model_name="LightGBM",
        model_version="1.0.0",
        training_date="2026-11-25T12:00:00Z",
        evaluation_metrics={"roc_auc": 0.85, "pr_auc": 0.72},
        model_path="artifacts/models/best_model.joblib",
    )
    reg_df = db.fetch_model_registry()
    assert len(reg_df) == 1
    assert reg_df.iloc[0]["model_id"] == mid
    assert int(reg_df.iloc[0]["is_active"]) == 1
