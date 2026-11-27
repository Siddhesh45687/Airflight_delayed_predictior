"""Unit tests for dataset loading and schema/leakage validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.loader import load_raw_dataset
from src.data.validator import DatasetValidator


def test_validate_raw_dataset_passes(synthetic_raw_dataframe: pd.DataFrame) -> None:
    validator = DatasetValidator()
    report = validator.validate_raw_dataset(synthetic_raw_dataframe)

    assert report.passed is True
    assert report.row_count == len(synthetic_raw_dataframe)
    assert report.column_count == 23
    assert report.missing_columns == []
    assert report.target_audit["binary_valid"] is True
    assert "Departure_Delay" in report.leakage_audit["forbidden_post_departure_columns"]


def test_validate_raw_dataset_detects_missing_column(synthetic_raw_dataframe: pd.DataFrame) -> None:
    broken = synthetic_raw_dataframe.drop(columns=["Origin_Airport"])
    validator = DatasetValidator()
    report = validator.validate_raw_dataset(broken)

    assert report.passed is False
    assert "Origin_Airport" in report.missing_columns
    assert len(report.errors) >= 1


def test_validate_inference_flags_leakage_and_same_route(sample_flight_record: dict) -> None:
    validator = DatasetValidator()
    bad_df = pd.DataFrame(
        [
            {
                **sample_flight_record,
                "Destination_Airport": sample_flight_record["Origin_Airport"],
                "Departure_Delay": 45,
                "Delay_Target": 1,
            }
        ]
    )
    report = validator.validate_inference_dataframe(bad_df)

    assert report.passed is False
    assert any("Origin_Airport equals Destination_Airport" in err for err in report.errors)
    assert any("prevent target leakage" in warn for warn in report.warnings)


def test_load_raw_dataset_missing_path_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(csv_path=tmp_path / "does_not_exist.csv")
