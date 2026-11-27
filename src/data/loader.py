"""Dataset loading utilities with explicit schema parsing and caching."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config.settings import Settings, get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_raw_dataset(
    csv_path: Optional[Path] = None,
    parse_dates: bool = True,
    settings: Optional[Settings] = None,
) -> pd.DataFrame:
    """Load the Indian flight delay dataset from CSV without silent mutation.

    Args:
        csv_path: Optional explicit CSV path. Defaults to ``settings.data_raw_path``.
        parse_dates: If True, parse ``Flight_Date`` into datetime64[ns] (keeping
            coercion errors observable as NaT rather than dropping rows).
        settings: Optional application settings instance.

    Returns:
        Loaded DataFrame preserving original rows and values.

    Raises:
        FileNotFoundError: If the dataset file does not exist at the resolved path.
        ValueError: If the CSV file is empty or unreadable.
    """
    cfg = settings or get_settings()
    target_path = Path(csv_path) if csv_path is not None else cfg.data_raw_path

    if not target_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{target_path}'. "
            "Place 'india_flight_delay_model_input.csv' in data/raw/."
        )

    logger.info("Loading flight delay dataset from %s", target_path)
    df = pd.read_csv(target_path, low_memory=False)

    if df.empty:
        raise ValueError(f"Dataset at '{target_path}' is empty.")

    if parse_dates and "Flight_Date" in df.columns:
        df["Flight_Date"] = pd.to_datetime(df["Flight_Date"], errors="coerce")

    logger.info(
        "Loaded %d rows and %d columns from %s",
        len(df),
        df.shape[1],
        target_path.name,
    )
    return df
