"""Safe JSON and artifact serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder supporting NumPy scalar and array types and Path objects."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def save_json(data: Any, path: Path) -> Path:
    """Serialize data to JSON with UTF-8 encoding and parent dir creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, cls=_NumpyEncoder)
    return path


def load_json(path: Path) -> Any:
    """Load JSON content from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
