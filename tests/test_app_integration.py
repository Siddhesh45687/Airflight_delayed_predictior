"""Integration tests verifying Streamlit app modules and multi-page rendering."""

from __future__ import annotations

import importlib
from streamlit.testing.v1 import AppTest

from src.config.settings import get_settings


def test_all_ui_page_modules_importable() -> None:
    module_names = [
        "src.ui.pages.executive_dashboard",
        "src.ui.pages.flight_prediction",
        "src.ui.pages.flight_analytics",
        "src.ui.pages.airport_intelligence",
        "src.ui.pages.airline_intelligence",
        "src.ui.pages.weather_impact",
        "src.ui.pages.model_intelligence",
        "src.ui.pages.prediction_history",
        "src.ui.pages.data_explorer",
        "src.ui.pages.settings_page",
    ]
    for mod in module_names:
        imported = importlib.import_module(mod)
        assert hasattr(imported, "render")


def test_streamlit_app_renders_all_pages_without_exceptions() -> None:
    cfg = get_settings()
    app_path = cfg.project_root / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception
    assert len(at.sidebar.radio) == 1

    options = list(at.sidebar.radio[0].options)
    assert len(options) == 10

    for page_name in options:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"


def test_prediction_form_submission_end_to_end() -> None:
    cfg = get_settings()
    app_path = cfg.project_root / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    at.sidebar.radio[0].set_value("Flight Delay Prediction").run()
    assert not at.exception

    # Disable SQLite persistence for test run, then click PREDICT FLIGHT DELAY
    for cb in at.checkbox:
        if "Log prediction to SQLite" in cb.label:
            cb.set_value(False)
    submit_btns = [btn for btn in at.button if "PREDICT FLIGHT DELAY" in btn.label]
    assert len(submit_btns) == 1
    submit_btns[0].click().run()
    assert not at.exception
    assert len(at.success) >= 1
