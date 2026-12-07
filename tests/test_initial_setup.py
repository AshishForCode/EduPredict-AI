"""Verification tests for the EduPredict AI project scaffold and navigation."""

from pathlib import Path

from config import APP_CONFIG
from pages import (
    about,
    dashboard,
    dataset_explorer,
    eda,
    explainable_ai,
    model_performance,
    predictions,
    reports,
    risk_analysis,
)


def test_required_directories_exist() -> None:
    """Verify all required project directories are created."""
    APP_CONFIG.ensure_directories()
    expected_dirs = (
        APP_CONFIG.paths.raw_data_dir,
        APP_CONFIG.paths.processed_data_dir,
        APP_CONFIG.paths.external_data_dir,
        APP_CONFIG.paths.models_dir,
        APP_CONFIG.paths.reports_dir,
        APP_CONFIG.paths.database_dir,
        APP_CONFIG.paths.assets_dir,
        APP_CONFIG.paths.diagrams_dir,
        APP_CONFIG.paths.screenshots_dir,
        APP_CONFIG.paths.report_dir,
        APP_CONFIG.paths.base_dir / "src",
        APP_CONFIG.paths.base_dir / "pages",
        APP_CONFIG.paths.base_dir / "components",
        APP_CONFIG.paths.base_dir / "tests",
        APP_CONFIG.paths.base_dir / "notebooks",
    )
    for directory in expected_dirs:
        assert directory.is_dir(), f"Missing directory: {directory}"


def test_app_config_metadata() -> None:
    """Verify reusable configuration and 8-page SaaS navigation."""
    assert APP_CONFIG.app_name == "EduPredict AI"
    assert APP_CONFIG.layout == "wide"
    assert APP_CONFIG.navigation_pages == (
        "Dashboard",
        "Dataset Explorer",
        "Student Prediction",
        "Academic Risk Analysis",
        "Model Performance",
        "Explainable AI",
        "Reports",
        "About Project",
    )
    assert Path(APP_CONFIG.paths.base_dir / "app.py").is_file()


def test_page_modules_expose_render() -> None:
    """Verify all page modules expose a callable render function."""
    modules = (
        dashboard,
        dataset_explorer,
        eda,
        predictions,
        risk_analysis,
        model_performance,
        explainable_ai,
        reports,
        about,
    )
    for module in modules:
        assert callable(getattr(module, "render", None))
