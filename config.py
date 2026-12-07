"""Central application configuration for EduPredict AI."""

from dataclasses import dataclass, field
from pathlib import Path


BASE_DIR: Path = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PathConfig:
    """Filesystem paths used across the application."""

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_data_dir: Path = BASE_DIR / "data" / "processed"
    external_data_dir: Path = BASE_DIR / "data" / "external"
    models_dir: Path = BASE_DIR / "models"
    reports_dir: Path = BASE_DIR / "reports"
    database_dir: Path = BASE_DIR / "database"
    database_path: Path = BASE_DIR / "database" / "edupredict.db"
    schema_path: Path = BASE_DIR / "database" / "schema.sql"
    assets_dir: Path = BASE_DIR / "assets"
    documentation_dir: Path = BASE_DIR / "documentation"
    diagrams_dir: Path = BASE_DIR / "documentation" / "diagrams"
    screenshots_dir: Path = BASE_DIR / "documentation" / "screenshots"
    report_dir: Path = BASE_DIR / "documentation" / "report"


@dataclass(frozen=True)
class AppConfig:
    """UI, metadata, and runtime configuration for EduPredict AI."""

    app_name: str = "EduPredict AI"
    full_title: str = (
        "An Explainable Machine Learning-Based System for Student "
        "Academic Performance Prediction and Risk Analysis"
    )
    short_description: str = (
        "B.Tech CSE Major Project (Semester VII) — JECRC University, Jaipur"
    )
    version: str = "0.1.0"
    page_icon: str = "🎓"
    layout: str = "wide"
    initial_sidebar_state: str = "expanded"
    dataset_name: str = "Open University Learning Analytics Dataset (OULAD)"
    navigation_pages: tuple[str, ...] = (
        "Dashboard",
        "Dataset Explorer",
        "Student Prediction",
        "Academic Risk Analysis",
        "Model Performance",
        "Explainable AI",
        "Reports",
        "About Project",
    )
    paths: PathConfig = field(default_factory=PathConfig)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        directories = (
            self.paths.raw_data_dir,
            self.paths.processed_data_dir,
            self.paths.external_data_dir,
            self.paths.models_dir,
            self.paths.reports_dir,
            self.paths.database_dir,
            self.paths.assets_dir,
            self.paths.diagrams_dir,
            self.paths.screenshots_dir,
            self.paths.report_dir,
        )
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


APP_CONFIG = AppConfig()
