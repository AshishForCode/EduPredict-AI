"""Automated verification of EduPredict AI Mermaid system design diagrams."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from config import APP_CONFIG

DIAGRAM_STEMS: tuple[str, ...] = (
    "01_system_architecture",
    "02_use_case_diagram",
    "03_activity_diagram",
    "04_sequence_diagram",
    "05_dfd_level_0",
    "06_dfd_level_1",
    "07_er_diagram",
    "08_database_schema",
)


def test_all_design_diagrams_exist_and_valid() -> None:
    """Verify .mmd sources, valid exported .svg XML, and readable .png images."""
    diagrams_dir: Path = APP_CONFIG.paths.diagrams_dir
    for stem in DIAGRAM_STEMS:
        mmd = diagrams_dir / f"{stem}.mmd"
        svg = diagrams_dir / f"{stem}.svg"
        png = diagrams_dir / f"{stem}.png"

        assert mmd.is_file() and mmd.stat().st_size > 100, f"Missing/empty: {mmd}"
        assert svg.is_file() and svg.stat().st_size > 500, f"Missing/empty: {svg}"
        assert png.is_file() and png.stat().st_size > 1000, f"Missing/empty: {png}"

        svg_text = svg.read_text(encoding="utf-8")
        assert "<svg" in svg_text, f"Invalid SVG XML in {svg.name}"
        assert "Syntax error in text" not in svg_text, f"Mermaid syntax error in {svg.name}"

        with Image.open(png) as img:
            img.verify()


def test_diagrams_reference_actual_project_modules_and_tables() -> None:
    """Confirm diagrams stay synchronized with real repo modules and SQLite tables."""
    diagrams_dir: Path = APP_CONFIG.paths.diagrams_dir
    arch_text = (diagrams_dir / "01_system_architecture.mmd").read_text(encoding="utf-8")
    for token in (
        "app.py",
        "pages/predictions.py",
        "src/predict.py",
        "src/explainability.py",
        "src/preprocessing.py",
        "src/train.py",
        "database/db.py",
    ):
        assert token in arch_text

    schema_text = (diagrams_dir / "08_database_schema.mmd").read_text(encoding="utf-8")
    for table_name in ("PREDICTION_HISTORY", "MODEL_REGISTRY", "DATASET_REGISTRY"):
        assert table_name in schema_text
