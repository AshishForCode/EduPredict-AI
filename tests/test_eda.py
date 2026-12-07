"""Unit and integration tests for src/eda.py and generated EDA figures."""

from pathlib import Path

from config import APP_CONFIG
from src.data_loader import load_all_oulad_tables
from src.eda import NUMERIC_CORRELATION_COLUMNS, run_full_eda


def test_full_eda_on_actual_oulad_data(tmp_path: Path) -> None:
    """Verify all 10 EDA analyses run on actual OULAD files and export 10 PNGs."""
    load_res = load_all_oulad_tables(APP_CONFIG.paths.raw_data_dir)
    assert len(load_res.tables) == 7

    eda_res = run_full_eda(
        load_res.tables,
        save_figures=True,
        screenshots_dir=tmp_path,
    )

    # Exact dataset totals
    assert eda_res.total_enrollments == 32593
    assert eda_res.unique_students == 28785
    assert int(eda_res.final_results["count"].sum()) == 32593

    # Ensure IDs and future unregistration are excluded from correlation features
    for forbidden in ("id_student", "id_assessment", "id_site", "date_unregistration"):
        assert forbidden not in NUMERIC_CORRELATION_COLUMNS
        assert forbidden not in eda_res.correlation_matrix.columns

    # Verify all 10 PNG figures are created and non-empty
    assert len(eda_res.saved_figures) == 10
    for fig_path in eda_res.saved_figures:
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 5000

    # Verify missing pattern summary detects expected missing columns
    assert not eda_res.missing_patterns.empty
    assert "date_unregistration" in set(eda_res.missing_patterns["column"])
    assert "imd_band" in set(eda_res.missing_patterns["column"])
