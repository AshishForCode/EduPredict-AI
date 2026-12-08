"""Unit and integration tests for src/data_loader.py and Dataset Explorer."""

from pathlib import Path
import zipfile

import pandas as pd
import pytest

from config import APP_CONFIG
from src.data_loader import (
    DatasetNotFoundError,
    DatasetValidationError,
    check_table_relationships,
    discover_oulad_files,
    ensure_oulad_raw_from_archive,
    get_column_info,
    get_duplicate_summary,
    get_missing_values_summary,
    get_statistical_summary,
    get_table_overview,
    load_all_oulad_tables,
    load_oulad_table,
)


def test_discover_actual_oulad_files() -> None:
    """Verify actual OULAD CSV files exist in data/raw/."""
    discovered = discover_oulad_files(APP_CONFIG.paths.raw_data_dir)
    expected = {
        "courses",
        "assessments",
        "vle",
        "studentInfo",
        "studentRegistration",
        "studentAssessment",
        "studentVle",
    }
    assert expected.issubset(set(discovered.keys()))


def test_load_actual_oulad_tables_and_profiles() -> None:
    """Verify loader reads actual OULAD CSVs accurately without modifying raw files."""
    core_tables = [
        "courses",
        "assessments",
        "vle",
        "studentInfo",
        "studentRegistration",
        "studentAssessment",
    ]
    result = load_all_oulad_tables(APP_CONFIG.paths.raw_data_dir, tables=core_tables)
    assert set(result.loaded_table_names) == set(core_tables)
    assert result.missing_files == []
    assert result.errors == {}

    # Check exact observed counts from OULAD
    assert result.tables["courses"].shape == (22, 3)
    assert result.tables["assessments"].shape == (206, 6)
    assert result.tables["vle"].shape == (6364, 6)
    assert result.tables["studentInfo"].shape == (32593, 12)
    assert result.tables["studentRegistration"].shape == (32593, 5)
    assert result.tables["studentAssessment"].shape == (173912, 5)

    # "?" in OULAD must be parsed as NaN
    assert result.tables["studentInfo"]["imd_band"].isna().sum() == 1111
    assert result.tables["studentRegistration"]["date_unregistration"].isna().sum() > 0

    overview = get_table_overview(result.tables)
    assert len(overview) == 6

    rel_df = check_table_relationships(result.tables)
    checked = rel_df[~rel_df["status"].str.startswith("Skipped")]
    assert not checked.empty
    assert (checked["status"] == "Valid").all()

    # Validate studentVle schema and sample loading without heavy overhead
    vle_sample, vle_val = load_oulad_table("studentVle", nrows=1000, strict=True)
    assert vle_val.is_valid
    assert vle_sample is not None and len(vle_sample) == 1000


def test_missing_directory_and_missing_file_handling(tmp_path: Path) -> None:
    """Verify informative errors when directory or CSV files are missing."""
    missing_dir = tmp_path / "does_not_exist"
    res_missing_dir = load_all_oulad_tables(missing_dir)
    assert res_missing_dir.tables == {}
    assert len(res_missing_dir.missing_files) == 7
    assert "does not exist" in res_missing_dir.errors["courses"]

    with pytest.raises(DatasetNotFoundError, match="does not exist"):
        load_oulad_table("courses", data_dir=missing_dir, strict=True)

    # Partial dataset directory (only courses.csv present)
    pd.DataFrame(
        {
            "code_module": ["AAA"],
            "code_presentation": ["2013J"],
            "module_presentation_length": [268],
        }
    ).to_csv(tmp_path / "courses.csv", index=False)

    partial = load_all_oulad_tables(tmp_path)
    assert partial.loaded_table_names == ["courses"]
    assert "studentInfo.csv" in partial.missing_files
    assert "Missing OULAD file" in partial.errors["studentInfo"]


def test_invalid_schema_and_empty_csv(tmp_path: Path) -> None:
    """Verify schema mismatch and empty CSV files are caught cleanly."""
    pd.DataFrame({"wrong_col": [1, 2]}).to_csv(tmp_path / "courses.csv", index=False)
    df, validation = load_oulad_table("courses", data_dir=tmp_path, strict=False)
    assert df is not None
    assert not validation.is_valid
    assert "missing required column" in (validation.error_message or "")

    with pytest.raises(DatasetValidationError, match="missing required column"):
        load_oulad_table("courses", data_dir=tmp_path, strict=True)

    (tmp_path / "vle.csv").write_text("", encoding="utf-8")
    vle_df, vle_val = load_oulad_table("vle", data_dir=tmp_path, strict=False)
    assert vle_df is None
    assert not vle_val.is_valid
    assert "empty" in (vle_val.error_message or "").lower()


def test_profiling_and_orphan_relationship_detection() -> None:
    """Verify missing value, duplicate, statistical, and orphan-key summaries."""
    courses = pd.DataFrame(
        {
            "code_module": ["AAA"],
            "code_presentation": ["2013J"],
            "module_presentation_length": [268],
        }
    )
    student_info = pd.DataFrame(
        {
            "code_module": ["AAA", "BBB", "AAA"],
            "code_presentation": ["2013J", "2013J", "2013J"],
            "id_student": [1, 2, 1],
            "gender": ["M", None, "M"],
            "region": ["North", "South", "North"],
            "highest_education": ["A Level", "HE", "A Level"],
            "imd_band": ["10-20%", "20-30%", "10-20%"],
            "age_band": ["0-35", "35-55", "0-35"],
            "num_of_prev_attempts": [0, 1, 0],
            "studied_credits": [60, 120, 60],
            "disability": ["N", "N", "N"],
            "final_result": ["Pass", "Fail", "Pass"],
        }
    )

    dup_summary = get_duplicate_summary(student_info)
    assert dup_summary["duplicate_count"] == 1

    missing_summary = get_missing_values_summary(student_info)
    gender_row = missing_summary[missing_summary["column"] == "gender"].iloc[0]
    assert gender_row["missing_count"] == 1

    col_info = get_column_info(student_info)
    assert set(["column", "dtype", "unique_count"]).issubset(col_info.columns)

    num_stats, cat_stats = get_statistical_summary(student_info)
    assert not num_stats.empty
    assert not cat_stats.empty

    rel_df = check_table_relationships({"courses": courses, "studentInfo": student_info})
    row = rel_df[
        (rel_df["child_table"] == "studentInfo") & (rel_df["parent_table"] == "courses")
    ].iloc[0]
    assert row["status"] == "Orphan Keys Found"
    assert row["unmatched_child_keys"] == 1


def test_ensure_oulad_raw_from_archive_extracts_safely(tmp_path: Path) -> None:
    """Verify bundled zip archive extracts expected CSVs and ignores unsafe entries."""
    zip_path = tmp_path / "oulad.zip"
    raw_dir = tmp_path / "raw"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("courses.csv", "code_module,code_presentation,module_presentation_length\nAAA,2013J,268\n")
        zf.writestr("../../evil.csv", "malicious")
        zf.writestr("unexpected.txt", "ignored")

    extracted = ensure_oulad_raw_from_archive(raw_dir=raw_dir, archive_path=zip_path)
    assert extracted is True
    assert (raw_dir / "courses.csv").is_file()
    assert not (tmp_path / "evil.csv").exists()
    assert not (raw_dir / "unexpected.txt").exists()
