"""Unit, leakage-prevention, and integration tests for feature engineering & preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import APP_CONFIG
from src.feature_engineering import (
    ALL_MODEL_FEATURES,
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    build_feature_dataset,
    get_feature_documentation_df,
)
from src.preprocessing import (
    assert_no_leakage_columns,
    fit_and_transform_splits,
    run_preprocessing_pipeline,
    temporal_train_test_split,
)


def _make_synthetic_oulad_tables() -> dict[str, pd.DataFrame]:
    """Create minimal synthetic OULAD tables for strict leakage & cutoff testing."""
    courses = pd.DataFrame(
        {
            "code_module": ["AAA", "AAA"],
            "code_presentation": ["2013J", "2014J"],
            "module_presentation_length": [268, 269],
        }
    )
    assessments = pd.DataFrame(
        {
            "code_module": ["AAA", "AAA", "AAA", "AAA"],
            "code_presentation": ["2013J", "2013J", "2014J", "2014J"],
            "id_assessment": [1, 2, 3, 4],
            "assessment_type": ["TMA", "Exam", "TMA", "Exam"],
            "date": [30, 200, 40, 210],
            "weight": [20, 100, 20, 100],
        }
    )
    vle = pd.DataFrame(
        {
            "id_site": [10, 11],
            "code_module": ["AAA", "AAA"],
            "code_presentation": ["2013J", "2014J"],
            "activity_type": ["oucontent", "forumng"],
            "week_from": [np.nan, np.nan],
            "week_to": [np.nan, np.nan],
        }
    )
    student_info = pd.DataFrame(
        {
            "code_module": ["AAA", "AAA", "AAA", "AAA"],
            "code_presentation": ["2013J", "2013J", "2014J", "2014J"],
            "id_student": [101, 102, 201, 202],
            "gender": ["M", "F", "M", "F"],
            "region": ["Scotland", "Wales", "London Region", "Scotland"],
            "highest_education": ["A Level or Equivalent"] * 4,
            "imd_band": ["10-20", np.nan, "50-60%", "90-100%"],
            "age_band": ["0-35", "35-55", "0-35", "55<="],
            "num_of_prev_attempts": [0, 1, 0, 0],
            "studied_credits": [60, 120, 60, 60],
            "disability": ["N", "Y", "N", "N"],
            "final_result": ["Pass", "Withdrawn", "Distinction", "Fail"],
        }
    )
    student_reg = pd.DataFrame(
        {
            "code_module": ["AAA", "AAA", "AAA", "AAA"],
            "code_presentation": ["2013J", "2013J", "2014J", "2014J"],
            "id_student": [101, 102, 201, 202],
            "date_registration": [-40, -10, -25, 120],
            "date_unregistration": [np.nan, 15, np.nan, np.nan],
        }
    )
    # Student 101 submits assessment 1 at day 25 (<=90) with score 80,
    # and assessment 2 at day 195 (>90) with score 100 (MUST BE EXCLUDED at cutoff 90).
    student_assess = pd.DataFrame(
        {
            "id_assessment": [1, 2, 3],
            "id_student": [101, 101, 201],
            "date_submitted": [25, 195, 38],
            "is_banked": [0, 0, 0],
            "score": [80.0, 100.0, 92.0],
        }
    )
    # Student 101 has 10 clicks at day 50 (<=90) and 999 clicks at day 180 (>90, EXCLUDED).
    student_vle = pd.DataFrame(
        {
            "code_module": ["AAA", "AAA", "AAA"],
            "code_presentation": ["2013J", "2013J", "2014J"],
            "id_student": [101, 101, 201],
            "id_site": [10, 10, 11],
            "date": [50, 180, 10],
            "sum_click": [10, 999, 25],
        }
    )
    return {
        "courses": courses,
        "assessments": assessments,
        "vle": vle,
        "studentInfo": student_info,
        "studentRegistration": student_reg,
        "studentAssessment": student_assess,
        "studentVle": student_vle,
    }


def test_cutoff_blocks_future_assessments_vle_and_leakage() -> None:
    """Verify post-cutoff events, IDs, and date_unregistration are excluded."""
    tables = _make_synthetic_oulad_tables()
    feat_df = build_feature_dataset(tables, cutoff_day=90)

    assert "id_student" not in feat_df.columns
    assert "date_unregistration" not in feat_df.columns
    assert set(ALL_MODEL_FEATURES).issubset(feat_df.columns)

    # Student 101 (row 0) should only include pre-cutoff assessment (score 80, count 1)
    # and pre-cutoff VLE clicks (10 clicks, not 1009).
    row_101 = feat_df.iloc[0]
    assert row_101["assessments_submitted_by_cutoff"] == 1
    assert row_101["mean_score_by_cutoff"] == 80.0
    assert row_101["vle_total_clicks"] == 10

    # Student 102 (row 1) had imd_band NaN; student 101 had '10-20' -> '10-20%'
    assert row_101["imd_band"] == "10-20%"

    # Student 202 (row 3) registered at day 120 (>90) -> masked to NaN
    row_202 = feat_df.iloc[3]
    assert pd.isna(row_202["date_registration"])

    X_train, X_test, y_train, y_test = temporal_train_test_split(
        feat_df, test_presentations=("2014J",)
    )
    assert len(X_train) == 2
    assert len(X_test) == 2
    assert "code_presentation" not in X_train.columns
    assert "final_result" not in X_train.columns

    # Leakage assertion must fail if forbidden columns are injected
    for bad_col in (*IDENTIFIER_COLUMNS, *LEAKAGE_COLUMNS):
        bad_df = X_train.copy()
        bad_df[bad_col] = 1
        with pytest.raises(ValueError, match="leakage"):
            assert_no_leakage_columns(bad_df)


def test_preprocessor_fits_only_on_train_split() -> None:
    """Verify imputer and scaler statistics are learned solely from X_train."""
    tables = _make_synthetic_oulad_tables()
    feat_df = build_feature_dataset(tables, cutoff_day=90)
    X_train, X_test, _, _ = temporal_train_test_split(feat_df)

    # Inject extreme test value to confirm scaler uses train stats, not test stats
    X_test_extreme = X_test.copy()
    X_test_extreme.loc[0, "studied_credits"] = 10000

    X_train_proc, X_test_proc, _, _ = fit_and_transform_splits(
        X_train, X_test_extreme
    )
    assert int(X_train_proc.isna().sum().sum()) == 0
    assert int(X_test_proc.isna().sum().sum()) == 0
    # Train studied_credits was [60, 120]; extreme test value 10000 must scale >> 10
    assert X_test_proc.loc[0, "studied_credits"] > 50.0


def test_feature_documentation_matches_model_features() -> None:
    """Verify every engineered feature has complete documentation."""
    doc_df = get_feature_documentation_df()
    assert list(doc_df["feature"]) == list(ALL_MODEL_FEATURES)
    assert not doc_df["rationale"].isna().any()


def test_full_oulad_preprocessing_pipeline(tmp_path: Path) -> None:
    """Verify end-to-end preprocessing on the actual OULAD dataset."""
    dataset, saved = run_preprocessing_pipeline(
        raw_data_dir=APP_CONFIG.paths.raw_data_dir,
        processed_data_dir=tmp_path,
        cutoff_day=90,
        save_outputs=True,
    )
    assert len(dataset.X_train_raw) == 21333
    assert len(dataset.X_test_raw) == 11260
    assert len(dataset.X_train_processed) == 21333
    assert len(dataset.X_test_processed) == 11260
    assert int(dataset.X_train_processed.isna().sum().sum()) == 0
    assert int(dataset.X_test_processed.isna().sum().sum()) == 0
    assert (tmp_path / "train_features.csv").is_file()
    assert (tmp_path / "test_features.csv").is_file()
    assert (tmp_path / "preprocessor.joblib").is_file()
    assert (tmp_path / "preprocessing_metadata.json").is_file()
    assert len(saved) == 8
