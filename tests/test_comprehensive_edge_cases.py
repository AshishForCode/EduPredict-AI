"""Additional unit, integration, validation, functional, and error-handling tests."""

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import APP_CONFIG
from database.db import get_prediction_history, save_prediction
from pages.reports import build_student_prediction_pdf
from src.data_loader import load_oulad_table
from src.explainability import EduPredictExplainer
from src.feature_engineering import build_feature_dataset
from src.predict import (
    EduPredictEngine,
    InputValidationError,
    build_feature_template,
    classify_academic_risk,
    load_prediction_artifacts,
    validate_prediction_inputs,
)
from src.preprocessing import temporal_train_test_split
from tests.test_preprocessing import _make_synthetic_oulad_tables
from tests.test_reports import _extract_pdf_text_bytes


def test_unknown_oulad_table_and_negative_cutoff_errors() -> None:
    """Error handling: reject unknown OULAD table names and negative cutoffs."""
    df, val = load_oulad_table("nonexistent_table", strict=False)
    assert df is None
    assert not val.is_valid
    assert "Unknown OULAD table" in (val.error_message or "")

    tables = _make_synthetic_oulad_tables()
    with pytest.raises(ValueError, match="non-negative"):
        build_feature_dataset(tables, cutoff_day=-10)


def test_temporal_split_error_on_empty_partition() -> None:
    """Error handling: reject temporal split when test cohort produces empty partition."""
    tables = _make_synthetic_oulad_tables()
    feat_df = build_feature_dataset(tables, cutoff_day=90)
    with pytest.raises(ValueError, match="empty partition"):
        temporal_train_test_split(feat_df, test_presentations=("2099J",))


def test_model_loading_all_candidates_and_missing_paths(tmp_path: Path) -> None:
    """Functional & error handling: load all candidate models and fail cleanly if missing."""
    models_dir = APP_CONFIG.paths.models_dir
    for fname in (
        "best_model.joblib",
        "logistic_regression.joblib",
        "random_forest.joblib",
        "gradient_boosting.joblib",
    ):
        model_art, prep, meta = load_prediction_artifacts(model_path=models_dir / fname)
        assert model_art is not None
        assert prep is not None
        assert meta.get("random_seed") == 42

    with pytest.raises(FileNotFoundError, match="Trained model artifact is missing"):
        load_prediction_artifacts(model_path=tmp_path / "missing_model.joblib")

    with pytest.raises(FileNotFoundError, match="Saved preprocessing pipeline is missing"):
        load_prediction_artifacts(preprocessor_path=tmp_path / "missing_prep.joblib")


def test_risk_classification_exact_boundaries() -> None:
    """Unit test: verify Low (<0.35), Medium [0.35, 0.60), High (>=0.60) boundaries."""
    cat_low, p_low = classify_academic_risk(
        {"Distinction": 0.30, "Pass": 0.3501, "Fail": 0.20, "Withdrawn": 0.1499}
    )
    assert cat_low == "Low Risk" and p_low == 0.3499

    cat_med_low, p_med_low = classify_academic_risk(
        {"Distinction": 0.30, "Pass": 0.35, "Fail": 0.20, "Withdrawn": 0.15}
    )
    assert cat_med_low == "Medium Risk" and p_med_low == 0.35

    cat_med_high, p_med_high = classify_academic_risk(
        {"Distinction": 0.10, "Pass": 0.3001, "Fail": 0.30, "Withdrawn": 0.2999}
    )
    assert cat_med_high == "Medium Risk" and p_med_high == 0.5999

    cat_high, p_high = classify_academic_risk(
        {"Distinction": 0.10, "Pass": 0.30, "Fail": 0.30, "Withdrawn": 0.30}
    )
    assert cat_high == "High Risk" and p_high == 0.60


def test_input_validation_infinite_empty_and_type_errors() -> None:
    """Input validation: reject empty inputs, invalid container types, and Inf values."""
    with pytest.raises(InputValidationError, match="cannot be empty"):
        validate_prediction_inputs({})

    with pytest.raises(InputValidationError, match="zero rows"):
        validate_prediction_inputs(pd.DataFrame())

    with pytest.raises(InputValidationError, match="dictionary or a Pandas DataFrame"):
        validate_prediction_inputs(["invalid"])  # type: ignore[arg-type]

    row = build_feature_template({"studied_credits": np.inf})
    with pytest.raises(InputValidationError, match="infinite"):
        validate_prediction_inputs(row)


def test_explainability_error_handling() -> None:
    """Error handling: reject invalid target class and multi-row explain_single calls."""
    explainer = EduPredictExplainer(background_sample_size=20)
    test_df = pd.read_csv(APP_CONFIG.paths.processed_data_dir / "test_features.csv")
    two_rows = test_df.drop(columns=["final_result"]).head(2)

    with pytest.raises(ValueError, match="exactly 1 row"):
        explainer.explain_single(two_rows)

    one_row = two_rows.iloc[0].to_dict()
    with pytest.raises(ValueError, match="Unknown target_class"):
        explainer.explain_single(one_row, target_class="InvalidOutcome")


def test_sqlite_history_csv_export_and_pdf_unicode_sanitization(tmp_path: Path) -> None:
    """Integration test: SQLite -> CSV round-trip and Unicode-safe PDF generation."""
    db_file = tmp_path / "export_test.db"
    engine = EduPredictEngine()
    test_df = pd.read_csv(APP_CONFIG.paths.processed_data_dir / "test_features.csv")
    row_dict = test_df.iloc[5].drop("final_result").to_dict()
    pred, _ = engine.predict_with_explanation(row_dict, top_k=5)

    save_prediction(pred, row_dict, source_mode="integration_test", db_path=db_file)
    hist_df = get_prediction_history(limit=10, db_path=db_file)
    csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
    parsed_csv = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(parsed_csv) == 1
    assert parsed_csv.iloc[0]["predicted_outcome"] == pred.predicted_outcome

    # Include em-dash / non-Latin-1 characters in record fields to confirm PDF safety
    record_with_unicode = hist_df.iloc[0].to_dict()
    record_with_unicode["model_version"] = "Random Forest — cutoff ± 90’s"
    pdf_bytes = build_student_prediction_pdf(
        record_with_unicode, contributing_features=pred.contributing_features
    )
    text = _extract_pdf_text_bytes(pdf_bytes)
    assert "EduPredict AI" in text
    assert "Random Forest - cutoff +/- 90's" in text
