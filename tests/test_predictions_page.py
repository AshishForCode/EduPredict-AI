"""Unit and integration tests for pages/predictions.py form payload & export helpers."""

import io

import pandas as pd

from pages.predictions import (
    DEFAULT_FORM_VALUES,
    build_result_export_csv,
    build_student_payload,
    validate_form_consistency,
)
from src.feature_engineering import ALL_MODEL_FEATURES
from src.predict import EduPredictEngine


def test_student_payload_matches_exact_trained_features() -> None:
    """Verify form payload contains all and only the 36 trained model features."""
    payload = build_student_payload(
        **DEFAULT_FORM_VALUES,
        no_scored_assessments=False,
    )
    assert tuple(payload.keys()) == ALL_MODEL_FEATURES
    assert "id_student" not in payload
    assert "final_result" not in payload
    assert "date_unregistration" not in payload


def test_form_consistency_validation() -> None:
    """Verify cross-field score ordering and VLE click/day consistency checks."""
    assert validate_form_consistency(2, False, 60.0, 70.0, 80.0, 100, 10) == []

    score_errs = validate_form_consistency(2, False, 85.0, 70.0, 80.0, 100, 10)
    assert len(score_errs) == 1
    assert "Min Score <= Mean Score <= Max Score" in score_errs[0]

    vle_errs_1 = validate_form_consistency(2, False, 60.0, 70.0, 80.0, 0, 5)
    assert len(vle_errs_1) == 1
    assert "VLE Active Days must be 0" in vle_errs_1[0]

    vle_errs_2 = validate_form_consistency(2, False, 60.0, 70.0, 80.0, 50, 0)
    assert len(vle_errs_2) == 1
    assert "at least 1" in vle_errs_2[0]


def test_payload_end_to_end_prediction_and_csv_export() -> None:
    """Verify form payload runs through EduPredictEngine + SHAP and exports valid CSV."""
    payload = build_student_payload(
        **DEFAULT_FORM_VALUES,
        no_scored_assessments=False,
    )
    engine = EduPredictEngine()
    prediction, local_exp = engine.predict_with_explanation(payload, top_k=6)

    assert prediction.predicted_outcome in {"Distinction", "Pass", "Fail", "Withdrawn"}
    assert prediction.risk_category in {"Low Risk", "Medium Risk", "High Risk"}
    assert len(local_exp.top_contributions) == 6

    csv_bytes = build_result_export_csv(prediction)
    exported_df = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(exported_df) == 1
    assert exported_df.iloc[0]["predicted_outcome"] == prediction.predicted_outcome
    assert exported_df.iloc[0]["risk_category"] == prediction.risk_category
