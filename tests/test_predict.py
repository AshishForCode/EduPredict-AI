"""Unit and integration tests for src/predict.py."""

import numpy as np
import pandas as pd
import pytest

from config import APP_CONFIG
from src.feature_engineering import (
    ALL_MODEL_FEATURES,
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_CLASSES,
)
from src.predict import (
    EduPredictEngine,
    InputValidationError,
    build_feature_template,
    classify_academic_risk,
    validate_prediction_inputs,
)


def test_risk_classification_thresholds() -> None:
    """Verify risk tiers map accurately from P(Fail) + P(Withdrawn)."""
    low_cat, low_p = classify_academic_risk(
        {"Distinction": 0.40, "Pass": 0.45, "Fail": 0.10, "Withdrawn": 0.05}
    )
    assert low_cat == "Low Risk"
    assert low_p == 0.15

    med_cat, med_p = classify_academic_risk(
        {"Distinction": 0.10, "Pass": 0.45, "Fail": 0.25, "Withdrawn": 0.20}
    )
    assert med_cat == "Medium Risk"
    assert med_p == 0.45

    high_cat, high_p = classify_academic_risk(
        {"Distinction": 0.02, "Pass": 0.18, "Fail": 0.35, "Withdrawn": 0.45}
    )
    assert high_cat == "High Risk"
    assert high_p == 0.80


def test_input_validation_rejects_ids_leakage_and_invalid_values() -> None:
    """Verify strict schema validation, ID blocking, and numeric bounds."""
    valid_row = build_feature_template(
        {
            "code_module": "BBB",
            "presentation_semester": "J",
            "module_presentation_length": 268,
            "gender": "F",
            "region": "Scotland",
            "highest_education": "A Level or Equivalent",
            "imd_band": "10-20",
            "age_band": "0-35",
            "disability": "N",
            "num_of_prev_attempts": 0,
            "studied_credits": 60,
            "vle_total_clicks": 250,
            "vle_active_days": 20,
        }
    )
    validated = validate_prediction_inputs(valid_row)
    assert list(validated.columns) == list(ALL_MODEL_FEATURES)
    assert validated.loc[0, "imd_band"] == "10-20%"

    # Reject identifier and leakage columns
    for bad_col in (*IDENTIFIER_COLUMNS, *LEAKAGE_COLUMNS):
        bad_row = dict(valid_row)
        bad_row[bad_col] = 12345
        with pytest.raises(InputValidationError, match="cannot be supplied"):
            validate_prediction_inputs(bad_row)

    # Reject missing required feature columns
    incomplete = dict(valid_row)
    incomplete.pop("studied_credits")
    with pytest.raises(InputValidationError, match="Missing required model feature"):
        validate_prediction_inputs(incomplete)

    # Reject non-numeric string in numeric field
    bad_type = dict(valid_row)
    bad_type["studied_credits"] = "invalid_number"
    with pytest.raises(InputValidationError, match="expects numeric values"):
        validate_prediction_inputs(bad_type)

    # Reject out-of-range score (> 100) and negative clicks
    bad_score = dict(valid_row)
    bad_score["mean_score_by_cutoff"] = 140.0
    with pytest.raises(InputValidationError, match="<= 100.0"):
        validate_prediction_inputs(bad_score)

    neg_clicks = dict(valid_row)
    neg_clicks["vle_total_clicks"] = -5
    with pytest.raises(InputValidationError, match=">= 0.0"):
        validate_prediction_inputs(neg_clicks)


def test_prediction_engine_multiple_real_and_missing_inputs() -> None:
    """Test EduPredictEngine with diverse real 2014J profiles and missing fields."""
    engine = EduPredictEngine()

    test_df = pd.read_csv(APP_CONFIG.paths.processed_data_dir / "test_features.csv")
    # Pick 4 distinct real students (one from each actual outcome)
    sample_rows = []
    for outcome in TARGET_CLASSES:
        row = test_df[test_df["final_result"] == outcome].iloc[0].drop("final_result")
        sample_rows.append(row.to_dict())

    results = engine.predict_batch(pd.DataFrame(sample_rows))
    assert len(results) == 4
    import json
    for res in results:
        json.dumps(res.to_dict())
        assert res.predicted_outcome in TARGET_CLASSES
        assert res.risk_category in {"Low Risk", "Medium Risk", "High Risk"}
        assert abs(sum(res.class_probabilities.values()) - 1.0) < 0.01
        assert len(res.contributing_features) > 0
        assert len(res.academic_suggestions) > 0
        assert res.uncertainty_level in {
            "Low Uncertainty",
            "Moderate Uncertainty",
            "High Uncertainty",
        }
        assert "not claimed to be scientifically" not in res.risk_threshold_note or "NOT" in res.risk_threshold_note or "heuristics" in res.risk_threshold_note

    # Also test a sparse profile with many missing optional numeric/categorical values
    sparse_input = build_feature_template(
        {
            "code_module": "DDD",
            "presentation_semester": "J",
            "module_presentation_length": 262,
            "num_of_prev_attempts": 1,
            "studied_credits": 120,
            "scheduled_assessments_by_cutoff": 2,
            "assessments_submitted_by_cutoff": 0,
            "assessment_completion_rate": 0.0,
            "has_submitted_assessment": 0,
            "banked_assessments_count": 0,
            "is_late_registration": 1,
            "vle_total_clicks": 0,
            "vle_active_days": 0,
            "vle_avg_clicks_per_active_day": 0.0,
            "vle_unique_sites_visited": 0,
            "vle_pre_start_clicks": 0,
            "has_vle_activity": 0,
            "vle_clicks_oucontent": 0,
            "vle_clicks_forumng": 0,
            "vle_clicks_quiz": 0,
            "vle_clicks_homepage": 0,
            "vle_clicks_subpage": 0,
        }
    )
    sparse_res = engine.predict_one(sparse_input)
    assert sparse_res.predicted_outcome in TARGET_CLASSES
    assert sparse_res.risk_category == "High Risk"
    assert sparse_res.unfavorable_probability >= 0.60
