"""Unit and integration tests for pages/risk_analysis.py."""

import io

import pandas as pd

from pages.risk_analysis import (
    build_risk_report_csv,
    filter_and_search_risk_records,
    summarize_risk_factors,
)


def _sample_risk_df() -> pd.DataFrame:
    """Create a small sample DataFrame matching risk_analysis table columns."""
    return pd.DataFrame(
        [
            {
                "record_origin": "Actual OULAD Record (2014J)",
                "code_module": "BBB",
                "presentation_semester": "J",
                "age_band": "0-35",
                "highest_education": "A Level or Equivalent",
                "num_of_prev_attempts": 0,
                "assessments_submitted_by_cutoff": 3,
                "assessment_completion_rate": 1.0,
                "mean_score_by_cutoff": 85.0,
                "vle_total_clicks": 900,
                "vle_active_days": 45,
                "predicted_outcome": "Pass",
                "risk_category": "Low Risk",
                "unfavorable_probability": 0.12,
                "prob_distinction": 0.28,
                "prob_pass": 0.60,
                "prob_fail": 0.08,
                "prob_withdrawn": 0.04,
                "confidence_score": 0.60,
                "top_risk_factors": "mean_score_by_cutoff=85.0",
            },
            {
                "record_origin": "Actual OULAD Record (2014J)",
                "code_module": "DDD",
                "presentation_semester": "J",
                "age_band": "35-55",
                "highest_education": "Lower Than A Level",
                "num_of_prev_attempts": 2,
                "assessments_submitted_by_cutoff": 0,
                "assessment_completion_rate": 0.0,
                "mean_score_by_cutoff": None,
                "vle_total_clicks": 20,
                "vle_active_days": 2,
                "predicted_outcome": "Withdrawn",
                "risk_category": "High Risk",
                "unfavorable_probability": 0.84,
                "prob_distinction": 0.01,
                "prob_pass": 0.15,
                "prob_fail": 0.24,
                "prob_withdrawn": 0.60,
                "confidence_score": 0.60,
                "top_risk_factors": "vle_active_days=2",
            },
            {
                "record_origin": "User/Test Submission (single)",
                "code_module": "BBB",
                "presentation_semester": "B",
                "age_band": "0-35",
                "highest_education": "HE Qualification",
                "num_of_prev_attempts": 1,
                "assessments_submitted_by_cutoff": 1,
                "assessment_completion_rate": 0.5,
                "mean_score_by_cutoff": 55.0,
                "vle_total_clicks": 150,
                "vle_active_days": 12,
                "predicted_outcome": "Fail",
                "risk_category": "Medium Risk",
                "unfavorable_probability": 0.52,
                "prob_distinction": 0.05,
                "prob_pass": 0.43,
                "prob_fail": 0.34,
                "prob_withdrawn": 0.18,
                "confidence_score": 0.43,
                "top_risk_factors": "num_of_prev_attempts=1",
            },
        ]
    )


def test_filter_and_search_risk_records() -> None:
    """Verify course, predicted outcome, risk category, and text search filters."""
    df = _sample_risk_df()

    by_course = filter_and_search_risk_records(df, course_filter="BBB")
    assert len(by_course) == 2

    by_outcome = filter_and_search_risk_records(df, outcome_filter="Withdrawn")
    assert len(by_outcome) == 1
    assert by_outcome.iloc[0]["code_module"] == "DDD"

    by_risk = filter_and_search_risk_records(df, risk_filter="High Risk")
    assert len(by_risk) == 1

    by_search = filter_and_search_risk_records(df, search_query="vle_active_days=2")
    assert len(by_search) == 1
    assert by_search.iloc[0]["predicted_outcome"] == "Withdrawn"

    by_origin_search = filter_and_search_risk_records(df, search_query="User/Test")
    assert len(by_origin_search) == 1
    assert by_origin_search.iloc[0]["risk_category"] == "Medium Risk"


def test_summarize_risk_factors_and_csv_export() -> None:
    """Verify risk factor aggregation across tiers and downloadable CSV output."""
    df = _sample_risk_df()
    summary = summarize_risk_factors(df)
    assert list(summary["risk_category"]) == ["Low Risk", "Medium Risk", "High Risk"]
    assert summary["students"].sum() == 3

    csv_bytes = build_risk_report_csv(df)
    exported = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(exported) == 3
    assert "record_origin" in exported.columns
    assert "prob_fail" in exported.columns
    assert "top_risk_factors" in exported.columns
