"""Unit and integration tests for pages/model_performance.py."""

from pages.model_performance import (
    build_dynamic_performance_analysis,
    load_evaluation_artifacts,
)


def test_load_real_evaluation_artifacts_and_analysis() -> None:
    """Verify Model Performance loads actual reports and computes dynamic insights."""
    comp_df, eval_json, meta_json = load_evaluation_artifacts()
    assert not comp_df.empty
    assert set(comp_df["model_name"]) == {
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting",
    }
    assert eval_json.get("best_model") == "Random Forest"
    assert meta_json.get("random_seed") == 42

    analysis = build_dynamic_performance_analysis(
        comp_df, eval_json, inspected_model_name="Random Forest"
    )
    assert "Random Forest" in analysis["best_summary"]
    assert "0.5717" in analysis["best_summary"]
    assert "Gradient Boosting" in analysis["why_chosen"]
    assert analysis["hardest_class"] == "Fail"
    assert analysis["easiest_class"] == "Withdrawn"
