"""Unit and integration tests for src/explainability.py and SHAP integration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import APP_CONFIG
from src.explainability import (
    EduPredictExplainer,
    plot_plotly_global_shap,
    plot_plotly_local_waterfall,
    save_global_and_local_panel,
    save_shap_bar_plot,
    save_shap_summary_plot,
    save_shap_waterfall_plot,
)
from src.predict import EduPredictEngine


def test_global_and_local_shap_on_best_model(tmp_path: Path) -> None:
    """Verify exact TreeSHAP global importance, local additivity, and all plots."""
    explainer = EduPredictExplainer(background_sample_size=50)
    assert explainer.explainer_type == "TreeExplainer"

    test_df = pd.read_csv(APP_CONFIG.paths.processed_data_dir / "test_features.csv")
    sample_df = test_df.drop(columns=["final_result"]).head(25)

    global_info = explainer.compute_global_importance(sample_df=sample_df)
    raw_imp = global_info["raw_importance_df"]
    assert not raw_imp.empty
    assert len(raw_imp) == 36
    assert (raw_imp["mean_abs_shap"] >= 0).all()

    # Verify local explanation + prediction engine integration on a single student
    engine = EduPredictEngine()
    student_row = test_df[test_df["final_result"] == "Fail"].iloc[0].drop(
        "final_result"
    ).to_dict()
    pred_res, local_exp = engine.predict_with_explanation(student_row, top_k=8)

    assert pred_res.shap_explanation is not None
    json.dumps(pred_res.to_dict())
    assert local_exp.target_class == pred_res.predicted_outcome
    assert local_exp.additivity_error < 1e-4
    assert len(local_exp.top_contributions) == 8
    assert len(local_exp.limitations) >= 3
    assert "not causal effects" in local_exp.explanation_text

    # Generate all Matplotlib and Plotly figures
    bar_path = save_shap_bar_plot(global_info, tmp_path / "shap_bar.png")
    sum_path = save_shap_summary_plot(
        global_info, tmp_path / "shap_summary.png", class_name="Withdrawn"
    )
    wf_path = save_shap_waterfall_plot(local_exp, tmp_path / "shap_waterfall.png")
    panel_path = save_global_and_local_panel(
        global_info, local_exp, tmp_path / "shap_panel.png"
    )

    for p in (bar_path, sum_path, wf_path, panel_path):
        assert p.is_file()
        assert p.stat().st_size > 5000

    fig_global = plot_plotly_global_shap(raw_imp, sample_size=25)
    fig_local = plot_plotly_local_waterfall(local_exp)
    assert len(fig_global.data) == 1
    assert len(fig_local.data) == 1


def test_linear_model_shap_compatibility() -> None:
    """Verify SHAP explainer handles Logistic Regression via LinearExplainer."""
    lr_path = APP_CONFIG.paths.models_dir / "logistic_regression.joblib"
    explainer = EduPredictExplainer(model_path=lr_path, background_sample_size=30)
    assert explainer.explainer_type in {"LinearExplainer", "KernelExplainer"}

    test_df = pd.read_csv(APP_CONFIG.paths.processed_data_dir / "test_features.csv")
    row = test_df.drop(columns=["final_result"]).iloc[0].to_dict()
    local_exp = explainer.explain_single(row, top_k=5)
    assert len(local_exp.top_contributions) == 5
    assert np.isfinite(local_exp.base_value)
