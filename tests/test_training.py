"""Unit and integration tests for src/train.py and src/evaluate.py."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import APP_CONFIG
from src.evaluate import (
    build_comparison_table,
    evaluate_predictions,
    select_best_model,
)
from src.feature_engineering import TARGET_CLASSES
from src.preprocessing import run_preprocessing_pipeline
from src.train import train_and_evaluate_models
from tests.test_preprocessing import _make_synthetic_oulad_tables


def test_evaluation_metrics_and_imbalance_aware_selection() -> None:
    """Verify evaluation metrics and best-model selection prioritize Macro F1 / Balanced Acc."""
    y_true = np.array([0, 0, 1, 1, 1, 1, 2, 2, 3, 3])
    # Model A collapses onto majority class 1 (higher accuracy=0.4? actually 4/10, low macro F1)
    y_pred_majority = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    # Model B predicts all 4 classes moderately well
    y_pred_balanced = np.array([0, 1, 1, 1, 1, 0, 2, 3, 3, 2])

    res_a = evaluate_predictions("MajorityBaseline", y_true, y_pred_majority)
    res_b = evaluate_predictions("BalancedModel", y_true, y_pred_balanced)

    assert res_b.macro_f1 > res_a.macro_f1
    assert res_b.balanced_accuracy > res_a.balanced_accuracy

    winner, rationale = select_best_model([res_a, res_b])
    assert winner.model_name == "BalancedModel"
    assert "Macro F1" in rationale

    comp_df = build_comparison_table([res_a, res_b])
    assert comp_df.iloc[0]["model_name"] == "BalancedModel"
    assert len(res_b.confusion_matrix) == len(TARGET_CLASSES)


def test_training_pipeline_end_to_end_synthetic(tmp_path: Path) -> None:
    """Verify full training, CV, persistence, and inference on synthetic OULAD data."""
    tables = _make_synthetic_oulad_tables()
    # Expand synthetic rows so 2-fold StratifiedKFold has enough per-class samples
    expanded_si = pd.concat([tables["studentInfo"]] * 6, ignore_index=True)
    expanded_si["id_student"] = np.arange(1000, 1000 + len(expanded_si))
    expanded_reg = pd.concat([tables["studentRegistration"]] * 6, ignore_index=True)
    expanded_reg["id_student"] = expanded_si["id_student"].to_numpy()
    tables["studentInfo"] = expanded_si
    tables["studentRegistration"] = expanded_reg

    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    run_preprocessing_pipeline(
        tables=tables,
        processed_data_dir=proc_dir,
        cutoff_day=90,
        save_outputs=True,
    )
    run_res = train_and_evaluate_models(
        processed_dir=proc_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        random_state=42,
        cv_splits=2,
    )

    assert len(run_res.evaluations) == 3
    assert set(run_res.pipelines.keys()) == {
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting",
    }
    assert (models_dir / "logistic_regression.joblib").is_file()
    assert (models_dir / "random_forest.joblib").is_file()
    assert (models_dir / "gradient_boosting.joblib").is_file()
    assert (models_dir / "best_model.joblib").is_file()
    assert (models_dir / "model_metadata.json").is_file()

    assert (reports_dir / "model_comparison.csv").is_file()
    assert (reports_dir / "evaluation_results.json").is_file()
    assert (reports_dir / "confusion_matrices.png").is_file()

    best_pipe = joblib.load(models_dir / "best_model.joblib")
    test_features = pd.read_csv(proc_dir / "test_features.csv").drop(
        columns=["final_result"]
    )
    preds = best_pipe.predict(test_features)
    assert len(preds) == len(test_features)


def test_saved_oulad_training_artifacts_exist_and_consistent() -> None:
    """Verify real OULAD trained models and evaluation reports are persisted and valid."""
    models_dir = APP_CONFIG.paths.models_dir
    reports_dir = APP_CONFIG.paths.reports_dir

    expected_models = (
        "logistic_regression.joblib",
        "random_forest.joblib",
        "gradient_boosting.joblib",
        "best_model.joblib",
        "model_metadata.json",
    )
    for fname in expected_models:
        assert (models_dir / fname).is_file(), f"Missing model artifact: {fname}"

    for fname in (
        "model_comparison.csv",
        "evaluation_results.json",
        "confusion_matrices.png",
    ):
        assert (reports_dir / fname).is_file(), f"Missing report artifact: {fname}"

    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert metadata["random_seed"] == 42
    assert metadata["dataset_version"]["cutoff_day"] == 90
    assert metadata["dataset_version"]["train_rows"] == 21333
    assert metadata["dataset_version"]["test_rows"] == 11260

    comp_df = pd.read_csv(reports_dir / "model_comparison.csv")
    assert len(comp_df) == 3
    assert comp_df.iloc[0]["model_name"] == metadata["best_model"]["display_name"]
