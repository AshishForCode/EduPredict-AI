"""Model training pipeline for EduPredict AI.

Trains Logistic Regression, Random Forest, and Gradient Boosting classifiers on
the leakage-free preprocessed OULAD training split, evaluates them with identical
Stratified K-Fold CV and held-out chronological testing (2014J), and persists
trained pipelines, metadata, and evaluation artifacts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from config import APP_CONFIG
from src.evaluate import (
    ModelEvaluationResult,
    build_comparison_table,
    cross_validate_model,
    evaluate_predictions,
    save_evaluation_results,
    select_best_model,
)
from src.feature_engineering import ALL_MODEL_FEATURES, TARGET_COLUMN
from src.preprocessing import (
    TARGET_TO_ID,
    assert_no_leakage_columns,
    build_preprocessor,
)

DEFAULT_RANDOM_SEED: int = 42
DEFAULT_CV_SPLITS: int = 5


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a candidate ML algorithm and its imbalance handling."""

    key: str
    display_name: str
    estimator: BaseEstimator
    imbalance_strategy: str
    use_sample_weight: bool = False


@dataclass
class TrainingRunResult:
    """Artifacts and metrics produced by a full training run."""

    pipelines: dict[str, Pipeline]
    evaluations: list[ModelEvaluationResult]
    cv_results: dict[str, dict[str, float]]
    comparison_df: pd.DataFrame
    best_model_name: str
    selection_rationale: str
    model_paths: dict[str, Path]
    report_paths: dict[str, Path]
    metadata: dict[str, Any]


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file for dataset version tracking."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_candidate_models(random_state: int = DEFAULT_RANDOM_SEED) -> list[ModelSpec]:
    """Return the three configured scikit-learn classifiers with imbalance handling."""
    return [
        ModelSpec(
            key="logistic_regression",
            display_name="Logistic Regression",
            estimator=LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
            imbalance_strategy="class_weight='balanced'",
            use_sample_weight=False,
        ),
        ModelSpec(
            key="random_forest",
            display_name="Random Forest",
            estimator=RandomForestClassifier(
                n_estimators=250,
                max_depth=16,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
            imbalance_strategy="class_weight='balanced_subsample'",
            use_sample_weight=False,
        ),
        ModelSpec(
            key="gradient_boosting",
            display_name="Gradient Boosting",
            estimator=GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.06,
                max_depth=4,
                subsample=0.8,
                random_state=random_state,
            ),
            imbalance_strategy="compute_sample_weight('balanced', y_train)",
            use_sample_weight=True,
        ),
    ]


def load_processed_training_data(
    processed_dir: Path | str = APP_CONFIG.paths.processed_data_dir,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    Any,
    dict[str, Any],
    dict[str, str],
]:
    """Load processed train/test splits, preprocessor, and metadata with leakage checks."""
    proc_path = Path(processed_dir)
    required_files = (
        "train_features.csv",
        "test_features.csv",
        "y_train.csv",
        "y_test.csv",
        "preprocessor.joblib",
        "preprocessing_metadata.json",
    )
    missing = [name for name in required_files if not (proc_path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing processed dataset artifact(s) in '{proc_path}': "
            f"{', '.join(missing)}. Run src/preprocessing.py first."
        )

    train_df = pd.read_csv(proc_path / "train_features.csv")
    test_df = pd.read_csv(proc_path / "test_features.csv")
    y_train_df = pd.read_csv(proc_path / "y_train.csv")
    y_test_df = pd.read_csv(proc_path / "y_test.csv")
    preprocessor = joblib.load(proc_path / "preprocessor.joblib")
    prep_metadata = json.loads(
        (proc_path / "preprocessing_metadata.json").read_text(encoding="utf-8")
    )

    feature_cols = list(ALL_MODEL_FEATURES)
    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    assert_no_leakage_columns(X_train)
    assert_no_leakage_columns(X_test)

    if TARGET_COLUMN in X_train.columns:
        raise ValueError("Target column leaked into X_train.")

    y_train = y_train_df["target_id"].to_numpy(dtype=int)
    y_test = y_test_df["target_id"].to_numpy(dtype=int)

    dataset_hashes = {
        "train_features_sha256": _sha256_file(proc_path / "train_features.csv"),
        "test_features_sha256": _sha256_file(proc_path / "test_features.csv"),
    }
    return X_train, X_test, y_train, y_test, preprocessor, prep_metadata, dataset_hashes


def train_and_evaluate_models(
    processed_dir: Path | str = APP_CONFIG.paths.processed_data_dir,
    models_dir: Path | str = APP_CONFIG.paths.models_dir,
    reports_dir: Path | str = APP_CONFIG.paths.reports_dir,
    random_state: int = DEFAULT_RANDOM_SEED,
    cv_splits: int = DEFAULT_CV_SPLITS,
) -> TrainingRunResult:
    """Train all candidate models, compare metrics, and persist models and reports."""
    (
        X_train,
        X_test,
        y_train,
        y_test,
        loaded_preprocessor,
        prep_metadata,
        dataset_hashes,
    ) = load_processed_training_data(processed_dir)

    candidates = get_candidate_models(random_state=random_state)
    trained_pipelines: dict[str, Pipeline] = {}
    evaluations: list[ModelEvaluationResult] = []
    cv_results: dict[str, dict[str, float]] = {}
    model_paths: dict[str, Path] = {}

    models_out = Path(models_dir)
    models_out.mkdir(parents=True, exist_ok=True)

    for spec in candidates:
        cv_summary = cross_validate_model(
            model_name=spec.display_name,
            estimator=spec.estimator,
            X_train=X_train,
            y_train=y_train,
            cv_splits=cv_splits,
            random_state=random_state,
            use_balanced_sample_weights=spec.use_sample_weight,
        )
        cv_results[spec.display_name] = cv_summary

        # Fit final pipeline on full training cohort using pre-fitted preprocessor
        # clone when available or fresh build_preprocessor() fit strictly on X_train.
        preprocessor_step = (
            clone(loaded_preprocessor)
            if loaded_preprocessor is not None
            else build_preprocessor()
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor_step),
                ("classifier", clone(spec.estimator)),
            ]
        )
        if spec.use_sample_weight:
            sample_weights = compute_sample_weight("balanced", y_train)
            pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)
        else:
            pipeline.fit(X_train, y_train)

        y_test_pred = pipeline.predict(X_test)
        eval_res = evaluate_predictions(spec.display_name, y_test, y_test_pred)
        evaluations.append(eval_res)
        trained_pipelines[spec.display_name] = pipeline

        artifact_path = models_out / f"{spec.key}.joblib"
        joblib.dump(pipeline, artifact_path)
        model_paths[spec.key] = artifact_path

    comparison_df = build_comparison_table(evaluations, cv_results=cv_results)
    best_eval, selection_rationale = select_best_model(evaluations)

    best_pipeline = trained_pipelines[best_eval.model_name]
    best_model_path = models_out / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path)
    model_paths["best_model"] = best_model_path

    report_paths = save_evaluation_results(
        evaluations=evaluations,
        comparison_df=comparison_df,
        best_model_name=best_eval.model_name,
        selection_rationale=selection_rationale,
        cv_results=cv_results,
        reports_dir=reports_dir,
    )

    metadata: dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": random_state,
        "validation_strategy": (
            f"{cv_splits}-fold StratifiedKFold on training cohorts "
            f"{prep_metadata.get('train_presentations')} + chronological holdout "
            f"evaluation on {prep_metadata.get('test_presentations')}"
        ),
        "dataset_version": {
            "cutoff_day": prep_metadata.get("cutoff_day"),
            "train_rows": prep_metadata.get("train_rows"),
            "test_rows": prep_metadata.get("test_rows"),
            "raw_feature_count": prep_metadata.get("raw_feature_count"),
            "preprocessed_feature_count": prep_metadata.get(
                "preprocessed_feature_count"
            ),
            **dataset_hashes,
        },
        "target_mapping": TARGET_TO_ID,
        "model_features": list(ALL_MODEL_FEATURES),
        "candidates": [
            {
                "key": spec.key,
                "display_name": spec.display_name,
                "imbalance_strategy": spec.imbalance_strategy,
                "params": spec.estimator.get_params(),
                "artifact_path": str(model_paths[spec.key].name),
            }
            for spec in candidates
        ],
        "best_model": {
            "display_name": best_eval.model_name,
            "artifact_path": best_model_path.name,
            "selection_rationale": selection_rationale,
            "test_metrics": best_eval.to_summary_dict(),
        },
    }
    metadata_path = models_out / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    model_paths["model_metadata"] = metadata_path

    return TrainingRunResult(
        pipelines=trained_pipelines,
        evaluations=evaluations,
        cv_results=cv_results,
        comparison_df=comparison_df,
        best_model_name=best_eval.model_name,
        selection_rationale=selection_rationale,
        model_paths=model_paths,
        report_paths=report_paths,
        metadata=metadata,
    )


if __name__ == "__main__":
    result = train_and_evaluate_models()
    print("Best model:", result.best_model_name)
    print(result.selection_rationale)
    print("\nModel Comparison:")
    print(result.comparison_df.to_string(index=False))
