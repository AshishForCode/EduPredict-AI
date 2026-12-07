"""Model evaluation metrics, stratified cross-validation, and reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import APP_CONFIG  # noqa: E402
from src.feature_engineering import TARGET_CLASSES  # noqa: E402
from src.preprocessing import build_preprocessor  # noqa: E402


@dataclass
class ModelEvaluationResult:
    """Structured evaluation metrics for a single trained classifier."""

    model_name: str
    accuracy: float
    balanced_accuracy: float
    precision_macro: float
    precision_weighted: float
    recall_macro: float
    recall_weighted: float
    macro_f1: float
    weighted_f1: float
    confusion_matrix: list[list[int]]
    per_class_report: dict[str, dict[str, float]]
    sample_count: int

    def to_summary_dict(self) -> dict[str, Any]:
        """Return scalar metrics formatted for tabular comparison."""
        return {
            "model_name": self.model_name,
            "accuracy": round(self.accuracy, 4),
            "balanced_accuracy": round(self.balanced_accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "precision_macro": round(self.precision_macro, 4),
            "precision_weighted": round(self.precision_weighted, 4),
            "recall_macro": round(self.recall_macro, 4),
            "recall_weighted": round(self.recall_weighted, 4),
            "test_samples": self.sample_count,
        }


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    class_names: Sequence[str] = TARGET_CLASSES,
) -> ModelEvaluationResult:
    """Compute comprehensive multiclass classification metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    label_ids = list(range(len(class_names)))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_ids)
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=label_ids,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls_name: {
            "precision": round(float(report_dict[cls_name]["precision"]), 4),
            "recall": round(float(report_dict[cls_name]["recall"]), 4),
            "f1_score": round(float(report_dict[cls_name]["f1-score"]), 4),
            "support": int(report_dict[cls_name]["support"]),
        }
        for cls_name in class_names
        if cls_name in report_dict
    }

    return ModelEvaluationResult(
        model_name=model_name,
        accuracy=float(accuracy_score(y_true_arr, y_pred_arr)),
        balanced_accuracy=float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        precision_macro=float(
            precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        precision_weighted=float(
            precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
        recall_macro=float(
            recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        recall_weighted=float(
            recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
        macro_f1=float(
            f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        weighted_f1=float(
            f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
        confusion_matrix=cm.tolist(),
        per_class_report=per_class,
        sample_count=int(len(y_true_arr)),
    )


def cross_validate_model(
    model_name: str,
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: int = 5,
    random_state: int = 42,
    use_balanced_sample_weights: bool = False,
) -> dict[str, float]:
    """Run leak-free Stratified K-Fold cross-validation on raw training features.

    A fresh preprocessing pipeline is fit inside each training fold to guarantee
    validation folds never influence imputation, encoding, or scaling.
    """
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    fold_metrics: list[dict[str, float]] = []

    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx]
        y_tr = y_train[train_idx]
        X_val = X_train.iloc[val_idx]
        y_val = y_train[val_idx]

        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clone(estimator)),
            ]
        )
        if use_balanced_sample_weights:
            weights = compute_sample_weight("balanced", y_tr)
            pipe.fit(X_tr, y_tr, classifier__sample_weight=weights)
        else:
            pipe.fit(X_tr, y_tr)

        y_val_pred = pipe.predict(X_val)
        fold_eval = evaluate_predictions(model_name, y_val, y_val_pred)
        fold_metrics.append(
            {
                "accuracy": fold_eval.accuracy,
                "balanced_accuracy": fold_eval.balanced_accuracy,
                "macro_f1": fold_eval.macro_f1,
                "weighted_f1": fold_eval.weighted_f1,
            }
        )

    df_folds = pd.DataFrame(fold_metrics)
    return {
        "cv_accuracy_mean": round(float(df_folds["accuracy"].mean()), 4),
        "cv_accuracy_std": round(float(df_folds["accuracy"].std()), 4),
        "cv_balanced_accuracy_mean": round(
            float(df_folds["balanced_accuracy"].mean()), 4
        ),
        "cv_balanced_accuracy_std": round(
            float(df_folds["balanced_accuracy"].std()), 4
        ),
        "cv_macro_f1_mean": round(float(df_folds["macro_f1"].mean()), 4),
        "cv_macro_f1_std": round(float(df_folds["macro_f1"].std()), 4),
        "cv_weighted_f1_mean": round(float(df_folds["weighted_f1"].mean()), 4),
    }


def build_comparison_table(
    evaluations: Sequence[ModelEvaluationResult],
    cv_results: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Create a sorted comparison DataFrame combining test and CV metrics."""
    rows: list[dict[str, Any]] = []
    for res in evaluations:
        row = res.to_summary_dict()
        if cv_results and res.model_name in cv_results:
            row.update(cv_results[res.model_name])
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["macro_f1", "balanced_accuracy", "weighted_f1"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
    return df


def select_best_model(
    evaluations: Sequence[ModelEvaluationResult],
) -> tuple[ModelEvaluationResult, str]:
    """Select the best model prioritizing Macro F1 and Balanced Accuracy.

    Returns:
        Tuple of ``(best_result, selection_rationale)``.
    """
    if not evaluations:
        raise ValueError("Cannot select best model from empty evaluation list.")

    ranked = sorted(
        evaluations,
        key=lambda r: (r.macro_f1, r.balanced_accuracy, r.weighted_f1),
        reverse=True,
    )
    winner = ranked[0]
    rationale = (
        f"Selected '{winner.model_name}' based on primary imbalance-aware criteria "
        f"(Macro F1 = {winner.macro_f1:.4f}, Balanced Accuracy = {winner.balanced_accuracy:.4f}, "
        f"Weighted F1 = {winner.weighted_f1:.4f}, Accuracy = {winner.accuracy:.4f}) "
        "evaluated on the held-out 2014J chronological test cohort."
    )
    return winner, rationale


def save_confusion_matrices_figure(
    evaluations: Sequence[ModelEvaluationResult],
    output_path: Path,
    class_names: Sequence[str] = TARGET_CLASSES,
) -> Path:
    """Save side-by-side confusion matrix plots for all evaluated models."""
    n_models = len(evaluations)
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 4.8))
    if n_models == 1:
        axes = [axes]

    for ax, res in zip(axes, evaluations):
        cm = np.asarray(res.confusion_matrix)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(class_names)), labels=class_names, rotation=30, ha="right")
        ax.set_yticks(range(len(class_names)), labels=class_names)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(
            f"{res.model_name}\n"
            f"Macro F1={res.macro_f1:.3f} | Bal Acc={res.balanced_accuracy:.3f}"
        )
        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=9,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Held-Out 2014J Test Cohort Confusion Matrices (n=11,260)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_evaluation_results(
    evaluations: Sequence[ModelEvaluationResult],
    comparison_df: pd.DataFrame,
    best_model_name: str,
    selection_rationale: str,
    cv_results: dict[str, dict[str, float]],
    reports_dir: Path | str = APP_CONFIG.paths.reports_dir,
) -> dict[str, Path]:
    """Persist comparison table, JSON metrics, and confusion matrix figure to reports/."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "model_comparison.csv"
    json_path = out_dir / "evaluation_results.json"
    fig_path = out_dir / "confusion_matrices.png"

    comparison_df.to_csv(csv_path, index=False)
    save_confusion_matrices_figure(evaluations, fig_path)

    payload = {
        "best_model": best_model_name,
        "selection_rationale": selection_rationale,
        "target_classes": list(TARGET_CLASSES),
        "cross_validation": cv_results,
        "test_evaluations": [
            {
                **res.to_summary_dict(),
                "confusion_matrix": res.confusion_matrix,
                "per_class_report": res.per_class_report,
            }
            for res in evaluations
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "comparison_csv": csv_path,
        "evaluation_json": json_path,
        "confusion_matrices_png": fig_path,
    }
