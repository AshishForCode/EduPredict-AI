"""Inference pipeline, input validation, and risk stratification for EduPredict AI.

Loads the serialized scikit-learn preprocessing pipeline and selected trained
model, validates student feature inputs against the exact Day-90 schema (never
accepting identifiers or target-leakage fields), computes class probabilities,
and assigns transparent heuristic academic risk tiers.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from config import APP_CONFIG
from src.feature_engineering import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_CLASSES,
)

# Heuristic operational thresholds on P(Unfavorable) = P(Fail) + P(Withdrawn).
# These cutoffs are chosen for pragmatic advisor triage (roughly splitting
# low, borderline, and elevated risk tiers) and are NOT claimed to be
# scientifically or clinically validated. Institutions should calibrate them
# to local advising capacity and false-positive/false-negative tolerances.
LOW_RISK_MAX_PROB: float = 0.35
MEDIUM_RISK_MAX_PROB: float = 0.60

RISK_THRESHOLD_DOCUMENTATION: str = (
    "Academic risk is derived from P(Unfavorable) = P(Fail) + P(Withdrawn). "
    f"Low Risk: P(Unfavorable) < {LOW_RISK_MAX_PROB:.2f}; "
    f"Medium Risk: {LOW_RISK_MAX_PROB:.2f} <= P(Unfavorable) < {MEDIUM_RISK_MAX_PROB:.2f}; "
    f"High Risk: P(Unfavorable) >= {MEDIUM_RISK_MAX_PROB:.2f}. "
    "These thresholds are operational decision-support heuristics rather than "
    "scientifically validated cutoffs."
)

NUMERIC_LOWER_BOUNDS: dict[str, float] = {
    "module_presentation_length": 1.0,
    "num_of_prev_attempts": 0.0,
    "studied_credits": 0.0,
    "registered_early_days": 0.0,
    "is_late_registration": 0.0,
    "scheduled_assessments_by_cutoff": 0.0,
    "assessments_submitted_by_cutoff": 0.0,
    "assessment_completion_rate": 0.0,
    "mean_score_by_cutoff": 0.0,
    "min_score_by_cutoff": 0.0,
    "max_score_by_cutoff": 0.0,
    "banked_assessments_count": 0.0,
    "vle_total_clicks": 0.0,
    "vle_active_days": 0.0,
    "vle_avg_clicks_per_active_day": 0.0,
    "vle_unique_sites_visited": 0.0,
    "vle_pre_start_clicks": 0.0,
    "vle_days_since_last_activity": 0.0,
    "has_submitted_assessment": 0.0,
    "has_vle_activity": 0.0,
    "vle_clicks_oucontent": 0.0,
    "vle_clicks_forumng": 0.0,
    "vle_clicks_quiz": 0.0,
    "vle_clicks_homepage": 0.0,
    "vle_clicks_subpage": 0.0,
}

NUMERIC_UPPER_BOUNDS: dict[str, float] = {
    "is_late_registration": 1.0,
    "has_submitted_assessment": 1.0,
    "has_vle_activity": 1.0,
    "mean_score_by_cutoff": 100.0,
    "min_score_by_cutoff": 100.0,
    "max_score_by_cutoff": 100.0,
}


class InputValidationError(ValueError):
    """Raised when prediction inputs violate schema, bounds, or leakage rules."""


class ModelArtifactError(RuntimeError):
    """Raised when serialized model or preprocessor artifacts are corrupt or invalid."""


def sanitize_dataframe_for_csv_export(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralize spreadsheet formula injection characters in exported string cells."""
    if df.empty:
        return df.copy()

    safe_df = df.copy()
    dangerous_prefixes = ("=", "+", "@", "\t", "\r")
    for col in safe_df.columns:
        if pd.api.types.is_object_dtype(safe_df[col]) or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].map(
                lambda val: (
                    f"'{val}"
                    if isinstance(val, str)
                    and (
                        val.startswith(dangerous_prefixes)
                        or (val.startswith("-") and not val.lstrip("-").replace(".", "", 1).isdigit())
                    )
                    else val
                )
            )
    return safe_df


@dataclass
class PredictionResult:
    """Structured prediction, probability, risk, and guidance output."""

    predicted_outcome: str
    class_probabilities: dict[str, float]
    unfavorable_probability: float
    risk_category: str
    risk_threshold_note: str
    confidence_score: float
    normalized_entropy: float
    uncertainty_level: str
    uncertainty_note: str
    contributing_features: list[dict[str, Any]]
    academic_suggestions: list[str]
    model_name: str
    cutoff_day: int | None = None
    shap_explanation: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction result to a plain dictionary."""
        return asdict(self)


def load_prediction_artifacts(
    model_path: Path | str | None = None,
    preprocessor_path: Path | str | None = None,
    metadata_path: Path | str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load the selected trained classifier, saved preprocessor, and metadata."""
    resolved_model_path = Path(
        model_path or (APP_CONFIG.paths.models_dir / "best_model.joblib")
    )
    resolved_prep_path = Path(
        preprocessor_path or (APP_CONFIG.paths.processed_data_dir / "preprocessor.joblib")
    )
    resolved_meta_path = Path(
        metadata_path or (APP_CONFIG.paths.models_dir / "model_metadata.json")
    )

    if not resolved_model_path.is_file():
        raise FileNotFoundError(
            "Trained model artifact is missing. Run model training before inference."
        )
    if not resolved_prep_path.is_file():
        raise FileNotFoundError(
            "Saved preprocessing pipeline is missing. Run preprocessing before inference."
        )

    try:
        model_artifact = joblib.load(resolved_model_path)
    except Exception as exc:
        logger.exception("Failed to load model artifact.")
        raise ModelArtifactError(
            "Trained model artifact is corrupted or unreadable."
        ) from exc

    try:
        preprocessor = joblib.load(resolved_prep_path)
    except Exception as exc:
        logger.exception("Failed to load preprocessing pipeline.")
        raise ModelArtifactError(
            "Saved preprocessing pipeline is corrupted or unreadable."
        ) from exc

    classifier = _extract_classifier(model_artifact)
    if not (hasattr(preprocessor, "transform") and hasattr(preprocessor, "get_feature_names_out")):
        raise ModelArtifactError(
            "Loaded preprocessing artifact does not implement a valid scikit-learn transformer."
        )
    if not (hasattr(classifier, "predict") and hasattr(classifier, "predict_proba")):
        raise ModelArtifactError(
            "Loaded model artifact does not implement predict() and predict_proba()."
        )

    metadata: dict[str, Any] = {}
    if resolved_meta_path.is_file():
        try:
            metadata = json.loads(resolved_meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not parse model metadata JSON: %s", exc)
            metadata = {}

    return model_artifact, preprocessor, metadata


def _extract_classifier(model_artifact: Any) -> Any:
    """Extract the final estimator from a scikit-learn Pipeline if wrapped."""
    if isinstance(model_artifact, Pipeline) and "classifier" in model_artifact.named_steps:
        return model_artifact.named_steps["classifier"]
    return model_artifact


def build_feature_template(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a schema-aligned feature dictionary initialized to NaN/defaults."""
    template: dict[str, Any] = {col: np.nan for col in ALL_MODEL_FEATURES}
    if overrides:
        for key, value in overrides.items():
            template[key] = value
    return template


def validate_prediction_inputs(
    inputs: dict[str, Any] | pd.DataFrame,
    expected_features: tuple[str, ...] = ALL_MODEL_FEATURES,
) -> pd.DataFrame:
    """Validate single or batch inputs against the exact training feature schema.

    Raises:
        InputValidationError: If identifiers/leakage columns are provided, required
            feature columns are missing, or numeric values fail parsing/bounds checks.
    """
    if isinstance(inputs, dict):
        if not inputs:
            raise InputValidationError("Input dictionary cannot be empty.")
        df = pd.DataFrame([inputs])
    elif isinstance(inputs, pd.DataFrame):
        if inputs.empty:
            raise InputValidationError("Input DataFrame contains zero rows.")
        df = inputs.copy()
    else:
        raise InputValidationError(
            "Inputs must be a feature dictionary or a Pandas DataFrame."
        )

    forbidden = set(IDENTIFIER_COLUMNS) | set(LEAKAGE_COLUMNS)
    present_forbidden = sorted(forbidden.intersection(df.columns))
    if present_forbidden:
        raise InputValidationError(
            "Identifier and target-leakage columns cannot be supplied as model features: "
            f"{', '.join(present_forbidden)}."
        )

    missing_cols = [col for col in expected_features if col not in df.columns]
    if missing_cols:
        raise InputValidationError(
            f"Missing required model feature(s): {', '.join(missing_cols)}."
        )

    validated = df[list(expected_features)].copy()

    # Validate & coerce numeric columns cleanly
    for col in NUMERIC_FEATURES:
        series = validated[col]
        coerced = pd.to_numeric(series, errors="coerce")
        invalid_mask = series.notna() & coerced.isna()
        if invalid_mask.any():
            bad_vals = series[invalid_mask].tolist()[:3]
            raise InputValidationError(
                f"Feature '{col}' expects numeric values, received invalid value(s): {bad_vals}."
            )
        if np.isinf(coerced.dropna()).any():
            raise InputValidationError(
                f"Feature '{col}' contains infinite values, which are not allowed."
            )

        lower = NUMERIC_LOWER_BOUNDS.get(col)
        if lower is not None:
            below = coerced.dropna() < lower
            if below.any():
                raise InputValidationError(
                    f"Feature '{col}' must be >= {lower}; received {coerced.dropna()[below].iloc[0]}."
                )

        upper = NUMERIC_UPPER_BOUNDS.get(col)
        if upper is not None:
            above = coerced.dropna() > upper
            if above.any():
                raise InputValidationError(
                    f"Feature '{col}' must be <= {upper}; received {coerced.dropna()[above].iloc[0]}."
                )

        validated[col] = coerced

    # Normalize categorical columns consistently with training
    for col in CATEGORICAL_FEATURES:
        validated[col] = (
            validated[col]
            .map(lambda val: np.nan if pd.isna(val) else str(val).strip())
            .astype(object)
        )
        if col == "imd_band":
            validated[col] = (
                validated[col]
                .map(lambda val: "10-20%" if val == "10-20" else val)
                .astype(object)
            )

    return validated


def classify_academic_risk(class_probabilities: dict[str, float]) -> tuple[str, float]:
    """Assign Low, Medium, or High risk from P(Fail) + P(Withdrawn)."""
    unfavorable_prob = float(
        class_probabilities.get("Fail", 0.0) + class_probabilities.get("Withdrawn", 0.0)
    )
    unfavorable_prob = min(max(unfavorable_prob, 0.0), 1.0)

    if unfavorable_prob < LOW_RISK_MAX_PROB:
        return "Low Risk", round(unfavorable_prob, 4)
    if unfavorable_prob < MEDIUM_RISK_MAX_PROB:
        return "Medium Risk", round(unfavorable_prob, 4)
    return "High Risk", round(unfavorable_prob, 4)


def _compute_uncertainty(probs: np.ndarray) -> tuple[float, float, str, str]:
    """Compute top probability, normalized Shannon entropy, and uncertainty note."""
    clipped = np.clip(probs, 1e-12, 1.0)
    entropy = float(-np.sum(clipped * np.log(clipped)))
    norm_entropy = entropy / math.log(len(probs))
    sorted_probs = np.sort(probs)[::-1]
    top1 = float(sorted_probs[0])
    margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else top1

    if top1 >= 0.65 and margin >= 0.25:
        level = "Low Uncertainty"
    elif top1 >= 0.45 and margin >= 0.12:
        level = "Moderate Uncertainty"
    else:
        level = "High Uncertainty"

    note = (
        f"{level}: top class probability is {top1:.2f} with a {margin:.2f} margin "
        f"over the runner-up class (normalized entropy = {norm_entropy:.2f}). "
        "Predictions represent Day-90 statistical estimates and carry inherent "
        "uncertainty; use alongside academic advisor judgment."
    )
    return round(top1, 4), round(norm_entropy, 4), level, note


def _prepare_feature_mapping(
    classifier: Any, preprocessor: Any
) -> tuple[list[str], np.ndarray | None, bool]:
    """Precompute raw feature mapping and classifier weights for fast batch inference."""
    try:
        transformed_names = [str(n) for n in preprocessor.get_feature_names_out()]
    except Exception:
        return [], None, False

    base_names: list[str] = []
    for feat_name in transformed_names:
        base_feat = feat_name
        for cat_col in CATEGORICAL_FEATURES:
            if feat_name.startswith(f"{cat_col}_"):
                base_feat = cat_col
                break
        base_names.append(base_feat)

    if hasattr(classifier, "feature_importances_"):
        return base_names, np.asarray(classifier.feature_importances_, dtype=float), False
    if hasattr(classifier, "coef_"):
        return base_names, np.asarray(classifier.coef_, dtype=float), True
    return base_names, None, False


def _extract_contributing_features(
    base_names: list[str],
    model_weights: np.ndarray | None,
    is_linear_coef: bool,
    raw_row: dict[str, Any],
    transformed_row: np.ndarray,
    predicted_class_idx: int,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Surface top salient features for a prediction (non-SHAP heuristic ranking)."""
    if model_weights is None or not base_names:
        return []

    if is_linear_coef:
        row_coef = (
            model_weights[predicted_class_idx]
            if model_weights.ndim > 1
            else model_weights
        )
        scores = np.abs(row_coef * transformed_row)
    else:
        scores = model_weights * np.maximum(np.abs(transformed_row), 0.1)

    raw_scores: dict[str, float] = {}
    for base_feat, score in zip(base_names, scores):
        raw_scores[base_feat] = raw_scores.get(base_feat, 0.0) + float(score)

    ranked = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    total_score = sum(val for _, val in ranked) or 1.0
    contributions: list[dict[str, Any]] = []
    for feat_name, val in ranked:
        raw_val = raw_row.get(feat_name)
        if pd.isna(raw_val):
            formatted_val: Any = "Missing"
        elif hasattr(raw_val, "item"):
            formatted_val = raw_val.item()
        else:
            formatted_val = raw_val
        contributions.append(
            {
                "feature": feat_name,
                "input_value": formatted_val,
                "relative_salience": round(val / total_score, 4),
            }
        )
    return contributions


def _generate_academic_suggestions(
    raw_row: dict[str, Any], risk_category: str
) -> list[str]:
    """Generate actionable, non-prescriptive academic support suggestions."""
    suggestions: list[str] = []

    vle_clicks = float(raw_row.get("vle_total_clicks") or 0.0)
    vle_days = float(raw_row.get("vle_active_days") or 0.0)
    days_inactive = raw_row.get("vle_days_since_last_activity")
    submitted = float(raw_row.get("assessments_submitted_by_cutoff") or 0.0)
    scheduled = float(raw_row.get("scheduled_assessments_by_cutoff") or 0.0)
    mean_score = raw_row.get("mean_score_by_cutoff")
    prev_attempts = float(raw_row.get("num_of_prev_attempts") or 0.0)
    is_late_reg = float(raw_row.get("is_late_registration") or 0.0)

    if vle_clicks == 0 or vle_days < 10:
        suggestions.append(
            "Increase weekly Virtual Learning Environment (VLE) participation; "
            "establish a consistent study routine across core course materials and quizzes."
        )
    if pd.notna(days_inactive) and float(days_inactive) >= 21:
        suggestions.append(
            "Recent VLE inactivity detected; schedule an early advisor or tutor "
            "check-in to address potential disengagement."
        )
    if scheduled > 0 and submitted < scheduled:
        suggestions.append(
            f"Assessment completion is {int(submitted)}/{int(scheduled)} by Day 90; "
            "prioritize upcoming TMA/CMA submissions and verify extension policies if needed."
        )
    if pd.notna(mean_score) and float(mean_score) < 55.0:
        suggestions.append(
            f"Early assessment average ({float(mean_score):.1f}) indicates academic "
            "difficulty; recommend targeted formative feedback and subject tutoring."
        )
    if prev_attempts >= 1:
        suggestions.append(
            "Prior module attempt(s) recorded; review past feedback areas and balance "
            "concurrent credit workload with advisor guidance."
        )
    if is_late_reg == 1:
        suggestions.append(
            "Late course registration observed; complete an onboarding catch-up "
            "plan for missed early-week resources."
        )

    if not suggestions:
        if risk_category == "Low Risk":
            suggestions.append(
                "Current engagement and early assessment trajectory are positive; "
                "maintain regular VLE activity and prepare steadily for upcoming assessments."
            )
        else:
            suggestions.append(
                "Review overall study workload and monitor upcoming assessment milestones "
                "with an academic mentor."
            )

    return suggestions


class EduPredictEngine:
    """Reusable inference engine wrapping the saved preprocessor and trained model."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        preprocessor_path: Path | str | None = None,
        metadata_path: Path | str | None = None,
    ) -> None:
        self.model_artifact, self.preprocessor, self.metadata = (
            load_prediction_artifacts(
                model_path=model_path,
                preprocessor_path=preprocessor_path,
                metadata_path=metadata_path,
            )
        )
        self._model_path = model_path
        self._preprocessor_path = preprocessor_path
        self._metadata_path = metadata_path
        self._explainer: Any = None
        self.classifier = _extract_classifier(self.model_artifact)
        self.model_name: str = (
            self.metadata.get("best_model", {}).get("display_name")
            or type(self.classifier).__name__
        )
        self.cutoff_day: int | None = self.metadata.get("dataset_version", {}).get(
            "cutoff_day"
        )
        self.expected_features: tuple[str, ...] = tuple(
            self.metadata.get("model_features") or ALL_MODEL_FEATURES
        )

    def predict_batch(
        self, inputs: dict[str, Any] | pd.DataFrame
    ) -> list[PredictionResult]:
        """Validate inputs, apply saved preprocessor, and return structured predictions."""
        validated_df = validate_prediction_inputs(
            inputs, expected_features=self.expected_features
        )
        X_transformed = np.asarray(self.preprocessor.transform(validated_df))

        pred_ids = np.asarray(self.classifier.predict(X_transformed), dtype=int)
        if hasattr(self.classifier, "predict_proba"):
            proba_matrix = np.asarray(
                self.classifier.predict_proba(X_transformed), dtype=float
            )
        else:
            # Fallback one-hot if an estimator lacks predict_proba
            proba_matrix = np.zeros((len(pred_ids), len(TARGET_CLASSES)), dtype=float)
            for idx, cls_id in enumerate(pred_ids):
                proba_matrix[idx, cls_id] = 1.0

        base_names, model_weights, is_linear_coef = _prepare_feature_mapping(
            self.classifier, self.preprocessor
        )
        raw_records = validated_df.to_dict(orient="records")

        results: list[PredictionResult] = []
        for idx, raw_row in enumerate(raw_records):
            pred_id = int(pred_ids[idx])
            probs = proba_matrix[idx]
            class_probs = {
                cls_name: round(float(probs[cls_idx]), 4)
                for cls_idx, cls_name in enumerate(TARGET_CLASSES)
            }
            risk_cat, unfav_prob = classify_academic_risk(class_probs)
            conf, entropy, unc_level, unc_note = _compute_uncertainty(probs)

            contributions = _extract_contributing_features(
                base_names=base_names,
                model_weights=model_weights,
                is_linear_coef=is_linear_coef,
                raw_row=raw_row,
                transformed_row=X_transformed[idx],
                predicted_class_idx=pred_id,
            )
            suggestions = _generate_academic_suggestions(raw_row, risk_cat)

            results.append(
                PredictionResult(
                    predicted_outcome=TARGET_CLASSES[pred_id],
                    class_probabilities=class_probs,
                    unfavorable_probability=unfav_prob,
                    risk_category=risk_cat,
                    risk_threshold_note=RISK_THRESHOLD_DOCUMENTATION,
                    confidence_score=conf,
                    normalized_entropy=entropy,
                    uncertainty_level=unc_level,
                    uncertainty_note=unc_note,
                    contributing_features=contributions,
                    academic_suggestions=suggestions,
                    model_name=self.model_name,
                    cutoff_day=self.cutoff_day,
                )
            )
        return results

    def predict_one(self, student_features: dict[str, Any]) -> PredictionResult:
        """Predict outcome, risk category, and guidance for a single student record."""
        return self.predict_batch(student_features)[0]

    def predict_with_explanation(
        self,
        student_features: dict[str, Any],
        target_class: str | None = None,
        top_k: int = 8,
    ) -> tuple[PredictionResult, Any]:
        """Run prediction and attach local SHAP feature attributions and limitations."""
        from src.explainability import EduPredictExplainer

        prediction = self.predict_one(student_features)
        if self._explainer is None:
            self._explainer = EduPredictExplainer(
                model_path=self._model_path,
                preprocessor_path=self._preprocessor_path,
                metadata_path=self._metadata_path,
            )

        local_exp = self._explainer.explain_single(
            student_features=student_features,
            target_class=target_class or prediction.predicted_outcome,
            top_k=top_k,
        )
        prediction.contributing_features = local_exp.top_contributions
        prediction.shap_explanation = local_exp.to_summary_dict()
        return prediction, local_exp
