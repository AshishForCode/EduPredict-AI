"""SHAP-based global and local explainability engine for EduPredict AI.

Computes exact TreeSHAP (with graceful fallbacks for linear/non-tree models)
over the preprocessed feature space, maps one-hot encoded contributions back to
the 36 human-readable OULAD features via SHAP additivity, verifies additivity
against actual model probabilities, and generates Matplotlib & Plotly charts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import APP_CONFIG  # noqa: E402
from src.feature_engineering import CATEGORICAL_FEATURES, TARGET_CLASSES  # noqa: E402
from src.predict import (  # noqa: E402
    _extract_classifier,
    load_prediction_artifacts,
    validate_prediction_inputs,
)

EXPLAINABILITY_LIMITATIONS: tuple[str, ...] = (
    "SHAP values explain how features associate with the model's prediction relative "
    "to the training/background baseline; they do NOT prove that a feature causes "
    "academic failure or withdrawal.",
    "Explanations reflect Day-90 early-warning inputs only; post-cutoff events "
    "(late assessments, personal circumstances, or later disengagement) are unseen.",
    "Predictions and explanations are learned from historical Open University (OULAD) "
    "2013–2014 cohorts and may require recalibration for other institutions.",
    "Categorical feature attributions aggregate one-hot encoded SHAP terms, which "
    "captures net additive effect relative to the background distribution.",
)


@dataclass
class LocalSHAPExplanation:
    """Structured local SHAP explanation for a single student prediction."""

    target_class: str
    class_index: int
    base_value: float
    predicted_probability: float
    shap_sum_check: float
    additivity_error: float
    explainer_type: str
    top_contributions: list[dict[str, Any]]
    explanation_text: str
    limitations: list[str]
    encoded_shap_values: np.ndarray
    encoded_feature_values: np.ndarray
    encoded_feature_names: list[str]

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize JSON-safe explanation summary (excluding raw arrays)."""
        return {
            "target_class": self.target_class,
            "class_index": self.class_index,
            "base_value": self.base_value,
            "predicted_probability": self.predicted_probability,
            "shap_sum_check": self.shap_sum_check,
            "additivity_error": self.additivity_error,
            "explainer_type": self.explainer_type,
            "top_contributions": self.top_contributions,
            "explanation_text": self.explanation_text,
            "limitations": self.limitations,
        }


def _map_encoded_to_raw_feature(encoded_name: str) -> str:
    """Map a one-hot encoded column name back to its raw OULAD feature name."""
    for cat_col in CATEGORICAL_FEATURES:
        if encoded_name.startswith(f"{cat_col}_"):
            return cat_col
    return encoded_name


def _create_explainer(
    classifier: Any, background_X: np.ndarray
) -> tuple[Any, str]:
    """Create the best compatible SHAP explainer with graceful fallback."""
    try:
        explainer = shap.TreeExplainer(classifier)
        return explainer, "TreeExplainer"
    except Exception:
        pass

    try:
        explainer = shap.LinearExplainer(classifier, background_X)
        return explainer, "LinearExplainer"
    except Exception:
        pass

    try:
        bg_summary = shap.kmeans(background_X, min(25, len(background_X)))
        explainer = shap.KernelExplainer(classifier.predict_proba, bg_summary)
        return explainer, "KernelExplainer"
    except Exception as exc:
        raise RuntimeError(
            f"Unable to initialize a compatible SHAP explainer for "
            f"{type(classifier).__name__}: {exc}"
        ) from exc


def _normalize_shap_outputs(
    raw_output: Any,
    explainer: Any,
    n_samples: int,
    n_features: int,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize SHAP output across SHAP versions/explainers into (N, F, C) and (N, C)."""
    if hasattr(raw_output, "values") and hasattr(raw_output, "base_values"):
        values = np.asarray(raw_output.values, dtype=float)
        base_values = np.asarray(raw_output.base_values, dtype=float)
    elif isinstance(raw_output, list):
        # Legacy list-of-arrays format: list[C] of (N, F)
        values = np.stack([np.asarray(arr, dtype=float) for arr in raw_output], axis=-1)
        expected = np.asarray(getattr(explainer, "expected_value", np.zeros(n_classes)), dtype=float)
        base_values = np.broadcast_to(expected, (n_samples, n_classes)).copy()
    else:
        values = np.asarray(raw_output, dtype=float)
        expected = np.asarray(getattr(explainer, "expected_value", np.zeros(n_classes)), dtype=float)
        base_values = np.broadcast_to(expected, (n_samples, n_classes)).copy()

    if values.ndim == 2:
        values = values[:, :, np.newaxis]
    if base_values.ndim == 1:
        if len(base_values) == n_classes:
            base_values = np.broadcast_to(base_values, (n_samples, n_classes)).copy()
        else:
            base_values = base_values[:, np.newaxis]

    if values.shape != (n_samples, n_features, n_classes):
        # Handle rare (C, N, F) ordering if encountered
        if values.shape == (n_classes, n_samples, n_features):
            values = np.transpose(values, (1, 2, 0))
    return values, base_values


class EduPredictExplainer:
    """SHAP global and local explainability wrapper aligned with preprocessing."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        preprocessor_path: Path | str | None = None,
        metadata_path: Path | str | None = None,
        background_sample_size: int = 100,
        random_state: int = 42,
    ) -> None:
        self.model_artifact, self.preprocessor, self.metadata = load_prediction_artifacts(
            model_path=model_path,
            preprocessor_path=preprocessor_path,
            metadata_path=metadata_path,
        )
        self.classifier = _extract_classifier(self.model_artifact)
        self.feature_names_out: list[str] = [
            str(n) for n in self.preprocessor.get_feature_names_out()
        ]
        self.raw_feature_names: tuple[str, ...] = tuple(
            self.metadata.get("model_features")
            or [
                col
                for col in dict.fromkeys(
                    _map_encoded_to_raw_feature(n) for n in self.feature_names_out
                )
            ]
        )
        self.background_X = self._load_background_matrix(
            sample_size=background_sample_size, random_state=random_state
        )
        self.explainer, self.explainer_type = _create_explainer(
            self.classifier, self.background_X
        )

    def _load_background_matrix(
        self, sample_size: int, random_state: int
    ) -> np.ndarray:
        """Load a small deterministic background sample from processed training data."""
        train_path = APP_CONFIG.paths.processed_data_dir / "train_features.csv"
        if train_path.is_file():
            df_train = pd.read_csv(train_path)
            if "final_result" in df_train.columns:
                df_train = df_train.drop(columns=["final_result"])
            n = min(sample_size, len(df_train))
            sampled = df_train.sample(n=n, random_state=random_state)
            return np.asarray(self.preprocessor.transform(sampled), dtype=float)
        return np.zeros((1, len(self.feature_names_out)), dtype=float)

    def _compute_shap_arrays(
        self, X_transformed: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute normalized (N, F, C) SHAP values and (N, C) base values."""
        if self.explainer_type == "TreeExplainer":
            raw_out = self.explainer(X_transformed, check_additivity=False)
        else:
            raw_out = self.explainer(X_transformed)
        return _normalize_shap_outputs(
            raw_out,
            self.explainer,
            n_samples=X_transformed.shape[0],
            n_features=X_transformed.shape[1],
            n_classes=len(TARGET_CLASSES),
        )

    def compute_global_importance(
        self,
        sample_df: pd.DataFrame | None = None,
        sample_size: int = 250,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Compute global Mean(|SHAP|) across dataset at both raw and encoded levels."""
        if sample_df is None:
            test_path = APP_CONFIG.paths.processed_data_dir / "test_features.csv"
            if not test_path.is_file():
                raise FileNotFoundError(
                    f"Processed test dataset not found at '{test_path}'."
                )
            df_loaded = pd.read_csv(test_path)
            if "final_result" in df_loaded.columns:
                df_loaded = df_loaded.drop(columns=["final_result"])
            sample_df = df_loaded.sample(
                n=min(sample_size, len(df_loaded)), random_state=random_state
            )
        else:
            sample_df = sample_df.copy()
            if "final_result" in sample_df.columns:
                sample_df = sample_df.drop(columns=["final_result"])

        validated = validate_prediction_inputs(sample_df)
        X_trans = np.asarray(self.preprocessor.transform(validated), dtype=float)
        shap_vals, _ = self._compute_shap_arrays(X_trans)

        # Mean |SHAP| per encoded feature & class -> (F, C)
        mean_abs_per_class = np.mean(np.abs(shap_vals), axis=0)
        mean_abs_overall = np.mean(mean_abs_per_class, axis=1)

        encoded_df = pd.DataFrame(
            {
                "encoded_feature": self.feature_names_out,
                "raw_feature": [
                    _map_encoded_to_raw_feature(f) for f in self.feature_names_out
                ],
                "mean_abs_shap": mean_abs_overall,
                **{
                    f"mean_abs_shap_{cls_name}": mean_abs_per_class[:, idx]
                    for idx, cls_name in enumerate(TARGET_CLASSES)
                },
            }
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        # Aggregate raw feature importance using additive raw-feature SHAP first
        raw_shap = self._aggregate_shap_to_raw_features(shap_vals)
        raw_mean_per_class = {
            cls_name: np.mean(np.abs(raw_shap[cls_name]), axis=0)
            for cls_name in TARGET_CLASSES
        }
        raw_cols = list(raw_shap[TARGET_CLASSES[0]].columns)
        raw_overall = np.mean(
            np.vstack([raw_mean_per_class[c] for c in TARGET_CLASSES]), axis=0
        )
        raw_df = pd.DataFrame(
            {
                "feature": raw_cols,
                "mean_abs_shap": np.round(raw_overall, 5),
                **{
                    f"mean_abs_shap_{c}": np.round(raw_mean_per_class[c], 5)
                    for c in TARGET_CLASSES
                },
            }
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        return {
            "sample_size": int(len(validated)),
            "explainer_type": self.explainer_type,
            "raw_importance_df": raw_df,
            "encoded_importance_df": encoded_df,
            "shap_values": shap_vals,
            "X_transformed": X_trans,
            "feature_names_out": self.feature_names_out,
        }

    def _aggregate_shap_to_raw_features(
        self, shap_vals: np.ndarray
    ) -> dict[str, pd.DataFrame]:
        """Group additive one-hot encoded SHAP values back to raw features per class."""
        raw_groups: dict[str, list[int]] = {}
        for idx, enc_name in enumerate(self.feature_names_out):
            raw_name = _map_encoded_to_raw_feature(enc_name)
            raw_groups.setdefault(raw_name, []).append(idx)

        per_class_frames: dict[str, pd.DataFrame] = {}
        for cls_idx, cls_name in enumerate(TARGET_CLASSES):
            cls_matrix = shap_vals[:, :, cls_idx]
            grouped_data = {
                raw_name: cls_matrix[:, col_indices].sum(axis=1)
                for raw_name, col_indices in raw_groups.items()
            }
            per_class_frames[cls_name] = pd.DataFrame(grouped_data)
        return per_class_frames

    def explain_single(
        self,
        student_features: dict[str, Any] | pd.DataFrame,
        target_class: str | None = None,
        top_k: int = 8,
    ) -> LocalSHAPExplanation:
        """Compute local SHAP feature contributions for a single student record."""
        validated = validate_prediction_inputs(student_features)
        if len(validated) != 1:
            raise ValueError(
                f"explain_single expects exactly 1 row, received {len(validated)}."
            )

        X_trans = np.asarray(self.preprocessor.transform(validated), dtype=float)
        probs = np.asarray(self.classifier.predict_proba(X_trans)[0], dtype=float)

        if target_class is None:
            class_idx = int(np.argmax(probs))
            resolved_class = TARGET_CLASSES[class_idx]
        else:
            if target_class not in TARGET_CLASSES:
                raise ValueError(
                    f"Unknown target_class '{target_class}'. Choose from {TARGET_CLASSES}."
                )
            class_idx = TARGET_CLASSES.index(target_class)
            resolved_class = target_class

        shap_vals, base_vals = self._compute_shap_arrays(X_trans)
        row_shap_enc = shap_vals[0, :, class_idx]
        base_value = float(base_vals[0, class_idx])
        shap_sum_check = float(base_value + np.sum(row_shap_enc))
        pred_prob = float(probs[class_idx])
        additivity_error = abs(pred_prob - shap_sum_check)

        # Aggregate SHAP cleanly to raw OULAD features
        raw_per_class = self._aggregate_shap_to_raw_features(shap_vals)
        raw_row_series = raw_per_class[resolved_class].iloc[0]
        raw_input_row = validated.iloc[0]

        contributions: list[dict[str, Any]] = []
        for feat_name, shap_val in raw_row_series.items():
            raw_val = raw_input_row.get(feat_name)
            if pd.isna(raw_val):
                display_val: Any = "Missing"
            elif hasattr(raw_val, "item"):
                display_val = raw_val.item()
            else:
                display_val = raw_val

            shap_float = float(shap_val)
            direction = (
                f"Increases P({resolved_class})"
                if shap_float >= 0
                else f"Decreases P({resolved_class})"
            )
            contributions.append(
                {
                    "feature": str(feat_name),
                    "input_value": display_val,
                    "shap_value": round(shap_float, 5),
                    "abs_shap": round(abs(shap_float), 5),
                    "direction": direction,
                }
            )

        contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
        top_items = contributions[:top_k]

        top_pos = [c for c in top_items if c["shap_value"] > 0][:3]
        top_neg = [c for c in top_items if c["shap_value"] < 0][:3]
        pos_str = (
            ", ".join(
                f"{c['feature']}={c['input_value']} (+{c['shap_value']:.3f})"
                for c in top_pos
            )
            or "none"
        )
        neg_str = (
            ", ".join(
                f"{c['feature']}={c['input_value']} ({c['shap_value']:.3f})"
                for c in top_neg
            )
            or "none"
        )
        explanation_text = (
            f"For outcome '{resolved_class}', the baseline cohort probability is "
            f"{base_value:.3f}, shifting to {pred_prob:.3f} based on this student's "
            f"Day-90 profile. Top upward drivers: {pos_str}. "
            f"Top downward drivers: {neg_str}. "
            "These attributions explain statistical model behavior, not causal effects."
        )

        return LocalSHAPExplanation(
            target_class=resolved_class,
            class_index=class_idx,
            base_value=round(base_value, 5),
            predicted_probability=round(pred_prob, 5),
            shap_sum_check=round(shap_sum_check, 5),
            additivity_error=round(additivity_error, 6),
            explainer_type=self.explainer_type,
            top_contributions=top_items,
            explanation_text=explanation_text,
            limitations=list(EXPLAINABILITY_LIMITATIONS),
            encoded_shap_values=row_shap_enc,
            encoded_feature_values=X_trans[0],
            encoded_feature_names=self.feature_names_out,
        )


def _save_mpl_figure(fig: plt.Figure, output_path: Path) -> Path:
    """Save Matplotlib figure cleanly and release memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_shap_bar_plot(
    global_info: dict[str, Any],
    output_path: Path,
    top_n: int = 15,
) -> Path:
    """Save clean global Mean |SHAP| horizontal bar plot."""
    raw_df = global_info["raw_importance_df"].head(top_n).sort_values(
        "mean_abs_shap", ascending=True
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.barh(
        raw_df["feature"],
        raw_df["mean_abs_shap"],
        color="#4B92DB",
        edgecolor="#2B5B8C",
    )
    ax.set_xlabel("Mean |SHAP| across dataset")
    ax.set_title(
        f"Global Feature Importance (n={global_info['sample_size']}, "
        f"{global_info['explainer_type']})",
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    return _save_mpl_figure(fig, output_path)


def save_shap_summary_plot(
    global_info: dict[str, Any],
    output_path: Path,
    class_name: str = "Withdrawn",
    max_display: int = 15,
) -> Path:
    """Save SHAP summary beeswarm plot for a target outcome class."""
    cls_idx = TARGET_CLASSES.index(class_name)
    shap_matrix = global_info["shap_values"][:, :, cls_idx]
    X_trans = global_info["X_transformed"]
    names = global_info["feature_names_out"]

    plt.figure(figsize=(10, 6))
    try:
        shap.summary_plot(
            shap_matrix,
            features=X_trans,
            feature_names=names,
            max_display=max_display,
            show=False,
        )
        plt.title(
            f"SHAP Summary Plot — Class '{class_name}' "
            f"(n={global_info['sample_size']})",
            fontweight="bold",
        )
        fig = plt.gcf()
    except Exception:
        plt.close()
        # Graceful fallback if beeswarm fails on incompatible SHAP/matplotlib setup
        fig, ax = plt.subplots(figsize=(9, 5))
        enc_df = global_info["encoded_importance_df"].head(max_display).sort_values(
            f"mean_abs_shap_{class_name}", ascending=True
        )
        ax.barh(enc_df["encoded_feature"], enc_df[f"mean_abs_shap_{class_name}"])
        ax.set_title(f"SHAP Feature Impact — Class '{class_name}' (Fallback)")
    return _save_mpl_figure(fig, output_path)


def save_shap_waterfall_plot(
    local_exp: LocalSHAPExplanation,
    output_path: Path,
    max_display: int = 10,
) -> Path:
    """Save SHAP waterfall plot (native shap.plots.waterfall with clean fallback)."""
    try:
        explanation_obj = shap.Explanation(
            values=local_exp.encoded_shap_values,
            base_values=local_exp.base_value,
            data=local_exp.encoded_feature_values,
            feature_names=local_exp.encoded_feature_names,
        )
        plt.figure(figsize=(9.5, 5.8))
        shap.plots.waterfall(explanation_obj, max_display=max_display, show=False)
        plt.title(
            f"Local SHAP Waterfall — Predicted '{local_exp.target_class}' "
            f"(p={local_exp.predicted_probability:.3f})",
            fontweight="bold",
        )
        fig = plt.gcf()
        return _save_mpl_figure(fig, output_path)
    except Exception:
        plt.close("all")
        return _save_custom_waterfall_fallback(local_exp, output_path, max_display)


def _save_custom_waterfall_fallback(
    local_exp: LocalSHAPExplanation,
    output_path: Path,
    max_display: int = 8,
) -> Path:
    """Render a clean Matplotlib waterfall fallback using aggregated raw SHAP values."""
    items = local_exp.top_contributions[:max_display]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    labels = ["Base value"] + [
        f"{item['feature']}={item['input_value']}" for item in items
    ] + ["Prediction"]
    y_pos = np.arange(len(labels))[::-1]

    running = local_exp.base_value
    ax.barh(y_pos[0], running, color="#8E8E8E", edgecolor="#555555")
    for idx, item in enumerate(items, start=1):
        val = item["shap_value"]
        left = running if val >= 0 else running + val
        color = "#4C9A2A" if val >= 0 else "#C0392B"
        ax.barh(y_pos[idx], abs(val), left=left, color=color, edgecolor="#333333")
        running += val
    ax.barh(y_pos[-1], local_exp.predicted_probability, color="#4F4F4F")

    ax.set_yticks(y_pos, labels=labels)
    ax.set_xlabel(f"Predicted probability P({local_exp.target_class})")
    ax.set_title("Local SHAP Waterfall (Aggregated Features)", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    return _save_mpl_figure(fig, output_path)


def save_global_and_local_panel(
    global_info: dict[str, Any],
    local_exp: LocalSHAPExplanation,
    output_path: Path,
    top_n: int = 8,
) -> Path:
    """Save a side-by-side Global Feature Importance + Local SHAP Waterfall panel."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5.6))

    # Left: Global Mean |SHAP|
    raw_df = global_info["raw_importance_df"].head(top_n).sort_values(
        "mean_abs_shap", ascending=True
    )
    ax_left.barh(
        raw_df["feature"],
        raw_df["mean_abs_shap"],
        color="#4B92DB",
        edgecolor="#2B5B8C",
    )
    ax_left.set_xlabel("Mean |SHAP| across dataset")
    ax_left.set_title(
        f"Global Feature Importance (n={global_info['sample_size']})",
        fontweight="bold",
    )
    ax_left.grid(axis="x", linestyle=":", alpha=0.5)

    # Right: Local Waterfall (raw-feature aggregated)
    items = local_exp.top_contributions[:top_n]
    labels = (
        ["Base value"]
        + [f"{item['feature']}={item['input_value']}" for item in items]
        + ["Prediction"]
    )
    y_pos = np.arange(len(labels))[::-1]
    running = local_exp.base_value
    ax_right.barh(y_pos[0], running, color="#8E8E8E", edgecolor="#555555")
    for idx, item in enumerate(items, start=1):
        val = item["shap_value"]
        left = running if val >= 0 else running + val
        color = "#4C9A2A" if val >= 0 else "#C0392B"
        ax_right.barh(y_pos[idx], abs(val), left=left, color=color, edgecolor="#333333")
        running += val
    ax_right.barh(
        y_pos[-1], local_exp.predicted_probability, color="#4F4F4F", edgecolor="#222222"
    )
    ax_right.set_yticks(y_pos, labels=labels)
    ax_right.set_xlabel(f"Predicted probability P({local_exp.target_class})")
    ax_right.set_title(
        f"Local SHAP Waterfall ('{local_exp.target_class}' = "
        f"{local_exp.predicted_probability:.3f})",
        fontweight="bold",
    )
    ax_right.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    return _save_mpl_figure(fig, output_path)


def plot_plotly_global_shap(
    raw_importance_df: pd.DataFrame, sample_size: int, top_n: int = 12
) -> go.Figure:
    """Create interactive Plotly bar chart for Global Mean |SHAP| importance."""
    df_top = raw_importance_df.head(top_n).sort_values("mean_abs_shap", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df_top["mean_abs_shap"],
            y=df_top["feature"],
            orientation="h",
            marker_color="#4B92DB",
            text=df_top["mean_abs_shap"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Global SHAP Feature Importance (n={sample_size})",
        xaxis_title="Mean |SHAP| across dataset",
        yaxis_title="Feature",
        height=max(360, 32 * len(df_top) + 90),
        margin=dict(l=20, r=60, t=55, b=30),
    )
    return fig


def plot_plotly_local_waterfall(local_exp: LocalSHAPExplanation) -> go.Figure:
    """Create interactive Plotly waterfall chart for a single student explanation."""
    items = local_exp.top_contributions
    other_sum = (
        local_exp.predicted_probability
        - local_exp.base_value
        - sum(item["shap_value"] for item in items)
    )

    x_labels = (
        ["Base value"]
        + [f"{item['feature']}={item['input_value']}" for item in items]
        + ["Other features", f"Prediction ({local_exp.target_class})"]
    )
    measures = (
        ["absolute"]
        + ["relative"] * len(items)
        + ["relative", "total"]
    )
    y_vals = (
        [local_exp.base_value]
        + [item["shap_value"] for item in items]
        + [round(other_sum, 5), local_exp.predicted_probability]
    )

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures,
            y=x_labels,
            x=y_vals,
            increasing={"marker": {"color": "#4C9A2A"}},
            decreasing={"marker": {"color": "#C0392B"}},
            totals={"marker": {"color": "#4F4F4F"}},
        )
    )
    fig.update_layout(
        title=(
            f"Local SHAP Contribution — P({local_exp.target_class}) = "
            f"{local_exp.predicted_probability:.3f}"
        ),
        xaxis_title=f"Predicted Probability P({local_exp.target_class})",
        yaxis=dict(autorange="reversed"),
        height=max(380, 34 * len(x_labels) + 100),
        margin=dict(l=20, r=40, t=55, b=30),
    )
    return fig
