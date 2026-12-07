"""Model Performance & Evaluation Comparison page for EduPredict AI."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.metrics import render_empty_state, render_kpi_row, render_page_header
from config import APP_CONFIG

MODEL_COLORS: dict[str, str] = {
    "Random Forest": "#2563EB",
    "Gradient Boosting": "#0D9488",
    "Logistic Regression": "#64748B",
}


@st.cache_data
def load_evaluation_artifacts() -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load real comparison CSV, evaluation JSON, and model metadata from disk."""
    comp_path = APP_CONFIG.paths.reports_dir / "model_comparison.csv"
    eval_path = APP_CONFIG.paths.reports_dir / "evaluation_results.json"
    meta_path = APP_CONFIG.paths.models_dir / "model_metadata.json"

    comp_df = pd.read_csv(comp_path) if comp_path.is_file() else pd.DataFrame()
    eval_json = (
        json.loads(eval_path.read_text(encoding="utf-8"))
        if eval_path.is_file()
        else {}
    )
    meta_json = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.is_file()
        else {}
    )
    return comp_df, eval_json, meta_json


def build_dynamic_performance_analysis(
    comp_df: pd.DataFrame,
    eval_json: dict[str, Any],
    inspected_model_name: str,
) -> dict[str, Any]:
    """Derive data-driven model comparison and class-difficulty insights without hardcoding."""
    best_name = str(eval_json.get("best_model", ""))
    best_row = comp_df[comp_df["model_name"] == best_name].iloc[0]

    bal_leader_row = comp_df.sort_values("balanced_accuracy", ascending=False).iloc[0]
    bal_leader_name = str(bal_leader_row["model_name"])

    test_evals = {
        item["model_name"]: item for item in eval_json.get("test_evaluations", [])
    }
    inspected = test_evals.get(inspected_model_name, {})
    per_cls = inspected.get("per_class_report", {})

    hardest_class = "-"
    hardest_f1 = 0.0
    easiest_class = "-"
    easiest_f1 = 0.0
    if per_cls:
        sorted_cls = sorted(per_cls.items(), key=lambda kv: kv[1].get("f1_score", 0.0))
        hardest_class, hardest_stats = sorted_cls[0]
        hardest_f1 = float(hardest_stats.get("f1_score", 0.0))
        easiest_class, easiest_stats = sorted_cls[-1]
        easiest_f1 = float(easiest_stats.get("f1_score", 0.0))

    # Find largest off-diagonal confusion pair for inspected model
    top_confusion_note = ""
    cm = np.asarray(inspected.get("confusion_matrix", []))
    classes = eval_json.get("target_classes", ["Distinction", "Pass", "Fail", "Withdrawn"])
    if cm.size > 0 and len(classes) == cm.shape[0]:
        cm_off = cm.copy()
        np.fill_diagonal(cm_off, -1)
        true_idx, pred_idx = np.unravel_index(np.argmax(cm_off), cm_off.shape)
        top_err_count = int(cm_off[true_idx, pred_idx])
        if top_err_count > 0:
            top_confusion_note = (
                f"The single largest misclassification pair is true **{classes[true_idx]}** "
                f"predicted as **{classes[pred_idx]}** ({top_err_count:,} students)."
            )

    best_summary = (
        f"**{best_name}** achieved the strongest overall imbalance-aware performance on the "
        f"held-out cohort (`Macro F1 = {best_row['macro_f1']:.4f}`, "
        f"`Weighted F1 = {best_row['weighted_f1']:.4f}`, `Accuracy = {best_row['accuracy']:.4f}`), "
        f"with `5-Fold CV Macro F1 = {best_row.get('cv_macro_f1_mean', 0):.4f} "
        f"± {best_row.get('cv_macro_f1_std', 0):.4f}`."
    )
    if bal_leader_name != best_name:
        why_chosen = (
            f"Model selection prioritizes **Macro F1** and **Balanced Accuracy** rather than "
            f"raw Accuracy alone because OULAD outcomes are imbalanced. Although **{bal_leader_name}** "
            f"reached slightly higher Balanced Accuracy (`{bal_leader_row['balanced_accuracy']:.4f}` vs "
            f"`{best_row['balanced_accuracy']:.4f}`), **{best_name}** delivered higher Macro F1 "
            f"(`{best_row['macro_f1']:.4f}` vs `{bal_leader_row['macro_f1']:.4f}`), Weighted F1 "
            f"(`{best_row['weighted_f1']:.4f}`), and Macro Precision (`{best_row['precision_macro']:.4f}`), "
            "offering a better precision–recall balance across all four classes."
        )
    else:
        why_chosen = (
            f"**{best_name}** led across both Macro F1 (`{best_row['macro_f1']:.4f}`) and "
            f"Balanced Accuracy (`{best_row['balanced_accuracy']:.4f}`), demonstrating the "
            "strongest overall balance across majority and minority classes."
        )

    difficulty_summary = (
        f"For **{inspected_model_name}**, **{hardest_class}** is the hardest class to predict "
        f"(`F1 = {hardest_f1:.4f}`), whereas **{easiest_class}** is predicted most reliably "
        f"(`F1 = {easiest_f1:.4f}`). {top_confusion_note} Because features stop at Day 90 without "
        "target leakage, separating borderline `Fail` vs `Pass` or late-term `Withdrawn` students "
        "before final exams remains inherently challenging."
    )

    return {
        "best_summary": best_summary,
        "why_chosen": why_chosen,
        "difficulty_summary": difficulty_summary,
        "hardest_class": hardest_class,
        "easiest_class": easiest_class,
    }


def _plot_single_metric_bar(
    comp_df: pd.DataFrame,
    test_col: str,
    cv_col: str | None,
    title: str,
) -> go.Figure:
    """Create a consistent comparison bar chart for one metric (Test vs 5-Fold CV)."""
    ordered = comp_df.sort_values(test_col, ascending=False)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Held-Out 2014J Test",
            x=ordered["model_name"],
            y=ordered[test_col],
            marker_color="#2563EB",
            text=ordered[test_col].map(lambda v: f"{v:.4f}"),
            textposition="outside",
        )
    )
    if cv_col and cv_col in ordered.columns:
        fig.add_trace(
            go.Bar(
                name="5-Fold CV Mean (2013B–2014B)",
                x=ordered["model_name"],
                y=ordered[cv_col],
                marker_color="#0D9488",
                text=ordered[cv_col].map(lambda v: f"{v:.4f}"),
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        title=title,
        yaxis=dict(range=[0, 0.80], title="Score"),
        height=330,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def render() -> None:
    """Render the Model Performance & Evaluation page."""
    render_page_header(
        "Model Performance & Evaluation",
        "Actual comparative evaluation of Logistic Regression, Random Forest, and "
        "Gradient Boosting using 5-fold Stratified CV and chronological 2014J holdout testing.",
    )

    comp_df, eval_json, meta_json = load_evaluation_artifacts()
    if comp_df.empty or not eval_json:
        render_empty_state(
            "Evaluation Results Not Found",
            "Run `python -m src.train` to generate actual evaluation reports in `reports/`.",
        )
        return

    best_name = str(eval_json.get("best_model", comp_df.iloc[0]["model_name"]))
    best_row = comp_df[comp_df["model_name"] == best_name].iloc[0]

    render_kpi_row(
        [
            {"label": "Selected Best Model", "value": best_name, "accent": "blue"},
            {
                "label": "Test Macro F1",
                "value": f"{best_row['macro_f1']:.4f}",
                "delta": f"CV Mean: {best_row.get('cv_macro_f1_mean', 0):.4f}",
                "accent": "teal",
            },
            {
                "label": "Test Balanced Accuracy",
                "value": f"{best_row['balanced_accuracy']:.4f}",
                "delta": f"CV Mean: {best_row.get('cv_balanced_accuracy_mean', 0):.4f}",
                "accent": "blue",
            },
            {
                "label": "Test Accuracy / Weighted F1",
                "value": f"{best_row['accuracy']:.4f} / {best_row['weighted_f1']:.4f}",
                "delta": f"2014J Holdout (n={int(best_row['test_samples']):,})",
                "accent": "slate",
            },
        ]
    )

    st.success(eval_json.get("selection_rationale", ""))

    # 1. Model Comparison Table
    st.subheader("1. Model Comparison Table")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # 2–5. Accuracy, Macro F1, Weighted F1, and Balanced Accuracy Comparisons
    st.subheader("2. Metric-by-Metric Comparison (Test vs 5-Fold CV)")
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.plotly_chart(
            _plot_single_metric_bar(
                comp_df, "accuracy", "cv_accuracy_mean", "Accuracy Comparison"
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            _plot_single_metric_bar(
                comp_df, "weighted_f1", "cv_weighted_f1_mean", "Weighted F1 Comparison"
            ),
            use_container_width=True,
        )
    with m_col2:
        st.plotly_chart(
            _plot_single_metric_bar(
                comp_df, "macro_f1", "cv_macro_f1_mean", "Macro F1 Comparison"
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            _plot_single_metric_bar(
                comp_df,
                "balanced_accuracy",
                "cv_balanced_accuracy_mean",
                "Balanced Accuracy Comparison",
            ),
            use_container_width=True,
        )

    st.divider()
    # 6–8. Interactive Model Selection: Confusion Matrix, Classification Report, Per-Class Precision & Recall
    st.subheader("3. Interactive Model Inspection")
    test_evals = {
        item["model_name"]: item for item in eval_json.get("test_evaluations", [])
    }
    model_names = list(test_evals.keys())
    default_idx = model_names.index(best_name) if best_name in model_names else 0
    selected_model = st.selectbox(
        "Select trained model to inspect Confusion Matrix & Classification Report",
        options=model_names,
        index=default_idx,
    )
    model_detail = test_evals[selected_model]
    classes = eval_json.get(
        "target_classes", ["Distinction", "Pass", "Fail", "Withdrawn"]
    )

    cm_col, pr_col = st.columns([1.05, 1])
    with cm_col:
        normalize_cm = st.checkbox(
            "Normalize Confusion Matrix by True Class (%)", value=False
        )
        cm_raw = np.asarray(model_detail["confusion_matrix"], dtype=float)
        if normalize_cm:
            row_sums = cm_raw.sum(axis=1, keepdims=True)
            cm_display = np.divide(
                cm_raw * 100.0, row_sums, out=np.zeros_like(cm_raw), where=row_sums != 0
            )
            text_tmpl = "%{text:.1f}%"
            cm_title = f"Row-Normalized Confusion Matrix (%) — {selected_model}"
        else:
            cm_display = cm_raw
            text_tmpl = "%{text:,.0f}"
            cm_title = (
                f"Confusion Matrix — {selected_model} "
                f"(n={int(model_detail['test_samples']):,})"
            )

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_display,
                x=classes,
                y=classes,
                colorscale="Blues",
                text=cm_display,
                texttemplate=text_tmpl,
                hovertemplate="True: %{y}<br>Predicted: %{x}<br>Value: %{z:.2f}<extra></extra>",
            )
        )
        fig_cm.update_layout(
            title=cm_title,
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            yaxis=dict(autorange="reversed"),
            height=410,
            margin=dict(l=20, r=20, t=55, b=30),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with pr_col:
        per_cls = model_detail.get("per_class_report", {})
        rep_df = (
            pd.DataFrame.from_dict(per_cls, orient="index")
            .reset_index()
            .rename(columns={"index": "Outcome"})
        )
        if not rep_df.empty:
            rep_melted = rep_df.melt(
                id_vars="Outcome",
                value_vars=["precision", "recall", "f1_score"],
                var_name="Metric",
                value_name="Score",
            )
            fig_pr = px.bar(
                rep_melted,
                x="Outcome",
                y="Score",
                color="Metric",
                barmode="group",
                text="Score",
                title=f"Per-Class Precision, Recall & F1 — {selected_model}",
                color_discrete_sequence=["#2563EB", "#0D9488", "#475569"],
            )
            fig_pr.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_pr.update_layout(
                yaxis=dict(range=[0, 1.05]),
                height=410,
                margin=dict(l=20, r=20, t=55, b=30),
            )
            st.plotly_chart(fig_pr, use_container_width=True)

    st.markdown(f"#### Classification Report — {selected_model}")
    if per_cls:
        st.dataframe(rep_df, use_container_width=True, hide_index=True)

    st.divider()
    # Dynamic explanations grounded in actual numbers
    st.subheader("4. Model Selection & Metric Interpretation")
    analysis = build_dynamic_performance_analysis(comp_df, eval_json, selected_model)
    ex1, ex2 = st.columns(2)
    with ex1:
        st.markdown("##### Which Model Performed Best & Why")
        st.markdown(analysis["best_summary"])
        st.markdown(analysis["why_chosen"])
    with ex2:
        st.markdown("##### Class Prediction Difficulty")
        st.markdown(analysis["difficulty_summary"])

    with st.expander("What the Evaluation Metrics Mean", expanded=False):
        st.markdown(
            """
            - **Accuracy:** Overall fraction of correct predictions across all 4 outcomes. Can be misleading under class imbalance.
            - **Balanced Accuracy:** Unweighted average of recall across each class; treats minority outcomes (`Distinction`, `Fail`) equally with `Pass` and `Withdrawn`.
            - **Precision:** Among students predicted into a class (e.g., `High Risk`/`Withdrawn`), the proportion who truly belong to that class.
            - **Recall:** Among students who truly belong to a class, the proportion the model successfully identifies.
            - **Macro F1-Score:** Unweighted mean of per-class F1 scores—our primary selection criterion because every academic outcome carries equal importance.
            - **Weighted F1-Score:** Support-weighted average of per-class F1 scores reflecting actual cohort class frequencies.
            - **Confusion Matrix:** Cross-tabulation of true outcomes (rows) vs predicted outcomes (columns) revealing exact misclassification patterns.
            """
        )

    st.divider()
    # 9 & 10. Selected Model Info & Training Configuration
    st.subheader("5. Selected Model & Training Configuration")
    if meta_json:
        ds_ver = meta_json.get("dataset_version", {})
        best_meta = meta_json.get("best_model", {})
        info_c1, info_c2 = st.columns(2)
        with info_c1:
            st.markdown("##### Selected Model Information")
            selected_info_df = pd.DataFrame(
                [
                    {"Attribute": "Selected Model", "Value": str(best_meta.get("display_name", best_name))},
                    {"Attribute": "Serialized Artifact", "Value": str(best_meta.get("artifact_path", "best_model.joblib"))},
                    {"Attribute": "Prediction Cutoff", "Value": f"Day {ds_ver.get('cutoff_day', '-')}"},
                    {"Attribute": "Training Rows / Features", "Value": f"{ds_ver.get('train_rows', 0):,} rows / {ds_ver.get('raw_feature_count', '-')} raw ({ds_ver.get('preprocessed_feature_count', '-')} encoded)"},
                    {"Attribute": "Test Rows (2014J)", "Value": f"{ds_ver.get('test_rows', 0):,} rows"},
                    {"Attribute": "Random Seed", "Value": str(meta_json.get("random_seed", "-"))},
                    {"Attribute": "Validation Strategy", "Value": str(meta_json.get("validation_strategy", "-"))},
                    {"Attribute": "Trained At (UTC)", "Value": str(meta_json.get("trained_at_utc", "-"))},
                ]
            )
            st.dataframe(selected_info_df, use_container_width=True, hide_index=True)

        with info_c2:
            st.markdown("##### Candidate Algorithms & Imbalance Configuration")
            cand_rows = []
            for cand in meta_json.get("candidates", []):
                params = cand.get("params", {})
                cand_rows.append(
                    {
                        "Model": cand.get("display_name"),
                        "Imbalance Handling": cand.get("imbalance_strategy"),
                        "Artifact": cand.get("artifact_path"),
                        "Key Hyperparameters": ", ".join(
                            f"{k}={params[k]}"
                            for k in (
                                "C",
                                "max_iter",
                                "n_estimators",
                                "max_depth",
                                "learning_rate",
                                "min_samples_leaf",
                                "subsample",
                            )
                            if k in params and params[k] is not None
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(cand_rows), use_container_width=True, hide_index=True)
    else:
        st.info("`models/model_metadata.json` not found.")


if __name__ == "__main__":
    render()
