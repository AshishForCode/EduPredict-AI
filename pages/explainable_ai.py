"""Explainable AI (SHAP) page for EduPredict AI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from components.metrics import render_empty_state, render_kpi_row, render_page_header
from config import APP_CONFIG
from src.explainability import (
    EXPLAINABILITY_LIMITATIONS,
    EduPredictExplainer,
    plot_plotly_global_shap,
    plot_plotly_local_waterfall,
)
from src.feature_engineering import TARGET_CLASSES


@st.cache_resource(show_spinner="Initializing SHAP explainer...")
def _get_explainer() -> EduPredictExplainer:
    """Load and cache the SHAP explainer aligned with the selected trained model."""
    return EduPredictExplainer(background_sample_size=100)


@st.cache_data(show_spinner="Computing global TreeSHAP feature importance...")
def _compute_cached_global_shap() -> dict[str, Any]:
    """Load saved global SHAP table if present, or compute on 200 2014J samples."""
    csv_path = APP_CONFIG.paths.reports_dir / "shap_global_importance.csv"
    explainer = _get_explainer()
    if csv_path.is_file():
        raw_df = pd.read_csv(csv_path)
        return {
            "raw_importance_df": raw_df,
            "sample_size": 200,
            "explainer_type": explainer.explainer_type,
        }
    return explainer.compute_global_importance(sample_size=200, random_state=42)


def render() -> None:
    """Render the Explainable AI (SHAP) page."""
    render_page_header(
        "Explainable AI (SHAP)",
        "Global feature importance and local waterfall explanations showing how Day-90 "
        "student indicators shift predicted outcome probabilities.",
    )

    try:
        explainer = _get_explainer()
    except FileNotFoundError as exc:
        st.error(
            f"SHAP explainability requires trained model and preprocessor artifacts: {exc}"
        )
        return
    except Exception as exc:
        st.error(f"Could not initialize SHAP explainer: {exc}")
        return

    tab_global, tab_local = st.tabs(
        ["Global Feature Importance", "Local Prediction Waterfall"]
    )

    with tab_global:
        try:
            global_info = _compute_cached_global_shap()
        except Exception as exc:
            st.error(f"Failed to compute global SHAP values: {exc}")
            return

        raw_df = global_info["raw_importance_df"]
        top_feature = str(raw_df.iloc[0]["feature"]) if not raw_df.empty else "-"

        render_kpi_row(
            [
                {
                    "label": "Explainer Engine",
                    "value": str(global_info["explainer_type"]),
                    "accent": "blue",
                },
                {
                    "label": "Reference Sample",
                    "value": f"{global_info['sample_size']:,}",
                    "delta": "2014J Held-Out Cohort",
                    "accent": "teal",
                },
                {
                    "label": "Top Global Driver",
                    "value": top_feature,
                    "delta": f"Mean |SHAP| = {raw_df.iloc[0]['mean_abs_shap']:.4f}",
                    "accent": "slate",
                },
            ]
        )

        st.plotly_chart(
            plot_plotly_global_shap(
                raw_df, sample_size=global_info["sample_size"], top_n=15
            ),
            use_container_width=True,
        )

        st.markdown("#### Full Feature Importance Breakdown (36 Model Features)")
        st.dataframe(raw_df, use_container_width=True, hide_index=True)

        summary_withdrawn = (
            APP_CONFIG.paths.screenshots_dir / "shap_summary_withdrawn.png"
        )
        summary_fail = APP_CONFIG.paths.screenshots_dir / "shap_summary_fail.png"
        if summary_withdrawn.is_file() or summary_fail.is_file():
            st.markdown("#### SHAP Beeswarm Summary Plots")
            c1, c2 = st.columns(2)
            with c1:
                if summary_withdrawn.is_file():
                    st.image(
                        str(summary_withdrawn),
                        caption="SHAP Summary — Withdrawn Class",
                        use_container_width=True,
                    )
            with c2:
                if summary_fail.is_file():
                    st.image(
                        str(summary_fail),
                        caption="SHAP Summary — Fail Class",
                        use_container_width=True,
                    )

    with tab_local:
        test_path = APP_CONFIG.paths.processed_data_dir / "test_features.csv"
        last_input = st.session_state.get("last_student_input")

        source_options = []
        if last_input is not None:
            source_options.append("Latest Student Prediction (Session)")
        if test_path.is_file():
            source_options.append("Sample Student from 2014J Cohort")

        if not source_options:
            render_empty_state(
                "No Observation Selected",
                "Run a prediction in **Student Prediction** or ensure `data/processed/test_features.csv` exists.",
            )
            return

        sel_source = st.radio("Observation Source", options=source_options, horizontal=True)
        target_class_choice = st.selectbox(
            "Explain probability for target outcome class",
            options=["Predicted Class (Auto)", *TARGET_CLASSES],
        )
        target_cls = (
            None
            if target_class_choice == "Predicted Class (Auto)"
            else target_class_choice
        )

        if sel_source == "Latest Student Prediction (Session)":
            obs_dict = last_input
        else:
            df_test = pd.read_csv(test_path)
            cohort_filter = st.selectbox(
                "Filter 2014J sample by actual outcome",
                options=list(TARGET_CLASSES),
            )
            sub = df_test[df_test["final_result"] == cohort_filter]
            if sub.empty:
                render_empty_state(
                    "No Matching Cohort Rows",
                    f"No rows found for actual outcome '{cohort_filter}'.",
                )
                return
            row_idx = st.number_input(
                "Row index within filtered outcome",
                min_value=0,
                max_value=max(0, len(sub) - 1),
                value=0,
            )
            obs_dict = sub.iloc[int(row_idx)].drop("final_result").to_dict()

        try:
            with st.spinner("Computing local TreeSHAP waterfall..."):
                local_exp = explainer.explain_single(
                    obs_dict, target_class=target_cls, top_k=10
                )
        except Exception as exc:
            st.error(f"Could not compute local SHAP explanation: {exc}")
            return

        render_kpi_row(
            [
                {
                    "label": "Explained Class",
                    "value": local_exp.target_class,
                    "accent": "blue",
                },
                {
                    "label": "Base Cohort Probability",
                    "value": f"{local_exp.base_value:.4f}",
                    "accent": "slate",
                },
                {
                    "label": "Predicted Probability",
                    "value": f"{local_exp.predicted_probability:.4f}",
                    "delta": f"Additivity err: {local_exp.additivity_error:.6f}",
                    "accent": "teal",
                },
            ]
        )

        st.plotly_chart(plot_plotly_local_waterfall(local_exp), use_container_width=True)
        st.info(local_exp.explanation_text)
        st.dataframe(
            pd.DataFrame(local_exp.top_contributions),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Important Methodological Limitations")
        for lim in EXPLAINABILITY_LIMITATIONS:
            st.markdown(f"- {lim}")


if __name__ == "__main__":
    render()
