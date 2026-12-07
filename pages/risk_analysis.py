"""Academic Risk Analysis & Segmentation page for EduPredict AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.metrics import render_empty_state, render_kpi_row, render_page_header
from config import APP_CONFIG
from database.db import DatabaseError, get_prediction_history
from src.feature_engineering import TARGET_CLASSES
from src.predict import (
    EduPredictEngine,
    ModelArtifactError,
    RISK_THRESHOLD_DOCUMENTATION,
    sanitize_dataframe_for_csv_export,
)

RISK_ORDER: tuple[str, ...] = ("Low Risk", "Medium Risk", "High Risk")
RISK_COLORS: dict[str, str] = {
    "Low Risk": "#0D9488",
    "Medium Risk": "#F59E0B",
    "High Risk": "#DC2626",
}
OUTCOME_COLORS: dict[str, str] = {
    "Distinction": "#2563EB",
    "Pass": "#0D9488",
    "Fail": "#F59E0B",
    "Withdrawn": "#DC2626",
}


@st.cache_data(show_spinner="Scoring actual 2014J OULAD cohort for risk analysis...")
def _load_real_cohort_predictions() -> tuple[pd.DataFrame, str | None]:
    """Load real 2014J OULAD records and run EduPredictEngine batch predictions."""
    test_path = APP_CONFIG.paths.processed_data_dir / "test_features.csv"
    model_path = APP_CONFIG.paths.models_dir / "best_model.joblib"
    if not test_path.is_file():
        return pd.DataFrame(), "Processed 2014J cohort data is missing. Run preprocessing first."
    if not model_path.is_file():
        return pd.DataFrame(), "Trained model artifact is missing. Run model training first."

    df = pd.read_csv(test_path)
    try:
        engine = EduPredictEngine()
    except (FileNotFoundError, ModelArtifactError) as exc:
        return pd.DataFrame(), str(exc)
    results = engine.predict_batch(df.drop(columns=["final_result"]))

    enriched = df.copy()
    enriched["record_origin"] = "Actual OULAD Record (2014J)"
    enriched["predicted_outcome"] = [r.predicted_outcome for r in results]
    enriched["risk_category"] = [r.risk_category for r in results]
    enriched["unfavorable_probability"] = [r.unfavorable_probability for r in results]
    enriched["prob_distinction"] = [
        r.class_probabilities["Distinction"] for r in results
    ]
    enriched["prob_pass"] = [r.class_probabilities["Pass"] for r in results]
    enriched["prob_fail"] = [r.class_probabilities["Fail"] for r in results]
    enriched["prob_withdrawn"] = [r.class_probabilities["Withdrawn"] for r in results]
    enriched["confidence_score"] = [r.confidence_score for r in results]
    enriched["top_risk_factors"] = [
        ", ".join(
            f"{item['feature']}={item['input_value']}"
            for item in r.contributing_features[:3]
        )
        for r in results
    ]
    return enriched, None


def filter_and_search_risk_records(
    df: pd.DataFrame,
    course_filter: str = "All",
    outcome_filter: str = "All",
    risk_filter: str = "All",
    search_query: str = "",
) -> pd.DataFrame:
    """Filter risk prediction DataFrame by course, predicted outcome, risk tier, and search."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)
    if course_filter != "All" and "code_module" in df.columns:
        mask &= df["code_module"].astype(str) == course_filter
    if outcome_filter != "All" and "predicted_outcome" in df.columns:
        mask &= df["predicted_outcome"].astype(str) == outcome_filter
    if risk_filter != "All" and "risk_category" in df.columns:
        mask &= df["risk_category"].astype(str) == risk_filter

    query = search_query.strip().lower()
    if query:
        search_cols = [
            col
            for col in (
                "code_module",
                "predicted_outcome",
                "risk_category",
                "highest_education",
                "region",
                "age_band",
                "top_risk_factors",
                "record_origin",
            )
            if col in df.columns
        ]
        if search_cols:
            text_match = pd.Series(False, index=df.index)
            for col in search_cols:
                text_match |= (
                    df[col].fillna("").astype(str).str.lower().str.contains(query, regex=False)
                )
            mask &= text_match

    return df.loc[mask].copy()


def summarize_risk_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate behavioral and academic risk factors across Low, Medium, High tiers."""
    if df.empty or "risk_category" not in df.columns:
        return pd.DataFrame()

    agg_spec: dict[str, tuple[str, str]] = {
        "students": ("predicted_outcome", "count"),
        "avg_unfavorable_prob": ("unfavorable_probability", "mean"),
    }
    optional_metrics = {
        "median_vle_clicks": ("vle_total_clicks", "median"),
        "median_active_days": ("vle_active_days", "median"),
        "mean_completion_rate": ("assessment_completion_rate", "mean"),
        "mean_early_score": ("mean_score_by_cutoff", "mean"),
        "mean_prev_attempts": ("num_of_prev_attempts", "mean"),
    }
    for out_col, (src_col, func) in optional_metrics.items():
        if src_col in df.columns:
            agg_spec[out_col] = (src_col, func)

    summary = df.groupby("risk_category", as_index=False).agg(**agg_spec)
    order_map = {name: i for i, name in enumerate(RISK_ORDER)}
    summary["_ord"] = summary["risk_category"].map(lambda v: order_map.get(v, 99))
    summary = summary.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)

    for col in summary.columns:
        if col not in ("risk_category", "students"):
            summary[col] = summary[col].round(3)
    return summary


def build_risk_report_csv(df: pd.DataFrame) -> bytes:
    """Serialize filtered risk predictions and probabilities into downloadable CSV."""
    preferred_cols = [
        "record_origin",
        "code_module",
        "presentation_semester",
        "age_band",
        "highest_education",
        "num_of_prev_attempts",
        "assessments_submitted_by_cutoff",
        "assessment_completion_rate",
        "mean_score_by_cutoff",
        "vle_total_clicks",
        "vle_active_days",
        "predicted_outcome",
        "risk_category",
        "unfavorable_probability",
        "prob_distinction",
        "prob_pass",
        "prob_fail",
        "prob_withdrawn",
        "confidence_score",
        "top_risk_factors",
    ]
    export_cols = [c for c in preferred_cols if c in df.columns]
    safe_df = sanitize_dataframe_for_csv_export(df[export_cols])
    return safe_df.to_csv(index=False).encode("utf-8")


def _load_sqlite_session_logs() -> pd.DataFrame:
    """Load persisted prediction logs from SQLite clearly labeled as user/test runs."""
    try:
        logs = get_prediction_history(limit=500)
    except DatabaseError as exc:
        st.error(f"Could not read SQLite prediction history: {exc}")
        return pd.DataFrame()
    if logs.empty:
        return logs
    logs = logs.copy()
    logs["record_origin"] = logs["source_mode"].map(
        lambda m: f"User/Test Submission ({m})"
    )
    return logs


def render() -> None:
    """Render the Academic Risk Analysis page."""
    render_page_header(
        "Academic Risk Analysis",
        "Analyze model predictions across Low, Medium, and High academic risk tiers, "
        "inspect probability estimates and risk drivers, and export filtered reports.",
    )

    st.warning(
        "**Important Disclaimer:** Predicted academic outcomes and risk tiers shown below "
        "are Day-90 statistical model estimates—**not** confirmed student academic outcomes. "
        "Real historical OULAD records (`2014J`) are strictly separated from user-submitted "
        "interactive predictions."
    )
    st.info(RISK_THRESHOLD_DOCUMENTATION)

    source_choice = st.radio(
        "Select Prediction Dataset Source",
        options=[
            "Real OULAD Held-Out Cohort (2014J Predictions)",
            "User-Submitted Predictions (SQLite Logs)",
        ],
        horizontal=True,
    )

    if source_choice == "Real OULAD Held-Out Cohort (2014J Predictions)":
        df_risk, err_msg = _load_real_cohort_predictions()
        if err_msg:
            st.error(err_msg)
            return
        if df_risk.empty:
            render_empty_state(
                "No Real Cohort Data Available",
                "Processed `test_features.csv` is empty.",
            )
            return
        is_real_cohort = True
    else:
        df_risk = _load_sqlite_session_logs()
        if df_risk.empty:
            render_empty_state(
                "No User-Submitted Predictions Logged",
                "Submit predictions on the **Student Prediction** page to inspect "
                "user-entered or test records here separately from the OULAD cohort.",
            )
            return
        is_real_cohort = False

    # Filters + Search bar
    f1, f2, f3, f4 = st.columns([1, 1, 1, 1.5])
    with f1:
        courses = ["All"] + sorted(df_risk["code_module"].dropna().astype(str).unique().tolist())
        sel_course = st.selectbox("Filter by Course", options=courses)
    with f2:
        outcomes = ["All", *TARGET_CLASSES]
        sel_outcome = st.selectbox("Filter by Predicted Outcome", options=outcomes)
    with f3:
        risks = ["All", *RISK_ORDER]
        sel_risk = st.selectbox("Filter by Risk Category", options=risks)
    with f4:
        search_query = st.text_input(
            "Search predictions",
            placeholder="Search module, outcome, risk, driver...",
        )

    filtered = filter_and_search_risk_records(
        df_risk,
        course_filter=sel_course,
        outcome_filter=sel_outcome,
        risk_filter=sel_risk,
        search_query=search_query,
    )

    if filtered.empty:
        render_empty_state(
            "No Matching Records",
            "Adjust the course, predicted outcome, risk tier, or search query.",
        )
        return

    n_filt = len(filtered)
    n_high = int((filtered["risk_category"] == "High Risk").sum())
    n_med = int((filtered["risk_category"] == "Medium Risk").sum())
    n_low = int((filtered["risk_category"] == "Low Risk").sum())

    render_kpi_row(
        [
            {
                "label": "Analyzed Predictions",
                "value": f"{n_filt:,}",
                "delta": "Actual OULAD 2014J" if is_real_cohort else "SQLite Logged",
                "accent": "blue",
            },
            {
                "label": "High Risk",
                "value": f"{n_high:,}",
                "delta": f"{(n_high / n_filt) * 100:.1f}%",
                "accent": "red",
            },
            {
                "label": "Medium Risk",
                "value": f"{n_med:,}",
                "delta": f"{(n_med / n_filt) * 100:.1f}%",
                "accent": "slate",
            },
            {
                "label": "Low Risk",
                "value": f"{n_low:,}",
                "delta": f"{(n_low / n_filt) * 100:.1f}%",
                "accent": "teal",
            },
        ]
    )

    # Row 1: Risk distribution chart + Predicted outcome distribution & Course-wise comparison
    v1, v2 = st.columns(2)
    with v1:
        risk_counts = (
            filtered["risk_category"]
            .value_counts()
            .reindex(RISK_ORDER, fill_value=0)
            .rename_axis("risk_category")
            .reset_index(name="students")
        )
        fig_risk = px.bar(
            risk_counts,
            x="risk_category",
            y="students",
            color="risk_category",
            color_discrete_map=RISK_COLORS,
            text="students",
            title=f"Risk Category Distribution (n={n_filt:,})",
            labels={"risk_category": "Risk Category", "students": "Records"},
        )
        fig_risk.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_risk.update_layout(height=370, showlegend=False, margin=dict(l=20, r=20, t=55, b=30))
        st.plotly_chart(fig_risk, use_container_width=True)

    with v2:
        out_counts = (
            filtered["predicted_outcome"]
            .value_counts()
            .reindex(TARGET_CLASSES, fill_value=0)
            .rename_axis("predicted_outcome")
            .reset_index(name="students")
        )
        fig_out = px.pie(
            out_counts,
            names="predicted_outcome",
            values="students",
            hole=0.42,
            color="predicted_outcome",
            color_discrete_map=OUTCOME_COLORS,
            title=f"Predicted Academic Outcome Distribution (n={n_filt:,})",
        )
        fig_out.update_traces(textinfo="percent+label")
        fig_out.update_layout(height=370, margin=dict(l=20, r=20, t=55, b=20))
        st.plotly_chart(fig_out, use_container_width=True)

    # Row 2: Course-wise outcome comparison + Prediction probability chart
    v3, v4 = st.columns(2)
    with v3:
        course_out = (
            filtered.groupby(["code_module", "predicted_outcome"], as_index=False)
            .size()
            .rename(columns={"size": "students"})
        )
        fig_course = px.bar(
            course_out,
            x="code_module",
            y="students",
            color="predicted_outcome",
            barmode="group",
            color_discrete_map=OUTCOME_COLORS,
            title=f"Course-Wise Predicted Outcome Comparison (n={n_filt:,})",
            labels={"code_module": "Course Module", "students": "Records"},
        )
        fig_course.update_layout(height=390, margin=dict(l=20, r=20, t=55, b=30))
        st.plotly_chart(fig_course, use_container_width=True)

    with v4:
        fig_prob = px.histogram(
            filtered,
            x="unfavorable_probability",
            color="risk_category",
            nbins=25,
            color_discrete_map=RISK_COLORS,
            title=f"Prediction Probability Distribution — P(Fail)+P(Withdrawn) (n={n_filt:,})",
            labels={"unfavorable_probability": "Unfavorable Outcome Probability"},
        )
        fig_prob.add_vline(x=0.35, line_dash="dash", line_color="#0D9488")
        fig_prob.add_vline(x=0.60, line_dash="dash", line_color="#DC2626")
        fig_prob.update_layout(height=390, margin=dict(l=20, r=20, t=55, b=30))
        st.plotly_chart(fig_prob, use_container_width=True)

    # Academic performance analysis & Factors contributing to risk
    st.subheader("Academic Performance & Contributing Risk Factors")
    factor_summary = summarize_risk_factors(filtered)
    if is_real_cohort and not factor_summary.empty:
        p_col1, p_col2 = st.columns([1.1, 1])
        with p_col1:
            fig_perf = go.Figure()
            for risk_tier in RISK_ORDER:
                vals = filtered.loc[
                    filtered["risk_category"] == risk_tier, "mean_score_by_cutoff"
                ].dropna()
                if not vals.empty:
                    fig_perf.add_trace(
                        go.Box(
                            y=vals,
                            name=f"{risk_tier} (n={len(vals):,})",
                            boxpoints=False,
                            marker_color=RISK_COLORS[risk_tier],
                        )
                    )
            fig_perf.update_layout(
                title="Academic Performance (Day-90 Mean Score) by Risk Tier",
                yaxis_title="Mean Score by Day 90",
                height=360,
                showlegend=False,
                margin=dict(l=20, r=20, t=50, b=30),
            )
            st.plotly_chart(fig_perf, use_container_width=True)
        with p_col2:
            st.markdown("##### Aggregated Risk Drivers by Tier")
            st.dataframe(factor_summary, use_container_width=True, hide_index=True)
    elif not factor_summary.empty:
        st.dataframe(factor_summary, use_container_width=True, hide_index=True)

    # Global SHAP summary if available
    shap_csv = APP_CONFIG.paths.reports_dir / "shap_global_importance.csv"
    if shap_csv.is_file():
        with st.expander("Global Model Risk Drivers (TreeSHAP Mean |SHAP|)", expanded=False):
            shap_df = pd.read_csv(shap_csv).head(10)
            st.dataframe(shap_df, use_container_width=True, hide_index=True)

    st.subheader("Searchable Prediction & Risk Table")
    display_cols = [
        c
        for c in (
            "record_origin",
            "code_module",
            "predicted_outcome",
            "risk_category",
            "unfavorable_probability",
            "prob_distinction",
            "prob_pass",
            "prob_fail",
            "prob_withdrawn",
            "confidence_score",
            "assessments_submitted_by_cutoff",
            "mean_score_by_cutoff",
            "vle_total_clicks",
            "top_risk_factors",
        )
        if c in filtered.columns
    ]
    sorted_filtered = filtered.sort_values("unfavorable_probability", ascending=False)
    st.caption(
        f"Showing top 200 of {len(sorted_filtered):,} matching records sorted by unfavorable probability. "
        "Use the Download button below to export all matching rows."
    )
    st.dataframe(
        sorted_filtered[display_cols].head(200),
        use_container_width=True,
        hide_index=True,
    )

    exp_c1, exp_c2 = st.columns(2)
    with exp_c1:
        st.download_button(
            "Download Filtered Predictions CSV",
            data=build_risk_report_csv(sorted_filtered),
            file_name="edupredict_filtered_risk_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_c2:
        st.download_button(
            "Download Risk Factor Summary CSV",
            data=factor_summary.to_csv(index=False).encode("utf-8"),
            file_name="edupredict_risk_factor_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    render()
