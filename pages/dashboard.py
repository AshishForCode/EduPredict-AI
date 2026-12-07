"""Executive Dashboard page for EduPredict AI."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.metrics import render_empty_state, render_kpi_row, render_page_header
from config import APP_CONFIG
from database.db import DatabaseError, fetch_recent_predictions
from src.feature_engineering import TARGET_CLASSES
from src.predict import EduPredictEngine, ModelArtifactError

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


@st.cache_data(show_spinner="Computing cohort statistics and model predictions...")
def _load_dashboard_snapshot() -> dict[str, Any]:
    """Load real processed cohort data, evaluation metadata, and 2014J predictions."""
    proc_dir = APP_CONFIG.paths.processed_data_dir
    train_path = proc_dir / "train_features.csv"
    test_path = proc_dir / "test_features.csv"
    meta_path = APP_CONFIG.paths.models_dir / "model_metadata.json"
    model_path = APP_CONFIG.paths.models_dir / "best_model.joblib"

    train_count = 0
    test_df = pd.DataFrame()
    if train_path.is_file():
        train_count = sum(1 for _ in train_path.open("r", encoding="utf-8")) - 1
    if test_path.is_file():
        test_df = pd.read_csv(test_path)

    total_records = train_count + len(test_df)
    if total_records == 0:
        raw_si = APP_CONFIG.paths.raw_data_dir / "studentInfo.csv"
        if raw_si.is_file():
            total_records = sum(1 for _ in raw_si.open("r", encoding="utf-8")) - 1

    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    pred_df = pd.DataFrame()
    model_available = model_path.is_file() and (proc_dir / "preprocessor.joblib").is_file()
    if model_available and not test_df.empty:
        try:
            engine = EduPredictEngine()
            features_only = test_df.drop(columns=["final_result"], errors="ignore")
            results = engine.predict_batch(features_only)
            pred_df = pd.DataFrame(
                [
                    {
                        "predicted_outcome": r.predicted_outcome,
                        "risk_category": r.risk_category,
                        "unfavorable_probability": r.unfavorable_probability,
                    }
                    for r in results
                ]
            )
        except (FileNotFoundError, ModelArtifactError):
            model_available = False
            pred_df = pd.DataFrame()

    return {
        "total_records": total_records,
        "train_count": train_count,
        "test_df": test_df,
        "pred_df": pred_df,
        "metadata": metadata,
        "model_available": model_available,
    }


def render() -> None:
    """Render the main EduPredict AI SaaS Dashboard."""
    render_page_header(
        "EduPredict AI Dashboard",
        "Real-time overview of Day-90 OULAD student cohorts, risk stratification, "
        "model readiness, and recent prediction activity.",
    )

    snapshot = _load_dashboard_snapshot()
    total_records: int = snapshot["total_records"]
    test_df: pd.DataFrame = snapshot["test_df"]
    pred_df: pd.DataFrame = snapshot["pred_df"]
    metadata: dict[str, Any] = snapshot["metadata"]

    if total_records == 0:
        render_empty_state(
            "Dataset Not Available",
            "No OULAD dataset records found. Run preprocessing (`src/preprocessing.py`) "
            "or place raw OULAD CSVs inside `data/raw/`.",
        )
        return

    if not snapshot["model_available"]:
        st.warning(
            "Trained model artifacts (`models/best_model.joblib` or "
            "`data/processed/preprocessor.joblib`) were not found. "
            "Run `python -m src.train` to enable live prediction metrics."
        )

    # Compute real KPIs
    if not pred_df.empty:
        top_pred = pred_df["predicted_outcome"].value_counts()
        top_label = str(top_pred.index[0])
        top_pct = (top_pred.iloc[0] / len(pred_df)) * 100.0
        pred_summary_val = f"{top_label} ({top_pct:.1f}%)"
        pred_delta = f"Across n={len(pred_df):,} (2014J cohort)"

        high_risk_cnt = int((pred_df["risk_category"] == "High Risk").sum())
        high_risk_pct = (high_risk_cnt / len(pred_df)) * 100.0
        high_risk_val = f"{high_risk_cnt:,}"
        high_risk_delta = f"{high_risk_pct:.1f}% of 2014J cohort"
    else:
        pred_summary_val = "Unavailable"
        pred_delta = "Train model to compute"
        high_risk_val = "Unavailable"
        high_risk_delta = "Model artifact missing"

    best_info = metadata.get("best_model", {})
    best_metrics = best_info.get("test_metrics", {})
    if best_info:
        eval_val = str(best_info.get("display_name", "Trained"))
        eval_delta = (
            f"Macro F1: {best_metrics.get('macro_f1', 0):.4f} | "
            f"Bal Acc: {best_metrics.get('balanced_accuracy', 0):.4f}"
        )
    else:
        eval_val = "Not Evaluated"
        eval_delta = "Run src/train.py"

    render_kpi_row(
        [
            {
                "label": "Total Student Records Analyzed",
                "value": f"{total_records:,}",
                "delta": f"Train: {snapshot['train_count']:,} | Test: {len(test_df):,}",
                "accent": "blue",
            },
            {
                "label": "Prediction Distribution (Top Class)",
                "value": pred_summary_val,
                "delta": pred_delta,
                "accent": "teal",
            },
            {
                "label": "High-Risk Predictions",
                "value": high_risk_val,
                "delta": high_risk_delta,
                "accent": "red",
            },
            {
                "label": "Model Evaluation Status",
                "value": eval_val,
                "delta": eval_delta,
                "accent": "slate",
            },
        ]
    )

    st.markdown("### Cohort Analytics & Risk Insights")
    row1_col1, row1_col2 = st.columns(2)

    with row1_col1:
        if not test_df.empty and not pred_df.empty:
            actual_counts = (
                test_df["final_result"]
                .value_counts()
                .reindex(TARGET_CLASSES, fill_value=0)
            )
            pred_counts = (
                pred_df["predicted_outcome"]
                .value_counts()
                .reindex(TARGET_CLASSES, fill_value=0)
            )
            comp_fig = go.Figure(
                data=[
                    go.Bar(
                        name="Actual Outcome (2014J)",
                        x=list(TARGET_CLASSES),
                        y=actual_counts.values,
                        marker_color="#2563EB",
                    ),
                    go.Bar(
                        name="Model Predicted (2014J)",
                        x=list(TARGET_CLASSES),
                        y=pred_counts.values,
                        marker_color="#0D9488",
                    ),
                ]
            )
            comp_fig.update_layout(
                barmode="group",
                title=f"Academic Outcome Distribution — Actual vs Predicted (n={len(test_df):,})",
                xaxis_title="Academic Outcome",
                yaxis_title="Students",
                height=370,
                margin=dict(l=20, r=20, t=55, b=30),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(comp_fig, use_container_width=True)
        elif not test_df.empty:
            actual_df = (
                test_df["final_result"]
                .value_counts()
                .rename_axis("final_result")
                .reset_index(name="count")
            )
            fig_act = px.bar(
                actual_df,
                x="final_result",
                y="count",
                color="final_result",
                color_discrete_map=OUTCOME_COLORS,
                title=f"Academic Outcome Distribution (2014J, n={len(test_df):,})",
            )
            fig_act.update_layout(height=370, showlegend=False)
            st.plotly_chart(fig_act, use_container_width=True)
        else:
            render_empty_state(
                "Outcome Distribution Unavailable",
                "Processed 2014J test dataset not found.",
            )

    with row1_col2:
        if not pred_df.empty:
            risk_order = ["Low Risk", "Medium Risk", "High Risk"]
            risk_counts = (
                pred_df["risk_category"]
                .value_counts()
                .reindex(risk_order, fill_value=0)
                .rename_axis("risk_category")
                .reset_index(name="students")
            )
            fig_risk = px.pie(
                risk_counts,
                names="risk_category",
                values="students",
                hole=0.45,
                color="risk_category",
                color_discrete_map=RISK_COLORS,
                title=f"Academic Risk Category Distribution (2014J, n={len(pred_df):,})",
            )
            fig_risk.update_traces(textinfo="percent+label")
            fig_risk.update_layout(height=370, margin=dict(l=20, r=20, t=55, b=20))
            st.plotly_chart(fig_risk, use_container_width=True)
        else:
            render_empty_state(
                "Risk Distribution Unavailable",
                "Train the ML models to view cohort risk stratification.",
            )

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        if not test_df.empty:
            fig_assess = go.Figure()
            for outcome in TARGET_CLASSES:
                vals = test_df.loc[
                    test_df["final_result"] == outcome, "mean_score_by_cutoff"
                ].dropna()
                if not vals.empty:
                    fig_assess.add_trace(
                        go.Box(
                            y=vals,
                            name=f"{outcome} (n={len(vals):,})",
                            boxpoints=False,
                            marker_color=OUTCOME_COLORS.get(outcome),
                        )
                    )
            fig_assess.update_layout(
                title="Day-90 Assessment Score Patterns by Outcome (2014J)",
                yaxis_title="Mean Score by Day 90",
                height=370,
                showlegend=False,
                margin=dict(l=20, r=20, t=55, b=30),
            )
            st.plotly_chart(fig_assess, use_container_width=True)

    with row2_col2:
        if not test_df.empty:
            eng_summary = (
                test_df.groupby("final_result", as_index=False)
                .agg(
                    median_clicks=("vle_total_clicks", "median"),
                    median_active_days=("vle_active_days", "median"),
                )
            )
            order_map = {name: i for i, name in enumerate(TARGET_CLASSES)}
            eng_summary["_ord"] = eng_summary["final_result"].map(
                lambda v: order_map.get(v, 99)
            )
            eng_summary = eng_summary.sort_values("_ord").drop(columns="_ord")

            fig_eng = px.bar(
                eng_summary,
                x="final_result",
                y="median_clicks",
                color="final_result",
                color_discrete_map=OUTCOME_COLORS,
                text="median_clicks",
                title=f"Day-90 Median VLE Clicks by Outcome (2014J, n={len(test_df):,})",
                labels={"median_clicks": "Median VLE Clicks", "final_result": "Outcome"},
            )
            fig_eng.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_eng.update_layout(
                height=370, showlegend=False, margin=dict(l=20, r=20, t=55, b=30)
            )
            st.plotly_chart(fig_eng, use_container_width=True)

    st.divider()
    st.markdown("### Recent Prediction Activity")
    try:
        recent_df = fetch_recent_predictions(limit=10)
    except Exception as exc:
        st.error(f"Could not read SQLite prediction logs: {exc}")
        return

    if recent_df.empty:
        render_empty_state(
            "No Recent Predictions Logged",
            "Submit a single-student assessment in the **Student Prediction** page "
            "to persist real prediction records here.",
        )
    else:
        st.dataframe(recent_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render()
