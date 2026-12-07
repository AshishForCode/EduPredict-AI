"""Reports, Analytics Export & Academic PDF Generator page for EduPredict AI."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
import streamlit as st
from fpdf import FPDF
from fpdf.enums import XPos, YPos

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from components.metrics import render_empty_state, render_kpi_row, render_page_header
from config import APP_CONFIG
from database.db import (
    DatabaseError,
    clear_prediction_logs,
    delete_prediction_by_id,
    get_dataset_registry,
    get_model_registry,
    get_prediction_history,
    get_prediction_log_count,
    sync_registries_from_artifacts,
)
from pages.risk_analysis import (
    RISK_COLORS,
    RISK_ORDER,
    _load_real_cohort_predictions,
    summarize_risk_factors,
)
from src.feature_engineering import TARGET_CLASSES
from src.predict import (
    PredictionResult,
    RISK_THRESHOLD_DOCUMENTATION,
    sanitize_dataframe_for_csv_export,
)


def _pdf_safe(text: Any) -> str:
    """Normalize text for core Helvetica PDF fonts (Latin-1 safe)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return "N/A"
    cleaned = (
        str(text)
        .replace("—", "-")
        .replace("–", "-")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("±", "+/-")
        .replace("≤", "<=")
        .replace("≥", ">=")
    )
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


class EduPredictPDF(FPDF):
    """Consistent academic PDF report template for EduPredict AI."""

    def __init__(self, report_title: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.report_title = _pdf_safe(report_title)
        self.set_auto_page_break(auto=True, margin=18)

    def header(self) -> None:
        self.set_fill_color(15, 23, 42)  # Dark navy (#0F172A)
        self.rect(0, 0, 210, 24, style="F")
        self.set_xy(12, 5)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(255, 255, 255)
        self.cell(
            0,
            7,
            _pdf_safe(APP_CONFIG.app_name),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_x(12)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(203, 213, 225)
        self.cell(
            0,
            5,
            f"{self.report_title}  |  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.ln(8)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            8,
            _pdf_safe(
                f"{APP_CONFIG.app_name} | JECRC University B.Tech CSE Major Project | "
                f"Page {self.page_no()}/{{nb}}"
            ),
            align="C",
        )

    def add_section_heading(self, title: str) -> None:
        self.ln(2)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(37, 99, 235)  # Accent Blue (#2563EB)
        self.cell(0, 7, _pdf_safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(203, 213, 225)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(2)
        self.set_text_color(15, 23, 42)

    def add_key_value_table(self, rows: list[tuple[str, str]]) -> None:
        self.set_font("Helvetica", "", 9.5)
        for idx, (key, val) in enumerate(rows):
            fill = idx % 2 == 0
            self.set_fill_color(248, 250, 252) if fill else self.set_fill_color(255, 255, 255)
            self.set_font("Helvetica", "B", 9.5)
            self.cell(62, 7, _pdf_safe(key), border=1, fill=fill)
            self.set_font("Helvetica", "", 9.5)
            self.cell(
                128,
                7,
                _pdf_safe(val),
                border=1,
                fill=fill,
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
        self.ln(2)

    def add_dataframe_table(
        self, df: pd.DataFrame, col_widths: list[float] | None = None
    ) -> None:
        if df.empty:
            self.set_font("Helvetica", "I", 9.5)
            self.cell(0, 6, "No records available.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            return

        n_cols = len(df.columns)
        widths = col_widths or [190.0 / n_cols] * n_cols

        self.set_fill_color(15, 23, 42)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 8.5)
        for col, w in zip(df.columns, widths):
            self.cell(w, 7, _pdf_safe(col)[:28], border=1, fill=True, align="C")
        self.ln()

        self.set_text_color(15, 23, 42)
        self.set_font("Helvetica", "", 8.5)
        for row_idx, (_, row) in enumerate(df.iterrows()):
            fill = row_idx % 2 == 0
            self.set_fill_color(248, 250, 252) if fill else self.set_fill_color(255, 255, 255)
            for col, w in zip(df.columns, widths):
                val = row[col]
                text = f"{val:.4f}" if isinstance(val, float) else _pdf_safe(val)
                self.cell(w, 6.5, text[:34], border=1, fill=fill)
            self.ln()
        self.ln(2)


def _load_model_info_summary() -> dict[str, Any]:
    """Load real trained model metadata safely without fabricating fields."""
    meta_path = APP_CONFIG.paths.models_dir / "model_metadata.json"
    if not meta_path.is_file():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_student_prediction_pdf(
    record: dict[str, Any],
    contributing_features: list[dict[str, Any]] | None = None,
) -> bytes:
    """Generate a formatted academic PDF report for a single real prediction."""
    pdf = EduPredictPDF("Student Prediction & Risk Report")
    pdf.alias_nb_pages()
    pdf.add_page()

    model_meta = _load_model_info_summary()
    best_meta = model_meta.get("best_model", {})
    best_metrics = best_meta.get("test_metrics", {})

    pdf.add_section_heading("1. Prediction Summary")
    pdf.add_key_value_table(
        [
            ("Project Name", APP_CONFIG.app_name),
            ("Full Title", APP_CONFIG.full_title),
            ("Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("Record Timestamp", str(record.get("prediction_timestamp", "Session Prediction"))),
            ("Source Mode", str(record.get("source_mode", "single"))),
            ("Course Module", str(record.get("code_module") or "N/A")),
            ("Predicted Academic Outcome", str(record.get("predicted_outcome", "N/A"))),
            ("Academic Risk Classification", str(record.get("risk_category", "N/A"))),
            (
                "Unfavorable Outcome Prob.",
                f"{float(record.get('unfavorable_probability', 0.0)):.2%}",
            ),
            (
                "Confidence / Uncertainty",
                f"{float(record.get('confidence_score', 0.0)):.2%} "
                f"({record.get('uncertainty_level', 'N/A')})",
            ),
        ]
    )

    pdf.add_section_heading("2. Class Probability Estimates")
    prob_rows = [
        {
            "Outcome": cls_name,
            "Probability": f"{float(record.get(f'prob_{cls_name.lower()}', 0.0)):.4f}",
            "Percentage": f"{float(record.get(f'prob_{cls_name.lower()}', 0.0)) * 100:.2f}%",
        }
        for cls_name in TARGET_CLASSES
    ]
    pdf.add_dataframe_table(pd.DataFrame(prob_rows), col_widths=[70, 60, 60])

    pdf.add_section_heading("3. Important Feature Contributions")
    if contributing_features:
        contrib_rows = []
        for item in contributing_features[:8]:
            contrib_rows.append(
                {
                    "Feature": str(item.get("feature", "")),
                    "Value": str(item.get("input_value", "N/A")),
                    "SHAP / Salience": (
                        f"{float(item['shap_value']):+.4f}"
                        if "shap_value" in item
                        else f"{float(item.get('relative_salience', 0.0)):.4f}"
                    ),
                    "Direction": str(item.get("direction", "Model Salience")),
                }
            )
        pdf.add_dataframe_table(
            pd.DataFrame(contrib_rows), col_widths=[56, 36, 36, 62]
        )
    else:
        pdf.set_font("Helvetica", "I", 9.5)
        pdf.multi_cell(
            0,
            5.5,
            "Detailed local SHAP feature attributions were not stored in SQLite for this "
            "historical record. Re-run the record on Student Prediction or Explainable AI "
            "to inspect full TreeSHAP attributions.",
        )
        pdf.ln(2)

    pdf.add_section_heading("4. Model Information")
    pdf.add_key_value_table(
        [
            (
                "Model Version",
                str(record.get("model_version") or best_meta.get("display_name") or "N/A"),
            ),
            (
                "Selected Classifier",
                str(best_meta.get("display_name", "N/A")),
            ),
            (
                "Prediction Cutoff",
                f"Day {model_meta.get('dataset_version', {}).get('cutoff_day', 'N/A')}",
            ),
            (
                "2014J Macro F1 / Bal. Acc.",
                f"{best_metrics.get('macro_f1', 'N/A')} / "
                f"{best_metrics.get('balanced_accuracy', 'N/A')}"
                if best_metrics
                else "Not available",
            ),
        ]
    )

    pdf.add_section_heading("5. Academic & Methodological Disclaimer")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        5,
        _pdf_safe(
            f"{RISK_THRESHOLD_DOCUMENTATION}\n\n"
            "Estimate Notice: Predictions are statistical Day-90 estimates learned from "
            "historical Open University Learning Analytics Dataset (OULAD) cohorts and are "
            "NOT guaranteed academic outcomes. Feature contributions describe statistical "
            "model associations and must not be interpreted as causal drivers of failure."
        ),
    )

    return bytes(pdf.output())


def build_academic_risk_pdf(
    risk_summary_df: pd.DataFrame,
    source_label: str,
    total_records: int,
    chart_png_bytes: bytes | None = None,
) -> bytes:
    """Generate a PDF summary of academic risk distribution and drivers."""
    pdf = EduPredictPDF("Academic Risk Summary Report")
    pdf.alias_nb_pages()
    pdf.add_page()

    model_meta = _load_model_info_summary()
    best_meta = model_meta.get("best_model", {})

    pdf.add_section_heading("1. Risk Cohort Summary")
    pdf.add_key_value_table(
        [
            ("Project Name", APP_CONFIG.app_name),
            ("Data Source", source_label),
            ("Total Analyzed Records", f"{total_records:,}"),
            ("Selected Model", str(best_meta.get("display_name", "N/A"))),
            ("Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ]
    )

    pdf.add_section_heading("2. Risk Tier Breakdown & Behavioral Drivers")
    if not risk_summary_df.empty:
        trimmed = risk_summary_df.iloc[:, :6].copy()
        pdf.add_dataframe_table(trimmed)
    else:
        pdf.set_font("Helvetica", "I", 9.5)
        pdf.cell(0, 6, "No risk summary rows available.", ln=True)

    if chart_png_bytes:
        pdf.add_section_heading("3. Risk Category Distribution Chart")
        pdf.image(io.BytesIO(chart_png_bytes), w=165)
        pdf.ln(3)

    pdf.add_section_heading("4. Methodology & Disclaimer")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        5,
        _pdf_safe(
            f"{RISK_THRESHOLD_DOCUMENTATION} Predictions do not represent confirmed "
            "final student outcomes and are intended strictly for early advisor support."
        ),
    )
    return bytes(pdf.output())


def build_model_performance_pdf(
    comp_df: pd.DataFrame,
    eval_json: dict[str, Any],
    cm_png_path: Path | None = None,
) -> bytes:
    """Generate an academic PDF summarizing trained model comparison and evaluation."""
    pdf = EduPredictPDF("Model Evaluation & Performance Report")
    pdf.alias_nb_pages()
    pdf.add_page()

    model_meta = _load_model_info_summary()
    ds_ver = model_meta.get("dataset_version", {})

    pdf.add_section_heading("1. Evaluation Overview")
    pdf.add_key_value_table(
        [
            ("Project Name", APP_CONFIG.app_name),
            ("Selected Best Model", str(eval_json.get("best_model", "N/A"))),
            ("Validation Strategy", str(model_meta.get("validation_strategy", "N/A"))),
            (
                "Dataset Split",
                f"Train={ds_ver.get('train_rows', 'N/A')} | Test={ds_ver.get('test_rows', 'N/A')} "
                f"(Cutoff Day {ds_ver.get('cutoff_day', 'N/A')})",
            ),
            ("Selection Rationale", str(eval_json.get("selection_rationale", "N/A"))),
        ]
    )

    pdf.add_section_heading("2. Held-Out 2014J & 5-Fold CV Comparison")
    cols = [
        c
        for c in (
            "model_name",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "weighted_f1",
            "cv_macro_f1_mean",
        )
        if c in comp_df.columns
    ]
    if cols:
        pdf.add_dataframe_table(comp_df[cols], col_widths=[45, 28, 32, 28, 29, 28])

    if cm_png_path and cm_png_path.is_file():
        pdf.add_section_heading("3. Confusion Matrices")
        pdf.image(str(cm_png_path), w=185)
        pdf.ln(3)

    pdf.add_section_heading("4. Evaluation Disclaimer")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        5,
        _pdf_safe(
            "All metrics reported above are computed directly from trained scikit-learn "
            "pipelines on held-out chronological OULAD records (2014J) without target leakage."
        ),
    )
    return bytes(pdf.output())


def render_risk_summary_chart_png(df: pd.DataFrame, title: str) -> bytes:
    """Render a clean Matplotlib risk distribution bar chart to PNG bytes."""
    counts = (
        df["risk_category"]
        .value_counts()
        .reindex(RISK_ORDER, fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    colors = [RISK_COLORS[k] for k in counts.index]
    bars = ax.bar(counts.index, counts.values, color=colors)
    ax.set_title(f"{title} (n={len(df):,})", fontweight="bold")
    ax.set_ylabel("Number of Records")
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(counts.values.max() * 0.02, 0.2),
            f"{int(val):,}",
            ha="center",
            fontsize=9,
        )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _prediction_result_to_record(res: PredictionResult) -> dict[str, Any]:
    """Convert a session PredictionResult into a flat dictionary for PDF generation."""
    return {
        "prediction_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_mode": "session",
        "code_module": "Current Session",
        "predicted_outcome": res.predicted_outcome,
        "risk_category": res.risk_category,
        "unfavorable_probability": res.unfavorable_probability,
        "confidence_score": res.confidence_score,
        "uncertainty_level": res.uncertainty_level,
        "model_version": f"{res.model_name} (cutoff-d{res.cutoff_day or 90})",
        "prob_distinction": res.class_probabilities.get("Distinction", 0.0),
        "prob_pass": res.class_probabilities.get("Pass", 0.0),
        "prob_fail": res.class_probabilities.get("Fail", 0.0),
        "prob_withdrawn": res.class_probabilities.get("Withdrawn", 0.0),
    }


def render() -> None:
    """Render the comprehensive Reports, Exports & PDF Generator page."""
    render_page_header(
        "Reports & Academic Exports",
        "Generate downloadable PDF reports, CSV exports, and analytical charts from "
        "actual SQLite predictions, OULAD cohort risk analysis, and trained model evaluations.",
    )

    try:
        total_logs = get_prediction_log_count()
    except DatabaseError as exc:
        st.error(f"Could not access SQLite database: {exc}")
        return

    comp_path = APP_CONFIG.paths.reports_dir / "model_comparison.csv"
    eval_path = APP_CONFIG.paths.reports_dir / "evaluation_results.json"
    screenshots = sorted(APP_CONFIG.paths.screenshots_dir.glob("*.png"))

    render_kpi_row(
        [
            {
                "label": "SQLite Prediction History",
                "value": f"{total_logs:,}",
                "accent": "blue",
            },
            {
                "label": "Model Evaluation Reports",
                "value": "Ready" if comp_path.is_file() else "Pending",
                "accent": "teal",
            },
            {
                "label": "Exportable Charts (PNG)",
                "value": f"{len(screenshots):,}",
                "delta": "documentation/screenshots/",
                "accent": "slate",
            },
        ]
    )

    tab_student, tab_risk, tab_model, tab_charts = st.tabs(
        [
            "1. Student Prediction Reports",
            "2. Academic Risk Summaries",
            "3. Model Performance & Registries",
            "4. Analytical Charts & Docs",
        ]
    )

    # Tab 1: Student Prediction Reports (SQLite + Session + CSV/PDF export + Delete)
    with tab_student:
        st.subheader("Student Prediction Reports (Real Outputs Only)")

        session_pred: PredictionResult | None = st.session_state.get("last_prediction")
        if session_pred is not None:
            with st.expander("Generate PDF for Latest Session Prediction", expanded=True):
                sess_rec = _prediction_result_to_record(session_pred)
                sess_pdf = build_student_prediction_pdf(
                    sess_rec,
                    contributing_features=session_pred.contributing_features,
                )
                st.write(
                    f"**Outcome:** `{session_pred.predicted_outcome}` | "
                    f"**Risk:** `{session_pred.risk_category}` | "
                    f"**Unfavorable Prob:** `{session_pred.unfavorable_probability:.2%}`"
                )
                st.download_button(
                    "Download Latest Session Prediction PDF",
                    data=sess_pdf,
                    file_name="edupredict_session_prediction_report.pdf",
                    mime="application/pdf",
                )

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            risk_filter = st.selectbox(
                "Filter Risk Category",
                options=["All", "Low Risk", "Medium Risk", "High Risk"],
            )
        with f2:
            outcome_filter = st.selectbox(
                "Filter Predicted Outcome",
                options=["All", *TARGET_CLASSES],
            )
        with f3:
            course_filter = st.selectbox(
                "Filter Course Module",
                options=["All", "AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"],
            )
        with f4:
            limit_rows = st.number_input(
                "Max records", min_value=10, max_value=500, value=100
            )

        try:
            logs_df = get_prediction_history(
                limit=int(limit_rows),
                risk_filter=risk_filter,
                outcome_filter=outcome_filter,
                course_filter=course_filter,
            )
        except DatabaseError as exc:
            st.error(f"Failed to query SQLite prediction history: {exc}")
            logs_df = pd.DataFrame()

        if logs_df.empty:
            render_empty_state(
                "No Persisted Predictions Available",
                "Run predictions on the **Student Prediction** page to store real "
                "anonymized predictions in SQLite and export PDF/CSV reports here.",
            )
        else:
            display_cols = [
                c
                for c in (
                    "id",
                    "prediction_timestamp",
                    "source_mode",
                    "code_module",
                    "predicted_outcome",
                    "risk_category",
                    "unfavorable_probability",
                    "prob_distinction",
                    "prob_pass",
                    "prob_fail",
                    "prob_withdrawn",
                    "confidence_score",
                    "model_version",
                )
                if c in logs_df.columns
            ]
            st.dataframe(logs_df[display_cols], use_container_width=True, hide_index=True)

            selected_id = st.selectbox(
                "Select logged prediction ID for PDF report or deletion",
                options=logs_df["id"].tolist(),
            )
            chosen_row = logs_df[logs_df["id"] == selected_id].iloc[0].to_dict()
            student_pdf_bytes = build_student_prediction_pdf(chosen_row)

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                st.download_button(
                    f"Download PDF (ID {selected_id})",
                    data=student_pdf_bytes,
                    file_name=f"edupredict_prediction_id_{selected_id}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with b2:
                safe_hist_df = sanitize_dataframe_for_csv_export(logs_df)
                st.download_button(
                    "Export History CSV",
                    data=safe_hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="edupredict_prediction_history.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with b3:
                if st.button("Delete Selected ID", use_container_width=True):
                    try:
                        if delete_prediction_by_id(int(selected_id)):
                            st.success(f"Deleted record ID {selected_id}.")
                            st.rerun()
                    except DatabaseError:
                        st.error("Unable to delete the selected prediction record.")
            with b4:
                if st.button("Clear All History", type="secondary", use_container_width=True):
                    try:
                        removed = clear_prediction_logs()
                        st.warning(f"Cleared {removed} prediction record(s).")
                        st.rerun()
                    except DatabaseError:
                        st.error("Unable to clear prediction history.")

    # Tab 2: Academic Risk Summaries
    with tab_risk:
        st.subheader("Academic Risk Summary Reports")
        risk_df, err_msg = _load_real_cohort_predictions()
        if err_msg:
            st.error(err_msg)
        elif risk_df.empty:
            render_empty_state(
                "Cohort Risk Data Unavailable",
                "Processed 2014J cohort predictions could not be loaded.",
            )
        else:
            summary_df = summarize_risk_factors(risk_df)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            chart_png = render_risk_summary_chart_png(
                risk_df, "2014J Cohort Risk Category Distribution"
            )
            st.image(chart_png, caption="Risk Distribution Chart (PNG Exportable)")

            risk_pdf = build_academic_risk_pdf(
                risk_summary_df=summary_df,
                source_label="OULAD Held-Out Cohort (2014J)",
                total_records=len(risk_df),
                chart_png_bytes=chart_png,
            )
            r1, r2, r3 = st.columns(3)
            with r1:
                st.download_button(
                    "Download Risk Summary PDF",
                    data=risk_pdf,
                    file_name="edupredict_academic_risk_summary.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with r2:
                st.download_button(
                    "Download Risk Summary CSV",
                    data=sanitize_dataframe_for_csv_export(summary_df)
                    .to_csv(index=False)
                    .encode("utf-8"),
                    file_name="edupredict_academic_risk_summary.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with r3:
                st.download_button(
                    "Download Risk Chart PNG",
                    data=chart_png,
                    file_name="edupredict_risk_distribution.png",
                    mime="image/png",
                    use_container_width=True,
                )

    # Tab 3: Model Performance Reports & SQLite Registries
    with tab_model:
        st.subheader("Model Performance Reports & SQLite Registries")
        if comp_path.is_file() and eval_path.is_file():
            comp_df = pd.read_csv(comp_path)
            eval_json = json.loads(eval_path.read_text(encoding="utf-8"))
            cm_png = APP_CONFIG.paths.reports_dir / "confusion_matrices.png"
            perf_pdf = build_model_performance_pdf(comp_df, eval_json, cm_png)

            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            m1, m2 = st.columns(2)
            with m1:
                st.download_button(
                    "Download Model Performance PDF",
                    data=perf_pdf,
                    file_name="edupredict_model_performance_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with m2:
                st.download_button(
                    "Download Model Comparison CSV",
                    data=sanitize_dataframe_for_csv_export(comp_df)
                    .to_csv(index=False)
                    .encode("utf-8"),
                    file_name="model_comparison.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        else:
            render_empty_state(
                "No Evaluation Reports Found",
                "Run `python -m src.train` to generate model evaluation reports.",
            )

        st.divider()
        if st.button("Sync SQLite Registries from Artifacts"):
            try:
                sync_registries_from_artifacts()
                st.success("Synchronized model_registry and dataset_registry.")
            except DatabaseError as exc:
                st.error(f"Sync failed: {exc}")

        try:
            st.markdown("##### `model_registry`")
            st.dataframe(get_model_registry(), use_container_width=True, hide_index=True)
            st.markdown("##### `dataset_registry`")
            st.dataframe(get_dataset_registry(), use_container_width=True, hide_index=True)
        except DatabaseError as exc:
            st.error(f"Could not query SQLite registries: {exc}")

    # Tab 4: Export Analytical Charts & Academic Docs
    with tab_charts:
        st.subheader("Export Analytical Charts & Documentation")
        cm_png = APP_CONFIG.paths.reports_dir / "confusion_matrices.png"
        chart_candidates: list[Path] = list(screenshots)
        if cm_png.is_file():
            chart_candidates.append(cm_png)

        if chart_candidates:
            selected_chart_name = st.selectbox(
                "Select analytical chart to preview and download",
                options=[p.name for p in chart_candidates],
            )
            chosen_chart = next(
                p for p in chart_candidates if p.name == selected_chart_name
            )
            st.image(str(chosen_chart), caption=chosen_chart.name, use_container_width=True)
            st.download_button(
                f"Download Chart ({chosen_chart.name})",
                data=chosen_chart.read_bytes(),
                file_name=chosen_chart.name,
                mime="image/png",
            )
        else:
            render_empty_state(
                "No Exported Charts Found",
                "Run EDA or SHAP modules to generate PNG figures.",
            )

        st.divider()
        st.markdown("#### Major Project Report Downloads")
        full_pdf = APP_CONFIG.paths.report_dir / "EduPredict_AI_Major_Project_Report.pdf"
        full_docx = APP_CONFIG.paths.report_dir / "EduPredict_AI_Major_Project_Report.docx"
        rep_c1, rep_c2 = st.columns(2)
        with rep_c1:
            if full_pdf.is_file():
                st.download_button(
                    "Download Full Project Report (PDF)",
                    data=full_pdf.read_bytes(),
                    file_name=full_pdf.name,
                    mime="application/pdf",
                    use_container_width=True,
                )
        with rep_c2:
            if full_docx.is_file():
                st.download_button(
                    "Download Full Project Report (DOCX)",
                    data=full_docx.read_bytes(),
                    file_name=full_docx.name,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )

        st.divider()
        st.markdown("#### Academic Documentation Files")
        for doc_name in ("eda_findings.md", "feature_dictionary.md", "development_log.md"):
            doc_path = APP_CONFIG.paths.documentation_dir / doc_name
            if doc_path.is_file():
                with st.expander(f"View `{doc_name}`", expanded=False):
                    st.markdown(doc_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    render()
