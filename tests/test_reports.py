"""Unit and file-integrity tests for pages/reports.py PDF, CSV, and PNG exports."""

import io
import json
import re
import zlib
from pathlib import Path

import pandas as pd
from PIL import Image

from config import APP_CONFIG
from pages.reports import (
    _prediction_result_to_record,
    build_academic_risk_pdf,
    build_model_performance_pdf,
    build_student_prediction_pdf,
    render_risk_summary_chart_png,
)
from pages.risk_analysis import summarize_risk_factors
from src.predict import EduPredictEngine


def _extract_pdf_text_bytes(pdf_bytes: bytes) -> str:
    """Decompress FlateDecode streams inside a generated PDF to inspect text."""
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-64:]
    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.DOTALL):
        raw_stream = match.group(1)
        try:
            chunks.append(zlib.decompress(raw_stream).decode("latin-1", errors="ignore"))
        except zlib.error:
            chunks.append(raw_stream.decode("latin-1", errors="ignore"))
    return "\n".join(chunks)


def test_student_prediction_pdf_with_and_without_shap(tmp_path: Path) -> None:
    """Verify student prediction PDF opens cleanly and contains all required sections."""
    engine = EduPredictEngine()
    test_df = pd.read_csv(APP_CONFIG.paths.processed_data_dir / "test_features.csv")
    row_dict = test_df.iloc[0].drop("final_result").to_dict()
    prediction, _ = engine.predict_with_explanation(row_dict, top_k=6)

    rec = _prediction_result_to_record(prediction)
    pdf_bytes = build_student_prediction_pdf(
        rec, contributing_features=prediction.contributing_features
    )
    pdf_file = tmp_path / "student_report.pdf"
    pdf_file.write_bytes(pdf_bytes)
    assert pdf_file.is_file() and pdf_file.stat().st_size > 1500

    extracted = _extract_pdf_text_bytes(pdf_file.read_bytes())
    for required_text in (
        "EduPredict AI",
        "Prediction Summary",
        "Class Probability Estimates",
        "Important Feature Contributions",
        "Model Information",
        "Disclaimer",
        prediction.predicted_outcome,
        prediction.risk_category,
    ):
        assert required_text in extracted, f"Missing '{required_text}' in PDF"

    # Graceful fallback when contributing_features is missing/None
    pdf_missing_contrib = build_student_prediction_pdf(rec, contributing_features=None)
    extracted_fallback = _extract_pdf_text_bytes(pdf_missing_contrib)
    assert "were not stored in SQLite" in extracted_fallback


def test_academic_risk_and_model_performance_pdf_and_png(tmp_path: Path) -> None:
    """Verify academic risk PDF, risk PNG, and model performance PDF open cleanly."""
    sample_df = pd.DataFrame(
        [
            {
                "predicted_outcome": "Pass",
                "risk_category": "Low Risk",
                "unfavorable_probability": 0.20,
                "vle_total_clicks": 500,
                "vle_active_days": 30,
                "assessment_completion_rate": 1.0,
                "mean_score_by_cutoff": 75.0,
                "num_of_prev_attempts": 0,
            },
            {
                "predicted_outcome": "Withdrawn",
                "risk_category": "High Risk",
                "unfavorable_probability": 0.80,
                "vle_total_clicks": 15,
                "vle_active_days": 2,
                "assessment_completion_rate": 0.0,
                "mean_score_by_cutoff": None,
                "num_of_prev_attempts": 1,
            },
        ]
    )
    chart_png = render_risk_summary_chart_png(sample_df, "Test Risk Chart")
    png_path = tmp_path / "risk_chart.png"
    png_path.write_bytes(chart_png)
    with Image.open(png_path) as img:
        img.verify()

    risk_summary = summarize_risk_factors(sample_df)
    risk_pdf = build_academic_risk_pdf(
        risk_summary_df=risk_summary,
        source_label="OULAD Held-Out Cohort (2014J)",
        total_records=2,
        chart_png_bytes=chart_png,
    )
    risk_pdf_text = _extract_pdf_text_bytes(risk_pdf)
    assert "Academic Risk Summary Report" in risk_pdf_text
    assert "EduPredict AI" in risk_pdf_text

    comp_df = pd.read_csv(APP_CONFIG.paths.reports_dir / "model_comparison.csv")
    eval_json = json.loads(
        (APP_CONFIG.paths.reports_dir / "evaluation_results.json").read_text(
            encoding="utf-8"
        )
    )
    cm_png = APP_CONFIG.paths.reports_dir / "confusion_matrices.png"
    perf_pdf = build_model_performance_pdf(comp_df, eval_json, cm_png)
    perf_pdf_text = _extract_pdf_text_bytes(perf_pdf)
    assert "Model Evaluation" in perf_pdf_text
    assert "Random Forest" in perf_pdf_text
