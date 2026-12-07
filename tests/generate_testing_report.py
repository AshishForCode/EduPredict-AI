"""Generate a formal Markdown and CSV testing report from actual pytest execution."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# Formal Test Case Catalog mapping executed pytest node names to academic report fields.
TEST_CASE_CATALOG: tuple[dict[str, str], ...] = (
    {
        "tc_id": "TC-01",
        "node_name": "test_discover_actual_oulad_files",
        "area": "Dataset Loading",
        "test_type": "Integration",
        "scenario": "Discover all 7 OULAD CSV files in data/raw/",
        "input": "data/raw/ directory containing raw OULAD CSVs",
        "expected": "All 7 expected OULAD tables discovered without modifying CSVs",
    },
    {
        "tc_id": "TC-02",
        "node_name": "test_load_actual_oulad_tables_and_profiles",
        "area": "Dataset Loading",
        "test_type": "Integration",
        "scenario": "Load OULAD CSVs, parse '?' as NaN, and check table relationships",
        "input": "Raw OULAD CSV tables in data/raw/",
        "expected": "Exact row counts (studentInfo=32,593), '?' parsed as NaN, 100% FK match",
    },
    {
        "tc_id": "TC-03",
        "node_name": "test_missing_directory_and_missing_file_handling",
        "area": "Missing File Handling",
        "test_type": "Error Handling",
        "scenario": "Handle missing data directory and partial OULAD CSV folder",
        "input": "Non-existent directory path & partial folder with only courses.csv",
        "expected": "Descriptive missing-file messages; DatasetNotFoundError in strict mode",
    },
    {
        "tc_id": "TC-04",
        "node_name": "test_invalid_schema_and_empty_csv",
        "area": "Missing File Handling",
        "test_type": "Error Handling",
        "scenario": "Detect missing schema columns and empty 0-byte CSV files",
        "input": "CSV missing required columns & empty vle.csv",
        "expected": "Validation fails with DatasetValidationError / descriptive error",
    },
    {
        "tc_id": "TC-05",
        "node_name": "test_unknown_oulad_table_and_negative_cutoff_errors",
        "area": "Missing File Handling",
        "test_type": "Error Handling",
        "scenario": "Reject unknown OULAD table names and negative cutoff_day",
        "input": "table_name='nonexistent_table'; cutoff_day=-10",
        "expected": "Invalid validation result and ValueError for negative cutoff",
    },
    {
        "tc_id": "TC-06",
        "node_name": "test_cutoff_blocks_future_assessments_vle_and_leakage",
        "area": "Feature Engineering",
        "test_type": "Unit",
        "scenario": "Enforce Day-90 cutoff and block identifiers/date_unregistration",
        "input": "Synthetic OULAD tables with Day 180/195 events & registration Day 120",
        "expected": "Post-Day-90 events excluded; id_student & date_unregistration absent",
    },
    {
        "tc_id": "TC-07",
        "node_name": "test_feature_documentation_matches_model_features",
        "area": "Feature Engineering",
        "test_type": "Unit",
        "scenario": "Verify all 36 engineered features have documented rationale",
        "input": "FEATURE_DOCUMENTATION registry",
        "expected": "Exact 1-to-1 match with ALL_MODEL_FEATURES and non-empty rationales",
    },
    {
        "tc_id": "TC-08",
        "node_name": "test_preprocessor_fits_only_on_train_split",
        "area": "Data Preprocessing",
        "test_type": "Unit",
        "scenario": "Confirm imputer and StandardScaler fit strictly on X_train",
        "input": "X_train [60, 120] and X_test with extreme studied_credits=10000",
        "expected": "Zero NaNs after transform; extreme test value scales > 50 SD",
    },
    {
        "tc_id": "TC-09",
        "node_name": "test_temporal_split_error_on_empty_partition",
        "area": "Data Preprocessing",
        "test_type": "Error Handling",
        "scenario": "Raise ValueError if temporal split yields empty train or test set",
        "input": "test_presentations=('2099J',)",
        "expected": "ValueError raised indicating empty partition",
    },
    {
        "tc_id": "TC-10",
        "node_name": "test_full_oulad_preprocessing_pipeline",
        "area": "Data Preprocessing",
        "test_type": "Integration",
        "scenario": "Run chronological split & preprocessing on full OULAD dataset",
        "input": "Full raw OULAD dataset (2013B-2014B train, 2014J test, Day 90)",
        "expected": "21,333 train rows, 11,260 test rows, 0 NaNs, 8 artifacts saved",
    },
    {
        "tc_id": "TC-11",
        "node_name": "test_model_loading_all_candidates_and_missing_paths",
        "area": "Model Loading",
        "test_type": "Functional",
        "scenario": "Load all trained Joblib pipelines and fail cleanly on missing paths",
        "input": "models/*.joblib & missing model/preprocessor paths",
        "expected": "All 4 model artifacts load; FileNotFoundError on missing paths",
    },
    {
        "tc_id": "TC-12",
        "node_name": "test_saved_oulad_training_artifacts_exist_and_consistent",
        "area": "Model Loading",
        "test_type": "Integration",
        "scenario": "Verify saved model metadata matches comparison report",
        "input": "models/model_metadata.json and reports/model_comparison.csv",
        "expected": "Consistent best model, seed=42, cutoff=90, train=21,333, test=11,260",
    },
    {
        "tc_id": "TC-13",
        "node_name": "test_prediction_engine_multiple_real_and_missing_inputs",
        "area": "Prediction Generation",
        "test_type": "Integration",
        "scenario": "Generate predictions on real 2014J records and sparse missing profile",
        "input": "4 real 2014J profiles (1 per class) + sparse 0-activity profile",
        "expected": "Valid outcomes, probabilities sum to 1.0, JSON-safe, High Risk for 0-activity",
    },
    {
        "tc_id": "TC-14",
        "node_name": "test_payload_end_to_end_prediction_and_csv_export",
        "area": "Prediction Generation",
        "test_type": "Functional",
        "scenario": "Run form payload through EduPredictEngine + SHAP and export CSV",
        "input": "DEFAULT_FORM_VALUES 36-feature payload",
        "expected": "Valid PredictionResult, 6 SHAP drivers, valid 1-row CSV export",
    },
    {
        "tc_id": "TC-15",
        "node_name": "test_input_validation_rejects_ids_leakage_and_invalid_values",
        "area": "Input Validation",
        "test_type": "Input Validation",
        "scenario": "Block student IDs, leakage columns, missing keys, bad strings, out-of-range values",
        "input": "Payloads with id_student, final_result, score=140, clicks=-5, 'invalid_number'",
        "expected": "InputValidationError raised with specific diagnostic message",
    },
    {
        "tc_id": "TC-16",
        "node_name": "test_input_validation_infinite_empty_and_type_errors",
        "area": "Input Validation",
        "test_type": "Input Validation",
        "scenario": "Reject empty dict/DataFrame, wrong container type, and np.inf",
        "input": "{}, empty DataFrame, list input, studied_credits=np.inf",
        "expected": "InputValidationError raised for each invalid input",
    },
    {
        "tc_id": "TC-17",
        "node_name": "test_form_consistency_validation",
        "area": "Input Validation",
        "test_type": "Input Validation",
        "scenario": "Enforce score ordering (min<=mean<=max) and VLE click/day consistency",
        "input": "min=85>mean=70; clicks=0 with active_days=5; clicks=50 with active_days=0",
        "expected": "Descriptive cross-field validation errors returned",
    },
    {
        "tc_id": "TC-18",
        "node_name": "test_risk_classification_thresholds",
        "area": "Risk Classification",
        "test_type": "Unit",
        "scenario": "Verify Low, Medium, and High risk mapping from P(Fail)+P(Withdrawn)",
        "input": "Probabilities summing to unfavorable 0.15, 0.45, and 0.80",
        "expected": "Classified as Low Risk, Medium Risk, and High Risk respectively",
    },
    {
        "tc_id": "TC-19",
        "node_name": "test_risk_classification_exact_boundaries",
        "area": "Risk Classification",
        "test_type": "Unit",
        "scenario": "Verify exact threshold boundaries at 0.35 and 0.60",
        "input": "Unfavorable probabilities 0.3499, 0.35, 0.5999, 0.60",
        "expected": "Low Risk (<0.35), Medium Risk [0.35, 0.60), High Risk (>=0.60)",
    },
    {
        "tc_id": "TC-20",
        "node_name": "test_global_and_local_shap_on_best_model",
        "area": "Explainability",
        "test_type": "Integration",
        "scenario": "Verify global TreeSHAP, local additivity, and PNG/Plotly charts",
        "input": "25 real 2014J records + Fail student profile on Random Forest",
        "expected": "36 aggregated features, additivity_error < 1e-4, 4 valid PNGs & Plotly figs",
    },
    {
        "tc_id": "TC-21",
        "node_name": "test_linear_model_shap_compatibility",
        "area": "Explainability",
        "test_type": "Functional",
        "scenario": "Verify SHAP fallback compatibility with Logistic Regression",
        "input": "models/logistic_regression.joblib + real 2014J sample",
        "expected": "LinearExplainer/KernelExplainer computes 5 finite feature contributions",
    },
    {
        "tc_id": "TC-22",
        "node_name": "test_explainability_error_handling",
        "area": "Explainability",
        "test_type": "Error Handling",
        "scenario": "Reject multi-row local explain calls and unknown target_class",
        "input": "2-row DataFrame & target_class='InvalidOutcome'",
        "expected": "ValueError raised with descriptive error message",
    },
    {
        "tc_id": "TC-23",
        "node_name": "test_sqlite_prediction_history_crud_and_privacy",
        "area": "Database Operations",
        "test_type": "Integration",
        "scenario": "Auto-create DB, strip PII/sensitive fields, SQL-injection-safe filter, delete",
        "input": "Real predictions + id_student/gender + SQL injection string \"' OR '1'='1\"",
        "expected": "All 3 tables created, PII stripped, SQL injection returns 0 rows, deletes work",
    },
    {
        "tc_id": "TC-24",
        "node_name": "test_model_and_dataset_registries_and_error_handling",
        "area": "Database Operations",
        "test_type": "Functional",
        "scenario": "Verify model_registry, dataset_registry sync, and DatabaseError handling",
        "input": "Artifact sync + missing schema path + corrupt SQLite file",
        "expected": "3 models & 2+ datasets registered; FileNotFoundError & DatabaseError raised",
    },
    {
        "tc_id": "TC-25",
        "node_name": "test_summarize_risk_factors_and_csv_export",
        "area": "CSV Export",
        "test_type": "Functional",
        "scenario": "Export filtered risk predictions to CSV and parse back cleanly",
        "input": "Sample risk predictions DataFrame across 3 tiers",
        "expected": "Valid CSV bytes with expected columns and row counts",
    },
    {
        "tc_id": "TC-26",
        "node_name": "test_sqlite_history_csv_export_and_pdf_unicode_sanitization",
        "area": "CSV Export & PDF Generation",
        "test_type": "Integration",
        "scenario": "Round-trip SQLite prediction history to CSV and generate Unicode-safe PDF",
        "input": "Persisted 2014J prediction + Unicode em-dash/plus-minus in model_version",
        "expected": "Valid CSV round-trip and valid PDF with sanitized Latin-1 text",
    },
    {
        "tc_id": "TC-27",
        "node_name": "test_student_prediction_pdf_with_and_without_shap",
        "area": "PDF Generation",
        "test_type": "Functional",
        "scenario": "Generate Student Prediction PDF with SHAP and missing-SHAP fallback",
        "input": "Real 2014J PredictionResult with and without contributing_features",
        "expected": "Valid PDF (%PDF- to %%EOF) containing all required academic headings",
    },
    {
        "tc_id": "TC-28",
        "node_name": "test_academic_risk_and_model_performance_pdf_and_png",
        "area": "PDF Generation",
        "test_type": "Functional",
        "scenario": "Generate Academic Risk PDF, Risk PNG, and Model Performance PDF",
        "input": "Real model_comparison.csv, evaluation_results.json, confusion_matrices.png",
        "expected": "PNG verified via PIL.Image.verify(); both PDFs open with valid text",
    },
    {
        "tc_id": "TC-29",
        "node_name": "test_full_eda_on_actual_oulad_data",
        "area": "EDA & Visual Analytics",
        "test_type": "Integration",
        "scenario": "Run all 10 OULAD EDA analyses and verify 10 PNG exports",
        "input": "Full raw OULAD dataset (7 tables)",
        "expected": "32,593 enrollments, 28,785 unique students, 10 valid PNG charts exported",
    },
    {
        "tc_id": "TC-30",
        "node_name": "test_filter_and_search_risk_records",
        "area": "Risk Analysis UI",
        "test_type": "Unit",
        "scenario": "Filter risk table by course, outcome, tier, and text search",
        "input": "Multi-row risk DataFrame with real and user/test origin tags",
        "expected": "Accurate subset returned for each filter and search query",
    },
    {
        "tc_id": "TC-31",
        "node_name": "test_load_real_evaluation_artifacts_and_analysis",
        "area": "Model Performance UI",
        "test_type": "Functional",
        "scenario": "Load evaluation reports and compute dynamic model selection insights",
        "input": "Saved reports/model_comparison.csv and evaluation_results.json",
        "expected": "Random Forest identified as best; Fail identified as hardest class",
    },
    {
        "tc_id": "TC-32",
        "node_name": "test_navigation_wiring_matches_config",
        "area": "Application Wiring",
        "test_type": "Functional",
        "scenario": "Verify all 8 configured sidebar routes map to callable page renderers",
        "input": "APP_CONFIG.navigation_pages & app.PAGE_RENDERERS",
        "expected": "Exact 1-to-1 route coverage with callable render() functions",
    },
    {
        "tc_id": "TC-33",
        "node_name": "test_profiling_and_orphan_relationship_detection",
        "area": "Dataset Loading",
        "test_type": "Unit",
        "scenario": "Compute duplicate/missing/statistical profiles and detect orphan keys",
        "input": "Synthetic courses and studentInfo tables with 1 duplicate and 1 orphan module",
        "expected": "duplicate_count=1, missing_count=1, status='Orphan Keys Found'",
    },
    {
        "tc_id": "TC-34",
        "node_name": "test_student_payload_matches_exact_trained_features",
        "area": "Input Validation",
        "test_type": "Unit",
        "scenario": "Verify Student Prediction form payload matches exact 36 model features",
        "input": "DEFAULT_FORM_VALUES passed to build_student_payload()",
        "expected": "Exact ALL_MODEL_FEATURES schema; no id_student, final_result, or date_unregistration",
    },
    {
        "tc_id": "TC-35",
        "node_name": "test_evaluation_metrics_and_imbalance_aware_selection",
        "area": "Model Evaluation",
        "test_type": "Unit",
        "scenario": "Verify Macro F1 and Balanced Accuracy govern best-model selection",
        "input": "Synthetic majority-class baseline vs balanced multiclass predictions",
        "expected": "Balanced model selected over majority baseline with rationale citing Macro F1",
    },
    {
        "tc_id": "TC-36",
        "node_name": "test_training_pipeline_end_to_end_synthetic",
        "area": "Model Loading",
        "test_type": "Integration",
        "scenario": "Train all 3 classifiers end-to-end on synthetic isolated dataset",
        "input": "Expanded synthetic OULAD train/test fixtures in tmp_path (seed=42, 2-fold CV)",
        "expected": "All 3 models trained, persisted as .joblib, and produce valid predictions",
    },
    {
        "tc_id": "TC-37",
        "node_name": "test_required_directories_exist",
        "area": "Application Setup",
        "test_type": "Functional",
        "scenario": "Verify all modular project directories exist or are auto-created",
        "input": "APP_CONFIG.ensure_directories()",
        "expected": "All data, models, reports, database, src, pages, components, docs dirs exist",
    },
    {
        "tc_id": "TC-38",
        "node_name": "test_app_config_metadata",
        "area": "Application Setup",
        "test_type": "Unit",
        "scenario": "Verify centralized AppConfig metadata and 8-page navigation tuple",
        "input": "APP_CONFIG instance",
        "expected": "app_name='EduPredict AI', layout='wide', 8 expected navigation pages",
    },
    {
        "tc_id": "TC-39",
        "node_name": "test_page_modules_expose_render",
        "area": "Application Wiring",
        "test_type": "Functional",
        "scenario": "Verify all Streamlit page modules expose a callable render() entrypoint",
        "input": "All 9 page modules in pages/",
        "expected": "Every page module exposes callable render()",
    },
)


def build_report_from_junit_xml(
    junit_xml_path: Path,
    csv_out: Path,
    md_out: Path,
    doc_md_out: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse pytest JUnit XML results and generate CSV & Markdown testing reports."""
    tree = ET.parse(junit_xml_path)
    root = tree.getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    assert suite is not None

    executed_cases: dict[str, dict[str, Any]] = {}
    for tc in suite.findall("testcase"):
        name = tc.attrib.get("name", "")
        time_s = float(tc.attrib.get("time", "0.0"))
        failure = tc.find("failure")
        error = tc.find("error")
        skipped = tc.find("skipped")
        if failure is not None:
            status = "FAIL"
            actual = f"Failed: {failure.attrib.get('message', 'Assertion failed')}"
        elif error is not None:
            status = "FAIL"
            actual = f"Error: {error.attrib.get('message', 'Execution error')}"
        elif skipped is not None:
            status = "SKIPPED"
            actual = f"Skipped: {skipped.attrib.get('message', '')}"
        else:
            status = "PASS"
            actual = f"Passed in {time_s:.2f}s (all assertions satisfied)"

        executed_cases[name] = {
            "status": status,
            "actual_output": actual,
            "duration_s": round(time_s, 3),
            "classname": tc.attrib.get("classname", ""),
        }

    rows: list[dict[str, Any]] = []
    for spec in TEST_CASE_CATALOG:
        exec_info = executed_cases.get(spec["node_name"])
        if exec_info is None:
            status = "NOT EXECUTED"
            actual = "Test case not found in JUnit XML run"
            duration = 0.0
        else:
            status = exec_info["status"]
            actual = exec_info["actual_output"]
            duration = exec_info["duration_s"]

        rows.append(
            {
                "Test Case ID": spec["tc_id"],
                "Category": spec["area"],
                "Testing Type": spec["test_type"],
                "Test Scenario": spec["scenario"],
                "Input": spec["input"],
                "Expected Output": spec["expected"],
                "Actual Output": actual,
                "Status": status,
                "Duration (s)": duration,
            }
        )

    df_report = pd.DataFrame(rows)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df_report.to_csv(csv_out, index=False)

    total_suite = int(suite.attrib.get("tests", len(executed_cases)))
    total_fail = int(suite.attrib.get("failures", 0)) + int(suite.attrib.get("errors", 0))
    total_skip = int(suite.attrib.get("skipped", 0))
    total_pass = total_suite - total_fail - total_skip
    total_time = float(suite.attrib.get("time", 0.0))

    header = "| " + " | ".join(df_report.columns) + " |\n"
    sep = "| " + " | ".join(["---"] * len(df_report.columns)) + " |\n"
    body = "\n".join(
        "| " + " | ".join(str(v).replace("|", "/") for v in row) + " |"
        for row in df_report.itertuples(index=False)
    )

    md_content = (
        "# EduPredict AI — Comprehensive Testing Report\n\n"
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
        f"- **Test Runner:** `pytest` (JUnit XML verified)\n"
        f"- **Total Executed Tests in Suite:** `{total_suite}` "
        f"(`{total_pass}` Passed, `{total_fail}` Failed, `{total_skip}` Skipped)\n"
        f"- **Total Execution Time:** `{total_time:.2f}s`\n"
        f"- **Formal Cataloged Test Cases:** `{len(df_report)}`\n"
        "- **Data Isolation:** Synthetic unit/validation fixtures and held-out `2014J` cohort are strictly separated from training (`2013B–2014B`).\n\n"
        "## Test Case Matrix\n\n"
        + header
        + sep
        + body
        + "\n"
    )
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(md_content, encoding="utf-8")

    doc_md_out.parent.mkdir(parents=True, exist_ok=True)
    doc_md_out.write_text(md_content, encoding="utf-8")

    summary = {
        "total_executed": total_suite,
        "passed": total_pass,
        "failed": total_fail,
        "skipped": total_skip,
        "duration_s": total_time,
        "catalog_count": len(df_report),
    }
    return df_report, summary


if __name__ == "__main__":
    import sys

    xml_path = Path(sys.argv[1])
    _, summary = build_report_from_junit_xml(
        junit_xml_path=xml_path,
        csv_out=Path("reports/test_cases.csv"),
        md_out=Path("reports/testing_report.md"),
        doc_md_out=Path("documentation/report/testing_report.md"),
    )
    print("Generated testing report:", summary)
