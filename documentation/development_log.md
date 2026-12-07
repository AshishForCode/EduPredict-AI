# EduPredict AI — Project Development Log

## Milestone 1: Project Initialization & Scaffold (2026-12-06)
- **Status:** Completed
- **Summary:**
  - Created modular directory hierarchy (`data/`, `models/`, `notebooks/`, `src/`, `database/`, `pages/`, `components/`, `tests/`, `assets/`, `documentation/`).
  - Configured centralized settings and path management in `config.py`.
  - Added `.gitignore`, `requirements.txt`, and `README.md`.
  - Implemented initial Streamlit landing page (`app.py`), sidebar navigation placeholders (`components/sidebar.py`), and placeholder page modules (`pages/`).
  - Added initial verification tests in `tests/test_initial_setup.py`.

## Milestone 2: OULAD Dataset Integration & Dataset Explorer (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Placed raw OULAD CSV tables inside `data/raw/` (downloaded from UCI ML Repository ID 349; kept strictly read-only).
  - Implemented `src/data_loader.py` with schema validation, missing-file error handling, `na_values=["?"]` parsing, missing-value & duplicate profiling, column dtype inspection, statistical summaries, and foreign-key relationship integrity checks.
  - Implemented reusable KPI cards (`components/metrics.py`) and Plotly chart helpers (`components/charts.py`).
  - Built interactive `pages/dataset_explorer.py` with cached loading, overview metrics, schema/relationship expander, interactive previews, and distributions.
  - Added unit and integration tests in `tests/test_data_loader.py` (all 8 tests passed).

## Milestone 3: Exploratory Data Analysis (EDA) Module (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Added `matplotlib>=3.9.0` to `requirements.txt` and installed `matplotlib-3.11.2`.
  - Implemented `src/eda.py` covering all 10 OULAD EDA dimensions (demographics, final results, courses/presentations, registration patterns, assessment scores, assessment participation, VLE engagement, previous attempts vs outcomes, assessment performance vs outcomes + non-ID correlations, and missing value patterns).
  - Added interactive Plotly EDA visualizations to `components/charts.py` and dedicated UI page `pages/eda.py` wired into `config.py` and `app.py`.
  - Exported 10 Matplotlib figures (`eda_01_demographics.png` through `eda_10_missing_patterns.png`) to `documentation/screenshots/` and documented empirical findings in `documentation/eda_findings.md`.
  - Added `tests/test_eda.py` to verify real-dataset EDA counts, leakage/ID exclusions, and PNG exports.

## Milestone 4: Leakage-Free Feature Engineering & Preprocessing Pipeline (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Implemented `src/feature_engineering.py` with a Day-90 prediction cutoff (`DEFAULT_CUTOFF_DAY = 90`), engineering 36 documented model features (27 numeric, 9 categorical) across demographics, academic history, workload, registration timing, early assessment participation/performance, and early VLE clickstream engagement.
  - Explicitly excluded relational identifiers (`id_student`, `id_assessment`, `id_site`, `code_presentation`) and post-outcome leakage (`final_result`, `date_unregistration`).
  - Implemented `src/preprocessing.py` with chronological cohort train/test splitting (`2013B`, `2013J`, `2014B` train = `21,333`; `2014J` test = `11,260`), median imputation + `StandardScaler` for numeric features, constant imputation + `OneHotEncoder(handle_unknown='ignore')` for categorical features (`73` encoded features), fitted strictly on training data.
  - Saved processed datasets, `preprocessor.joblib`, and `preprocessing_metadata.json` to `data/processed/`, documented all features in `documentation/feature_dictionary.md`, and verified leakage/cutoff invariants in `tests/test_preprocessing.py`.

## Milestone 5: Model Training & Comparative Evaluation (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Implemented `src/evaluate.py` with leak-free 5-fold Stratified K-Fold CV, held-out `2014J` evaluation (`Accuracy`, `Balanced Accuracy`, `Precision`, `Recall`, `Macro F1`, `Weighted F1`, confusion matrices, and per-class reports), and imbalance-aware model selection prioritizing `Macro F1` and `Balanced Accuracy`.
  - Implemented `src/train.py` training Logistic Regression (`class_weight='balanced'`), Random Forest (`class_weight='balanced_subsample'`), and Gradient Boosting (`compute_sample_weight('balanced')`) with `RANDOM_STATE=42`.
  - Persisted trained pipelines (`models/*.joblib`), dataset-versioned `models/model_metadata.json`, and evaluation reports (`reports/model_comparison.csv`, `reports/evaluation_results.json`, `reports/confusion_matrices.png`).
  - Best model selected: **Random Forest** (`Macro F1 = 0.5717`, `Balanced Accuracy = 0.5857`, `Weighted F1 = 0.6160`, `Accuracy = 0.6005` on `n = 11,260` held-out `2014J` records).

## Milestone 6: Prediction Engine & Academic Risk Classification (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Implemented `src/predict.py` (`EduPredictEngine`) loading `models/best_model.joblib`, `data/processed/preprocessor.joblib`, and `models/model_metadata.json`.
  - Added strict schema, bounds, type, and ID/leakage validation (`InputValidationError`), refusing `id_student`, `id_assessment`, `id_site`, `code_presentation`, `final_result`, and `date_unregistration`.
  - Implemented heuristic operational risk classification (`Low Risk`: `P(Fail)+P(Withdrawn) < 0.35`, `Medium Risk`: `0.35 <= P < 0.60`, `High Risk`: `>= 0.60`) with explicit uncertainty metrics (top probability, margin, normalized entropy), salient contributing features, and actionable academic guidance.
  - Verified with `tests/test_predict.py` across multiple real `2014J` profiles and edge cases.

## Milestone 7: SHAP Explainability Engine (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Implemented `src/explainability.py` (`EduPredictExplainer`) using `shap.TreeExplainer` for the selected Random Forest model with graceful `LinearExplainer`/`KernelExplainer` fallbacks.
  - Mapped additive one-hot encoded SHAP attributions back to the 36 raw OULAD features while preserving exact encoded-level additivity (`base_value + sum(shap) == predicted_probability`).
  - Integrated SHAP explanations into `src/predict.py` (`EduPredictEngine.predict_with_explanation`), surfacing top drivers, directional impact, narrative explanations, and causal/temporal limitations.
  - Exported SHAP figures (`shap_global_bar.png`, `shap_summary_withdrawn.png`, `shap_summary_fail.png`, `shap_local_waterfall.png`, `shap_global_and_local_panel.png`) to `documentation/screenshots/` and global importance data to `reports/shap_global_importance.csv`.
  - Verified with `tests/test_explainability.py`.

## Milestone 8: SQLite Database & Full SaaS Streamlit Application (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Implemented SQLite schema (`database/schema.sql`) and persistence layer (`database/db.py`) for `prediction_logs` and `model_runs`.
  - Designed modern SaaS dashboard styling (`components/metrics.py` and `components/sidebar.py`) with dark navy sidebar, light neutral workspace, blue/teal accents, KPI cards, risk badges, and live backend readiness status.
  - Wired all 8 sidebar navigation routes in `app.py` and `config.py`: `Dashboard`, `Dataset Explorer` (including EDA), `Student Prediction`, `Academic Risk Analysis`, `Model Performance`, `Explainable AI`, `Reports`, and `About Project`.
  - Connected all pages strictly to real OULAD data, trained models, SHAP explanations, and SQLite logs with empty states, loading indicators, and missing-artifact handling.
  - Added SQLite and navigation wiring tests in `tests/test_database_and_ui.py`.

## Milestone 9: Dedicated Student Prediction Page Refinement (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Refined `pages/predictions.py` with a structured 4-section form (`1. Student Information`, `2. Academic Background`, `3. Assessment Information`, `4. Learning Engagement`) strictly mapped to the 36 trained OULAD features (`ALL_MODEL_FEATURES`), using exact categorical values and privacy-preserving optional demographics (no student IDs or PII).
  - Added cross-field consistency checks (`validate_form_consistency`), gauge summary card, estimate warning banner, class probability chart, TreeSHAP local waterfall & explanation table, SQLite logging, form reset, and CSV/JSON result downloads.
  - Added `tests/test_predictions_page.py` verifying schema exactness, consistency validation, and end-to-end prediction + CSV export.

## Milestone 10: Academic Risk Analysis Module Refinement (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Upgraded `pages/risk_analysis.py` with explicit separation between real `2014J` OULAD cohort predictions and SQLite user-submitted predictions, estimate disclaimers, and `Low`/`Medium`/`High` risk stratification.
  - Added course, predicted outcome, and risk-tier filters plus live text search across predictions, probability estimates, and top risk drivers.
  - Added all 4 visualizations (Risk Distribution, Predicted Outcome Distribution, Course-Wise Outcome Comparison, Prediction Probability Distribution, and Academic Performance by Risk Tier) plus full filtered CSV & summary CSV exports.
  - Verified filtering, search, aggregation, and CSV export in `tests/test_risk_analysis.py`.

## Milestone 11: Model Performance & Evaluation Dashboard (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Enhanced `pages/model_performance.py` loading real reports (`reports/model_comparison.csv`, `reports/evaluation_results.json`, `models/model_metadata.json`) without hardcoded values.
  - Added dedicated metric comparison charts (Accuracy, Balanced Accuracy, Macro F1, Weighted F1 vs 5-fold CV), interactive model selector with raw/normalized Confusion Matrix heatmap, Per-Class Precision/Recall/F1 chart & Classification Report, structured Selected Model & Training Configuration tables, and dynamic data-driven performance/difficulty analysis (`build_dynamic_performance_analysis`).
  - Verified with `tests/test_model_performance.py`.

## Milestone 12: SQLite Database Integration & Privacy-Safe Registries (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Upgraded `database/schema.sql` and `database/db.py` to implement the three core tables: `prediction_history`, `model_registry`, and `dataset_registry`.
  - Enforced strict privacy filtering (`sanitize_input_features_for_storage`) stripping student IDs and sensitive demographic attributes (`gender`, `region`, `imd_band`, `age_band`, `disability`) from persisted JSON snapshots.
  - Implemented automatic DB initialization, parameterized SQL queries (`?`), multi-filter retrieval (`risk_filter`, `outcome_filter`, `course_filter`, `model_version_filter`), single-record/batch deletion (`delete_prediction_by_id`, `clear_prediction_logs`), artifact registry sync (`sync_registries_from_artifacts`), and explicit `DatabaseError` handling.
  - Tested DB operations before UI integration (`tests/test_database_and_ui.py`), replaced the initial prototype DB (`database/edupredict.db`) with the new schema, and integrated registries into `app.py`, `pages/predictions.py`, `pages/risk_analysis.py`, and `pages/reports.py`.

## Milestone 13: Reports & Academic PDF Export Module (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Added `fpdf2>=2.7.0` (`fpdf2-2.9.0`) to `requirements.txt`.
  - Enhanced `pages/reports.py` with downloadable academic PDF reports (`build_student_prediction_pdf`, `build_academic_risk_pdf`, `build_model_performance_pdf`), CSV exports, downloadable Matplotlib/SHAP/EDA PNG charts, and SQLite registry inspection.
  - Verified generated PDFs (header, EOF, decompressed section text), CSVs, and PNG images open cleanly via `tests/test_reports.py`.

## Milestone 14: Comprehensive Test Suite & Testing Report (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Added `tests/test_comprehensive_edge_cases.py` covering missing/unknown tables, negative cutoff, empty temporal partition, all-model loading & missing paths, exact risk boundaries (`0.35`, `0.60`), invalid input types/`np.inf`, explainability errors, SQLite CSV round-trip, and PDF Unicode sanitization.
  - Added `tests/generate_testing_report.py` generating formal Test Case Matrices (`Test Case ID`, `Category`, `Testing Type`, `Test Scenario`, `Input`, `Expected Output`, `Actual Output`, `Status`, `Duration`) directly from `pytest` JUnit XML output (`reports/pytest_results.xml`).
  - Executed the full test suite (`39 passed in 35.94s`) and persisted `reports/test_cases.csv`, `reports/testing_report.md`, and `documentation/report/testing_report.md`.

## Milestone 15: Security, Reliability & Data Quality Hardening (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Audited all 12 security, reliability, and data quality areas (`pip check` clean, zero hardcoded secrets, zero `eval`/`exec`/unsafe SQL).
  - Hardened CSV uploads in `pages/predictions.py` (`validate_uploaded_csv` enforcing `.csv` extension, `5.0 MB` max size, `5,000` max rows, UTF-8 decoding, and non-empty check).
  - Added CSV formula injection sanitization (`sanitize_dataframe_for_csv_export`) across prediction, risk, and history exports.
  - Added `ModelArtifactError` in `src/predict.py` to handle corrupted/invalid `.joblib` artifacts cleanly and hide internal filesystem paths in UI error messages.
  - Added `pred_form_version` state counter in `pages/predictions.py` for clean preset loading/reset and empty-slice guards in `pages/explainable_ai.py`.
  - Tightened compatible dependency bounds in `requirements.txt`, documented findings in `documentation/security_reliability_checklist.md`, and verified with `tests/test_security_reliability.py`.

## Milestone 16: Academic Major Project Report & Design Diagrams (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Added `python-docx>=1.1.0,<2.0.0` (`python-docx-1.2.0`) to `requirements.txt` for programmatic DOCX generation.
  - Created `documentation/diagrams/generate_diagrams.py` and generated 6 system design figures (`01_system_architecture.png`, `02_use_case_diagram.png`, `03_activity_diagram.png`, `04_sequence_diagram.png`, `05_dfd_level_1.png`, `06_er_diagram.png`) plus `documentation/screenshots/risk_2014j_distribution.png`.
  - Created `documentation/report/build_project_report.py` and built `documentation/report/EduPredict_AI_Major_Project_Report.docx` following JECRC University formatting (A4, Times New Roman, 1.5 in left margin / 1.0 in others, 1.5 line spacing, 18/16/14/12 pt headings, Roman preliminary numbering with Cover Page suppressed, Arabic numbering from Chapter 1 onward, dynamically loaded experimental tables, 20 embedded figures, 162-word abstract, verified DOI references, and Appendices A–C).

## Milestone 17: Validated Mermaid System Design Diagrams (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Authored all 8 codebase-synchronized Mermaid diagram definitions in `documentation/diagrams/`: `01_system_architecture.mmd`, `02_use_case_diagram.mmd`, `03_activity_diagram.mmd`, `04_sequence_diagram.mmd`, `05_dfd_level_0.mmd`, `06_dfd_level_1.mmd`, `07_er_diagram.mmd`, and `08_database_schema.mmd`, styled via `mermaid_config.json`.
  - Added `documentation/diagrams/render_mermaid.py` to validate every diagram with `@mermaid-js/mermaid-cli` (`mmdc`) and export both vector `.svg` and high-DPI `.png` artifacts (`16` exported diagram files).
  - Visualized and refined arrow wrapping (`03_activity_diagram.mmd`) and actor header contrast (`04_sequence_diagram.mmd`), updated `documentation/report/build_project_report.py` to embed all 8 figures in Chapter 3, removed the superseded Matplotlib diagram generator, and added `tests/test_diagrams.py` to verify diagram existence, valid SVG XML, readable PNGs, and module alignment.

## Milestone 18: 25-Slide Major Project Presentation & Live UI Screenshots (2026-12-07)
- **Status:** Completed
- **Summary:**
  - Added `python-pptx>=1.0.0,<2.0.0` (`python-pptx-1.0.2`) to `requirements.txt`.
  - Launched the running Streamlit application (`--theme.base light`) and captured authentic live screenshots into `documentation/screenshots/`: `ui_01_dashboard.png`, `ui_02_student_prediction.png`, `ui_03_risk_analysis.png`, and `ui_04_explainable_ai.png`.
  - Created `documentation/presentation/generate_ppt_charts.py` to plot real empirical CSV/JSON metrics (`ppt_temporal_split_cohorts.png`, `ppt_model_comparison_bar.png`, `ppt_per_class_f1.png`, `ppt_testing_summary.png`) in Times New Roman.
  - Created `documentation/presentation/build_presentation.py` and generated the editable 25-slide PPTX at `documentation/presentation/EduPredict_AI_Major_Project_Presentation.pptx` with strict `Times New Roman` typography, Blue/White/Neutral palette, actual diagrams/screenshots/charts, and 10–15 minute speaker notes per slide; added `tests/test_presentation.py` to verify structure, fonts, bounds, and notes.

## Milestone 19: Sample-Aligned JECRC Report Reformating & Audit Fixes (2026-12-08)
- **Status:** Completed
- **Summary:**
  - Extracted the official JECRC University red shield logo from the provided sample DOCX to `assets/jecrc_logo.png` (`300x117`).
  - Reformatted `documentation/report/build_project_report.py` and regenerated `documentation/report/EduPredict_AI_Major_Project_Report.docx` to match the provided JECRC sample structure and rules verbatim: Cover Page with JECRC logo & `Session: 2025–26`, exact Declaration wording (`Counter Signature / Guide`), Certificate with all three signature blocks (`Project Guide`, `HOD`, `Dean, School of Engineering`), `16 pt` Bold+Italic `ABSTRACT` heading with two `12 pt` blank lines + `12 pt` Italic justified summary + `Keywords:`, `TABLE OF CONTENTS` -> `LIST OF TABLES` -> `LIST OF FIGURES` -> `LIST OF ABBREVIATIONS`, `Garamond 10 pt Bold Centered` Figure & Table captions, and Appendix B expanded with the 4 live Streamlit UI screenshots (`ui_01_dashboard.png`–`ui_04_explainable_ai.png`).
  - Added `tests/test_report_docx.py` to enforce JECRC DOCX compliance automatically across all future `pytest` runs.
