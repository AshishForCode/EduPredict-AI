# EduPredict AI

**An Explainable Machine Learning-Based System for Student Academic Performance Prediction and Risk Analysis**

- **Author / Program:** B.Tech CSE Major Project (Semester VII)
- **Institution:** JECRC University, Jaipur
- **Dataset:** Open University Learning Analytics Dataset (OULAD)

## Overview

EduPredict AI is an academic decision-support web application built with Python and Streamlit. It analyzes student demographic, enrollment, assessment, and Virtual Learning Environment (VLE) engagement data from OULAD to predict academic outcomes, stratify academic risk, and explain predictions using SHAP.

## Technology Stack

- **Frontend / Dashboard:** Streamlit, Plotly
- **Data Processing:** Pandas, NumPy
- **Machine Learning & Explainability:** Scikit-learn, SHAP, Joblib
- **Storage:** SQLite
- **Testing:** Pytest

## Project Structure

```text
major project/
├── app.py                     # Streamlit entry point and page shell
├── config.py                  # Centralized application and path configuration
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── .gitignore                 # Git ignore rules
├── data/
│   ├── raw/                   # Raw OULAD CSV files
│   ├── processed/             # Cleaned and feature-engineered datasets
│   └── external/              # Supplementary external data
├── models/                    # Serialized ML pipelines and artifacts
├── notebooks/                 # Exploratory notebooks
├── src/                       # Modular ML pipeline source code
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── explainability.py
├── database/                  # SQLite schema and data access layer
│   ├── db.py
│   └── schema.sql
├── pages/                     # Streamlit application pages
├── components/                # Reusable UI components (sidebar, charts, metrics)
├── tests/                     # Unit and integration tests
├── assets/                    # Static UI assets
└── documentation/             # Academic report artifacts, diagrams, screenshots, dev log
```

## Setup & Running Locally

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Launch the Streamlit application:
   ```powershell
   streamlit run app.py
   ```
4. Run tests:
   ```powershell
   pytest
   ```

## Current Status

- **Module 1 (Project Initialization):** Completed. Directory structure, configuration, dependencies, sidebar navigation, and landing page verified.
- **Module 2 (OULAD Dataset Integration & Explorer):** Completed. Implemented `src/data_loader.py`, `components/metrics.py`, `components/charts.py`, and `pages/dataset_explorer.py` with full OULAD validation and profiling.
- **Module 3 (Exploratory Data Analysis):** Completed. Implemented `src/eda.py` and `pages/eda.py`, exported 10 report figures to `documentation/screenshots/`, and documented empirical results in [documentation/eda_findings.md](documentation/eda_findings.md).
- **Module 4 (Preprocessing & Feature Engineering):** Completed. Implemented leakage-free temporal features (`cutoff_day=90`) in `src/feature_engineering.py`, chronological train/test preprocessing in `src/preprocessing.py`, saved outputs to `data/processed/`, and documented all 36 features in [documentation/feature_dictionary.md](documentation/feature_dictionary.md).
- **Module 5 (Model Training & Evaluation):** Completed. Trained Logistic Regression, Random Forest, and Gradient Boosting in `src/train.py` and `src/evaluate.py` using 5-fold Stratified CV and held-out `2014J` testing; saved artifacts to `models/` and `reports/`.
- **Module 6 (Prediction Engine & Risk Stratification):** Completed. Implemented `src/predict.py` with schema/leakage validation, `preprocessor.joblib` + `best_model.joblib` inference, uncertainty quantification, and heuristic `Low`/`Medium`/`High` academic risk classification.
- **Module 7 (SHAP Explainability):** Completed. Implemented `src/explainability.py` (`TreeExplainer` with fallbacks), integrated local explanations into `EduPredictEngine`, and exported global/local SHAP plots to `documentation/screenshots/`.
- **Module 8 (SQLite & Streamlit SaaS Application):** Completed. Implemented `database/schema.sql` and `database/db.py`, SaaS theme & KPI components, and all 8 connected pages (`Dashboard`, `Dataset Explorer`, `Student Prediction`, `Academic Risk Analysis`, `Model Performance`, `Explainable AI`, `Reports`, `About Project`).
- **Module 9 (Student Prediction Page):** Completed. Structured 4-section prediction form in `pages/predictions.py` strictly aligned with the 36 trained features, cross-field validation, gauge summary, TreeSHAP explanations, estimate disclaimers, and CSV/JSON result exports.
- **Module 10 (Academic Risk Analysis):** Completed. Enhanced `pages/risk_analysis.py` with course/outcome/risk filtering, searchable prediction table, real vs user-submitted dataset separation, 4 Plotly risk/performance visualizations, risk factor aggregation, and CSV exports.
- **Module 11 (Model Performance Page):** Completed. Enhanced `pages/model_performance.py` with all 4 metric comparisons (Test vs 5-fold CV), interactive raw/normalized confusion matrix, per-class precision/recall analysis, training configuration, and dynamic selection rationale.
- **Module 12 (SQLite Database & Registries):** Completed. Implemented `prediction_history`, `model_registry`, and `dataset_registry` in `database/schema.sql` and `database/db.py` with parameterized queries, PII/sensitive-field stripping, deletion controls, and registry sync across the application.
- **Module 13 (Reports & PDF Export):** Completed. Implemented academic PDF report generation (`fpdf2`), CSV exports, analytical PNG chart downloads, and SQLite registry reporting in `pages/reports.py`.
- **Module 14 (Comprehensive Testing & Report):** Completed. Expanded `tests/` to 39 automated tests across all 12 categories and 5 testing types (`39 passed`), generating verified test-case matrices in [reports/testing_report.md](reports/testing_report.md) and [documentation/report/testing_report.md](documentation/report/testing_report.md).
- **Module 15 (Security, Reliability & Data Quality Audit):** Completed. Hardened CSV upload limits, formula-injection export sanitization, corrupted `.joblib` handling (`ModelArtifactError`), session-state form resets, and documented controls in [documentation/security_reliability_checklist.md](documentation/security_reliability_checklist.md).
- **Module 16 (Academic Major Project Report — JECRC Sample Aligned):** Completed. Aligned [documentation/report/EduPredict_AI_Major_Project_Report.docx](documentation/report/EduPredict_AI_Major_Project_Report.docx) with the official JECRC University sample format (Cover Page with [assets/jecrc_logo.png](assets/jecrc_logo.png), Declaration, Certificate with Guide/HOD/Dean blocks, 16 pt Bold-Italic Abstract + Keywords, Garamond 10 pt Bold centered captions, A4 margins, empirical metrics, 8 Mermaid diagrams, and live UI screenshots) verified by `tests/test_report_docx.py`.
- **Module 17 (Validated Mermaid System Design Diagrams):** Completed. Created 8 codebase-synchronized Mermaid `.mmd` sources (`01_system_architecture` through `08_database_schema`) validated via `@mermaid-js/mermaid-cli` and exported as `.svg` and `.png` in `documentation/diagrams/` via [documentation/diagrams/render_mermaid.py](documentation/diagrams/render_mermaid.py).
- **Module 18 (25-Slide Major Project Presentation & Live UI Captures):** Completed. Captured light-theme Streamlit UI screenshots (`ui_01_dashboard.png`–`ui_04_explainable_ai.png`), generated real-data Times New Roman charts in `documentation/presentation/charts/`, and built the editable 25-slide presentation at [documentation/presentation/EduPredict_AI_Major_Project_Presentation.pptx](documentation/presentation/EduPredict_AI_Major_Project_Presentation.pptx) with speaker notes verified by `tests/test_presentation.py`.
- See [documentation/development_log.md](documentation/development_log.md) for detailed milestone tracking.
