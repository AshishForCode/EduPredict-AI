"""About Project page for EduPredict AI."""

from __future__ import annotations

import streamlit as st

from components.metrics import render_kpi_row, render_page_header
from config import APP_CONFIG
from src.predict import RISK_THRESHOLD_DOCUMENTATION


def render() -> None:
    """Render the About Project page summarizing academic context and architecture."""
    render_page_header(
        APP_CONFIG.app_name,
        APP_CONFIG.full_title,
    )

    render_kpi_row(
        [
            {"label": "Institution", "value": "JECRC University", "delta": "Jaipur", "accent": "blue"},
            {"label": "Program", "value": "B.Tech CSE", "delta": "Semester VII", "accent": "teal"},
            {"label": "Dataset", "value": "OULAD", "delta": "32,593 Enrollments", "accent": "slate"},
            {"label": "Prediction Cutoff", "value": "Day 90", "delta": "Leakage-Free", "accent": "blue"},
        ]
    )

    st.markdown("### System Architecture & Engineering Principles")
    st.markdown(
        """
        - **Modular ML Pipeline:** Strict separation of ingestion (`src/data_loader.py`),
          EDA (`src/eda.py`), temporal feature engineering (`src/feature_engineering.py`),
          train-only preprocessing (`src/preprocessing.py`), model training & evaluation
          (`src/train.py`, `src/evaluate.py`), inference (`src/predict.py`), and SHAP
          explainability (`src/explainability.py`).
        - **Target-Leakage Prevention:** Identifiers (`id_student`, `id_assessment`,
          `id_site`, `code_presentation`), direct outcome columns (`final_result`),
          withdrawal timestamps (`date_unregistration`), and all post-Day-90 assessment/VLE
          events are excluded from model inputs.
        - **Time-Aware Validation:** Models are trained on chronological past cohorts
          (`2013B`, `2013J`, `2014B`; `n = 21,333`) with 5-fold Stratified CV and evaluated
          on the unseen future cohort (`2014J`; `n = 11,260`).
        - **Persistence & Transparency:** Prediction history is stored in SQLite
          (`database/edupredict.db`), and every prediction communicates probability estimates,
          uncertainty (entropy and class margin), and non-causal SHAP attributions.
        """
    )

    st.markdown("### Risk Stratification & Limitations")
    st.info(RISK_THRESHOLD_DOCUMENTATION)

    st.markdown("### Technology Stack")
    st.markdown(
        "- **UI & Visualization:** Streamlit, Plotly, Matplotlib\n"
        "- **Data & Modeling:** Pandas, NumPy, Scikit-learn, Joblib\n"
        "- **Explainability:** SHAP (`TreeExplainer` with linear/kernel fallbacks)\n"
        "- **Persistence & Testing:** SQLite, Pytest"
    )


if __name__ == "__main__":
    render()
