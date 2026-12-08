"""Streamlit entry point for EduPredict AI."""

import json
import shutil
from typing import Callable

import streamlit as st

from components.metrics import inject_saas_theme
from components.sidebar import render_sidebar
from config import APP_CONFIG
from database.db import DatabaseError, init_db, sync_registries_from_artifacts
from src.data_loader import ensure_oulad_raw_from_archive
from pages import (
    about,
    dashboard,
    dataset_explorer,
    explainable_ai,
    model_performance,
    predictions,
    reports,
    risk_analysis,
)

PAGE_RENDERERS: dict[str, Callable[[], None]] = {
    "Dashboard": dashboard.render,
    "Dataset Explorer": dataset_explorer.render,
    "Student Prediction": predictions.render,
    "Academic Risk Analysis": risk_analysis.render,
    "Model Performance": model_performance.render,
    "Explainable AI": explainable_ai.render,
    "Reports": reports.render,
    "About Project": about.render,
}


def ensure_deployment_artifacts() -> None:
    """Hydrate raw OULAD CSVs from bundled archive and restore model aliases on boot."""
    ensure_oulad_raw_from_archive()

    models_dir = APP_CONFIG.paths.models_dir
    best_path = models_dir / "best_model.joblib"
    rf_path = models_dir / "random_forest.joblib"
    meta_path = models_dir / "model_metadata.json"
    if best_path.is_file() and not rf_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("best_model", {}).get("display_name") == "Random Forest":
                shutil.copy2(best_path, rf_path)
        except Exception:
            pass


def render_shell() -> None:
    """Apply SaaS theme, render dark navy sidebar, and dispatch active page."""
    inject_saas_theme()
    selected_page = render_sidebar()

    renderer = PAGE_RENDERERS.get(selected_page)
    if renderer is not None:
        renderer()
    else:
        st.error(f"Unknown navigation target: {selected_page}")


def main() -> None:
    """Configure Streamlit, initialize storage, and run EduPredict AI."""
    APP_CONFIG.ensure_directories()
    ensure_deployment_artifacts()
    st.set_page_config(
        page_title=APP_CONFIG.app_name,
        page_icon=APP_CONFIG.page_icon,
        layout=APP_CONFIG.layout,
        initial_sidebar_state=APP_CONFIG.initial_sidebar_state,
    )
    try:
        init_db()
        sync_registries_from_artifacts()
    except DatabaseError as exc:
        st.error(f"Database initialization error: {exc}")
        return
    navigation = st.navigation(
        [st.Page(render_shell, title=APP_CONFIG.app_name, icon=APP_CONFIG.page_icon)],
        position="hidden",
    )
    navigation.run()


if __name__ == "__main__":
    main()
