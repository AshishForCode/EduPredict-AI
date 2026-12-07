"""Streamlit entry point for EduPredict AI."""

from typing import Callable

import streamlit as st

from components.metrics import inject_saas_theme
from components.sidebar import render_sidebar
from config import APP_CONFIG
from database.db import DatabaseError, init_db, sync_registries_from_artifacts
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
