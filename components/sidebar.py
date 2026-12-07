"""Dark navy SaaS sidebar navigation and live backend readiness status."""

from __future__ import annotations

import json

import streamlit as st

from config import APP_CONFIG
from database.db import get_prediction_log_count


def _get_system_status() -> tuple[str, str, int]:
    """Inspect actual model, dataset, and SQLite readiness without inventing stats."""
    raw_ok = (APP_CONFIG.paths.raw_data_dir / "studentInfo.csv").is_file()
    model_ok = (APP_CONFIG.paths.models_dir / "best_model.joblib").is_file()
    meta_path = APP_CONFIG.paths.models_dir / "model_metadata.json"

    best_model_label = "Not trained"
    if model_ok and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            best_model_label = meta.get("best_model", {}).get("display_name", "Ready")
        except Exception:
            best_model_label = "Ready"

    data_status = "OULAD Loaded" if raw_ok else "OULAD Missing"
    try:
        log_count = get_prediction_log_count()
    except Exception:
        log_count = 0

    return data_status, best_model_label, log_count


def render_sidebar() -> str:
    """Render the dark navy SaaS sidebar and return the selected page name."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = APP_CONFIG.navigation_pages[0]

    pages = list(APP_CONFIG.navigation_pages)
    current_index = (
        pages.index(st.session_state["active_page"])
        if st.session_state["active_page"] in pages
        else 0
    )

    with st.sidebar:
        st.markdown(f"## {APP_CONFIG.page_icon} {APP_CONFIG.app_name}")
        st.caption("Explainable Student Risk Analytics")
        st.divider()

        st.markdown("#### Navigation")
        selected_page = st.radio(
            label="Navigation Menu",
            options=pages,
            index=current_index,
            key="sidebar_navigation_radio",
            label_visibility="collapsed",
        )
        st.session_state["active_page"] = selected_page

        st.divider()
        data_status, model_status, log_count = _get_system_status()
        st.markdown("#### System Status")
        st.markdown(f"- **Dataset:** `{data_status}`")
        st.markdown(f"- **Model:** `{model_status}`")
        st.markdown(f"- **Logged Predictions:** `{log_count:,}`")
        st.caption(f"v{APP_CONFIG.version} | Cutoff: Day 90 | JECRC University")

    return selected_page
