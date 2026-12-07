"""Reusable SaaS theme, KPI cards, headers, badges, and empty states."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

SAAS_THEME_CSS = """
<style>
/* Light neutral main workspace */
[data-testid="stAppViewContainer"] {
    background-color: #F4F6FA;
    color: #0F172A;
}
[data-testid="stHeader"] {
    background-color: rgba(244, 246, 250, 0.85);
}

/* Dark navy SaaS sidebar */
[data-testid="stSidebar"] {
    background-color: #0F172A;
    border-right: 1px solid #1E293B;
}
[data-testid="stSidebar"] * {
    color: #E2E8F0;
}
[data-testid="stSidebar"] code {
    background-color: #1E293B !important;
    color: #38BDF8 !important;
    padding: 0.12rem 0.38rem;
    border-radius: 4px;
}
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] p {
    color: #94A3B8;
}
[data-testid="stSidebar"] hr {
    border-color: #1E293B;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background-color: transparent;
    border-radius: 8px;
    padding: 0.35rem 0.6rem;
    margin-bottom: 0.2rem;
    transition: background-color 0.15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background-color: #1E293B;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(90deg, #2563EB 0%, #0D9488 100%);
    color: #FFFFFF !important;
    font-weight: 600;
}

/* SaaS Metric Cards */
.edupredict-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    margin-bottom: 0.75rem;
}
.edupredict-card-accent-blue {
    border-top: 3px solid #2563EB;
}
.edupredict-card-accent-teal {
    border-top: 3px solid #0D9488;
}
.edupredict-card-accent-red {
    border-top: 3px solid #DC2626;
}
.edupredict-card-accent-slate {
    border-top: 3px solid #475569;
}
.edupredict-kpi-label {
    font-size: 0.80rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    margin-bottom: 0.35rem;
}
.edupredict-kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}
.edupredict-kpi-delta {
    font-size: 0.82rem;
    color: #0D9488;
    margin-top: 0.35rem;
    font-weight: 500;
}

/* Page header banner */
.edupredict-header {
    background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
    border: 1px solid #DBEAFE;
    border-left: 5px solid #2563EB;
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1.1rem;
}
.edupredict-header h1 {
    margin: 0;
    font-size: 1.65rem;
    color: #0F172A;
    font-weight: 700;
}
.edupredict-header p {
    margin: 0.35rem 0 0 0;
    color: #475569;
    font-size: 0.94rem;
}

/* Risk badges */
.risk-badge {
    display: inline-block;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}
.risk-low {
    background-color: #DCFCE7;
    color: #166534;
    border: 1px solid #86EFAC;
}
.risk-medium {
    background-color: #FEF3C7;
    color: #92400E;
    border: 1px solid #FCD34D;
}
.risk-high {
    background-color: #FEE2E2;
    color: #991B1B;
    border: 1px solid #FCA5A5;
}
</style>
"""


def inject_saas_theme() -> None:
    """Inject modern SaaS dashboard CSS into the current Streamlit page."""
    st.markdown(SAAS_THEME_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent SaaS banner header for a page."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="edupredict-header">
            <h1>{safe_title}</h1>
            <p>{safe_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(metrics: list[dict[str, Any]]) -> None:
    """Render a responsive row of styled SaaS KPI cards.

    Args:
        metrics: List of dicts supporting ``label``, ``value``, optional ``delta``,
            optional ``accent`` (``blue``, ``teal``, ``red``, ``slate``), and ``help``.
    """
    if not metrics:
        return

    accents = ("blue", "teal", "red", "slate")
    columns = st.columns(len(metrics))
    for idx, (col, metric) in enumerate(zip(columns, metrics)):
        accent = metric.get("accent") or accents[idx % len(accents)]
        label = html.escape(str(metric.get("label", "")))
        value = html.escape(str(metric.get("value", "-")))
        delta = metric.get("delta")
        delta_html = (
            f'<div class="edupredict-kpi-delta">{html.escape(str(delta))}</div>'
            if delta
            else ""
        )
        with col:
            st.markdown(
                f"""
                <div class="edupredict-card edupredict-card-accent-{accent}">
                    <div class="edupredict-kpi-label">{label}</div>
                    <div class="edupredict-kpi-value">{value}</div>
                    {delta_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_risk_badge(risk_category: str) -> str:
    """Return HTML pill badge for Low Risk, Medium Risk, or High Risk."""
    css_map = {
        "Low Risk": "risk-low",
        "Medium Risk": "risk-medium",
        "High Risk": "risk-high",
    }
    cls_name = css_map.get(risk_category, "risk-medium")
    return f'<span class="risk-badge {cls_name}">{html.escape(risk_category)}</span>'


def render_empty_state(title: str, guidance: str) -> None:
    """Render an informative empty state card when data or logs are unavailable."""
    st.info(f"**{title}**\n\n{guidance}")
