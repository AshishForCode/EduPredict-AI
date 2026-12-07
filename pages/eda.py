"""Dedicated Exploratory Data Analysis (EDA) page for EduPredict AI."""

from __future__ import annotations

import streamlit as st

from components.charts import (
    plot_eda_bar,
    plot_eda_box_by_outcome,
    plot_eda_correlation_heatmap,
    plot_eda_pie,
    plot_eda_stacked_percentage,
    plot_numeric_distribution,
)
from components.metrics import render_kpi_row
from config import APP_CONFIG
from src.data_loader import load_all_oulad_tables
from src.eda import EDAResults, OUTCOME_COLORS, OUTCOME_ORDER, run_full_eda


@st.cache_resource(show_spinner="Running full OULAD Exploratory Data Analysis...")
def _run_cached_eda(data_dir_str: str, screenshots_dir_str: str) -> tuple[EDAResults | None, list[str]]:
    """Load OULAD tables and compute EDA results once per session."""
    load_res = load_all_oulad_tables(data_dir=data_dir_str)
    required = {
        "courses",
        "assessments",
        "vle",
        "studentInfo",
        "studentRegistration",
        "studentAssessment",
        "studentVle",
    }
    missing = sorted(required - set(load_res.tables.keys()))
    if missing:
        return None, missing
    eda_results = run_full_eda(
        load_res.tables,
        save_figures=True,
        screenshots_dir=screenshots_dir_str,
    )
    return eda_results, []


def render() -> None:
    """Render the Exploratory Data Analysis page."""
    st.title("Exploratory Data Analysis (OULAD)")
    st.caption(
        "Empirical analysis of actual OULAD records. Student and assessment IDs "
        "are used strictly as join keys and excluded from predictive features. "
        "Observed associations do not imply causation."
    )

    eda_res, missing_tables = _run_cached_eda(
        str(APP_CONFIG.paths.raw_data_dir),
        str(APP_CONFIG.paths.screenshots_dir),
    )
    if eda_res is None:
        st.error(
            f"Cannot run full EDA because required OULAD tables are missing: "
            f"{', '.join(missing_tables)}."
        )
        return

    n_enroll = eda_res.total_enrollments
    render_kpi_row(
        [
            {"label": "Enrollments (n)", "value": f"{n_enroll:,}"},
            {"label": "Unique Students", "value": f"{eda_res.unique_students:,}"},
            {
                "label": "Assessment Submissions",
                "value": f"{len(eda_res.assessment_joined):,}",
            },
            {
                "label": "Total VLE Clicks",
                "value": f"{int(eda_res.vle_activity_clicks['total_clicks'].sum()):,}",
            },
        ]
    )

    st.info(
        "**Methodological Guardrails:** (1) All sample sizes `n` are explicitly labeled; "
        "(2) Correlation values represent statistical association, not causation; "
        "(3) `id_student`, `id_assessment`, and `id_site` are excluded from modeling; "
        "(4) `date_unregistration` and full-course totals occur after early-term prediction "
        "checkpoints and are treated with strict temporal leakage controls during modeling."
    )

    tab_demo, tab_courses, tab_assess, tab_vle, tab_outcomes, tab_missing = st.tabs(
        [
            "1–2. Demographics & Outcomes",
            "3–4. Courses & Registration",
            "5–6. Assessments",
            "7. VLE Engagement",
            "8–9. Performance Comparisons",
            "10. Missing Patterns & Figures",
        ]
    )

    with tab_demo:
        st.subheader(f"Final Academic Results Distribution (n = {n_enroll:,})")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_eda_pie(
                    eda_res.final_results,
                    "final_result",
                    "count",
                    f"Final Outcome Share (n={n_enroll:,})",
                    color_map=OUTCOME_COLORS,
                ),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(
                plot_eda_bar(
                    eda_res.final_results,
                    "final_result",
                    "count",
                    f"Final Outcome Counts (n={n_enroll:,})",
                    color_col="final_result",
                    color_map=OUTCOME_COLORS,
                ),
                use_container_width=True,
            )
        st.dataframe(eda_res.final_results, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader(f"Student Demographic Distributions (n = {n_enroll:,})")
        demo_choice = st.selectbox(
            "Select demographic attribute",
            options=list(eda_res.demographics.keys()),
        )
        demo_df = eda_res.demographics[demo_choice]
        d1, d2 = st.columns([1.3, 1])
        with d1:
            st.plotly_chart(
                plot_eda_bar(
                    demo_df,
                    demo_choice,
                    "count",
                    f"{demo_choice} Distribution (n={n_enroll:,})",
                    orientation="h",
                ),
                use_container_width=True,
            )
        with d2:
            st.dataframe(demo_df, use_container_width=True, hide_index=True)

    with tab_courses:
        st.subheader(f"Course & Presentation Distribution (n = {n_enroll:,})")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_eda_bar(
                    eda_res.module_counts,
                    "code_module",
                    "count",
                    f"Enrollments by Module (n={n_enroll:,})",
                ),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(
                plot_eda_bar(
                    eda_res.presentation_counts,
                    "code_presentation",
                    "count",
                    f"Enrollments by Presentation (n={n_enroll:,})",
                ),
                use_container_width=True,
            )
        st.dataframe(eda_res.courses_summary, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Student Registration & Unregistration Patterns")
        r1, r2 = st.columns(2)
        with r1:
            reg_series = eda_res.student_frame["date_registration"].dropna()
            st.plotly_chart(
                plot_numeric_distribution(
                    reg_series,
                    f"date_registration (n={len(reg_series):,})",
                    bins=30,
                ),
                use_container_width=True,
            )
            st.json(eda_res.registration_stats)
        with r2:
            unreg_series = eda_res.student_frame["date_unregistration"].dropna()
            st.plotly_chart(
                plot_numeric_distribution(
                    unreg_series,
                    f"date_unregistration — Withdrawn Only (n={len(unreg_series):,})",
                    bins=30,
                ),
                use_container_width=True,
            )
            st.warning(
                "Note: `date_unregistration` is recorded only when a student withdraws "
                "and is excluded from predictive features to prevent target leakage."
            )
            st.json(eda_res.unregistration_stats)

    with tab_assess:
        scored_n = int(eda_res.assessment_joined["score"].dropna().shape[0])
        st.subheader(f"Assessment Score Distribution (Scored n = {scored_n:,})")
        a1, a2 = st.columns(2)
        with a1:
            st.plotly_chart(
                plot_numeric_distribution(
                    eda_res.assessment_joined["score"],
                    f"score (n={scored_n:,})",
                    bins=25,
                ),
                use_container_width=True,
            )
        with a2:
            st.dataframe(
                eda_res.assessment_score_stats,
                use_container_width=True,
                hide_index=True,
            )

        st.divider()
        st.subheader(f"Assessment Participation (n = {n_enroll:,} enrollments)")
        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(
                plot_eda_bar(
                    eda_res.participation_counts,
                    "assessments_submitted",
                    "enrollment_count",
                    f"Assessments Submitted per Enrollment (n={n_enroll:,})",
                ),
                use_container_width=True,
            )
        with p2:
            st.plotly_chart(
                plot_eda_bar(
                    eda_res.participation_by_type,
                    "assessment_type",
                    "submissions",
                    "Total Submissions by Assessment Type",
                ),
                use_container_width=True,
            )
        st.dataframe(eda_res.participation_by_type, use_container_width=True, hide_index=True)

    with tab_vle:
        st.subheader("Online Learning (VLE) Engagement")
        v1, v2 = st.columns(2)
        with v1:
            st.plotly_chart(
                plot_eda_bar(
                    eda_res.vle_activity_clicks.head(12),
                    "activity_type",
                    "total_clicks",
                    "Top 12 VLE Activity Types by Total Clicks",
                    orientation="h",
                ),
                use_container_width=True,
            )
        with v2:
            st.plotly_chart(
                plot_eda_box_by_outcome(
                    eda_res.student_frame,
                    "total_clicks",
                    OUTCOME_ORDER,
                    OUTCOME_COLORS,
                    f"Log(1 + Total VLE Clicks) by Outcome (n={n_enroll:,})",
                    "log1p(total_clicks)",
                    log1p=True,
                ),
                use_container_width=True,
            )
        st.dataframe(eda_res.vle_engagement_by_outcome, use_container_width=True, hide_index=True)

    with tab_outcomes:
        st.subheader(f"Previous Attempts vs Final Outcomes (n = {n_enroll:,})")
        st.plotly_chart(
            plot_eda_stacked_percentage(
                eda_res.prev_attempts_pct,
                "prev_attempts",
                OUTCOME_ORDER,
                OUTCOME_COLORS,
                f"Final Academic Result Share by Previous Attempts (n={n_enroll:,})",
            ),
            use_container_width=True,
        )
        st.dataframe(eda_res.prev_attempts_vs_outcome, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Assessment Performance vs Final Outcomes & Correlations")
        o1, o2 = st.columns(2)
        scored_enroll_n = int(eda_res.student_frame["mean_score"].dropna().shape[0])
        with o1:
            st.plotly_chart(
                plot_eda_box_by_outcome(
                    eda_res.student_frame,
                    "mean_score",
                    OUTCOME_ORDER,
                    OUTCOME_COLORS,
                    f"Mean Assessment Score by Outcome (Scored n={scored_enroll_n:,})",
                    "Mean Score (0–100)",
                    log1p=False,
                ),
                use_container_width=True,
            )
        with o2:
            st.plotly_chart(
                plot_eda_correlation_heatmap(
                    eda_res.correlation_matrix,
                    f"Non-ID Numeric Correlation Matrix (n={eda_res.correlation_sample_size:,})",
                ),
                use_container_width=True,
            )
        st.dataframe(eda_res.assessment_vs_outcome, use_container_width=True, hide_index=True)

    with tab_missing:
        st.subheader("Missing Value Patterns Across OULAD Tables")
        st.dataframe(eda_res.missing_patterns, use_container_width=True, hide_index=True)
        st.divider()
        st.subheader("Saved Matplotlib Report Figures (`documentation/screenshots/`)")
        if eda_res.saved_figures:
            for fig_path in eda_res.saved_figures:
                st.markdown(f"- `{fig_path.name}`")


if __name__ == "__main__":
    render()
