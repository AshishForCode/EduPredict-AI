"""Student Prediction page for EduPredict AI."""

from __future__ import annotations

import io
import json
import logging
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.metrics import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_risk_badge,
)
from config import APP_CONFIG
from database.db import DatabaseError, save_prediction
from src.explainability import plot_plotly_local_waterfall
from src.feature_engineering import ALL_MODEL_FEATURES, DEFAULT_CUTOFF_DAY, TARGET_CLASSES
from src.predict import (
    EduPredictEngine,
    InputValidationError,
    ModelArtifactError,
    PredictionResult,
    build_feature_template,
    sanitize_dataframe_for_csv_export,
)

logger = logging.getLogger(__name__)
MAX_UPLOAD_SIZE_MB: float = 5.0
MAX_UPLOAD_ROWS: int = 5000

OULAD_MODULES: tuple[str, ...] = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG")
OULAD_SEMESTERS: tuple[str, ...] = ("B", "J")
OULAD_GENDERS: tuple[str, ...] = ("F", "M")
OULAD_AGE_BANDS: tuple[str, ...] = ("0-35", "35-55", "55<=")
OULAD_DISABILITIES: tuple[str, ...] = ("N", "Y")
OULAD_EDUCATION_LEVELS: tuple[str, ...] = (
    "A Level or Equivalent",
    "Lower Than A Level",
    "HE Qualification",
    "No Formal quals",
    "Post Graduate Qualification",
)
OULAD_IMD_BANDS: tuple[str, ...] = (
    "Missing",
    "0-10%",
    "10-20%",
    "20-30%",
    "30-40%",
    "40-50%",
    "50-60%",
    "60-70%",
    "70-80%",
    "80-90%",
    "90-100%",
)
OULAD_REGIONS: tuple[str, ...] = (
    "East Anglian Region",
    "East Midlands Region",
    "Ireland",
    "London Region",
    "North Region",
    "North Western Region",
    "Scotland",
    "South East Region",
    "South Region",
    "South West Region",
    "Wales",
    "West Midlands Region",
    "Yorkshire Region",
)

DEFAULT_FORM_VALUES: dict[str, Any] = {
    "code_module": "BBB",
    "presentation_semester": "J",
    "module_presentation_length": 268,
    "gender": "F",
    "region": "Scotland",
    "highest_education": "A Level or Equivalent",
    "imd_band": "50-60%",
    "age_band": "0-35",
    "disability": "N",
    "num_of_prev_attempts": 0,
    "studied_credits": 60,
    "date_registration": -30.0,
    "scheduled_assessments_by_cutoff": 2,
    "assessments_submitted_by_cutoff": 2,
    "mean_score_by_cutoff": 70.0,
    "min_score_by_cutoff": 65.0,
    "max_score_by_cutoff": 75.0,
    "mean_submission_delay_days": -2.0,
    "banked_assessments_count": 0,
    "vle_total_clicks": 350,
    "vle_active_days": 25,
    "vle_unique_sites_visited": 30,
    "vle_pre_start_clicks": 20,
    "vle_last_active_day": 85.0,
    "vle_clicks_oucontent": 140,
    "vle_clicks_forumng": 60,
    "vle_clicks_quiz": 50,
    "vle_clicks_homepage": 70,
    "vle_clicks_subpage": 30,
}


@st.cache_resource(show_spinner="Loading trained ML model and preprocessing pipeline...")
def _get_engine() -> EduPredictEngine:
    """Load and cache EduPredictEngine across reruns."""
    return EduPredictEngine()


@st.cache_data(show_spinner="Loading reference 2014J student profiles...")
def _load_reference_profiles() -> pd.DataFrame:
    """Load processed 2014J records to populate real sample presets."""
    path = APP_CONFIG.paths.processed_data_dir / "test_features.csv"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def validate_form_consistency(
    submitted_assess: int,
    no_scored_assessments: bool,
    min_score: float,
    mean_score: float,
    max_score: float,
    vle_total_clicks: int,
    vle_active_days: int,
) -> list[str]:
    """Validate cross-field consistency before running inference."""
    errors: list[str] = []
    if not no_scored_assessments and submitted_assess > 0:
        if min_score > mean_score or mean_score > max_score:
            errors.append(
                "Assessment scores must satisfy Min Score <= Mean Score <= Max Score."
            )
    if vle_total_clicks == 0 and vle_active_days > 0:
        errors.append("VLE Active Days must be 0 when Total VLE Clicks is 0.")
    if vle_total_clicks > 0 and vle_active_days == 0:
        errors.append("VLE Active Days must be at least 1 when Total VLE Clicks > 0.")
    return errors


def build_student_payload(
    *,
    code_module: str,
    presentation_semester: str,
    module_presentation_length: int,
    gender: str | None,
    region: str | None,
    highest_education: str,
    imd_band: str | None,
    age_band: str,
    disability: str | None,
    num_of_prev_attempts: int,
    studied_credits: int,
    date_registration: float,
    scheduled_assessments_by_cutoff: int,
    assessments_submitted_by_cutoff: int,
    no_scored_assessments: bool,
    mean_score_by_cutoff: float,
    min_score_by_cutoff: float,
    max_score_by_cutoff: float,
    mean_submission_delay_days: float,
    banked_assessments_count: int,
    vle_total_clicks: int,
    vle_active_days: int,
    vle_unique_sites_visited: int,
    vle_pre_start_clicks: int,
    vle_last_active_day: float,
    vle_clicks_oucontent: int,
    vle_clicks_forumng: int,
    vle_clicks_quiz: int,
    vle_clicks_homepage: int,
    vle_clicks_subpage: int,
    cutoff_day: int = DEFAULT_CUTOFF_DAY,
) -> dict[str, Any]:
    """Construct an exact 36-feature schema dictionary from validated form inputs."""
    has_scores = (assessments_submitted_by_cutoff > 0) and (not no_scored_assessments)
    no_vle = vle_total_clicks == 0

    payload: dict[str, Any] = {
        "code_module": code_module,
        "presentation_semester": presentation_semester,
        "module_presentation_length": int(module_presentation_length),
        "gender": None if gender in (None, "Prefer not to say / Missing") else gender,
        "region": None if region in (None, "Missing") else region,
        "highest_education": highest_education,
        "imd_band": None if imd_band in (None, "Missing") else imd_band,
        "age_band": age_band,
        "disability": (
            None if disability in (None, "Prefer not to say / Missing") else disability
        ),
        "num_of_prev_attempts": int(num_of_prev_attempts),
        "studied_credits": int(studied_credits),
        "date_registration": float(date_registration),
        "registered_early_days": max(0.0, -float(date_registration)),
        "is_late_registration": 1 if float(date_registration) >= 0 else 0,
        "scheduled_assessments_by_cutoff": int(scheduled_assessments_by_cutoff),
        "assessments_submitted_by_cutoff": int(assessments_submitted_by_cutoff),
        "assessment_completion_rate": (
            float(assessments_submitted_by_cutoff) / float(scheduled_assessments_by_cutoff)
            if scheduled_assessments_by_cutoff > 0
            else 0.0
        ),
        "mean_score_by_cutoff": float(mean_score_by_cutoff) if has_scores else None,
        "min_score_by_cutoff": float(min_score_by_cutoff) if has_scores else None,
        "max_score_by_cutoff": float(max_score_by_cutoff) if has_scores else None,
        "has_submitted_assessment": 1 if assessments_submitted_by_cutoff > 0 else 0,
        "mean_submission_delay_days": (
            float(mean_submission_delay_days) if has_scores else None
        ),
        "banked_assessments_count": int(banked_assessments_count),
        "vle_total_clicks": int(vle_total_clicks),
        "vle_active_days": int(vle_active_days),
        "vle_avg_clicks_per_active_day": (
            float(vle_total_clicks) / float(vle_active_days)
            if vle_active_days > 0
            else 0.0
        ),
        "vle_unique_sites_visited": int(vle_unique_sites_visited),
        "vle_pre_start_clicks": int(vle_pre_start_clicks),
        "vle_last_active_day": None if no_vle else float(vle_last_active_day),
        "vle_days_since_last_activity": (
            None if no_vle else max(0.0, float(cutoff_day) - float(vle_last_active_day))
        ),
        "has_vle_activity": 0 if no_vle else 1,
        "vle_clicks_oucontent": int(vle_clicks_oucontent),
        "vle_clicks_forumng": int(vle_clicks_forumng),
        "vle_clicks_quiz": int(vle_clicks_quiz),
        "vle_clicks_homepage": int(vle_clicks_homepage),
        "vle_clicks_subpage": int(vle_clicks_subpage),
    }
    return payload


def build_result_export_csv(result: PredictionResult) -> bytes:
    """Serialize a single prediction result into downloadable CSV bytes."""
    row = {
        "predicted_outcome": result.predicted_outcome,
        "risk_category": result.risk_category,
        "unfavorable_probability": result.unfavorable_probability,
        "prob_distinction": result.class_probabilities.get("Distinction", 0.0),
        "prob_pass": result.class_probabilities.get("Pass", 0.0),
        "prob_fail": result.class_probabilities.get("Fail", 0.0),
        "prob_withdrawn": result.class_probabilities.get("Withdrawn", 0.0),
        "confidence_score": result.confidence_score,
        "normalized_entropy": result.normalized_entropy,
        "uncertainty_level": result.uncertainty_level,
        "model_name": result.model_name,
        "cutoff_day": result.cutoff_day,
        "top_drivers": "; ".join(
            f"{d['feature']}={d['input_value']} ({d.get('shap_value', d.get('relative_salience', 0)):+.4f})"
            for d in result.contributing_features[:5]
        ),
    }
    safe_df = sanitize_dataframe_for_csv_export(pd.DataFrame([row]))
    return safe_df.to_csv(index=False).encode("utf-8")


def validate_uploaded_csv(
    file_name: str,
    raw_bytes: bytes,
    max_size_mb: float = MAX_UPLOAD_SIZE_MB,
    max_rows: int = MAX_UPLOAD_ROWS,
) -> pd.DataFrame:
    """Validate uploaded CSV file extension, size, encoding, row limits, and schema."""
    if not file_name or not file_name.lower().endswith(".csv"):
        raise InputValidationError("Only .csv files are permitted for batch prediction.")

    max_bytes = int(max_size_mb * 1024 * 1024)
    if len(raw_bytes) == 0:
        raise InputValidationError("Uploaded CSV file is empty.")
    if len(raw_bytes) > max_bytes:
        raise InputValidationError(
            f"Uploaded CSV exceeds maximum allowed size of {max_size_mb:.1f} MB."
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except UnicodeDecodeError as exc:
        raise InputValidationError(
            "Uploaded CSV could not be decoded as UTF-8 text."
        ) from exc
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise InputValidationError(f"Malformed CSV file: {exc}") from exc

    if df.empty:
        raise InputValidationError("Uploaded CSV contains headers but zero data rows.")
    if len(df) > max_rows:
        raise InputValidationError(
            f"Uploaded CSV has {len(df):,} rows, exceeding the batch limit of {max_rows:,} rows."
        )

    return df


def _plot_favorable_gauge(result: PredictionResult) -> go.Figure:
    """Render a clean ring/gauge chart showing favorable outcome probability."""
    favorable_pct = (
        result.class_probabilities.get("Distinction", 0.0)
        + result.class_probabilities.get("Pass", 0.0)
    ) * 100.0
    color = (
        "#0D9488"
        if result.risk_category == "Low Risk"
        else ("#F59E0B" if result.risk_category == "Medium Risk" else "#DC2626")
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(favorable_pct, 1),
            number={"suffix": "%", "font": {"size": 34, "color": "#0F172A"}},
            title={
                "text": "Estimated Favorable Outcome Probability<br>"
                "<span style='font-size:12px;color:#64748B'>P(Distinction) + P(Pass)</span>",
                "font": {"size": 14, "color": "#0F172A"},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "bgcolor": "#E2E8F0",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "#FEE2E2"},
                    {"range": [40, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#CCFBF1"},
                ],
            },
        )
    )
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def _render_result_summary_card(res: PredictionResult) -> None:
    """Render the compact right-panel result summary with gauge, warnings, and export."""
    st.markdown("#### Prediction Summary")
    st.plotly_chart(_plot_favorable_gauge(res), use_container_width=True)

    st.markdown(
        f"<div class='edupredict-card edupredict-card-accent-blue'>"
        f"<div class='edupredict-kpi-label'>Predicted Academic Outcome</div>"
        f"<div class='edupredict-kpi-value'>{res.predicted_outcome}</div>"
        f"<div style='margin-top:0.5rem;'>Risk Tier: {render_risk_badge(res.risk_category)} "
        f"&nbsp;|&nbsp; Unfavorable Prob: <strong>{res.unfavorable_probability:.1%}</strong></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.warning(
        "**Important Estimate Notice:** This output is a statistical Day-90 estimate "
        "based on historical OULAD cohorts and is **not a guaranteed academic outcome**. "
        "Final student performance depends on subsequent coursework, exams, and personal support."
    )
    st.caption(res.risk_threshold_note)
    st.info(res.uncertainty_note)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download CSV",
            data=build_result_export_csv(res),
            file_name="edupredict_prediction_result.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download JSON",
            data=json.dumps(res.to_dict(), indent=2).encode("utf-8"),
            file_name="edupredict_prediction_result.json",
            mime="application/json",
            use_container_width=True,
        )


def _render_detailed_analysis(res: PredictionResult, local_exp: Any) -> None:
    """Render probability bars, SHAP waterfall, feature contributions, and suggestions."""
    render_kpi_row(
        [
            {"label": "Predicted Outcome", "value": res.predicted_outcome, "accent": "blue"},
            {"label": "Risk Category", "value": res.risk_category, "accent": "red"},
            {
                "label": "Top Class Probability",
                "value": f"{res.confidence_score:.2%}",
                "delta": res.uncertainty_level,
                "accent": "teal",
            },
            {
                "label": "Normalized Entropy",
                "value": f"{res.normalized_entropy:.3f}",
                "delta": f"Model: {res.model_name}",
                "accent": "slate",
            },
        ]
    )

    col_prob, col_shap = st.columns(2)
    with col_prob:
        prob_df = pd.DataFrame(
            [
                {"Outcome": cls_name, "Probability": res.class_probabilities[cls_name]}
                for cls_name in TARGET_CLASSES
            ]
        )
        fig_probs = px.bar(
            prob_df,
            x="Probability",
            y="Outcome",
            orientation="h",
            text="Probability",
            title="Class Probability Estimates",
            color="Outcome",
            color_discrete_map={
                "Distinction": "#2563EB",
                "Pass": "#0D9488",
                "Fail": "#F59E0B",
                "Withdrawn": "#DC2626",
            },
        )
        fig_probs.update_traces(texttemplate="%{text:.2%}", textposition="outside")
        fig_probs.update_layout(
            xaxis=dict(range=[0, 1.1]),
            height=360,
            showlegend=False,
            margin=dict(l=20, r=40, t=50, b=20),
        )
        st.plotly_chart(fig_probs, use_container_width=True)

    with col_shap:
        if local_exp is not None:
            st.plotly_chart(
                plot_plotly_local_waterfall(local_exp), use_container_width=True
            )

    if local_exp is not None:
        st.markdown("#### Feature Explanations (TreeSHAP)")
        st.write(local_exp.explanation_text)
        st.dataframe(
            pd.DataFrame(local_exp.top_contributions),
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Important Interpretability Limitations", expanded=False):
            for lim in local_exp.limitations:
                st.markdown(f"- {lim}")

    st.markdown("#### Academic Support Suggestions")
    for item in res.academic_suggestions:
        st.markdown(f"- {item}")


def render() -> None:
    """Render the Student Prediction page."""
    render_page_header(
        "Student Prediction",
        "Structured Day-90 student profile form mapped strictly to the 36 features "
        "used by the trained Random Forest model. No student IDs or personal PII are collected.",
    )

    try:
        engine = _get_engine()
    except (FileNotFoundError, ModelArtifactError) as exc:
        st.error(
            f"Prediction artifacts unavailable: {exc} "
            "Run `python -m src.preprocessing` and `python -m src.train` first."
        )
        return
    except Exception:
        logger.exception("Unexpected error initializing EduPredictEngine")
        st.error("Unable to initialize the prediction engine due to an internal error.")
        return

    ref_df = _load_reference_profiles()
    tab_single, tab_batch = st.tabs(["Single Student Prediction", "Batch CSV Scoring"])

    with tab_single:
        if "pred_form_version" not in st.session_state:
            st.session_state["pred_form_version"] = 0

        if not ref_df.empty:
            p_col1, p_col2, p_col3 = st.columns([2, 1, 1])
            with p_col1:
                preset_outcome = st.selectbox(
                    "Optional: Load an anonymized sample profile from 2014J",
                    options=list(TARGET_CLASSES),
                    key="preset_outcome_choice",
                    help="Populates the form below with an actual anonymized OULAD 2014J record.",
                )
            with p_col2:
                st.write("")
                st.write("")
                if st.button("Load Sample Profile", use_container_width=True):
                    subset = ref_df[ref_df["final_result"] == preset_outcome]
                    if not subset.empty:
                        sample_row = (
                            subset.iloc[0].drop("final_result").to_dict()
                        )
                        st.session_state["student_form_preset"] = sample_row
                        st.session_state["pred_form_version"] += 1
                        st.rerun()
            with p_col3:
                st.write("")
                st.write("")
                if st.button("Reset Form", use_container_width=True):
                    for key in (
                        "student_form_preset",
                        "last_prediction",
                        "last_local_shap",
                        "last_student_input",
                    ):
                        st.session_state.pop(key, None)
                    st.session_state["pred_form_version"] += 1
                    st.rerun()

        default_row = st.session_state.get("student_form_preset")
        if default_row is None:
            default_row = build_feature_template(DEFAULT_FORM_VALUES)

        def _val(key: str, fallback: Any) -> Any:
            val = default_row.get(key, fallback)
            return fallback if pd.isna(val) else val

        form_col, result_col = st.columns([1.35, 1.0], gap="large")
        form_ver = st.session_state["pred_form_version"]

        with form_col:
            with st.form(f"single_student_prediction_form_{form_ver}"):
                # 1. Student Information
                st.markdown("#### 1. Student Information")
                st.caption(
                    "Anonymized demographic cohort attributes only. No student IDs, names, "
                    "or sensitive PII are requested; optional attributes may be left as Missing."
                )
                s1, s2, s3 = st.columns(3)
                with s1:
                    gender_opts = ["Prefer not to say / Missing", *OULAD_GENDERS]
                    g_raw = default_row.get("gender")
                    g_def = "Prefer not to say / Missing" if pd.isna(g_raw) else str(g_raw)
                    gender = st.selectbox(
                        "Gender",
                        options=gender_opts,
                        index=gender_opts.index(g_def) if g_def in gender_opts else 0,
                        help="OULAD demographic attribute ('M', 'F', or Missing).",
                    )
                    age_def = str(_val("age_band", "0-35"))
                    age_band = st.selectbox(
                        "Age Band",
                        options=list(OULAD_AGE_BANDS),
                        index=(
                            OULAD_AGE_BANDS.index(age_def)
                            if age_def in OULAD_AGE_BANDS
                            else 0
                        ),
                        help="Student age group at enrollment.",
                    )
                with s2:
                    region_opts = ["Missing", *OULAD_REGIONS]
                    reg_raw = default_row.get("region")
                    reg_def = "Missing" if pd.isna(reg_raw) else str(reg_raw)
                    region = st.selectbox(
                        "Geographic Region",
                        options=region_opts,
                        index=region_opts.index(reg_def) if reg_def in region_opts else 0,
                        help="UK region where the student resided during the presentation.",
                    )
                    imd_raw = default_row.get("imd_band")
                    imd_def = "Missing" if pd.isna(imd_raw) else str(imd_raw)
                    imd_choice = st.selectbox(
                        "Socioeconomic IMD Band",
                        options=list(OULAD_IMD_BANDS),
                        index=(
                            OULAD_IMD_BANDS.index(imd_def)
                            if imd_def in OULAD_IMD_BANDS
                            else 0
                        ),
                        help="Index of Multiple Deprivation decile band (optional).",
                    )
                with s3:
                    dis_opts = ["Prefer not to say / Missing", *OULAD_DISABILITIES]
                    d_raw = default_row.get("disability")
                    d_def = (
                        "Prefer not to say / Missing" if pd.isna(d_raw) else str(d_raw)
                    )
                    disability = st.selectbox(
                        "Declared Disability",
                        options=dis_opts,
                        index=dis_opts.index(d_def) if d_def in dis_opts else 0,
                        help="Whether the student declared a disability ('Y', 'N', or Missing).",
                    )

                st.divider()
                # 2. Academic Background
                st.markdown("#### 2. Academic Background")
                b1, b2, b3 = st.columns(3)
                with b1:
                    mod_def = str(_val("code_module", "BBB"))
                    code_module = st.selectbox(
                        "Course Module",
                        options=list(OULAD_MODULES),
                        index=(
                            OULAD_MODULES.index(mod_def)
                            if mod_def in OULAD_MODULES
                            else 1
                        ),
                        help="OULAD subject module code (AAA–GGG).",
                    )
                    sem_def = str(_val("presentation_semester", "J"))
                    presentation_semester = st.selectbox(
                        "Presentation Semester",
                        options=list(OULAD_SEMESTERS),
                        index=(
                            OULAD_SEMESTERS.index(sem_def)
                            if sem_def in OULAD_SEMESTERS
                            else 1
                        ),
                        help="Intake semester: 'B' (February) or 'J' (October).",
                    )
                    module_length = st.number_input(
                        "Module Length (days)",
                        min_value=100,
                        max_value=400,
                        value=int(_val("module_presentation_length", 268)),
                        help="Planned duration of the module presentation in days.",
                    )
                with b2:
                    ed_def = str(_val("highest_education", "A Level or Equivalent"))
                    highest_education = st.selectbox(
                        "Highest Prior Education",
                        options=list(OULAD_EDUCATION_LEVELS),
                        index=(
                            OULAD_EDUCATION_LEVELS.index(ed_def)
                            if ed_def in OULAD_EDUCATION_LEVELS
                            else 0
                        ),
                        help="Highest educational qualification on entry.",
                    )
                    prev_attempts = st.number_input(
                        "Previous Module Attempts",
                        min_value=0,
                        max_value=10,
                        value=int(_val("num_of_prev_attempts", 0)),
                        help="Number of prior attempts on this module.",
                    )
                with b3:
                    studied_credits = st.number_input(
                        "Studied Credits",
                        min_value=0,
                        max_value=655,
                        value=int(_val("studied_credits", 60)),
                        step=30,
                        help="Total concurrent study credits across enrolled modules.",
                    )
                    date_registration = st.number_input(
                        "Registration Day (<= 90)",
                        min_value=-400.0,
                        max_value=90.0,
                        value=float(_val("date_registration", -30.0)),
                        help="Days relative to course start (negative = registered early).",
                    )

                st.divider()
                # 3. Assessment Information
                st.markdown("#### 3. Assessment Information (Up to Day 90)")
                a1, a2, a3 = st.columns(3)
                with a1:
                    scheduled_assess = st.number_input(
                        "Scheduled Assessments (<= Day 90)",
                        min_value=0,
                        max_value=20,
                        value=int(_val("scheduled_assessments_by_cutoff", 2)),
                        help="Module assessments due on or before Day 90.",
                    )
                    submitted_assess = st.number_input(
                        "Submitted Assessments (<= Day 90)",
                        min_value=0,
                        max_value=20,
                        value=int(_val("assessments_submitted_by_cutoff", 2)),
                        help="Number of assessments submitted by Day 90.",
                    )
                    banked_count = st.number_input(
                        "Banked Assessments",
                        min_value=0,
                        max_value=20,
                        value=int(_val("banked_assessments_count", 0)),
                        help="Assessments transferred from a previous presentation.",
                    )
                with a2:
                    mean_score = st.slider(
                        "Mean Assessment Score (0–100)",
                        min_value=0.0,
                        max_value=100.0,
                        value=float(_val("mean_score_by_cutoff", 70.0)),
                        step=1.0,
                        help="Average score across scored assessments submitted by Day 90.",
                    )
                    min_score = st.slider(
                        "Minimum Assessment Score (0–100)",
                        min_value=0.0,
                        max_value=100.0,
                        value=float(_val("min_score_by_cutoff", 65.0)),
                        step=1.0,
                        help="Lowest score among Day-90 submissions.",
                    )
                with a3:
                    max_score = st.slider(
                        "Maximum Assessment Score (0–100)",
                        min_value=0.0,
                        max_value=100.0,
                        value=float(_val("max_score_by_cutoff", 75.0)),
                        step=1.0,
                        help="Highest score among Day-90 submissions.",
                    )
                    mean_delay = st.number_input(
                        "Mean Submission Delay (days)",
                        min_value=-150.0,
                        max_value=150.0,
                        value=float(_val("mean_submission_delay_days", -2.0)),
                        help="Average (submitted_day - due_day); negative = early submission.",
                    )
                    no_scored_assessments = st.checkbox(
                        "No scored assessments yet (impute missing scores)",
                        value=pd.isna(default_row.get("mean_score_by_cutoff")),
                        help="Check if student has 0 scored submissions by Day 90.",
                    )

                st.divider()
                # 4. Learning Engagement
                st.markdown("#### 4. Learning Engagement (VLE Up to Day 90)")
                v1, v2, v3 = st.columns(3)
                with v1:
                    vle_total_clicks = st.number_input(
                        "Total VLE Clicks",
                        min_value=0,
                        max_value=50000,
                        value=int(_val("vle_total_clicks", 350)),
                        help="Total Virtual Learning Environment clicks up to Day 90.",
                    )
                    vle_active_days = st.slider(
                        "Active VLE Days",
                        min_value=0,
                        max_value=120,
                        value=min(120, int(_val("vle_active_days", 25))),
                        help="Distinct calendar days with VLE activity up to Day 90.",
                    )
                    vle_unique_sites = st.number_input(
                        "Unique VLE Materials Visited",
                        min_value=0,
                        max_value=500,
                        value=int(_val("vle_unique_sites_visited", 30)),
                        help="Number of distinct VLE resource IDs accessed by Day 90.",
                    )
                    vle_pre_clicks = st.number_input(
                        "Pre-Start Clicks (Day < 0)",
                        min_value=0,
                        max_value=10000,
                        value=int(_val("vle_pre_start_clicks", 20)),
                        help="Onboarding clicks recorded before presentation Day 0.",
                    )
                with v2:
                    vle_last_day = st.slider(
                        "Last Active VLE Day (<= 90)",
                        min_value=-30.0,
                        max_value=90.0,
                        value=float(_val("vle_last_active_day", 85.0)),
                        step=1.0,
                        help="Most recent day with VLE interaction up to Day 90.",
                    )
                    vle_oucontent = st.number_input(
                        "Clicks: Course Content (oucontent)",
                        min_value=0,
                        max_value=30000,
                        value=int(_val("vle_clicks_oucontent", 140)),
                        help="Clicks on core structured study content.",
                    )
                    vle_forumng = st.number_input(
                        "Clicks: Discussion Forums (forumng)",
                        min_value=0,
                        max_value=30000,
                        value=int(_val("vle_clicks_forumng", 60)),
                        help="Clicks in course discussion forums.",
                    )
                with v3:
                    vle_quiz = st.number_input(
                        "Clicks: Practice Quizzes (quiz)",
                        min_value=0,
                        max_value=30000,
                        value=int(_val("vle_clicks_quiz", 50)),
                        help="Clicks on online quizzes.",
                    )
                    vle_homepage = st.number_input(
                        "Clicks: Course Homepage (homepage)",
                        min_value=0,
                        max_value=30000,
                        value=int(_val("vle_clicks_homepage", 70)),
                        help="Clicks on the module landing homepage.",
                    )
                    vle_subpage = st.number_input(
                        "Clicks: Module Subpages (subpage)",
                        min_value=0,
                        max_value=30000,
                        value=int(_val("vle_clicks_subpage", 30)),
                        help="Clicks on module subpages and topic links.",
                    )

                submitted_btn = st.form_submit_button(
                    "Predict Academic Outcome & Risk",
                    type="primary",
                    use_container_width=True,
                )

        if submitted_btn:
            consistency_errors = validate_form_consistency(
                submitted_assess=int(submitted_assess),
                no_scored_assessments=no_scored_assessments,
                min_score=float(min_score),
                mean_score=float(mean_score),
                max_score=float(max_score),
                vle_total_clicks=int(vle_total_clicks),
                vle_active_days=int(vle_active_days),
            )
            if consistency_errors:
                for err in consistency_errors:
                    st.error(err)
            else:
                student_payload = build_student_payload(
                    code_module=code_module,
                    presentation_semester=presentation_semester,
                    module_presentation_length=int(module_length),
                    gender=gender,
                    region=region,
                    highest_education=highest_education,
                    imd_band=imd_choice,
                    age_band=age_band,
                    disability=disability,
                    num_of_prev_attempts=int(prev_attempts),
                    studied_credits=int(studied_credits),
                    date_registration=float(date_registration),
                    scheduled_assessments_by_cutoff=int(scheduled_assess),
                    assessments_submitted_by_cutoff=int(submitted_assess),
                    no_scored_assessments=no_scored_assessments,
                    mean_score_by_cutoff=float(mean_score),
                    min_score_by_cutoff=float(min_score),
                    max_score_by_cutoff=float(max_score),
                    mean_submission_delay_days=float(mean_delay),
                    banked_assessments_count=int(banked_count),
                    vle_total_clicks=int(vle_total_clicks),
                    vle_active_days=int(vle_active_days),
                    vle_unique_sites_visited=int(vle_unique_sites),
                    vle_pre_start_clicks=int(vle_pre_clicks),
                    vle_last_active_day=float(vle_last_day),
                    vle_clicks_oucontent=int(vle_oucontent),
                    vle_clicks_forumng=int(vle_forumng),
                    vle_clicks_quiz=int(vle_quiz),
                    vle_clicks_homepage=int(vle_homepage),
                    vle_clicks_subpage=int(vle_subpage),
                )
                try:
                    with st.spinner("Running prediction and TreeSHAP explanation..."):
                        prediction, local_exp = engine.predict_with_explanation(
                            student_payload, top_k=8
                        )
                    st.session_state["last_prediction"] = prediction
                    st.session_state["last_local_shap"] = local_exp
                    st.session_state["last_student_input"] = student_payload
                    try:
                        save_prediction(prediction, student_payload, source_mode="single")
                        st.success("Prediction generated and saved to SQLite prediction_history.")
                    except DatabaseError:
                        logger.exception("Failed saving prediction to SQLite")
                        st.warning(
                            "Prediction generated, but local SQLite history could not be updated."
                        )
                except InputValidationError as exc:
                    st.error(f"Input validation failed: {exc}")
                except Exception:
                    logger.exception("Single prediction execution failed")
                    st.error("Prediction could not be completed due to an unexpected internal error.")

        with result_col:
            if "last_prediction" in st.session_state:
                _render_result_summary_card(st.session_state["last_prediction"])
            else:
                render_empty_state(
                    "Ready to Predict",
                    "Complete or adjust the four student sections on the left and click "
                    "**Predict Academic Outcome & Risk** to view estimated outcomes, "
                    "risk classification, SHAP explanations, and downloadable results.",
                )

        if "last_prediction" in st.session_state:
            st.divider()
            _render_detailed_analysis(
                st.session_state["last_prediction"],
                st.session_state.get("last_local_shap"),
            )

    with tab_batch:
        st.markdown(
            f"Upload a `.csv` file (max {MAX_UPLOAD_SIZE_MB:.0f} MB, {MAX_UPLOAD_ROWS:,} rows) "
            f"containing the exact {len(ALL_MODEL_FEATURES)} Day-90 model features "
            "(student IDs and `final_result` must not be supplied)."
        )
        uploaded = st.file_uploader("Upload student features CSV", type=["csv"])
        sample_btn = False
        if not ref_df.empty:
            sample_btn = st.button("Score Sample 100 Records from 2014J Cohort")

        batch_df: pd.DataFrame | None = None
        if uploaded is not None:
            try:
                batch_df = validate_uploaded_csv(
                    uploaded.name, uploaded.getvalue()
                )
            except InputValidationError as exc:
                st.error(f"Upload validation failed: {exc}")
            except Exception:
                logger.exception("Unexpected error reading uploaded CSV")
                st.error("Could not process uploaded CSV file.")
        elif sample_btn:
            batch_df = ref_df.drop(columns=["final_result"]).head(100)

        if batch_df is not None:
            try:
                with st.spinner(f"Scoring {len(batch_df):,} student records..."):
                    batch_preds = engine.predict_batch(batch_df)
                out_df = pd.DataFrame(
                    [
                        {
                            "row_index": i,
                            "code_module": batch_df.iloc[i].get("code_module"),
                            "predicted_outcome": r.predicted_outcome,
                            "risk_category": r.risk_category,
                            "unfavorable_probability": r.unfavorable_probability,
                            "prob_distinction": r.class_probabilities["Distinction"],
                            "prob_pass": r.class_probabilities["Pass"],
                            "prob_fail": r.class_probabilities["Fail"],
                            "prob_withdrawn": r.class_probabilities["Withdrawn"],
                            "uncertainty_level": r.uncertainty_level,
                        }
                        for i, r in enumerate(batch_preds)
                    ]
                )
                st.session_state["last_batch_results"] = out_df
            except InputValidationError as exc:
                st.error(f"Batch input validation error: {exc}")
            except Exception:
                logger.exception("Batch scoring execution failed")
                st.error("Batch scoring failed due to an unexpected internal error.")

        if "last_batch_results" in st.session_state:
            out_df = st.session_state["last_batch_results"]
            st.warning(
                "Batch predictions are statistical Day-90 estimates and not guaranteed "
                "final academic outcomes."
            )
            st.success(f"Scored {len(out_df):,} student records.")
            st.dataframe(out_df.head(50), use_container_width=True, hide_index=True)
            safe_batch_export = sanitize_dataframe_for_csv_export(out_df)
            st.download_button(
                "Download Batch Predictions CSV",
                data=safe_batch_export.to_csv(index=False).encode("utf-8"),
                file_name="edupredict_batch_predictions.csv",
                mime="text/csv",
            )
        else:
            render_empty_state(
                "No Batch Results Yet",
                f"Upload a CSV with the {len(ALL_MODEL_FEATURES)} model features or click "
                "the sample scoring button above.",
            )


if __name__ == "__main__":
    render()
