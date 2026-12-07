"""Leakage-free temporal feature engineering for EduPredict AI (OULAD).

All dynamic features (assessments and VLE activity) are strictly filtered to
events occurring on or before ``cutoff_day`` relative to presentation start
(Day 0). Identifiers (``id_student``, ``id_assessment``, ``id_site``) and
direct outcome/leakage fields (``final_result`` as feature, ``date_unregistration``)
are explicitly excluded from model inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_CUTOFF_DAY: int = 90
TARGET_COLUMN: str = "final_result"
TARGET_CLASSES: tuple[str, ...] = ("Distinction", "Pass", "Fail", "Withdrawn")

# Identifiers used strictly for joins/grouping and excluded from ML features.
IDENTIFIER_COLUMNS: tuple[str, ...] = (
    "id_student",
    "id_assessment",
    "id_site",
    "code_presentation",
)

# Columns that directly reveal outcomes or occur post-outcome.
LEAKAGE_COLUMNS: tuple[str, ...] = (
    "final_result",
    "date_unregistration",
)

TOP_VLE_ACTIVITIES: tuple[str, ...] = (
    "oucontent",
    "forumng",
    "quiz",
    "homepage",
    "subpage",
)


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata describing a single engineered or retained model feature."""

    name: str
    category: str
    feature_type: str
    source_tables: str
    temporal_rule: str
    rationale: str


FEATURE_DOCUMENTATION: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        "code_module",
        "Course Context",
        "categorical",
        "studentInfo",
        "Static at enrollment",
        "Captures subject difficulty, grading structure, and assessment load differences across modules (AAA–GGG).",
    ),
    FeatureSpec(
        "presentation_semester",
        "Course Context",
        "categorical",
        "studentInfo (derived from code_presentation)",
        "Static at enrollment",
        "Captures February ('B') vs October ('J') intake differences without leaking cohort-year strings.",
    ),
    FeatureSpec(
        "module_presentation_length",
        "Course Context",
        "numeric",
        "courses",
        "Static at enrollment",
        "Planned duration of the course presentation in days.",
    ),
    FeatureSpec(
        "gender",
        "Demographics",
        "categorical",
        "studentInfo",
        "Static at enrollment",
        "Demographic context factor included for cohort fairness and baseline modeling.",
    ),
    FeatureSpec(
        "region",
        "Demographics",
        "categorical",
        "studentInfo",
        "Static at enrollment",
        "Geographic region during presentation; captures regional educational background variation.",
    ),
    FeatureSpec(
        "highest_education",
        "Academic Background",
        "categorical",
        "studentInfo",
        "Static at enrollment",
        "Entry qualification level strongly relates to academic preparedness.",
    ),
    FeatureSpec(
        "imd_band",
        "Demographics",
        "categorical",
        "studentInfo",
        "Static at enrollment",
        "Socioeconomic deprivation decile band (normalized formatting; missing handled via imputer).",
    ),
    FeatureSpec(
        "age_band",
        "Demographics",
        "categorical",
        "studentInfo",
        "Static at enrollment",
        "Age group (0-35, 35-55, 55<=) reflecting study maturity and external commitments.",
    ),
    FeatureSpec(
        "disability",
        "Demographics",
        "categorical",
        "studentInfo",
        "Static at enrollment",
        "Declared disability indicator useful for identifying support needs.",
    ),
    FeatureSpec(
        "num_of_prev_attempts",
        "Academic History",
        "numeric",
        "studentInfo",
        "Static at enrollment",
        "Prior attempts on the module; EDA showed pass/distinction drops sharply for repeat attempts.",
    ),
    FeatureSpec(
        "studied_credits",
        "Academic Workload",
        "numeric",
        "studentInfo",
        "Static at enrollment",
        "Total concurrent credit load indicating student academic workload.",
    ),
    FeatureSpec(
        "date_registration",
        "Registration",
        "numeric",
        "studentRegistration",
        "Masked to NaN if > cutoff_day",
        "Registration timing relative to course start; early vs last-minute enrollment signal.",
    ),
    FeatureSpec(
        "registered_early_days",
        "Registration",
        "numeric",
        "studentRegistration",
        "Derived from pre-cutoff registration",
        "Days registered ahead of Day 0 (0 if registered on/after Day 0).",
    ),
    FeatureSpec(
        "is_late_registration",
        "Registration",
        "numeric",
        "studentRegistration",
        "Derived from pre-cutoff registration",
        "Binary indicator (1 if registered on or after Day 0, else 0).",
    ),
    FeatureSpec(
        "scheduled_assessments_by_cutoff",
        "Assessment Participation",
        "numeric",
        "assessments",
        "assessments.date <= cutoff_day",
        "Number of module assessments due by the prediction cutoff (normalizes submission opportunity).",
    ),
    FeatureSpec(
        "assessments_submitted_by_cutoff",
        "Assessment Participation",
        "numeric",
        "studentAssessment",
        "date_submitted <= cutoff_day",
        "Count of assessments submitted on or before cutoff_day; non-submission is a primary withdrawal/fail signal.",
    ),
    FeatureSpec(
        "assessment_completion_rate",
        "Assessment Participation",
        "numeric",
        "studentAssessment + assessments",
        "Submissions <= cutoff_day / scheduled <= cutoff_day",
        "Ratio of completed early assessments to scheduled assessments due by cutoff_day.",
    ),
    FeatureSpec(
        "mean_score_by_cutoff",
        "Assessment Performance",
        "numeric",
        "studentAssessment",
        "date_submitted <= cutoff_day",
        "Average score across early assessments; directly measures early academic mastery.",
    ),
    FeatureSpec(
        "min_score_by_cutoff",
        "Assessment Performance",
        "numeric",
        "studentAssessment",
        "date_submitted <= cutoff_day",
        "Minimum early assessment score; captures early academic struggle.",
    ),
    FeatureSpec(
        "max_score_by_cutoff",
        "Assessment Performance",
        "numeric",
        "studentAssessment",
        "date_submitted <= cutoff_day",
        "Maximum early assessment score; distinguishes high-achieving potential.",
    ),
    FeatureSpec(
        "has_submitted_assessment",
        "Assessment Participation",
        "numeric",
        "studentAssessment",
        "date_submitted <= cutoff_day",
        "Binary indicator (1 if >=1 assessment submitted by cutoff_day, else 0).",
    ),
    FeatureSpec(
        "mean_submission_delay_days",
        "Assessment Participation",
        "numeric",
        "studentAssessment + assessments",
        "date_submitted <= cutoff_day & assessments.date <= cutoff_day",
        "Average (date_submitted - due_date); negative values indicate proactive early submission.",
    ),
    FeatureSpec(
        "banked_assessments_count",
        "Assessment Participation",
        "numeric",
        "studentAssessment",
        "date_submitted <= cutoff_day",
        "Count of credit-transferred (banked) assessments before cutoff_day.",
    ),
    FeatureSpec(
        "vle_total_clicks",
        "VLE Engagement",
        "numeric",
        "studentVle",
        "studentVle.date <= cutoff_day",
        "Cumulative VLE clicks up to cutoff_day; EDA shows stark separation across outcomes.",
    ),
    FeatureSpec(
        "vle_active_days",
        "VLE Engagement",
        "numeric",
        "studentVle",
        "studentVle.date <= cutoff_day",
        "Distinct active days in VLE up to cutoff_day; measures study consistency.",
    ),
    FeatureSpec(
        "vle_avg_clicks_per_active_day",
        "VLE Engagement",
        "numeric",
        "studentVle",
        "studentVle.date <= cutoff_day",
        "Engagement intensity per active study day.",
    ),
    FeatureSpec(
        "vle_unique_sites_visited",
        "VLE Engagement",
        "numeric",
        "studentVle",
        "studentVle.date <= cutoff_day",
        "Breadth of distinct learning resources accessed by cutoff_day.",
    ),
    FeatureSpec(
        "vle_pre_start_clicks",
        "VLE Engagement",
        "numeric",
        "studentVle",
        "studentVle.date < 0 and <= cutoff_day",
        "Pre-semester onboarding clicks before Day 0.",
    ),
    FeatureSpec(
        "vle_last_active_day",
        "VLE Engagement",
        "numeric",
        "studentVle",
        "studentVle.date <= cutoff_day",
        "Most recent active VLE day up to cutoff_day (recency of engagement).",
    ),
    FeatureSpec(
        "vle_days_since_last_activity",
        "VLE Engagement",
        "numeric",
        "studentVle",
        "cutoff_day - max(date <= cutoff_day)",
        "Inactivity gap before cutoff_day; rising inactivity precedes disengagement.",
    ),
    FeatureSpec(
        "has_vle_activity",
        "VLE Engagement",
        "numeric",
        "studentVle",
        "studentVle.date <= cutoff_day",
        "Binary indicator (1 if any VLE click recorded by cutoff_day, else 0).",
    ),
    FeatureSpec(
        "vle_clicks_oucontent",
        "VLE Engagement",
        "numeric",
        "studentVle + vle",
        "studentVle.date <= cutoff_day",
        "Clicks on core course content materials ('oucontent') by cutoff_day.",
    ),
    FeatureSpec(
        "vle_clicks_forumng",
        "VLE Engagement",
        "numeric",
        "studentVle + vle",
        "studentVle.date <= cutoff_day",
        "Clicks on course discussion forums ('forumng') by cutoff_day.",
    ),
    FeatureSpec(
        "vle_clicks_quiz",
        "VLE Engagement",
        "numeric",
        "studentVle + vle",
        "studentVle.date <= cutoff_day",
        "Clicks on formative/practice quizzes ('quiz') by cutoff_day.",
    ),
    FeatureSpec(
        "vle_clicks_homepage",
        "VLE Engagement",
        "numeric",
        "studentVle + vle",
        "studentVle.date <= cutoff_day",
        "Clicks on module homepage ('homepage') by cutoff_day.",
    ),
    FeatureSpec(
        "vle_clicks_subpage",
        "VLE Engagement",
        "numeric",
        "studentVle + vle",
        "studentVle.date <= cutoff_day",
        "Clicks on module subpages ('subpage') by cutoff_day.",
    ),
)

CATEGORICAL_FEATURES: tuple[str, ...] = tuple(
    spec.name for spec in FEATURE_DOCUMENTATION if spec.feature_type == "categorical"
)
NUMERIC_FEATURES: tuple[str, ...] = tuple(
    spec.name for spec in FEATURE_DOCUMENTATION if spec.feature_type == "numeric"
)
ALL_MODEL_FEATURES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_DOCUMENTATION)


def get_feature_documentation_df() -> pd.DataFrame:
    """Return the complete documented feature catalog as a DataFrame."""
    return pd.DataFrame(
        [
            {
                "feature": spec.name,
                "category": spec.category,
                "type": spec.feature_type,
                "source_tables": spec.source_tables,
                "temporal_rule": spec.temporal_rule,
                "rationale": spec.rationale,
            }
            for spec in FEATURE_DOCUMENTATION
        ]
    )


def _normalize_imd_band(series: pd.Series) -> pd.Series:
    """Standardize OULAD '10-20' typo to '10-20%' while preserving NaNs."""
    return series.map(lambda val: "10-20%" if val == "10-20" else val)


def _build_assessment_features(
    assessments: pd.DataFrame,
    student_assessment: pd.DataFrame,
    cutoff_day: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute scheduled and submitted assessment features strictly <= cutoff_day."""
    due_by_cutoff = assessments[
        assessments["date"].notna() & (assessments["date"] <= cutoff_day)
    ]
    scheduled_counts = (
        due_by_cutoff.groupby(["code_module", "code_presentation"], as_index=False)
        .agg(scheduled_assessments_by_cutoff=("id_assessment", "count"))
    )

    # Filter submissions strictly by date_submitted <= cutoff_day
    sa_pre_cutoff = student_assessment[
        student_assessment["date_submitted"].notna()
        & (student_assessment["date_submitted"] <= cutoff_day)
    ].copy()

    sa_joined = sa_pre_cutoff.merge(
        assessments[["id_assessment", "code_module", "code_presentation", "date"]],
        on="id_assessment",
        how="left",
    )
    sa_joined["submission_delay_days"] = np.where(
        sa_joined["date"].notna() & (sa_joined["date"] <= cutoff_day),
        sa_joined["date_submitted"] - sa_joined["date"],
        np.nan,
    )

    sa_agg = (
        sa_joined.groupby(["code_module", "code_presentation", "id_student"], as_index=False)
        .agg(
            assessments_submitted_by_cutoff=("id_assessment", "count"),
            mean_score_by_cutoff=("score", "mean"),
            min_score_by_cutoff=("score", "min"),
            max_score_by_cutoff=("score", "max"),
            mean_submission_delay_days=("submission_delay_days", "mean"),
            banked_assessments_count=("is_banked", "sum"),
        )
    )
    return scheduled_counts, sa_agg


def _build_vle_features(
    student_vle: pd.DataFrame,
    vle: pd.DataFrame,
    cutoff_day: int,
) -> pd.DataFrame:
    """Compute cumulative and activity-type VLE features strictly <= cutoff_day."""
    vle_pre = student_vle[
        student_vle["date"].notna() & (student_vle["date"] <= cutoff_day)
    ]

    if vle_pre.empty:
        empty_cols: dict[str, Any] = {
            "code_module": pd.Series(dtype=str),
            "code_presentation": pd.Series(dtype=str),
            "id_student": pd.Series(dtype=int),
            "vle_total_clicks": pd.Series(dtype=int),
            "vle_active_days": pd.Series(dtype=int),
            "vle_unique_sites_visited": pd.Series(dtype=int),
            "vle_last_active_day": pd.Series(dtype=float),
            "vle_pre_start_clicks": pd.Series(dtype=int),
        }
        for act in TOP_VLE_ACTIVITIES:
            empty_cols[f"vle_clicks_{act}"] = pd.Series(dtype=int)
        return pd.DataFrame(empty_cols)

    vle_agg = (
        vle_pre.groupby(["code_module", "code_presentation", "id_student"], as_index=False)
        .agg(
            vle_total_clicks=("sum_click", "sum"),
            vle_active_days=("date", "nunique"),
            vle_unique_sites_visited=("id_site", "nunique"),
            vle_last_active_day=("date", "max"),
        )
    )

    pre_start = (
        vle_pre[vle_pre["date"] < 0]
        .groupby(["code_module", "code_presentation", "id_student"], as_index=False)
        .agg(vle_pre_start_clicks=("sum_click", "sum"))
    )
    vle_agg = vle_agg.merge(
        pre_start, on=["code_module", "code_presentation", "id_student"], how="left"
    )
    vle_agg["vle_pre_start_clicks"] = (
        vle_agg["vle_pre_start_clicks"].fillna(0).astype(int)
    )

    # Aggregate clicks by site first (much smaller than raw 10M-row table)
    student_site_clicks = (
        vle_pre.groupby(
            ["code_module", "code_presentation", "id_student", "id_site"],
            as_index=False,
        )
        .agg(clicks=("sum_click", "sum"))
    )
    vle_types = vle[
        vle["activity_type"].isin(TOP_VLE_ACTIVITIES)
    ][["id_site", "code_module", "code_presentation", "activity_type"]]

    typed_clicks = student_site_clicks.merge(
        vle_types,
        on=["id_site", "code_module", "code_presentation"],
        how="inner",
    )

    if not typed_clicks.empty:
        pivoted = (
            typed_clicks.groupby(
                ["code_module", "code_presentation", "id_student", "activity_type"]
            )["clicks"]
            .sum()
            .unstack(fill_value=0)
            .reset_index()
        )
        rename_map = {
            act: f"vle_clicks_{act}"
            for act in TOP_VLE_ACTIVITIES
            if act in pivoted.columns
        }
        pivoted = pivoted.rename(columns=rename_map)
        vle_agg = vle_agg.merge(
            pivoted,
            on=["code_module", "code_presentation", "id_student"],
            how="left",
        )

    for act in TOP_VLE_ACTIVITIES:
        col_name = f"vle_clicks_{act}"
        if col_name not in vle_agg.columns:
            vle_agg[col_name] = 0
        else:
            vle_agg[col_name] = vle_agg[col_name].fillna(0).astype(int)

    return vle_agg


def build_feature_dataset(
    tables: dict[str, pd.DataFrame],
    cutoff_day: int = DEFAULT_CUTOFF_DAY,
) -> pd.DataFrame:
    """Join OULAD tables and engineer leakage-free features up to ``cutoff_day``.

    The returned DataFrame contains ``code_presentation`` (for time-aware train/test
    splitting), ``final_result`` (target), and the documented ``ALL_MODEL_FEATURES``.
    Student/assessment/site IDs and ``date_unregistration`` are excluded.

    Args:
        tables: Dictionary of OULAD DataFrames from ``load_all_oulad_tables()``.
        cutoff_day: Prediction checkpoint in days relative to presentation start.

    Returns:
        Enrollment-level feature DataFrame ready for temporal splitting.
    """
    required = {
        "courses",
        "assessments",
        "vle",
        "studentInfo",
        "studentRegistration",
        "studentAssessment",
        "studentVle",
    }
    missing = sorted(required - set(tables.keys()))
    if missing:
        raise ValueError(
            f"Missing required OULAD tables for feature engineering: {', '.join(missing)}"
        )
    if cutoff_day < 0:
        raise ValueError("cutoff_day must be non-negative.")

    base = tables["studentInfo"][
        [
            "code_module",
            "code_presentation",
            "id_student",
            "gender",
            "region",
            "highest_education",
            "imd_band",
            "age_band",
            "num_of_prev_attempts",
            "studied_credits",
            "disability",
            TARGET_COLUMN,
        ]
    ].copy()

    base["imd_band"] = _normalize_imd_band(base["imd_band"])
    base["presentation_semester"] = base["code_presentation"].astype(str).str[-1]

    # Join course length
    base = base.merge(
        tables["courses"][["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left",
    )

    # Join registration date ONLY (strictly drop date_unregistration to prevent leakage)
    reg = tables["studentRegistration"][
        ["code_module", "code_presentation", "id_student", "date_registration"]
    ].copy()
    reg["date_registration"] = reg["date_registration"].where(
        reg["date_registration"] <= cutoff_day, np.nan
    )
    base = base.merge(
        reg,
        on=["code_module", "code_presentation", "id_student"],
        how="left",
    )
    base["registered_early_days"] = np.where(
        base["date_registration"].notna(),
        np.maximum(0.0, -base["date_registration"]),
        np.nan,
    )
    base["is_late_registration"] = np.where(
        base["date_registration"].notna() & (base["date_registration"] >= 0),
        1,
        0,
    )

    # Join pre-cutoff assessment features
    scheduled_counts, sa_agg = _build_assessment_features(
        tables["assessments"], tables["studentAssessment"], cutoff_day=cutoff_day
    )
    base = base.merge(
        scheduled_counts, on=["code_module", "code_presentation"], how="left"
    )
    base["scheduled_assessments_by_cutoff"] = (
        base["scheduled_assessments_by_cutoff"].fillna(0).astype(int)
    )
    base = base.merge(
        sa_agg, on=["code_module", "code_presentation", "id_student"], how="left"
    )
    base["assessments_submitted_by_cutoff"] = (
        base["assessments_submitted_by_cutoff"].fillna(0).astype(int)
    )
    base["banked_assessments_count"] = (
        base["banked_assessments_count"].fillna(0).astype(int)
    )
    base["has_submitted_assessment"] = (
        base["assessments_submitted_by_cutoff"] > 0
    ).astype(int)
    base["assessment_completion_rate"] = np.where(
        base["scheduled_assessments_by_cutoff"] > 0,
        base["assessments_submitted_by_cutoff"] / base["scheduled_assessments_by_cutoff"],
        0.0,
    )

    # Join pre-cutoff VLE features
    vle_agg = _build_vle_features(
        tables["studentVle"], tables["vle"], cutoff_day=cutoff_day
    )
    base = base.merge(
        vle_agg, on=["code_module", "code_presentation", "id_student"], how="left"
    )

    zero_fill_vle_cols = [
        "vle_total_clicks",
        "vle_active_days",
        "vle_unique_sites_visited",
        "vle_pre_start_clicks",
        *[f"vle_clicks_{act}" for act in TOP_VLE_ACTIVITIES],
    ]
    for col in zero_fill_vle_cols:
        base[col] = base[col].fillna(0).astype(int)

    base["has_vle_activity"] = (base["vle_total_clicks"] > 0).astype(int)
    base["vle_avg_clicks_per_active_day"] = np.where(
        base["vle_active_days"] > 0,
        base["vle_total_clicks"] / base["vle_active_days"],
        0.0,
    )
    base["vle_days_since_last_activity"] = np.where(
        base["vle_last_active_day"].notna(),
        cutoff_day - base["vle_last_active_day"],
        np.nan,
    )

    # Drop student identifier explicitly so it cannot be memorized
    ordered_cols = ["code_presentation", *ALL_MODEL_FEATURES, TARGET_COLUMN]
    return base[ordered_cols].copy()
