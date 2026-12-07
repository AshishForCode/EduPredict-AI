"""Exploratory Data Analysis (EDA) computations and figure exports for OULAD.

All calculations operate on actual OULAD dataset tables without modifying raw
CSV files. Student and assessment identifiers are used strictly as relational
join keys and are never treated as predictive features. Correlation matrices
describe statistical associations only and must not be interpreted causally.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import APP_CONFIG  # noqa: E402

OUTCOME_ORDER: tuple[str, ...] = ("Distinction", "Pass", "Fail", "Withdrawn")
OUTCOME_COLORS: dict[str, str] = {
    "Distinction": "#1f77b4",
    "Pass": "#2ca02c",
    "Fail": "#ff7f0e",
    "Withdrawn": "#d62728",
}

# Explicit non-ID, non-future-unregistration numeric columns for descriptive EDA
NUMERIC_CORRELATION_COLUMNS: tuple[str, ...] = (
    "studied_credits",
    "num_of_prev_attempts",
    "date_registration",
    "assessments_submitted",
    "mean_score",
    "total_clicks",
    "active_days",
)


@dataclass
class EDAResults:
    """Structured container holding all computed OULAD EDA tables and metrics."""

    student_frame: pd.DataFrame
    demographics: dict[str, pd.DataFrame]
    unique_students: int
    total_enrollments: int
    final_results: pd.DataFrame
    module_counts: pd.DataFrame
    presentation_counts: pd.DataFrame
    module_presentation_counts: pd.DataFrame
    courses_summary: pd.DataFrame
    registration_stats: dict[str, Any]
    unregistration_stats: dict[str, Any]
    assessment_joined: pd.DataFrame
    assessment_score_stats: pd.DataFrame
    participation_counts: pd.DataFrame
    participation_by_type: pd.DataFrame
    vle_activity_clicks: pd.DataFrame
    vle_engagement_by_outcome: pd.DataFrame
    prev_attempts_vs_outcome: pd.DataFrame
    prev_attempts_pct: pd.DataFrame
    assessment_vs_outcome: pd.DataFrame
    correlation_matrix: pd.DataFrame
    correlation_sample_size: int
    missing_patterns: pd.DataFrame
    saved_figures: list[Path]


def build_student_eda_frame(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Construct an enrollment-level analytical table keyed by module, presentation, student.

    Note: ``id_student`` is retained solely as an entity count/join identifier
    and is excluded from feature correlations. ``date_unregistration`` is kept
    for retrospective registration-pattern analysis only and flagged as target
    leakage for predictive modeling.
    """
    required = {"studentInfo", "studentRegistration", "studentAssessment", "assessments", "studentVle"}
    missing = sorted(required - set(tables.keys()))
    if missing:
        raise ValueError(f"Missing required OULAD tables for EDA: {', '.join(missing)}")

    student_info = tables["studentInfo"].copy()
    student_reg = tables["studentRegistration"][
        ["code_module", "code_presentation", "id_student", "date_registration", "date_unregistration"]
    ]

    eda_df = student_info.merge(
        student_reg,
        on=["code_module", "code_presentation", "id_student"],
        how="left",
    )

    # Join studentAssessment -> assessments so multi-module students map cleanly
    # to the right (code_module, code_presentation).
    sa_joined = tables["studentAssessment"].merge(
        tables["assessments"][["id_assessment", "code_module", "code_presentation", "assessment_type", "date", "weight"]],
        on="id_assessment",
        how="left",
    )
    sa_agg = (
        sa_joined.groupby(["code_module", "code_presentation", "id_student"], as_index=False)
        .agg(
            assessments_submitted=("id_assessment", "count"),
            scored_assessments=("score", "count"),
            mean_score=("score", "mean"),
        )
    )
    eda_df = eda_df.merge(
        sa_agg,
        on=["code_module", "code_presentation", "id_student"],
        how="left",
    )
    eda_df["assessments_submitted"] = eda_df["assessments_submitted"].fillna(0).astype(int)
    eda_df["scored_assessments"] = eda_df["scored_assessments"].fillna(0).astype(int)

    # Aggregate VLE clickstream logs at enrollment grain
    vle_agg = (
        tables["studentVle"]
        .groupby(["code_module", "code_presentation", "id_student"], as_index=False)
        .agg(
            total_clicks=("sum_click", "sum"),
            active_days=("date", "nunique"),
            vle_log_entries=("sum_click", "count"),
        )
    )
    eda_df = eda_df.merge(
        vle_agg,
        on=["code_module", "code_presentation", "id_student"],
        how="left",
    )
    eda_df["total_clicks"] = eda_df["total_clicks"].fillna(0).astype(int)
    eda_df["active_days"] = eda_df["active_days"].fillna(0).astype(int)
    eda_df["vle_log_entries"] = eda_df["vle_log_entries"].fillna(0).astype(int)

    return eda_df


def _value_counts_table(series: pd.Series, column_label: str) -> pd.DataFrame:
    """Compute exact counts and percentages including missing values."""
    total = len(series)
    counts = series.fillna("Missing").astype(str).value_counts(dropna=False)
    df = counts.rename_axis(column_label).reset_index(name="count")
    df["percentage"] = (df["count"] / total * 100.0).round(2) if total > 0 else 0.0
    return df


def analyze_demographics(student_info: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute frequency tables for demographic columns in studentInfo."""
    demographic_cols = (
        "gender",
        "age_band",
        "region",
        "highest_education",
        "imd_band",
        "disability",
    )
    return {col: _value_counts_table(student_info[col], col) for col in demographic_cols}


def analyze_final_results(student_info: pd.DataFrame) -> pd.DataFrame:
    """Compute distribution of final academic outcomes."""
    df = _value_counts_table(student_info["final_result"], "final_result")
    order_map = {label: idx for idx, label in enumerate(OUTCOME_ORDER)}
    df["_sort"] = df["final_result"].map(lambda val: order_map.get(val, 99))
    return df.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)


def analyze_courses_and_presentations(
    courses: pd.DataFrame, student_info: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute module, presentation, and course-length enrollment distributions."""
    total = len(student_info)
    module_counts = _value_counts_table(student_info["code_module"], "code_module").sort_values(
        "code_module"
    ).reset_index(drop=True)
    presentation_counts = _value_counts_table(
        student_info["code_presentation"], "code_presentation"
    ).sort_values("code_presentation").reset_index(drop=True)

    mp_counts = (
        student_info.groupby(["code_module", "code_presentation"], as_index=False)
        .agg(enrollments=("id_student", "count"))
    )
    mp_counts["percentage"] = (mp_counts["enrollments"] / total * 100.0).round(2) if total > 0 else 0.0
    courses_summary = courses.merge(
        mp_counts, on=["code_module", "code_presentation"], how="left"
    )
    courses_summary["enrollments"] = courses_summary["enrollments"].fillna(0).astype(int)
    return module_counts, presentation_counts, mp_counts, courses_summary


def analyze_registration_patterns(
    eda_df: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Summarize student registration and withdrawal timing patterns."""
    reg_valid = eda_df["date_registration"].dropna()
    reg_stats = {
        "n_valid": int(len(reg_valid)),
        "n_missing": int(eda_df["date_registration"].isna().sum()),
        "min_day": float(reg_valid.min()) if not reg_valid.empty else np.nan,
        "median_day": float(reg_valid.median()) if not reg_valid.empty else np.nan,
        "mean_day": round(float(reg_valid.mean()), 2) if not reg_valid.empty else np.nan,
        "max_day": float(reg_valid.max()) if not reg_valid.empty else np.nan,
        "registered_before_start": int((reg_valid < 0).sum()),
        "registered_on_or_after_start": int((reg_valid >= 0).sum()),
    }

    unreg_valid = eda_df["date_unregistration"].dropna()
    unreg_stats = {
        "n_valid": int(len(unreg_valid)),
        "n_completed_or_not_unregistered": int(eda_df["date_unregistration"].isna().sum()),
        "min_day": float(unreg_valid.min()) if not unreg_valid.empty else np.nan,
        "median_day": float(unreg_valid.median()) if not unreg_valid.empty else np.nan,
        "mean_day": round(float(unreg_valid.mean()), 2) if not unreg_valid.empty else np.nan,
        "max_day": float(unreg_valid.max()) if not unreg_valid.empty else np.nan,
        "unregistered_before_start": int((unreg_valid < 0).sum()),
    }
    return reg_stats, unreg_stats


def analyze_assessment_scores(
    student_assessment: pd.DataFrame, assessments: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join submissions to assessment metadata and compute score statistics."""
    joined = student_assessment.merge(
        assessments[["id_assessment", "code_module", "code_presentation", "assessment_type", "date", "weight"]],
        on="id_assessment",
        how="left",
    )
    joined["submission_delay_days"] = joined["date_submitted"] - joined["date"]

    scored = joined.dropna(subset=["score"])
    overall_row = {
        "assessment_type": "All Types",
        "submissions_n": int(len(scored)),
        "mean_score": round(float(scored["score"].mean()), 2),
        "median_score": round(float(scored["score"].median()), 2),
        "std_score": round(float(scored["score"].std()), 2),
        "below_40_pct": round(float((scored["score"] < 40).mean() * 100.0), 2),
    }

    rows = [overall_row]
    for atype, grp in scored.groupby("assessment_type"):
        rows.append(
            {
                "assessment_type": str(atype),
                "submissions_n": int(len(grp)),
                "mean_score": round(float(grp["score"].mean()), 2),
                "median_score": round(float(grp["score"].median()), 2),
                "std_score": round(float(grp["score"].std()), 2),
                "below_40_pct": round(float((grp["score"] < 40).mean() * 100.0), 2),
            }
        )
    return joined, pd.DataFrame(rows)


def analyze_assessment_participation(
    eda_df: pd.DataFrame, assessment_joined: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze assessment submission counts per enrollment and by assessment type."""
    total_enrollments = len(eda_df)
    part_counts = (
        eda_df["assessments_submitted"]
        .value_counts()
        .sort_index()
        .rename_axis("assessments_submitted")
        .reset_index(name="enrollment_count")
    )
    part_counts["percentage"] = (
        (part_counts["enrollment_count"] / total_enrollments) * 100.0
    ).round(2)

    by_type = (
        assessment_joined.groupby("assessment_type", as_index=False)
        .agg(
            submissions=("id_assessment", "count"),
            unique_students=("id_student", "nunique"),
            banked_count=("is_banked", "sum"),
            mean_delay_days=("submission_delay_days", "mean"),
        )
    )
    by_type["mean_delay_days"] = by_type["mean_delay_days"].round(2)
    return part_counts, by_type


def analyze_vle_engagement(
    student_vle: pd.DataFrame, vle: pd.DataFrame, eda_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute total clicks by VLE activity type and engagement across outcomes."""
    site_clicks = (
        student_vle.groupby(["id_site", "code_module", "code_presentation"], as_index=False)
        .agg(total_clicks=("sum_click", "sum"), log_entries=("sum_click", "count"))
    )
    site_with_type = site_clicks.merge(
        vle[["id_site", "code_module", "code_presentation", "activity_type"]],
        on=["id_site", "code_module", "code_presentation"],
        how="left",
    )
    activity_clicks = (
        site_with_type.groupby("activity_type", as_index=False)
        .agg(total_clicks=("total_clicks", "sum"), log_entries=("log_entries", "sum"))
        .sort_values("total_clicks", ascending=False)
        .reset_index(drop=True)
    )
    grand_clicks = activity_clicks["total_clicks"].sum()
    activity_clicks["click_share_pct"] = (
        (activity_clicks["total_clicks"] / grand_clicks) * 100.0
        if grand_clicks > 0
        else 0.0
    ).round(2)

    eng_by_outcome = (
        eda_df.groupby("final_result", as_index=False)
        .agg(
            enrollments_n=("id_student", "count"),
            zero_click_enrollments=("total_clicks", lambda s: int((s == 0).sum())),
            median_clicks=("total_clicks", "median"),
            mean_clicks=("total_clicks", "mean"),
            median_active_days=("active_days", "median"),
            mean_active_days=("active_days", "mean"),
        )
    )
    eng_by_outcome["mean_clicks"] = eng_by_outcome["mean_clicks"].round(1)
    eng_by_outcome["mean_active_days"] = eng_by_outcome["mean_active_days"].round(1)
    order_map = {label: idx for idx, label in enumerate(OUTCOME_ORDER)}
    eng_by_outcome["_sort"] = eng_by_outcome["final_result"].map(lambda v: order_map.get(v, 99))
    eng_by_outcome = eng_by_outcome.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)
    return activity_clicks, eng_by_outcome


def analyze_prev_attempts_vs_outcome(
    student_info: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare previous module attempt buckets against final academic outcome."""
    bucket = student_info["num_of_prev_attempts"].apply(
        lambda val: "3+" if val >= 3 else str(int(val))
    )
    counts = pd.crosstab(bucket, student_info["final_result"])
    cols = [col for col in OUTCOME_ORDER if col in counts.columns]
    counts = counts[cols]
    counts["Total (n)"] = counts.sum(axis=1)

    pct = counts[cols].div(counts["Total (n)"], axis=0).mul(100.0).round(2)
    pct["Total (n)"] = counts["Total (n)"]
    return counts.reset_index(names="prev_attempts"), pct.reset_index(names="prev_attempts")


def analyze_assessment_vs_outcome(
    eda_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Summarize assessment performance by final outcome and non-ID correlations."""
    summary = (
        eda_df.groupby("final_result", as_index=False)
        .agg(
            enrollments_n=("id_student", "count"),
            scored_enrollments_n=("mean_score", "count"),
            mean_of_mean_scores=("mean_score", "mean"),
            median_of_mean_scores=("mean_score", "median"),
            mean_submissions=("assessments_submitted", "mean"),
            median_submissions=("assessments_submitted", "median"),
        )
    )
    summary["mean_of_mean_scores"] = summary["mean_of_mean_scores"].round(2)
    summary["median_of_mean_scores"] = summary["median_of_mean_scores"].round(2)
    summary["mean_submissions"] = summary["mean_submissions"].round(2)
    order_map = {label: idx for idx, label in enumerate(OUTCOME_ORDER)}
    summary["_sort"] = summary["final_result"].map(lambda v: order_map.get(v, 99))
    summary = summary.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)

    corr_subset = eda_df[list(NUMERIC_CORRELATION_COLUMNS)].dropna()
    corr_matrix = corr_subset.corr().round(3)
    return summary, corr_matrix, int(len(corr_subset))


def analyze_missing_patterns(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize all columns containing missing values across loaded OULAD tables."""
    rows: list[dict[str, Any]] = []
    for table_name, df in sorted(tables.items()):
        total_rows = len(df)
        for col in df.columns:
            missing_count = int(df[col].isna().sum())
            if missing_count > 0:
                rows.append(
                    {
                        "table_name": table_name,
                        "column": str(col),
                        "table_rows": total_rows,
                        "missing_count": missing_count,
                        "missing_pct": round((missing_count / total_rows) * 100.0, 2)
                        if total_rows > 0
                        else 0.0,
                    }
                )
    missing_df = pd.DataFrame(rows)
    if not missing_df.empty:
        missing_df = missing_df.sort_values(
            "missing_pct", ascending=False
        ).reset_index(drop=True)
    return missing_df


def _save_figure(fig: plt.Figure, output_path: Path) -> Path:
    """Save a Matplotlib figure cleanly to disk and close it."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_eda_figures(
    results: EDAResults,
    output_dir: Path | str = APP_CONFIG.paths.screenshots_dir,
) -> list[Path]:
    """Generate and save all 10 Matplotlib EDA figures to documentation/screenshots/."""
    out_dir = Path(output_dir)
    saved: list[Path] = []
    n_enroll = results.total_enrollments

    # 1. Student demographic distribution
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    demo_specs = [
        ("gender", "Gender"),
        ("age_band", "Age Band"),
        ("highest_education", "Highest Education"),
        ("imd_band", "IMD Deprivation Band"),
    ]
    for ax, (col, label) in zip(axes.flat, demo_specs):
        df_demo = results.demographics[col].sort_values("count", ascending=True)
        ax.barh(df_demo[col], df_demo["count"], color="#3b7ddd")
        ax.set_title(f"{label} (n={n_enroll:,})")
        ax.set_xlabel("Enrollments")
    fig.suptitle(
        f"OULAD Student Demographic Distributions (n={n_enroll:,} enrollments)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    saved.append(_save_figure(fig, out_dir / "eda_01_demographics.png"))

    # 2. Final academic results (pie + bar)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fr = results.final_results
    colors = [OUTCOME_COLORS.get(val, "#7f7f7f") for val in fr["final_result"]]
    ax1.pie(
        fr["count"],
        labels=fr["final_result"],
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
    )
    ax1.set_title(f"Final Result Share (n={n_enroll:,})")
    ax2.bar(fr["final_result"], fr["count"], color=colors)
    ax2.set_title(f"Final Result Counts (n={n_enroll:,})")
    ax2.set_ylabel("Enrollments")
    for idx, val in enumerate(fr["count"]):
        ax2.text(idx, val + 200, f"{val:,}", ha="center", fontsize=9)
    fig.tight_layout()
    saved.append(_save_figure(fig, out_dir / "eda_02_final_results.png"))

    # 3. Course & presentation distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    mc = results.module_counts
    pc = results.presentation_counts
    ax1.bar(mc["code_module"], mc["count"], color="#2a9d8f")
    ax1.set_title(f"Enrollments by Module (n={n_enroll:,})")
    ax1.set_ylabel("Enrollments")
    ax2.bar(pc["code_presentation"], pc["count"], color="#264653")
    ax2.set_title(f"Enrollments by Presentation (n={n_enroll:,})")
    ax2.set_ylabel("Enrollments")
    fig.tight_layout()
    saved.append(_save_figure(fig, out_dir / "eda_03_courses_presentations.png"))

    # 4. Registration & unregistration patterns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    reg_days = results.student_frame["date_registration"].dropna()
    unreg_days = results.student_frame["date_unregistration"].dropna()
    ax1.hist(reg_days, bins=40, color="#457b9d", edgecolor="white")
    ax1.axvline(0, color="red", linestyle="--", label="Course Start (Day 0)")
    ax1.set_title(f"Registration Day Relative to Start (n={len(reg_days):,})")
    ax1.set_xlabel("Days Relative to Presentation Start")
    ax1.set_ylabel("Enrollments")
    ax1.legend()

    ax2.hist(unreg_days, bins=40, color="#e76f51", edgecolor="white")
    ax2.axvline(0, color="black", linestyle="--", label="Course Start (Day 0)")
    ax2.set_title(
        f"Unregistration Day (Withdrawn Cohort Only, n={len(unreg_days):,})\n"
        "[Leakage Warning: Future Post-Outcome Event]"
    )
    ax2.set_xlabel("Days Relative to Presentation Start")
    ax2.set_ylabel("Enrollments")
    ax2.legend()
    fig.tight_layout()
    saved.append(_save_figure(fig, out_dir / "eda_04_registration_patterns.png"))

    # 5. Assessment score distribution (histogram + boxplot by type)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    scored = results.assessment_joined.dropna(subset=["score"])
    ax1.hist(scored["score"], bins=25, color="#1d3557", edgecolor="white")
    ax1.axvline(40, color="red", linestyle="--", label="Fail Threshold (40)")
    ax1.set_title(f"Assessment Score Distribution (n={len(scored):,} submissions)")
    ax1.set_xlabel("Score (0–100)")
    ax1.set_ylabel("Submissions")
    ax1.legend()

    types = sorted(scored["assessment_type"].dropna().unique())
    box_data = [scored.loc[scored["assessment_type"] == t, "score"].to_numpy() for t in types]
    ax2.boxplot(box_data, tick_labels=types, showfliers=False)
    ax2.set_title(f"Score by Assessment Type (n={len(scored):,})")
    ax2.set_ylabel("Score (0–100)")
    fig.tight_layout()
    saved.append(_save_figure(fig, out_dir / "eda_05_assessment_scores.png"))

    # 6. Assessment participation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    part = results.participation_counts
    ax1.bar(part["assessments_submitted"].astype(str), part["enrollment_count"], color="#4ea8de")
    ax1.set_title(f"Assessments Submitted per Enrollment (n={n_enroll:,})")
    ax1.set_xlabel("Submitted Assessments Count")
    ax1.set_ylabel("Enrollments")
    ax1.tick_params(axis="x", rotation=45)

    p_type = results.participation_by_type
    ax2.bar(p_type["assessment_type"], p_type["submissions"], color="#5e60ce")
    ax2.set_title(f"Total Submissions by Type (n={int(p_type['submissions'].sum()):,})")
    ax2.set_ylabel("Submissions")
    fig.tight_layout()
    saved.append(_save_figure(fig, out_dir / "eda_06_assessment_participation.png"))

    # 7. Online learning engagement (VLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    top_vle = results.vle_activity_clicks.head(10).sort_values("total_clicks", ascending=True)
    ax1.barh(top_vle["activity_type"], top_vle["total_clicks"], color="#0077b6")
    ax1.set_title(
        f"Top 10 VLE Activity Types (Total Clicks = {int(results.vle_activity_clicks['total_clicks'].sum()):,})"
    )
    ax1.set_xlabel("Total Clicks")

    outcome_labels = [
        o for o in OUTCOME_ORDER if o in set(results.student_frame["final_result"].unique())
    ]
    click_boxes = [
        np.log1p(
            results.student_frame.loc[
                results.student_frame["final_result"] == o, "total_clicks"
            ].to_numpy()
        )
        for o in outcome_labels
    ]
    ax2.boxplot(click_boxes, tick_labels=outcome_labels, showfliers=False)
    ax2.set_title(f"Log(1 + Total Clicks) by Final Outcome (n={n_enroll:,})")
    ax2.set_ylabel("log1p(total_clicks)")
    fig.tight_layout()
    saved.append(_save_figure(fig, out_dir / "eda_07_vle_engagement.png"))

    # 8. Previous attempts vs final outcome
    fig, ax = plt.subplots(figsize=(9, 5))
    pct_df = results.prev_attempts_pct
    bottom = np.zeros(len(pct_df))
    x_labels = [
        f"{row['prev_attempts']} (n={int(row['Total (n)']):,})"
        for _, row in pct_df.iterrows()
    ]
    for outcome in OUTCOME_ORDER:
        if outcome in pct_df.columns:
            vals = pct_df[outcome].to_numpy()
            ax.bar(
                x_labels,
                vals,
                bottom=bottom,
                label=outcome,
                color=OUTCOME_COLORS.get(outcome),
            )
            bottom += vals
    ax.set_title(f"Final Academic Outcome Share by Previous Attempts (n={n_enroll:,})")
    ax.set_xlabel("Number of Previous Attempts")
    ax.set_ylabel("Percentage of Enrollments (%)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    saved.append(_save_figure(fig, out_dir / "eda_08_prev_attempts_vs_outcome.png"))

    # 9. Assessment performance vs outcome & Correlation heatmap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    scored_students = results.student_frame.dropna(subset=["mean_score"])
    score_boxes = [
        scored_students.loc[scored_students["final_result"] == o, "mean_score"].to_numpy()
        for o in outcome_labels
    ]
    ax1.boxplot(score_boxes, tick_labels=outcome_labels, showfliers=False)
    ax1.set_title(
        f"Mean Assessment Score by Final Outcome\n(Scored Enrollments n={len(scored_students):,})"
    )
    ax1.set_ylabel("Student Mean Score")

    corr = results.correlation_matrix
    im = ax2.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(corr.columns)), labels=corr.columns, rotation=45, ha="right")
    ax2.set_yticks(range(len(corr.index)), labels=corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax2.text(
                j,
                i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="black",
            )
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    ax2.set_title(
        f"Non-ID Numeric Correlation (n={results.correlation_sample_size:,})\n"
        "[Correlation != Causation]"
    )
    fig.tight_layout()
    saved.append(_save_figure(fig, out_dir / "eda_09_performance_and_correlation.png"))

    # 10. Missing value patterns
    fig, ax = plt.subplots(figsize=(10, 5))
    mp = results.missing_patterns
    if not mp.empty:
        mp_sorted = mp.sort_values("missing_pct", ascending=True)
        labels = [f"{r['table_name']}.{r['column']}" for _, r in mp_sorted.iterrows()]
        ax.barh(labels, mp_sorted["missing_pct"], color="#6d597a")
        ax.set_xlabel("Missing Values (%)")
        ax.set_title("Missing Value Patterns Across OULAD Tables")
        for idx, (_, r) in enumerate(mp_sorted.iterrows()):
            ax.text(
                r["missing_pct"] + 0.5,
                idx,
                f"{int(r['missing_count']):,} ({r['missing_pct']}%)",
                va="center",
                fontsize=8,
            )
    else:
        ax.text(0.5, 0.5, "No missing values detected.", ha="center", va="center")
    fig.tight_layout()
    saved.append(_save_figure(fig, out_dir / "eda_10_missing_patterns.png"))

    return saved


def run_full_eda(
    tables: dict[str, pd.DataFrame],
    save_figures: bool = True,
    screenshots_dir: Path | str = APP_CONFIG.paths.screenshots_dir,
) -> EDAResults:
    """Execute all 10 OULAD EDA analyses and optionally export PNG figures."""
    eda_df = build_student_eda_frame(tables)
    student_info = tables["studentInfo"]

    demographics = analyze_demographics(student_info)
    final_results = analyze_final_results(student_info)
    module_counts, presentation_counts, mp_counts, courses_summary = (
        analyze_courses_and_presentations(tables["courses"], student_info)
    )
    reg_stats, unreg_stats = analyze_registration_patterns(eda_df)
    assessment_joined, assessment_score_stats = analyze_assessment_scores(
        tables["studentAssessment"], tables["assessments"]
    )
    part_counts, part_by_type = analyze_assessment_participation(
        eda_df, assessment_joined
    )
    vle_activity_clicks, vle_eng_outcome = analyze_vle_engagement(
        tables["studentVle"], tables["vle"], eda_df
    )
    prev_counts, prev_pct = analyze_prev_attempts_vs_outcome(student_info)
    assess_outcome, corr_matrix, corr_n = analyze_assessment_vs_outcome(eda_df)
    missing_patterns = analyze_missing_patterns(tables)

    results = EDAResults(
        student_frame=eda_df,
        demographics=demographics,
        unique_students=int(student_info["id_student"].nunique()),
        total_enrollments=int(len(student_info)),
        final_results=final_results,
        module_counts=module_counts,
        presentation_counts=presentation_counts,
        module_presentation_counts=mp_counts,
        courses_summary=courses_summary,
        registration_stats=reg_stats,
        unregistration_stats=unreg_stats,
        assessment_joined=assessment_joined,
        assessment_score_stats=assessment_score_stats,
        participation_counts=part_counts,
        participation_by_type=part_by_type,
        vle_activity_clicks=vle_activity_clicks,
        vle_engagement_by_outcome=vle_eng_outcome,
        prev_attempts_vs_outcome=prev_counts,
        prev_attempts_pct=prev_pct,
        assessment_vs_outcome=assess_outcome,
        correlation_matrix=corr_matrix,
        correlation_sample_size=corr_n,
        missing_patterns=missing_patterns,
        saved_figures=[],
    )

    if save_figures:
        results.saved_figures = generate_eda_figures(results, screenshots_dir)

    return results
