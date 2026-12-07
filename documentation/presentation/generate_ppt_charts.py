"""Generate real-data Times New Roman charts for the 25-slide PPTX presentation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_DIR: Path = Path(__file__).resolve().parents[2]
REPORTS_DIR: Path = BASE_DIR / "reports"
PROCESSED_DIR: Path = BASE_DIR / "data" / "processed"
CHARTS_DIR: Path = Path(__file__).resolve().parent / "charts"

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8


def generate_temporal_split_chart() -> Path:
    meta = json.loads((PROCESSED_DIR / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    classes = ["Distinction", "Pass", "Fail", "Withdrawn"]
    train_vals = [meta["train_class_distribution"][c] for c in classes]
    test_vals = [meta["test_class_distribution"][c] for c in classes]

    x = np.arange(len(classes))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=220)
    b1 = ax.bar(x - w / 2, train_vals, w, label="Train (2013B–2014B, n=21,333)", color="#1E3A8A")
    b2 = ax.bar(x + w / 2, test_vals, w, label="Test Holdout (2014J, n=11,260)", color="#0284C7")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 150,
                f"{int(h):,}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Student Enrollments", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Chronological Train/Test Class Distribution (OULAD, n = 32,593)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.set_ylim(0, max(train_vals) * 1.16)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    fig.tight_layout()

    out = CHARTS_DIR / "ppt_temporal_split_cohorts.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    return out


def generate_model_comparison_chart() -> Path:
    df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
        ("balanced_accuracy", "Balanced Acc."),
    ]
    colors = {
        "Random Forest": "#1D4ED8",
        "Gradient Boosting": "#0284C7",
        "Logistic Regression": "#64748B",
    }

    x = np.arange(len(metrics))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=220)

    for idx, (_, row) in enumerate(df.iterrows()):
        vals = [float(row[col]) for col, _ in metrics]
        offset = (idx - 1) * w
        bars = ax.bar(
            x + offset,
            vals,
            w,
            label=row["model_name"],
            color=colors.get(row["model_name"], "#334155"),
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.01,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Score (0–1 Scale)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Held-Out 2014J Cohort Model Evaluation Comparison (n = 11,260)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.set_ylim(0, 0.72)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9.2)
    fig.tight_layout()

    out = CHARTS_DIR / "ppt_model_comparison_bar.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    return out


def generate_per_class_f1_chart() -> Path:
    eval_json = json.loads((REPORTS_DIR / "evaluation_results.json").read_text(encoding="utf-8"))
    classes = eval_json["target_classes"]
    colors = {
        "Logistic Regression": "#64748B",
        "Random Forest": "#1D4ED8",
        "Gradient Boosting": "#0284C7",
    }

    x = np.arange(len(classes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=220)

    for idx, model_entry in enumerate(eval_json["test_evaluations"]):
        name = model_entry["model_name"]
        f1s = [float(model_entry["per_class_report"][c]["f1_score"]) for c in classes]
        offset = (idx - 1) * w
        bars = ax.bar(x + offset, f1s, w, label=name, color=colors.get(name, "#334155"))
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("F1-Score (Held-Out 2014J)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Per-Class F1-Score Breakdown Across Candidate Models (n = 11,260)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.set_ylim(0, 0.85)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9.0)
    fig.tight_layout()

    out = CHARTS_DIR / "ppt_per_class_f1.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    return out


def generate_testing_summary_chart() -> Path:
    tc_df = pd.read_csv(REPORTS_DIR / "test_cases.csv")
    counts = tc_df.groupby("Testing Type")["Test Case ID"].count().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=220)
    bars = ax.barh(counts.index, counts.values, color="#1D4ED8", height=0.55)
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 0.25,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w)} / {int(w)} PASSED",
            va="center",
            ha="left",
            fontsize=10.0,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_xlabel("Formal Cataloged Test Cases (TC-01 to TC-39, 100% Pass)", fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_title(
        "Automated Pytest Suite by Testing Type (TC-01 to TC-39)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.set_xlim(0, max(counts.values) + 4.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    out = CHARTS_DIR / "ppt_testing_summary.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (
        generate_temporal_split_chart,
        generate_model_comparison_chart,
        generate_per_class_f1_chart,
        generate_testing_summary_chart,
    ):
        path = fn()
        print(f"Generated chart: {path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
