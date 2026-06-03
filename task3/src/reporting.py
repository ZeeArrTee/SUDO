from __future__ import annotations

from pathlib import Path

import pandas as pd


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    display = df.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
        else:
            display[column] = display[column].astype(str)
    lines = [
        "| " + " | ".join(display.columns) + " |",
        "| " + " | ".join(["---"] * len(display.columns)) + " |",
    ]
    for row in display.values.tolist():
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_methodology(output_dir: Path, metrics: pd.DataFrame, course_profiles: pd.DataFrame) -> None:
    lines = [
        "# Task 3 Methodology Writeup: Course Recommendation Engine",
        "",
        "## Objective",
        "",
        "The recommender suggests the top 3 next-semester modules for each student. The primary user is the student, with advisor-readable explanations included so staff can review or discuss the recommendation.",
        "",
        "## Data Preparation",
        "",
        "The implementation builds one row per student-course enrollment from OULAD. It combines static student profile fields, course metadata, full-course VLE engagement aggregates, assessment behavior, and final result. Successful completion is defined as Pass or Distinction.",
        "",
        "## Approach A: Content-Based Recommendation",
        "",
        "The content-based model creates profiles of students who completed each module successfully. A target student's prior course history is encoded with the same numeric and categorical preprocessing, then compared with each course profile using cosine similarity. This supports recommendations even when similar-student outcome history is sparse.",
        "",
        "## Approach B: Collaborative Filtering",
        "",
        "The collaborative model builds a student-module matrix where successful completion is 1 and unsuccessful or unseen modules are 0. It uses user-user cosine similarity and scores unseen modules by the weighted success rate among similar students.",
        "",
        "## Cold Start",
        "",
        "For students without usable course history, the system falls back to smoothed historical module success rates. Smoothing prevents small modules from being over-recommended due to noisy pass rates.",
        "",
        "## Hybrid Ranking and Final Method Selection",
        "",
        "A hybrid scorer is evaluated by blending normalized content score, collaborative score, and adjusted historical success rate using weights 45%, 45%, and 10%. The final recommendation file then uses the best evaluated method by hit-rate@3 instead of forcing a lower-performing blend.",
        "",
        "## Evaluation",
        "",
        "Evaluation uses a student-level holdout: for students with multiple modules and at least one successful completion, the latest successful module is hidden. The recommender is trained on the remaining history and receives credit if the held-out module appears in the top 3.",
        "",
        markdown_table(metrics),
        "",
        "## Course Profiles",
        "",
        markdown_table(course_profiles.head(10)),
        "",
        "## Product Output",
        "",
        "Each recommendation includes student ID, module, selected method, recommendation score, adjusted success rate, and an explanation field. The output is designed to support a student-facing recommendation surface with advisor review.",
    ]
    (output_dir / "TASK3_RECOMMENDATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_outputs(
    output_dir: Path,
    history: pd.DataFrame,
    course_profiles: pd.DataFrame,
    recommendations: pd.DataFrame,
    cold_start: pd.DataFrame,
    metrics: pd.DataFrame,
    eval_detail: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    history.to_csv(output_dir / "task3_student_course_history.csv", index=False)
    course_profiles.to_csv(output_dir / "task3_course_profiles.csv", index=False)
    recommendations.to_csv(output_dir / "task3_recommendations.csv", index=False)
    cold_start.to_csv(output_dir / "task3_cold_start_recommendations.csv", index=False)
    metrics.to_csv(output_dir / "task3_evaluation_metrics.csv", index=False)
    eval_detail.to_csv(output_dir / "task3_holdout_evaluation_detail.csv", index=False)
    write_methodology(output_dir, metrics, course_profiles)
