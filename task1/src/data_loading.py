from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import COURSE_KEYS, KEYS


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    df = pd.read_csv(path, **kwargs)
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed") or str(c) == ""]
    return df.drop(columns=unnamed, errors="ignore")


def week_from_day(day: pd.Series) -> pd.Series:
    return np.floor(pd.to_numeric(day, errors="coerce").fillna(0).clip(lower=0) / 7).astype(int)


def build_student_week_grid(data_dir: Path) -> pd.DataFrame:
    info = read_csv(data_dir / "studentInfo.csv")
    courses = read_csv(data_dir / "courses.csv")
    courses["module_presentation_length"] = pd.to_numeric(
        courses["module_presentation_length"], errors="coerce"
    )
    info = info.merge(courses, on=COURSE_KEYS, how="left")
    info["max_week"] = np.ceil(info["module_presentation_length"].fillna(280) / 7).astype(int)

    rows = []
    for row in info[KEYS + ["final_result", "max_week"]].itertuples(index=False):
        rows.append(
            pd.DataFrame(
                {
                    "code_module": row.code_module,
                    "code_presentation": row.code_presentation,
                    "id_student": row.id_student,
                    "final_result": row.final_result,
                    "week": np.arange(row.max_week + 1, dtype=int),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def load_weekly_vle(data_dir: Path, chunksize: int = 1_000_000) -> pd.DataFrame:
    """Aggregate raw VLE clickstream rows to one row per student-course-week."""
    vle = read_csv(data_dir / "vle.csv")
    vle = vle[COURSE_KEYS + ["id_site", "activity_type"]]

    click_parts = []
    day_parts = []
    site_parts = []
    activity_parts = []
    last_day_parts = []
    usecols = COURSE_KEYS + ["id_student", "id_site", "date", "sum_click"]
    for file in sorted(data_dir.glob("studentVle*.csv")):
        for chunk in pd.read_csv(file, usecols=lambda c: c in usecols, chunksize=chunksize):
            chunk["date"] = pd.to_numeric(chunk["date"], errors="coerce")
            chunk = chunk[chunk["date"].ge(0)]
            chunk["sum_click"] = pd.to_numeric(chunk["sum_click"], errors="coerce").fillna(0)
            chunk["week"] = week_from_day(chunk["date"])
            chunk = chunk.merge(vle, on=COURSE_KEYS + ["id_site"], how="left")

            click_parts.append(
                chunk.groupby(KEYS + ["week"], observed=True)["sum_click"]
                .sum()
                .rename("total_clicks")
                .reset_index()
            )
            day_parts.append(chunk[KEYS + ["week", "date"]].drop_duplicates())
            site_parts.append(chunk[KEYS + ["week", "id_site"]].drop_duplicates())
            activity_parts.append(chunk[KEYS + ["week", "activity_type"]].drop_duplicates())
            last_day_parts.append(
                chunk.groupby(KEYS + ["week"], observed=True)["date"]
                .max()
                .rename("last_activity_day")
                .reset_index()
            )

    clicks = (
        pd.concat(click_parts, ignore_index=True)
        .groupby(KEYS + ["week"], observed=True)["total_clicks"]
        .sum()
        .reset_index()
    )
    active_days = (
        pd.concat(day_parts, ignore_index=True)
        .drop_duplicates()
        .groupby(KEYS + ["week"], observed=True)["date"]
        .nunique()
        .rename("active_days")
        .reset_index()
    )
    active_sites = (
        pd.concat(site_parts, ignore_index=True)
        .drop_duplicates()
        .groupby(KEYS + ["week"], observed=True)["id_site"]
        .nunique()
        .rename("active_sites")
        .reset_index()
    )
    activity_diversity = (
        pd.concat(activity_parts, ignore_index=True)
        .drop_duplicates()
        .groupby(KEYS + ["week"], observed=True)["activity_type"]
        .nunique()
        .rename("activity_diversity")
        .reset_index()
    )
    last_activity = (
        pd.concat(last_day_parts, ignore_index=True)
        .groupby(KEYS + ["week"], observed=True)["last_activity_day"]
        .max()
        .reset_index()
    )

    return (
        clicks.merge(active_days, on=KEYS + ["week"], how="left")
        .merge(active_sites, on=KEYS + ["week"], how="left")
        .merge(activity_diversity, on=KEYS + ["week"], how="left")
        .merge(last_activity, on=KEYS + ["week"], how="left")
    )


def load_assessment_features(data_dir: Path, grid: pd.DataFrame) -> pd.DataFrame:
    assessments = read_csv(data_dir / "assessments.csv")
    submissions = read_csv(data_dir / "studentAssessment.csv")

    assessments["date"] = pd.to_numeric(assessments["date"], errors="coerce")
    submissions["date_submitted"] = pd.to_numeric(submissions["date_submitted"], errors="coerce")
    submissions["score"] = pd.to_numeric(submissions["score"], errors="coerce")

    valid_assessments = assessments.dropna(subset=["date"]).copy()
    valid_assessments["due_week"] = week_from_day(valid_assessments["date"])

    due_by_course_week = (
        valid_assessments.groupby(COURSE_KEYS + ["due_week"], observed=True)
        .size()
        .rename("assessments_due_this_week")
        .reset_index()
        .rename(columns={"due_week": "week"})
    )

    events = submissions.merge(
        assessments[COURSE_KEYS + ["id_assessment", "date"]],
        on="id_assessment",
        how="left",
    )
    events = events.dropna(subset=["date_submitted"])
    events["week"] = week_from_day(events["date_submitted"])
    events["submitted"] = 1
    events["late"] = (events["date_submitted"] > events["date"]).astype(int)

    submitted_by_week = (
        events.groupby(KEYS + ["week"], observed=True)
        .agg(
            submissions_this_week=("submitted", "sum"),
            late_submissions_this_week=("late", "sum"),
            mean_score_this_week=("score", "mean"),
        )
        .reset_index()
    )

    out = grid[KEYS + ["week"]].merge(due_by_course_week, on=COURSE_KEYS + ["week"], how="left")
    out = out.merge(submitted_by_week, on=KEYS + ["week"], how="left")
    fill_zero = [
        "assessments_due_this_week",
        "submissions_this_week",
        "late_submissions_this_week",
    ]
    out[fill_zero] = out[fill_zero].fillna(0)
    out["mean_score_this_week"] = out["mean_score_this_week"].fillna(np.nan)

    out = out.sort_values(KEYS + ["week"])
    out["assessments_due_to_date"] = out.groupby(KEYS)["assessments_due_this_week"].cumsum()
    out["submissions_to_date"] = out.groupby(KEYS)["submissions_this_week"].cumsum()
    out["late_submissions_to_date"] = out.groupby(KEYS)["late_submissions_this_week"].cumsum()
    out["mean_score_to_date"] = out.groupby(KEYS)["mean_score_this_week"].transform(
        lambda s: s.expanding().mean()
    )
    return out
