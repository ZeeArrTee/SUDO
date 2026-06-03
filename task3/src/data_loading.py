from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import COURSE_KEYS, KEYS


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    df = pd.read_csv(path, **kwargs)
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed") or str(c) == ""]
    return df.drop(columns=unnamed, errors="ignore")


def load_vle_history(data_dir: Path, chunksize: int = 1_000_000) -> pd.DataFrame:
    vle = read_csv(data_dir / "vle.csv")
    vle = vle[COURSE_KEYS + ["id_site", "activity_type"]]

    click_parts = []
    day_parts = []
    site_parts = []
    activity_parts = []
    usecols = COURSE_KEYS + ["id_student", "id_site", "date", "sum_click"]

    for file in sorted(data_dir.glob("studentVle*.csv")):
        for chunk in pd.read_csv(file, usecols=lambda c: c in usecols, chunksize=chunksize):
            chunk["date"] = pd.to_numeric(chunk["date"], errors="coerce")
            chunk = chunk[chunk["date"].ge(0)]
            if chunk.empty:
                continue
            chunk["sum_click"] = pd.to_numeric(chunk["sum_click"], errors="coerce").fillna(0)
            chunk = chunk.merge(vle, on=COURSE_KEYS + ["id_site"], how="left")

            click_parts.append(
                chunk.groupby(KEYS, observed=True)["sum_click"]
                .sum()
                .rename("total_clicks")
                .reset_index()
            )
            day_parts.append(chunk[KEYS + ["date"]].drop_duplicates())
            site_parts.append(chunk[KEYS + ["id_site"]].drop_duplicates())
            activity_parts.append(chunk[KEYS + ["activity_type"]].drop_duplicates())

    clicks = (
        pd.concat(click_parts, ignore_index=True)
        .groupby(KEYS, observed=True)["total_clicks"]
        .sum()
        .reset_index()
    )
    active_days = (
        pd.concat(day_parts, ignore_index=True)
        .drop_duplicates()
        .groupby(KEYS, observed=True)["date"]
        .nunique()
        .rename("active_days")
        .reset_index()
    )
    active_sites = (
        pd.concat(site_parts, ignore_index=True)
        .drop_duplicates()
        .groupby(KEYS, observed=True)["id_site"]
        .nunique()
        .rename("active_sites")
        .reset_index()
    )
    activity_diversity = (
        pd.concat(activity_parts, ignore_index=True)
        .drop_duplicates()
        .groupby(KEYS, observed=True)["activity_type"]
        .nunique()
        .rename("activity_diversity")
        .reset_index()
    )

    return (
        clicks.merge(active_days, on=KEYS, how="left")
        .merge(active_sites, on=KEYS, how="left")
        .merge(activity_diversity, on=KEYS, how="left")
    )


def load_assessment_history(data_dir: Path) -> pd.DataFrame:
    assessments = read_csv(data_dir / "assessments.csv")
    submissions = read_csv(data_dir / "studentAssessment.csv")

    assessments["date"] = pd.to_numeric(assessments["date"], errors="coerce")
    submissions["date_submitted"] = pd.to_numeric(submissions["date_submitted"], errors="coerce")
    submissions["score"] = pd.to_numeric(submissions["score"], errors="coerce")

    due = (
        assessments.dropna(subset=["date"])
        .groupby(COURSE_KEYS, observed=True)
        .size()
        .rename("assessments_due")
        .reset_index()
    )

    events = submissions.merge(
        assessments[COURSE_KEYS + ["id_assessment", "date"]],
        on="id_assessment",
        how="left",
    )
    events = events.dropna(subset=["date_submitted"])
    events["submitted"] = 1
    events["late"] = (events["date_submitted"] > events["date"]).astype(int)

    submitted = (
        events.groupby(KEYS, observed=True)
        .agg(
            submissions=("submitted", "sum"),
            late_submissions=("late", "sum"),
            mean_score=("score", "mean"),
        )
        .reset_index()
    )
    return submitted.merge(due, on=COURSE_KEYS, how="left")


def load_enrollment_history(data_dir: Path, chunksize: int = 1_000_000) -> pd.DataFrame:
    info = read_csv(data_dir / "studentInfo.csv")
    courses = read_csv(data_dir / "courses.csv")
    courses["module_presentation_length"] = pd.to_numeric(
        courses["module_presentation_length"], errors="coerce"
    )

    df = info.merge(courses, on=COURSE_KEYS, how="left")
    df = df.merge(load_vle_history(data_dir, chunksize=chunksize), on=KEYS, how="left")
    df = df.merge(load_assessment_history(data_dir), on=KEYS, how="left")

    zero_columns = [
        "total_clicks",
        "active_days",
        "active_sites",
        "activity_diversity",
        "assessments_due",
        "submissions",
        "late_submissions",
    ]
    df[zero_columns] = df[zero_columns].fillna(0)
    df["mean_score"] = df["mean_score"].fillna(np.nan)
    df["submission_rate"] = np.where(
        df["assessments_due"].gt(0),
        df["submissions"] / df["assessments_due"],
        0.5,
    )
    df["late_submission_rate"] = np.where(
        df["submissions"].gt(0),
        df["late_submissions"] / df["submissions"],
        0.0,
    )
    return df
