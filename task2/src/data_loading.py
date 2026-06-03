from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import COURSE_KEYS, CUTOFF_DAY, KEYS, NEGATIVE_RESULTS, TARGET_COLUMN


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    df = pd.read_csv(path, **kwargs)
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed") or str(c) == ""]
    return df.drop(columns=unnamed, errors="ignore")


def week_from_day(day: pd.Series) -> pd.Series:
    return np.floor(pd.to_numeric(day, errors="coerce").fillna(0).clip(lower=0) / 7).astype(int)


def load_student_labels(data_dir: Path) -> pd.DataFrame:
    info = read_csv(data_dir / "studentInfo.csv")
    info[TARGET_COLUMN] = info["final_result"].isin(NEGATIVE_RESULTS).astype(int)
    return info


def load_week6_vle_features(data_dir: Path, chunksize: int = 1_000_000) -> pd.DataFrame:
    vle = read_csv(data_dir / "vle.csv")
    vle = vle[COURSE_KEYS + ["id_site", "activity_type"]]

    weekly_parts = []
    day_parts = []
    site_parts = []
    activity_parts = []
    last_day_parts = []

    usecols = COURSE_KEYS + ["id_student", "id_site", "date", "sum_click"]
    for file in sorted(data_dir.glob("studentVle*.csv")):
        for chunk in pd.read_csv(file, usecols=lambda c: c in usecols, chunksize=chunksize):
            chunk["date"] = pd.to_numeric(chunk["date"], errors="coerce")
            chunk = chunk[chunk["date"].between(0, CUTOFF_DAY, inclusive="both")]
            if chunk.empty:
                continue

            chunk["sum_click"] = pd.to_numeric(chunk["sum_click"], errors="coerce").fillna(0)
            chunk["week"] = week_from_day(chunk["date"])
            chunk = chunk.merge(vle, on=COURSE_KEYS + ["id_site"], how="left")

            weekly_parts.append(
                chunk.groupby(KEYS + ["week"], observed=True)["sum_click"]
                .sum()
                .rename("weekly_clicks")
                .reset_index()
            )
            day_parts.append(chunk[KEYS + ["date"]].drop_duplicates())
            site_parts.append(chunk[KEYS + ["id_site"]].drop_duplicates())
            activity_parts.append(chunk[KEYS + ["activity_type"]].drop_duplicates())
            last_day_parts.append(
                chunk.groupby(KEYS, observed=True)["date"].max().rename("last_activity_day").reset_index()
            )

    if not weekly_parts:
        return pd.DataFrame(columns=KEYS)

    weekly = (
        pd.concat(weekly_parts, ignore_index=True)
        .groupby(KEYS + ["week"], observed=True)["weekly_clicks"]
        .sum()
        .reset_index()
    )
    weekly_wide = (
        weekly.pivot_table(index=KEYS, columns="week", values="weekly_clicks", fill_value=0)
        .reindex(columns=range(7), fill_value=0)
        .reset_index()
    )
    weekly_columns = [f"clicks_week_{week}" for week in range(7)]
    weekly_wide.columns = KEYS + weekly_columns

    x = np.arange(7, dtype=float)
    x_centered = x - x.mean()
    denominator = float(np.sum(x_centered * x_centered))
    click_matrix = weekly_wide[weekly_columns].to_numpy(dtype=float)
    weekly_wide["click_trend_slope_week6"] = ((click_matrix - click_matrix.mean(axis=1, keepdims=True)) @ x_centered) / denominator
    weekly_wide["clicks_to_week6"] = click_matrix.sum(axis=1)
    weekly_wide["mean_weekly_clicks"] = click_matrix.mean(axis=1)
    weekly_wide["std_weekly_clicks"] = click_matrix.std(axis=1)
    weekly_wide["active_weeks_to_week6"] = (click_matrix > 0).sum(axis=1)
    weekly_wide["weeks_with_zero_clicks"] = (click_matrix == 0).sum(axis=1)

    active_days = (
        pd.concat(day_parts, ignore_index=True)
        .drop_duplicates()
        .groupby(KEYS, observed=True)["date"]
        .nunique()
        .rename("active_days_to_week6")
        .reset_index()
    )
    active_sites = (
        pd.concat(site_parts, ignore_index=True)
        .drop_duplicates()
        .groupby(KEYS, observed=True)["id_site"]
        .nunique()
        .rename("active_sites_to_week6")
        .reset_index()
    )
    activity_diversity = (
        pd.concat(activity_parts, ignore_index=True)
        .drop_duplicates()
        .groupby(KEYS, observed=True)["activity_type"]
        .nunique()
        .rename("activity_diversity_to_week6")
        .reset_index()
    )
    last_activity = (
        pd.concat(last_day_parts, ignore_index=True)
        .groupby(KEYS, observed=True)["last_activity_day"]
        .max()
        .reset_index()
    )

    out = (
        weekly_wide.merge(active_days, on=KEYS, how="left")
        .merge(active_sites, on=KEYS, how="left")
        .merge(activity_diversity, on=KEYS, how="left")
        .merge(last_activity, on=KEYS, how="left")
    )
    out["days_since_last_activity_week6"] = CUTOFF_DAY - out["last_activity_day"]
    return out


def load_week6_assessment_features(data_dir: Path) -> pd.DataFrame:
    assessments = read_csv(data_dir / "assessments.csv")
    submissions = read_csv(data_dir / "studentAssessment.csv")

    assessments["date"] = pd.to_numeric(assessments["date"], errors="coerce")
    submissions["date_submitted"] = pd.to_numeric(submissions["date_submitted"], errors="coerce")
    submissions["score"] = pd.to_numeric(submissions["score"], errors="coerce")

    due = assessments[assessments["date"].between(0, CUTOFF_DAY, inclusive="both")]
    due_by_course = (
        due.groupby(COURSE_KEYS, observed=True).size().rename("assessments_due_to_week6").reset_index()
    )

    events = submissions.merge(
        assessments[COURSE_KEYS + ["id_assessment", "date"]],
        on="id_assessment",
        how="left",
    )
    events = events[events["date_submitted"].between(0, CUTOFF_DAY, inclusive="both")]
    if events.empty:
        return due_by_course

    events["submitted"] = 1
    events["late"] = (events["date_submitted"] > events["date"]).astype(int)
    submitted = (
        events.groupby(KEYS, observed=True)
        .agg(
            submissions_to_week6=("submitted", "sum"),
            late_submissions_to_week6=("late", "sum"),
            mean_score_to_week6=("score", "mean"),
        )
        .reset_index()
    )
    return submitted.merge(due_by_course, on=COURSE_KEYS, how="left")
