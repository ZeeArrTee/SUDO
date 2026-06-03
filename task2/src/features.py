from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEMOGRAPHIC_COLUMNS, KEYS
from .data_loading import load_student_labels, load_week6_assessment_features, load_week6_vle_features


def build_week6_modeling_dataset(data_dir: Path, chunksize: int = 1_000_000) -> pd.DataFrame:
    labels = load_student_labels(data_dir)
    vle = load_week6_vle_features(data_dir, chunksize=chunksize)
    assessments = load_week6_assessment_features(data_dir)

    df = labels.merge(vle, on=KEYS, how="left").merge(assessments, on=KEYS, how="left")

    zero_columns = [
        "clicks_to_week6",
        "mean_weekly_clicks",
        "std_weekly_clicks",
        "active_weeks_to_week6",
        "weeks_with_zero_clicks",
        "click_trend_slope_week6",
        "active_days_to_week6",
        "active_sites_to_week6",
        "activity_diversity_to_week6",
        "assessments_due_to_week6",
        "submissions_to_week6",
        "late_submissions_to_week6",
    ] + [f"clicks_week_{week}" for week in range(7)]
    for column in zero_columns:
        if column in df.columns:
            df[column] = df[column].fillna(0)

    df["last_activity_day"] = df["last_activity_day"].fillna(-1)
    df["days_since_last_activity_week6"] = df["days_since_last_activity_week6"].fillna(999)
    df["mean_score_to_week6"] = df["mean_score_to_week6"].fillna(np.nan)

    df["submission_rate_to_week6"] = np.where(
        df["assessments_due_to_week6"].gt(0),
        df["submissions_to_week6"] / df["assessments_due_to_week6"],
        0.5,
    )
    df["late_submission_rate_to_week6"] = np.where(
        df["submissions_to_week6"].gt(0),
        df["late_submissions_to_week6"] / df["submissions_to_week6"],
        0.0,
    )
    df["clicks_per_active_day_week6"] = np.where(
        df["active_days_to_week6"].gt(0),
        df["clicks_to_week6"] / df["active_days_to_week6"],
        0.0,
    )

    keep_columns = (
        KEYS
        + ["final_result", "disengaged"]
        + DEMOGRAPHIC_COLUMNS
        + [
            "clicks_to_week6",
            "mean_weekly_clicks",
            "std_weekly_clicks",
            "active_weeks_to_week6",
            "weeks_with_zero_clicks",
            "click_trend_slope_week6",
            "active_days_to_week6",
            "active_sites_to_week6",
            "activity_diversity_to_week6",
            "last_activity_day",
            "days_since_last_activity_week6",
            "clicks_per_active_day_week6",
            "assessments_due_to_week6",
            "submissions_to_week6",
            "late_submissions_to_week6",
            "submission_rate_to_week6",
            "late_submission_rate_to_week6",
            "mean_score_to_week6",
        ]
        + [f"clicks_week_{week}" for week in range(7)]
    )
    seen = set()
    ordered_columns = []
    for column in keep_columns:
        if column in df.columns and column not in seen:
            ordered_columns.append(column)
            seen.add(column)
    return df.loc[:, ordered_columns]
