from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COURSE_KEYS, KEYS, SCORE_WEIGHTS


def percentile_by_course_week(df: pd.DataFrame, column: str) -> pd.Series:
    return df.groupby(COURSE_KEYS + ["week"], observed=True)[column].rank(pct=True).fillna(0.5) * 100


def score_weekly_engagement(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(KEYS + ["week"]).copy()
    df["days_since_last_activity"] = df["week"] * 7 + 6 - df["last_activity_day"]
    df["days_since_last_activity"] = df["days_since_last_activity"].fillna(999)

    df["frequency_score"] = percentile_by_course_week(df, "total_clicks")
    df["consistency_score"] = (df["active_days"].clip(upper=7) / 7 * 100).fillna(0)

    p90_diversity = df.groupby(COURSE_KEYS + ["week"], observed=True)["activity_diversity"].transform(
        lambda s: max(float(s.quantile(0.9)), 1.0)
    )
    df["diversity_score"] = (df["activity_diversity"] / p90_diversity * 100).clip(0, 100).fillna(0)

    df["recency_score"] = np.select(
        [
            df["days_since_last_activity"].le(2),
            df["days_since_last_activity"].le(7),
            df["days_since_last_activity"].le(14),
            df["days_since_last_activity"].le(28),
        ],
        [100, 80, 55, 25],
        default=0,
    )

    completion = np.where(
        df["assessments_due_to_date"].gt(0),
        df["submissions_to_date"] / df["assessments_due_to_date"],
        0.5,
    )
    timeliness = np.where(
        df["submissions_to_date"].gt(0),
        1 - df["late_submissions_to_date"] / df["submissions_to_date"],
        np.where(df["assessments_due_to_date"].gt(0), 0, 0.5),
    )
    score_to_date = df["mean_score_to_date"].fillna(50) / 100
    df["assessment_pattern_score"] = (
        0.50 * completion.clip(0, 1) + 0.30 * timeliness.clip(0, 1) + 0.20 * score_to_date.clip(0, 1)
    ) * 100

    trend_scale = df.groupby(COURSE_KEYS + ["week"], observed=True)["weekly_click_trend_slope"].transform(
        lambda s: max(float(s.abs().quantile(0.75)), 1.0)
    )
    df["trend_score"] = (50 + 50 * np.tanh(df["weekly_click_trend_slope"] / trend_scale)).clip(0, 100)

    df["engagement_score"] = sum(
        df[column] * weight for column, weight in SCORE_WEIGHTS.items()
    ).round(1)
    return df

