from __future__ import annotations

import numpy as np
import pandas as pd

from .config import KEYS
from .data_loading import build_student_week_grid, load_assessment_features, load_weekly_vle


ZERO_FEATURE_COLUMNS = [
    "total_clicks",
    "active_days",
    "active_sites",
    "activity_diversity",
    "assessments_due_this_week",
    "submissions_this_week",
    "late_submissions_this_week",
    "assessments_due_to_date",
    "submissions_to_date",
    "late_submissions_to_date",
]


def add_trend_slope(df: pd.DataFrame) -> pd.DataFrame:
    def slope_last_four(clicks: pd.Series) -> pd.Series:
        values = clicks.to_numpy(dtype=float)
        slopes = np.zeros(len(values), dtype=float)
        for idx in range(len(values)):
            window = values[max(0, idx - 3) : idx + 1]
            if len(window) < 2:
                slopes[idx] = 0
                continue
            xw = np.arange(len(window), dtype=float)
            xw = xw - xw.mean()
            slopes[idx] = np.sum(xw * (window - window.mean())) / np.sum(xw * xw)
        return pd.Series(slopes, index=clicks.index)

    df["weekly_click_trend_slope"] = df.groupby(KEYS, group_keys=False)["total_clicks"].apply(
        slope_last_four
    )
    return df


def build_weekly_features(data_dir, chunksize: int = 1_000_000) -> pd.DataFrame:
    grid = build_student_week_grid(data_dir)
    weekly_vle = load_weekly_vle(data_dir, chunksize=chunksize)
    assessment = load_assessment_features(data_dir, grid)

    features = grid.merge(weekly_vle, on=KEYS + ["week"], how="left")
    features = features.merge(assessment, on=KEYS + ["week"], how="left")
    features[ZERO_FEATURE_COLUMNS] = features[ZERO_FEATURE_COLUMNS].fillna(0)
    return add_trend_slope(features)

