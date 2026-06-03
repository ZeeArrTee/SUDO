from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import COURSE_KEYS, KEYS, SUCCESS_RESULTS
from .data_loading import load_enrollment_history


def presentation_order(value: str) -> int:
    text = str(value)
    year = int(text[:4]) if text[:4].isdigit() else 0
    suffix = text[4:] if len(text) > 4 else ""
    term = {"B": 1, "J": 2}.get(suffix, 0)
    return year * 10 + term


def build_student_course_history(data_dir: Path, chunksize: int = 1_000_000) -> pd.DataFrame:
    df = load_enrollment_history(data_dir, chunksize=chunksize)
    df["successful_completion"] = df["final_result"].isin(SUCCESS_RESULTS).astype(int)
    df["course_id"] = df["code_module"]
    df["presentation_order"] = df["code_presentation"].map(presentation_order)
    return df.sort_values(["id_student", "presentation_order", "code_module"]).reset_index(drop=True)


def build_course_profiles(history: pd.DataFrame) -> pd.DataFrame:
    global_success = history["successful_completion"].mean()
    profiles = (
        history.groupby("code_module", observed=True)
        .agg(
            enrollments=("id_student", "size"),
            successful_completions=("successful_completion", "sum"),
            raw_success_rate=("successful_completion", "mean"),
            median_score=("mean_score", "median"),
            median_clicks=("total_clicks", "median"),
            median_active_days=("active_days", "median"),
        )
        .reset_index()
    )
    profiles["adjusted_success_rate"] = (
        profiles["successful_completions"] + global_success * 20
    ) / (profiles["enrollments"] + 20)
    return profiles.sort_values("adjusted_success_rate", ascending=False)


def filter_training_columns(df: pd.DataFrame) -> pd.DataFrame:
    excluded = set(KEYS + COURSE_KEYS + ["final_result", "successful_completion", "course_id", "presentation_order"])
    return df[[column for column in df.columns if column not in excluded]]
