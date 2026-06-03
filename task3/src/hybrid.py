from __future__ import annotations

import pandas as pd

from .config import TOP_K


def minmax(series: pd.Series) -> pd.Series:
    low = series.min()
    high = series.max()
    if pd.isna(low) or pd.isna(high) or high == low:
        return pd.Series(0.5, index=series.index)
    return (series - low) / (high - low)


def build_hybrid_recommendations(
    content_scores: pd.DataFrame,
    collaborative_scores: pd.DataFrame,
    course_profiles: pd.DataFrame,
    top_k: int = TOP_K,
) -> pd.DataFrame:
    popularity = course_profiles[["code_module", "adjusted_success_rate"]]
    merged = content_scores.merge(
        collaborative_scores,
        on=["id_student", "code_module"],
        how="outer",
    ).merge(popularity, on="code_module", how="left")
    merged[["content_score", "collaborative_score", "adjusted_success_rate"]] = merged[
        ["content_score", "collaborative_score", "adjusted_success_rate"]
    ].fillna(0)

    merged["content_score_norm"] = merged.groupby("id_student")["content_score"].transform(minmax)
    merged["collaborative_score_norm"] = merged.groupby("id_student")["collaborative_score"].transform(minmax)
    merged["popularity_score_norm"] = merged.groupby("id_student")["adjusted_success_rate"].transform(minmax)
    merged["hybrid_score"] = (
        0.45 * merged["content_score_norm"]
        + 0.45 * merged["collaborative_score_norm"]
        + 0.10 * merged["popularity_score_norm"]
    )
    merged["recommendation_reason"] = merged.apply(
        lambda row: "Profile fit, similar-student outcomes, and historical success rate all support this recommendation."
        if row["collaborative_score"] > 0
        else "Cold-start/profile fit recommendation weighted toward historical course success.",
        axis=1,
    )
    return (
        merged.sort_values(["id_student", "hybrid_score"], ascending=[True, False])
        .groupby("id_student", as_index=False, observed=True)
        .head(top_k)
        .reset_index(drop=True)
    )
