from __future__ import annotations

import pandas as pd

from .config import TOP_K
from .content_based import ContentBasedRecommender
from .collaborative import CollaborativeRecommender
from .features import build_course_profiles
from .hybrid import build_hybrid_recommendations


def make_holdout_split(history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    holdout_rows = []
    for _, student_rows in history.groupby("id_student", observed=True):
        modules = student_rows["code_module"].nunique()
        successes = student_rows[student_rows["successful_completion"].eq(1)]
        if modules < 2 or successes.empty:
            continue
        holdout_rows.append(successes.sort_values("presentation_order").tail(1))

    if not holdout_rows:
        return history.copy(), pd.DataFrame(columns=history.columns)

    holdout = pd.concat(holdout_rows).drop_duplicates(KEY_COLUMNS)
    holdout_index = set(holdout.index)
    train = history.loc[~history.index.isin(holdout_index)].copy()
    return train, holdout.copy()


KEY_COLUMNS = ["code_module", "code_presentation", "id_student"]


def evaluate_recommendations(recommendations: pd.DataFrame, holdout: pd.DataFrame, score_column: str, method: str) -> dict[str, float | str]:
    if holdout.empty or recommendations.empty:
        return {
            "method": method,
            "evaluated_students": 0,
            "hit_rate_at_3": 0.0,
            "precision_at_3": 0.0,
            "coverage": 0.0,
        }

    top = (
        recommendations.sort_values(["id_student", score_column], ascending=[True, False])
        .groupby("id_student", as_index=False, observed=True)
        .head(TOP_K)
    )
    expected = holdout[["id_student", "code_module"]].rename(columns={"code_module": "heldout_module"})
    joined = expected.merge(top, on="id_student", how="left")
    hits = (
        joined.groupby("id_student", observed=True)
        .apply(lambda df: int((df["code_module"] == df["heldout_module"].iloc[0]).any()), include_groups=False)
        .reset_index(name="hit")
    )
    total_catalog = max(holdout["code_module"].nunique(), top["code_module"].nunique())
    return {
        "method": method,
        "evaluated_students": int(hits.shape[0]),
        "hit_rate_at_3": float(hits["hit"].mean()),
        "precision_at_3": float(hits["hit"].mean() / TOP_K),
        "coverage": float(top["code_module"].nunique() / total_catalog) if total_catalog else 0.0,
    }


def run_holdout_evaluation(history: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, holdout = make_holdout_split(history)
    course_profiles = build_course_profiles(train)
    student_ids = holdout["id_student"].drop_duplicates().astype(int).tolist()

    content = ContentBasedRecommender().fit(train, feature_columns, course_profiles)
    collaborative = CollaborativeRecommender().fit(train, course_profiles)

    content_scores = pd.concat([content.score_student(student_id, train) for student_id in student_ids], ignore_index=True)
    collaborative_scores = pd.concat(
        [collaborative.score_student(student_id, train) for student_id in student_ids],
        ignore_index=True,
    )
    hybrid_scores = build_hybrid_recommendations(content_scores, collaborative_scores, course_profiles, top_k=TOP_K)

    metrics = pd.DataFrame(
        [
            evaluate_recommendations(content_scores, holdout, "content_score", "content_based"),
            evaluate_recommendations(collaborative_scores, holdout, "collaborative_score", "collaborative_filtering"),
            evaluate_recommendations(hybrid_scores, holdout, "hybrid_score", "hybrid"),
        ]
    )

    detailed = holdout[["id_student", "code_module"]].rename(columns={"code_module": "heldout_module"})
    detailed = detailed.merge(hybrid_scores, on="id_student", how="left")
    detailed["hit"] = detailed["code_module"].eq(detailed["heldout_module"]).astype(int)
    return metrics, detailed
