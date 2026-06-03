"""Task 3: Course recommendation engine for OULAD.

Run from the task3 directory:
  python task3_recommendation.py --data-dir ../data --output-dir outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.collaborative import CollaborativeRecommender
from src.config import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, TOP_K
from src.content_based import ContentBasedRecommender
from src.evaluation import run_holdout_evaluation
from src.features import build_course_profiles, build_student_course_history
from src.hybrid import build_hybrid_recommendations
from src.reporting import write_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data", type=Path)
    parser.add_argument("--output-dir", default="outputs", type=Path)
    parser.add_argument("--chunksize", default=1_000_000, type=int)
    parser.add_argument("--sample-students", default=1000, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    history = build_student_course_history(args.data_dir, chunksize=args.chunksize)
    course_profiles = build_course_profiles(history)
    feature_columns = [column for column in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS if column in history.columns]

    metrics, eval_detail = run_holdout_evaluation(history, feature_columns)

    student_ids = history["id_student"].drop_duplicates().astype(int).head(args.sample_students).tolist()
    content = ContentBasedRecommender(top_k=TOP_K).fit(history, feature_columns, course_profiles)
    collaborative = CollaborativeRecommender(top_k=TOP_K).fit(history, course_profiles)
    content_scores = content.recommend(student_ids, history)
    collaborative_scores = collaborative.recommend(student_ids, history)
    hybrid_scores = build_hybrid_recommendations(content_scores, collaborative_scores, course_profiles, top_k=TOP_K)

    best_method = str(metrics.sort_values("hit_rate_at_3", ascending=False).iloc[0]["method"])
    if best_method == "content_based":
        recommendations = (
            content_scores.merge(
                course_profiles[["code_module", "adjusted_success_rate"]],
                on="code_module",
                how="left",
            )
            .rename(columns={"content_score": "recommendation_score", "content_reason": "recommendation_reason"})
            .assign(selected_method="content_based")
            .sort_values(["id_student", "recommendation_score"], ascending=[True, False])
            .groupby("id_student", as_index=False, observed=True)
            .head(TOP_K)
        )
    elif best_method == "collaborative_filtering":
        recommendations = (
            collaborative_scores.merge(
                course_profiles[["code_module", "adjusted_success_rate"]],
                on="code_module",
                how="left",
            )
            .rename(
                columns={
                    "collaborative_score": "recommendation_score",
                    "collaborative_reason": "recommendation_reason",
                }
            )
            .assign(selected_method="collaborative_filtering")
            .sort_values(["id_student", "recommendation_score"], ascending=[True, False])
            .groupby("id_student", as_index=False, observed=True)
            .head(TOP_K)
        )
    else:
        recommendations = (
            hybrid_scores.rename(columns={"hybrid_score": "recommendation_score"})
            .assign(selected_method="hybrid")
            .sort_values(["id_student", "recommendation_score"], ascending=[True, False])
            .groupby("id_student", as_index=False, observed=True)
            .head(TOP_K)
        )

    cold_start = (
        course_profiles.sort_values("adjusted_success_rate", ascending=False)
        .head(TOP_K)
        .assign(
            id_student="cold_start",
            recommendation_reason="No prior history: ranked by smoothed historical module success rate.",
        )
    )

    write_outputs(args.output_dir, history, course_profiles, recommendations, cold_start, metrics, eval_detail)
    print(f"Wrote recommendations: {args.output_dir / 'task3_recommendations.csv'}")
    print(f"Wrote evaluation metrics: {args.output_dir / 'task3_evaluation_metrics.csv'}")
    print(f"Wrote report: {args.output_dir / 'TASK3_RECOMMENDATION_REPORT.md'}")


if __name__ == "__main__":
    main()
