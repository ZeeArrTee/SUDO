from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .config import TOP_K


class CollaborativeRecommender:
    def __init__(self, top_k: int = TOP_K):
        self.top_k = top_k
        self.matrix: pd.DataFrame | None = None
        self.similarity: pd.DataFrame | None = None
        self.popularity_scores: dict[str, float] = {}
        self.modules: list[str] = []

    def fit(self, history: pd.DataFrame, course_profiles: pd.DataFrame) -> "CollaborativeRecommender":
        self.modules = sorted(history["code_module"].unique().tolist())
        self.popularity_scores = dict(zip(course_profiles["code_module"], course_profiles["adjusted_success_rate"]))
        matrix = history.pivot_table(
            index="id_student",
            columns="code_module",
            values="successful_completion",
            aggfunc="max",
            fill_value=0,
        ).reindex(columns=self.modules, fill_value=0)
        self.matrix = matrix
        sim = cosine_similarity(matrix.to_numpy(dtype=float))
        self.similarity = pd.DataFrame(sim, index=matrix.index, columns=matrix.index)
        return self

    def score_student(self, student_id: int, history: pd.DataFrame) -> pd.DataFrame:
        if self.matrix is None or self.similarity is None:
            raise RuntimeError("CollaborativeRecommender must be fitted first.")

        taken = set(history.loc[history["id_student"].eq(student_id), "code_module"])
        if student_id not in self.matrix.index:
            rows = [
                {"id_student": student_id, "code_module": module, "collaborative_score": score}
                for module, score in self.popularity_scores.items()
                if module not in taken
            ]
            return pd.DataFrame(rows).sort_values("collaborative_score", ascending=False)

        similarities = self.similarity.loc[student_id].copy()
        similarities.loc[student_id] = 0
        positive_weight = similarities.clip(lower=0)
        denominator = float(positive_weight.sum())

        rows = []
        for module in self.modules:
            if module in taken:
                continue
            if denominator <= 0:
                score = self.popularity_scores.get(module, 0.0)
            else:
                score = float(np.dot(positive_weight, self.matrix[module]) / denominator)
                score = 0.85 * score + 0.15 * self.popularity_scores.get(module, 0.0)
            rows.append(
                {
                    "id_student": student_id,
                    "code_module": module,
                    "collaborative_score": score,
                    "collaborative_reason": "Similar students completed this module successfully.",
                }
            )
        return pd.DataFrame(rows).sort_values("collaborative_score", ascending=False)

    def recommend(self, student_ids: list[int], history: pd.DataFrame) -> pd.DataFrame:
        frames = [self.score_student(student_id, history).head(self.top_k) for student_id in student_ids]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
