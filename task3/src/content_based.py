from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, TOP_K


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    categorical = [column for column in CATEGORICAL_COLUMNS if column in feature_columns]
    numeric = [column for column in NUMERIC_COLUMNS if column in feature_columns]
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric,
            ),
            (
                "categorical",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", _one_hot_encoder())]),
                categorical,
            ),
        ],
        remainder="drop",
    )


class ContentBasedRecommender:
    def __init__(self, top_k: int = TOP_K):
        self.top_k = top_k
        self.feature_columns: list[str] = []
        self.preprocessor: ColumnTransformer | None = None
        self.course_vectors: dict[str, np.ndarray] = {}
        self.popularity_scores: dict[str, float] = {}
        self.modules: list[str] = []

    def fit(self, history: pd.DataFrame, feature_columns: list[str], course_profiles: pd.DataFrame) -> "ContentBasedRecommender":
        self.feature_columns = feature_columns
        self.modules = sorted(history["code_module"].unique().tolist())
        self.popularity_scores = dict(zip(course_profiles["code_module"], course_profiles["adjusted_success_rate"]))
        self.preprocessor = make_preprocessor(feature_columns)
        matrix = self.preprocessor.fit_transform(history[feature_columns])

        history_with_index = history.reset_index(drop=True)
        for module in self.modules:
            mask = history_with_index["code_module"].eq(module) & history_with_index["successful_completion"].eq(1)
            if not mask.any():
                mask = history_with_index["code_module"].eq(module)
            self.course_vectors[module] = np.asarray(matrix[mask].mean(axis=0)).reshape(1, -1)
        return self

    def _student_vector(self, student_history: pd.DataFrame) -> np.ndarray | None:
        if student_history.empty or self.preprocessor is None:
            return None
        matrix = self.preprocessor.transform(student_history[self.feature_columns])
        return np.asarray(matrix.mean(axis=0)).reshape(1, -1)

    def score_student(self, student_id: int, history: pd.DataFrame) -> pd.DataFrame:
        student_history = history[history["id_student"].eq(student_id)]
        taken = set(student_history["code_module"])
        vector = self._student_vector(student_history)

        rows = []
        for module in self.modules:
            if module in taken:
                continue
            if vector is None:
                score = self.popularity_scores.get(module, 0.0)
            else:
                similarity = float(cosine_similarity(vector, self.course_vectors[module])[0, 0])
                score = 0.80 * similarity + 0.20 * self.popularity_scores.get(module, 0.0)
            rows.append(
                {
                    "id_student": student_id,
                    "code_module": module,
                    "content_score": score,
                    "content_reason": "Profile and prior behavior resemble successful students in this module.",
                }
            )
        return pd.DataFrame(rows).sort_values("content_score", ascending=False)

    def recommend(self, student_ids: list[int], history: pd.DataFrame) -> pd.DataFrame:
        frames = [self.score_student(student_id, history).head(self.top_k) for student_id in student_ids]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
