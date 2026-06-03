from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


KEYS = ["code_module", "code_presentation", "id_student"]
COMPONENTS = [
    "frequency_score",
    "recency_score",
    "consistency_score",
    "diversity_score",
    "assessment_pattern_score",
    "trend_score",
]


def label_archetypes(summary: pd.DataFrame) -> pd.DataFrame:
    summary = summary.copy()
    summary["archetype"] = pd.NA

    positive = summary["final_result"].isin(["Pass", "Distinction"])
    steady = (
        positive
        & summary["mean_score"].ge(summary["mean_score"].quantile(0.70))
        & summary["score_std"].le(summary["score_std"].quantile(0.40))
    )
    dropout = (
        summary["final_result"].eq("Withdrawn")
        & summary["active_weeks"].le(summary["active_weeks"].quantile(0.35))
    )
    recoverer = (
        positive
        & summary["recovery_delta"].ge(summary["recovery_delta"].quantile(0.90))
        & summary["early_score"].le(summary["early_score"].quantile(0.35))
    )

    summary.loc[steady, "archetype"] = "steady_engager"
    summary.loc[dropout, "archetype"] = "early_dropout"
    summary.loc[recoverer, "archetype"] = "late_recoverer"
    return summary.dropna(subset=["archetype"])


def main() -> None:
    output_dir = Path("outputs")
    weekly_path = output_dir / "task1_weekly_engagement_scores.csv"
    scored = pd.read_csv(weekly_path)
    scored = scored.sort_values(KEYS + ["week"])
    scored["base_component_score"] = scored[COMPONENTS].mean(axis=1)

    aggregations = {
        "final_result": ("final_result", "last"),
        "mean_score": ("base_component_score", "mean"),
        "score_std": ("base_component_score", "std"),
        "early_score": ("base_component_score", lambda s: s.head(4).mean()),
        "late_score": ("base_component_score", lambda s: s.tail(4).mean()),
        "active_weeks": ("total_clicks", lambda s: int((s > 0).sum())),
        "max_week": ("week", "max"),
    }
    for component in COMPONENTS:
        aggregations[f"mean_{component}"] = (component, "mean")

    summary = scored.groupby(KEYS, observed=True).agg(**aggregations).reset_index()
    summary["score_std"] = summary["score_std"].fillna(0)
    summary["recovery_delta"] = summary["late_score"] - summary["early_score"]
    labelled = label_archetypes(summary)

    feature_cols = [f"mean_{component}" for component in COMPONENTS]
    X = labelled[feature_cols]
    y = labelled["archetype"]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y))
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    classifier = model.named_steps["logisticregression"]
    importances = np.abs(classifier.coef_).mean(axis=0)
    weights = importances / importances.sum()

    weights_table = pd.DataFrame(
        {
            "feature": COMPONENTS,
            "optimized_weight": weights,
        }
    )
    weights_table.to_csv(output_dir / "task1_optimized_weights.csv", index=False)

    y_pred = model.predict(X.iloc[test_idx])
    report = classification_report(y.iloc[test_idx], y_pred, output_dict=True, zero_division=0)
    report_table = pd.DataFrame(report).transpose().reset_index(names="class_or_average")
    report_table.to_csv(output_dir / "task1_archetype_weight_model_report.csv", index=False)

    labels = list(classifier.classes_)
    matrix = pd.DataFrame(
        confusion_matrix(y.iloc[test_idx], y_pred, labels=labels),
        index=[f"actual_{label}" for label in labels],
        columns=[f"predicted_{label}" for label in labels],
    )
    matrix.to_csv(output_dir / "task1_archetype_weight_confusion_matrix.csv")

    print("Label counts")
    print(labelled["archetype"].value_counts().to_string())
    print()
    print("Optimized weights")
    print(weights_table.to_string(index=False))
    print()
    print("Macro F1", round(float(report["macro avg"]["f1-score"]), 4))


if __name__ == "__main__":
    main()
