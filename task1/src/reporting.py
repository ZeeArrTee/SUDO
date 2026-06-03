from __future__ import annotations

import numpy as np
import pandas as pd

from .config import KEYS


SCORE_OUTPUT_COLUMNS = KEYS + [
    "final_result",
    "week",
    "engagement_score",
    "frequency_score",
    "recency_score",
    "consistency_score",
    "diversity_score",
    "assessment_pattern_score",
    "trend_score",
    "total_clicks",
    "active_days",
    "active_sites",
    "activity_diversity",
    "days_since_last_activity",
    "weekly_click_trend_slope",
    "assessments_due_to_date",
    "submissions_to_date",
    "late_submissions_to_date",
    "mean_score_to_date",
]


def build_feature_rationale(scored: pd.DataFrame) -> pd.DataFrame:
    latest = scored.sort_values("week").groupby(KEYS, as_index=False).tail(1)
    latest["positive_outcome"] = latest["final_result"].isin(["Pass", "Distinction"]).astype(int)

    rationale_text = {
        "frequency_score": "Learners who keep returning to the VLE are more likely to be actively working through material.",
        "recency_score": "Long gaps since last activity are an immediate disengagement signal advisors can act on.",
        "consistency_score": "Engagement spread across multiple days is healthier than one burst of activity.",
        "diversity_score": "Using a broader set of activity types suggests deeper course participation, not just passive browsing.",
        "assessment_pattern_score": "On-time submissions and sustained scores indicate that engagement is converting into academic work.",
        "trend_score": "A rising or falling click trajectory captures direction of travel before final outcomes are known.",
    }

    rows = []
    for feature, rationale in rationale_text.items():
        corr = latest[[feature, "positive_outcome"]].corr(method="spearman").iloc[0, 1]
        pos_mean = latest.loc[latest["positive_outcome"].eq(1), feature].mean()
        neg_mean = latest.loc[latest["positive_outcome"].eq(0), feature].mean()
        rows.append(
            {
                "feature": feature,
                "product_rationale": rationale,
                "spearman_corr_with_pass_or_distinction": round(float(corr), 4)
                if pd.notna(corr)
                else np.nan,
                "mean_for_pass_or_distinction": round(float(pos_mean), 2),
                "mean_for_withdraw_or_fail": round(float(neg_mean), 2),
            }
        )
    return pd.DataFrame(rows)


def pick_archetypes(scored: pd.DataFrame) -> pd.DataFrame:
    summary = (
        scored.groupby(KEYS + ["final_result"], observed=True)
        .agg(
            mean_score=("engagement_score", "mean"),
            score_std=("engagement_score", "std"),
            early_score=("engagement_score", lambda s: s.head(4).mean()),
            late_score=("engagement_score", lambda s: s.tail(4).mean()),
            active_weeks=("total_clicks", lambda s: int((s > 0).sum())),
            max_week=("week", "max"),
        )
        .reset_index()
    )
    summary["recovery_delta"] = summary["late_score"] - summary["early_score"]

    candidates = []
    steady = summary[
        summary["final_result"].isin(["Pass", "Distinction"])
        & summary["mean_score"].ge(summary["mean_score"].quantile(0.70))
        & summary["score_std"].le(summary["score_std"].quantile(0.40))
    ].sort_values(["mean_score", "score_std"], ascending=[False, True])
    if not steady.empty:
        candidates.append(("steady_engager", steady.iloc[0]))

    dropout = summary[
        summary["final_result"].eq("Withdrawn")
        & summary["active_weeks"].le(summary["active_weeks"].quantile(0.35))
    ].sort_values(["active_weeks", "late_score"], ascending=[True, True])
    if not dropout.empty:
        candidates.append(("early_dropout", dropout.iloc[0]))

    recoverer = summary[
        summary["final_result"].isin(["Pass", "Distinction"])
        & summary["recovery_delta"].ge(summary["recovery_delta"].quantile(0.90))
        & summary["early_score"].le(summary["early_score"].quantile(0.35))
    ].sort_values("recovery_delta", ascending=False)
    if not recoverer.empty:
        candidates.append(("late_recoverer", recoverer.iloc[0]))

    frames = []
    for name, row in candidates:
        mask = (
            scored["code_module"].eq(row["code_module"])
            & scored["code_presentation"].eq(row["code_presentation"])
            & scored["id_student"].eq(row["id_student"])
        )
        trajectory = scored.loc[mask].copy()
        trajectory.insert(0, "archetype", name)
        frames.append(trajectory)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def write_outputs(scored: pd.DataFrame, output_dir) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rationale = build_feature_rationale(scored)
    archetypes = pick_archetypes(scored)

    scored[SCORE_OUTPUT_COLUMNS].to_csv(output_dir / "task1_weekly_engagement_scores.csv", index=False)
    rationale.to_csv(output_dir / "task1_feature_rationale.csv", index=False)
    archetypes[["archetype"] + SCORE_OUTPUT_COLUMNS].to_csv(
        output_dir / "task1_archetype_trajectories.csv", index=False
    )

