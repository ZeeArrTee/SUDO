from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from optimize_task1_weights import COMPONENTS, KEYS, label_archetypes


COLORS = {
    "steady_engager": "#2ca02c",
    "early_dropout": "#d62728",
    "late_recoverer": "#1f77b4",
}

EXTENDED_COLORS = {
    "steady_high": "#2ca02c",
    "early_dropout": "#d62728",
    "late_recoverer": "#1f77b4",
}

DISPLAY_NAMES = {
    "steady_engager": "Steady engager",
    "early_dropout": "Early dropout",
    "late_recoverer": "Late recoverer",
}

EXTENDED_DISPLAY_NAMES = {
    "steady_high": "Steady",
    "early_dropout": "Early dropout",
    "late_recoverer": "Late recoverer",
}

MAX_PLOT_WEEK = 33


def build_labelled_weekly_scores(scored: pd.DataFrame) -> pd.DataFrame:
    scored = scored.sort_values(KEYS + ["week"]).copy()
    scored["base_component_score"] = scored[COMPONENTS].mean(axis=1)

    summary = (
        scored.groupby(KEYS, observed=True)
        .agg(
            final_result=("final_result", "last"),
            mean_score=("base_component_score", "mean"),
            score_std=("base_component_score", "std"),
            early_score=("base_component_score", lambda s: s.head(4).mean()),
            late_score=("base_component_score", lambda s: s.tail(4).mean()),
            active_weeks=("total_clicks", lambda s: int((s > 0).sum())),
        )
        .reset_index()
    )
    summary["score_std"] = summary["score_std"].fillna(0)
    summary["recovery_delta"] = summary["late_score"] - summary["early_score"]

    labelled = label_archetypes(summary)[KEYS + ["archetype"]]
    return scored.merge(labelled, on=KEYS, how="inner")


def summarize_trajectories(scored: pd.DataFrame) -> pd.DataFrame:
    scored = scored.sort_values(KEYS + ["week"]).copy()
    scored["base_component_score"] = scored[COMPONENTS].mean(axis=1)
    summary = (
        scored.groupby(KEYS, observed=True)
        .agg(
            final_result=("final_result", "last"),
            mean_score=("base_component_score", "mean"),
            score_std=("base_component_score", "std"),
            early_score=("base_component_score", lambda s: s.head(4).mean()),
            middle_score=("base_component_score", lambda s: s.iloc[len(s) // 3 : max(len(s) // 3 + 1, 2 * len(s) // 3)].mean()),
            late_score=("base_component_score", lambda s: s.tail(4).mean()),
            active_weeks=("total_clicks", lambda s: int((s > 0).sum())),
        )
        .reset_index()
    )
    summary["score_std"] = summary["score_std"].fillna(0)
    summary["recovery_delta"] = summary["late_score"] - summary["early_score"]
    summary["drop_delta"] = summary["early_score"] - summary["late_score"]
    return summary


def label_extended_archetypes(summary: pd.DataFrame) -> pd.DataFrame:
    labelled = summary.copy()
    labelled["plot_archetype"] = "unclassified"

    positive = labelled["final_result"].isin(["Pass", "Distinction"])
    mean_q70 = labelled["mean_score"].quantile(0.70)
    mean_q35 = labelled["mean_score"].quantile(0.35)
    std_q40 = labelled["score_std"].quantile(0.40)
    std_q75 = labelled["score_std"].quantile(0.75)
    active_q35 = labelled["active_weeks"].quantile(0.35)
    recovery_q90 = labelled["recovery_delta"].quantile(0.90)
    drop_q80 = labelled["drop_delta"].quantile(0.80)

    steady_high = positive & labelled["mean_score"].ge(mean_q70) & labelled["score_std"].le(std_q40)
    steady_low = labelled["mean_score"].le(mean_q35) & labelled["score_std"].le(std_q40)
    early_dropout = labelled["final_result"].eq("Withdrawn") & (
        labelled["active_weeks"].le(active_q35) | labelled["drop_delta"].ge(drop_q80)
    )
    late_recoverer = (
        positive
        & labelled["recovery_delta"].ge(recovery_q90)
        & labelled["late_score"].gt(labelled["middle_score"])
        & labelled["late_score"].gt(labelled["early_score"])
    )
    volatile = labelled["score_std"].ge(std_q75) & ~early_dropout & ~late_recoverer

    labelled.loc[steady_high, "plot_archetype"] = "steady_high"
    labelled.loc[steady_low & labelled["plot_archetype"].eq("unclassified"), "plot_archetype"] = "steady_low"
    labelled.loc[early_dropout, "plot_archetype"] = "early_dropout"
    labelled.loc[late_recoverer, "plot_archetype"] = "late_recoverer"
    labelled.loc[volatile & labelled["plot_archetype"].eq("unclassified"), "plot_archetype"] = "volatile_engager"
    return labelled


def build_extended_labelled_weekly_scores(scored: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_trajectories(scored)
    labelled = label_extended_archetypes(summary)[KEYS + ["plot_archetype"]]
    return scored.merge(labelled, on=KEYS, how="left")


def plot_archetype_trends(labelled: pd.DataFrame, output_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(13, 7))
    labelled = labelled[labelled["week"].le(MAX_PLOT_WEEK)]

    for archetype, color in COLORS.items():
        archetype_df = labelled[labelled["archetype"].eq(archetype)]
        sampled_keys = (
            archetype_df[KEYS]
            .drop_duplicates()
            .sample(n=min(40, archetype_df[KEYS].drop_duplicates().shape[0]), random_state=42)
        )
        sampled = archetype_df.merge(sampled_keys, on=KEYS, how="inner")

        for _, trajectory in sampled.groupby(KEYS, observed=True):
            ax.plot(
                trajectory["week"],
                trajectory["engagement_score"],
                color=color,
                alpha=0.08,
                linewidth=0.8,
            )

        average = (
            archetype_df.groupby("week", as_index=False, observed=True)["engagement_score"]
            .mean()
            .sort_values("week")
        )
        ax.plot(
            average["week"],
            average["engagement_score"],
            color=color,
            linewidth=3,
            label=f"{DISPLAY_NAMES[archetype]} average",
        )

    ax.set_title("Weekly Engagement Score by Archetype")
    ax.set_xlabel("Week")
    ax.set_ylabel("Weekly score")
    ax.set_ylim(0, 100)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_extended_archetype_trends(labelled: pd.DataFrame, output_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(14, 7.5))
    labelled = labelled[labelled["week"].le(MAX_PLOT_WEEK)]

    for archetype, color in EXTENDED_COLORS.items():
        archetype_df = labelled[labelled["plot_archetype"].eq(archetype)]
        if archetype_df.empty:
            continue

        average = (
            archetype_df.groupby("week", as_index=False, observed=True)["engagement_score"]
            .mean()
            .sort_values("week")
        )
        ax.plot(
            average["week"],
            average["engagement_score"],
            color=color,
            linewidth=3,
            label=f"{EXTENDED_DISPLAY_NAMES[archetype]} average",
        )

    ax.set_title("Weekly Engagement Score by Archetype")
    ax.set_xlabel("Week")
    ax.set_ylabel("Weekly score")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, MAX_PLOT_WEEK)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    output_dir = Path("outputs")
    scored = pd.read_csv(output_dir / "task1_weekly_engagement_scores.csv")
    labelled = build_labelled_weekly_scores(scored)
    extended_labelled = build_extended_labelled_weekly_scores(scored)

    plot_archetype_trends(labelled, output_dir / "task1_archetype_weekly_trends.png")
    plot_extended_archetype_trends(
        extended_labelled,
        output_dir / "task1_extended_archetype_weekly_trends.png",
    )
    labelled[KEYS + ["final_result", "week", "archetype", "engagement_score"]].to_csv(
        output_dir / "task1_labelled_archetype_weekly_scores.csv",
        index=False,
    )
    extended_labelled[
        KEYS + ["final_result", "week", "plot_archetype", "engagement_score"]
    ].to_csv(
        output_dir / "task1_extended_labelled_archetype_weekly_scores.csv",
        index=False,
    )

    counts = labelled[KEYS + ["archetype"]].drop_duplicates()["archetype"].value_counts()
    extended_counts = (
        extended_labelled[KEYS + ["plot_archetype"]]
        .drop_duplicates()["plot_archetype"]
        .value_counts()
    )
    print("Labelled student-course counts")
    print(counts.to_string())
    print()
    print("Extended labelled student-course counts")
    print(extended_counts.to_string())
    print("Wrote outputs/task1_archetype_weekly_trends.png")
    print("Wrote outputs/task1_labelled_archetype_weekly_scores.csv")
    print("Wrote outputs/task1_extended_archetype_weekly_trends.png")
    print("Wrote outputs/task1_extended_labelled_archetype_weekly_scores.csv")


if __name__ == "__main__":
    main()
