from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import KEYS, TARGET_COLUMN
from .modeling import build_permutation_importance


FEATURE_MECHANISMS = {
    "days_since_last_activity_week6": "Longer inactivity gaps indicate disengagement before a formal fail or withdrawal appears.",
    "active_days_to_week6": "Fewer active days suggests the student is not returning to the learning environment regularly.",
    "active_weeks_to_week6": "Inactive early weeks are a strong sign that the student has not formed a study routine.",
    "weeks_with_zero_clicks": "Zero-click weeks expose silent disengagement that grades may not yet capture.",
    "clicks_to_week6": "Low early click volume means less exposure to course material and support resources.",
    "click_trend_slope_week6": "A falling early click trajectory shows momentum is worsening before the semester outcome is known.",
    "submission_rate_to_week6": "Missed early assessments show engagement is not converting into required academic work.",
    "late_submission_rate_to_week6": "Late submissions can indicate time-management pressure or loss of course pace.",
    "mean_score_to_week6": "Lower early scores can signal academic difficulty that may compound without intervention.",
}


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"

    display = df.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
        else:
            display[column] = display[column].astype(str)

    headers = [str(column) for column in display.columns]
    rows = display.values.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def calibration_table(predictions: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    out = predictions.copy()
    out["risk_bin"] = pd.cut(
        out["predicted_risk"],
        bins=np.linspace(0, 1, bins + 1),
        include_lowest=True,
    )
    return (
        out.groupby("risk_bin", observed=False)
        .agg(
            student_count=(TARGET_COLUMN, "size"),
            mean_predicted_risk=("predicted_risk", "mean"),
            actual_withdraw_or_fail_rate=(TARGET_COLUMN, "mean"),
        )
        .reset_index()
    )


def write_plots(calibration: pd.DataFrame, thresholds: pd.DataFrame, output_dir: Path) -> None:
    usable = calibration.dropna(subset=["mean_predicted_risk", "actual_withdraw_or_fail_rate"])

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", label="Perfect calibration")
    ax.plot(
        usable["mean_predicted_risk"],
        usable["actual_withdraw_or_fail_rate"],
        marker="o",
        color="#1f77b4",
        label="Model",
    )
    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Actual withdraw/fail rate")
    ax.set_title("Task 2 Calibration Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "task2_calibration_plot.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds["threshold"], thresholds["precision"], label="Precision", color="#2ca02c")
    ax.plot(thresholds["threshold"], thresholds["recall"], label="Recall", color="#d62728")
    ax.plot(thresholds["threshold"], thresholds["f1"], label="F1", color="#1f77b4")
    ax.set_xlabel("Alert threshold")
    ax.set_ylabel("Score")
    ax.set_title("Precision, Recall, and F1 by Threshold")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "task2_precision_recall_thresholds.png", dpi=180)
    plt.close(fig)


def build_alert_examples(predictions: pd.DataFrame, modeling_dataset: pd.DataFrame, importance: pd.DataFrame) -> pd.DataFrame:
    top_feature_names = importance.head(3)["feature"].tolist()
    merged = predictions.merge(modeling_dataset, on=KEYS + ["final_result", TARGET_COLUMN], how="left")
    alerts = merged[merged["predicted_alert"].eq(1)].sort_values("predicted_risk", ascending=False).head(10).copy()

    def risk_band(risk: float) -> str:
        if risk >= 0.70:
            return "Critical"
        if risk >= 0.50:
            return "High"
        return "Medium"

    def top_signals(row: pd.Series) -> str:
        parts = []
        for feature in top_feature_names:
            if feature in row.index:
                parts.append(f"{feature}={row[feature]}")
        return "; ".join(parts)

    alerts["risk_band"] = alerts["predicted_risk"].map(risk_band)
    alerts["advisor_message"] = alerts.apply(
        lambda row: (
            f"{row['risk_band']} disengagement risk before Week 6. "
            f"Risk={row['predicted_risk']:.0%}. Review early activity and contact student within 3 working days."
        ),
        axis=1,
    )
    alerts["top_signals"] = alerts.apply(top_signals, axis=1)
    return alerts[
        KEYS
        + [
            "final_result",
            "predicted_risk",
            "risk_band",
            "threshold",
            "top_signals",
            "advisor_message",
        ]
    ]


def write_markdown_summary(
    output_dir: Path,
    metrics: pd.DataFrame,
    importance: pd.DataFrame,
    calibration: pd.DataFrame,
) -> None:
    top_features = importance.head(3).copy()
    lines = [
        "# Task 2: Predictive Disengagement Model",
        "",
        "## Leakage Control",
        "",
        "The model predicts withdraw/fail risk at the end of Week 6. Raw VLE and assessment rows are filtered to dates <= 48 before aggregation, so future clicks, future submissions, and final outcomes are not used as features.",
        "",
        "## Recall Rationale",
        "",
        "The threshold is selected to prioritize recall because the product risk of missing a disengaging student is higher than the cost of asking an advisor to review an extra alert.",
        "",
        "## Final Metrics",
        "",
        markdown_table(metrics),
        "",
        "## Top 3 Risk Drivers",
        "",
    ]
    for _, row in top_features.iterrows():
        feature = row["feature"]
        lines.append(
            f"- `{feature}`: recall permutation importance {row['recall_importance_mean']:.4f}. "
            f"{FEATURE_MECHANISMS.get(feature, 'This feature changed recall when permuted, so it carries early-risk signal in the fitted model.')}"
        )
    lines.extend(
        [
            "",
            "## Calibration",
            "",
            "Calibration is reported by predicted-risk decile in `task2_calibration_bins.csv`; the calibration plot compares mean predicted risk against observed withdraw/fail rate.",
            "",
            markdown_table(calibration),
            "",
            "## Staff Alert Design",
            "",
            "Each alert includes student, course, calibrated risk, risk band, threshold, top model signals, and a concise advisor message. Critical alerts use risk >= 70%, High uses risk >= 50%, and Medium covers remaining students above the recall-optimized operating threshold.",
        ]
    )
    (output_dir / "TASK2_MODEL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_outputs(modeling_dataset: pd.DataFrame, results: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = results["predictions"]
    thresholds = results["thresholds"]
    metrics = results["metrics"]
    comparison = results["model_comparison"]
    confusion = results["confusion_matrix"]

    importance = build_permutation_importance(results["model"], results["X_test"], results["y_test"])
    calibration = calibration_table(predictions)
    alerts = build_alert_examples(predictions, modeling_dataset, importance)

    modeling_dataset.to_csv(output_dir / "task2_week6_modeling_dataset.csv", index=False)
    metrics.to_csv(output_dir / "task2_metrics.csv", index=False)
    comparison.to_csv(output_dir / "task2_model_comparison.csv", index=False)
    confusion.to_csv(output_dir / "task2_confusion_matrix.csv")
    predictions.to_csv(output_dir / "task2_predictions.csv", index=False)
    thresholds.to_csv(output_dir / "task2_precision_recall_thresholds.csv", index=False)
    importance.to_csv(output_dir / "task2_feature_importance.csv", index=False)
    calibration.to_csv(output_dir / "task2_calibration_bins.csv", index=False)
    alerts.to_csv(output_dir / "task2_alert_examples.csv", index=False)

    write_plots(calibration, thresholds, output_dir)
    write_markdown_summary(output_dir, metrics, importance, calibration)
