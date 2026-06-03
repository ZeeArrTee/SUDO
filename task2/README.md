# Task 2: Predictive Disengagement Model

This implementation predicts which OULAD student-course enrollments are likely
to withdraw or fail using only data available through the end of Week 6.

## Run

```bash
pip install -r ../task1/requirements.txt
python task2_disengagement.py --data-dir ../data --output-dir outputs
```

## Leakage Boundary

The prediction point is the end of Week 6. VLE and assessment events are
filtered to `date <= 48` before feature aggregation. The target is derived only
from `final_result` after features are built:

- `Withdrawn` or `Fail` = 1
- `Pass` or `Distinction` = 0

## Outputs

- `outputs/task2_week6_modeling_dataset.csv`: auditable Week 6 feature table.
- `outputs/task2_metrics.csv`: precision, recall, F1, ROC-AUC, and alert rate.
- `outputs/task2_confusion_matrix.csv`: binary confusion matrix.
- `outputs/task2_calibration_bins.csv`: predicted risk vs observed outcome rate.
- `outputs/task2_feature_importance.csv`: permutation importance optimized for recall.
- `outputs/task2_alert_examples.csv`: advisor-facing alert examples.
- `outputs/TASK2_MODEL_REPORT.md`: concise report text for the final writeup.
- `outputs/task2_calibration_plot.png`: calibration curve.
- `outputs/task2_precision_recall_thresholds.png`: threshold tradeoff chart.
- `METHODOLOGY_WRITEUP.md`: methodology-focused explanation for the report.

## Product Framing

The operating threshold is selected to prioritize recall because missing a
student who is already disengaging is more costly than sending an additional
advisor review. Alerts include risk band, calibrated risk, top model signals,
and a suggested advisor action.
