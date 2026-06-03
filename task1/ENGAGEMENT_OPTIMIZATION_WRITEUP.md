# Task 1 Engagement Optimization Write-Up

## Feature Choices

The engagement score is built from six weekly behavioural features. Each feature captures a different type of student interaction, so the final score is not based only on raw click volume.

`frequency_score` measures how active a student was in the VLE during a given week. It is percentile-ranked within the same course and week, so students are compared fairly against peers in the same learning context.

`recency_score` measures how recently the student last interacted with the VLE. This is useful because long gaps in activity are often a strong early signal of disengagement.

`consistency_score` measures how many different days in the week the student was active. This separates regular engagement from one-off bursts of activity.

`diversity_score` measures the range of VLE activity types used by the student. Broader interaction suggests the student is engaging with more parts of the course, not only clicking through one resource type.

`assessment_pattern_score` captures whether the student is completing assessments, submitting on time, and maintaining reasonable scores. This links platform engagement to academic progress.

`trend_score` captures whether the student's weekly click activity is rising or falling over recent weeks. This helps identify changes in behaviour before the final outcome is known.

Together, these features provide a balanced view of engagement: volume, timing, regularity, breadth, assessment behaviour, and trajectory.

## Code Written

The main scoring logic is in:

```text
task1/src/scoring.py
```

This file calculates the six score components and combines them into a final `engagement_score`.

The score weights are stored in:

```text
task1/src/config.py
```

Originally, the weights were manually chosen. They were replaced with optimized weights derived from the data:

```text
frequency_score:           0.166276
recency_score:             0.398758
consistency_score:         0.159251
diversity_score:           0.123190
assessment_pattern_score:  0.093403
trend_score:               0.059123
```

The optimization script is:

```text
task1/optimize_task1_weights.py
```

This script calculates optimized weights from the generated weekly engagement data. It reads:

```text
task1/outputs/task1_weekly_engagement_scores.csv
```

It then builds student-course level summaries, derives archetype labels, trains a classifier, evaluates performance, and writes the optimized weights and diagnostics.

The optimization script produces:

```text
task1/outputs/task1_optimized_weights.csv
task1/outputs/task1_archetype_weight_model_report.csv
task1/outputs/task1_archetype_weight_confusion_matrix.csv
```

For visualization, the plotting script is:

```text
task1/plot_archetype_trends.py
```

This creates a Matplotlib plot showing average weekly engagement trends for the selected archetypes. The final chart displays:

```text
steady
early_dropout
late_recoverer
```

The x-axis is `week`, and the y-axis is `weekly engagement score`. The plot is cut off at week 33 to avoid the end-of-course drop-off artifact.

The plotting script produces:

```text
task1/outputs/task1_extended_archetype_weekly_trends.png
task1/outputs/task1_extended_labelled_archetype_weekly_scores.csv
```

## Training Process

The goal of training was to find the best weights for the six score components so that the engagement score better separates student behaviour archetypes.

The process was:

1. Generate weekly engagement scores for every student-course-week.
2. Summarize each student-course trajectory into one row.
3. Create archetype labels from trajectory behaviour.
4. Train a multiclass classifier.
5. Extract the learned feature importance as optimized weights.
6. Normalize the weights so they sum to 1.
7. Insert the optimized weights back into the scoring configuration.
8. Regenerate the weekly engagement outputs using the learned weights.

The classifier was trained to distinguish three main archetypes:

```text
steady_engager
early_dropout
late_recoverer
```

To avoid circular logic, the archetype labels were not based directly on the final weighted `engagement_score`. Instead, they were based on a neutral average of the six component scores. This means the model was learning from the underlying behavioural signals rather than simply reproducing the old weighted score.

The model used was logistic regression. This was chosen because it is interpretable: the learned coefficients can be converted into clear feature weights. More complex models could potentially improve prediction accuracy, but they would make the scoring framework harder to explain.

The dataset was split into training and held-out validation data using stratified sampling, so each archetype was represented in both sets.

The final model achieved:

```text
macro F1: 0.9374
accuracy: 0.9747
```

The confusion matrix showed strong performance for steady engagers and early dropouts, while late recoverers were harder to classify but still reasonably captured.

## Final Interpretation

The optimized weights show that `recency_score` is the strongest signal. This makes sense because students who stop interacting with the platform are much more likely to resemble dropout behaviour.

The next strongest signals are `frequency_score` and `consistency_score`, which capture how often and how regularly students interact with the course.

`diversity_score`, `assessment_pattern_score`, and `trend_score` still contribute, but with smaller weights. These are useful supporting signals, but they are not as dominant as recent and regular activity.

The final scoring framework is data-driven, explainable, and aligned with the archetype classification task.
