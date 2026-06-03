# Task 2 Methodology Writeup: Predictive Disengagement Model

## Objective

The goal of Task 2 is to predict, before the end of Week 6, which students are
likely to withdraw from or fail a course. The model is designed as an early
advisor-support signal rather than a final academic judgment. In product terms,
the output should help university staff decide which students need timely
outreach while there is still enough time to intervene.

The prediction target is binary:

- `1`: `Withdrawn` or `Fail`
- `0`: `Pass` or `Distinction`

This framing treats withdrawal and failure as forms of disengagement risk. It
also matches the operational use case: both outcomes warrant an early staff
review.

## Data Cutoff and Leakage Control

The prediction point is the end of Week 6. In OULAD day indexing, this means
the latest allowed event date is day `48`, calculated as:

```text
Week 6 cutoff = 6 * 7 + 6 = 48
```

The implementation filters raw clickstream and assessment events before any
aggregation:

- VLE events are restricted to `0 <= date <= 48`.
- Assessment submissions are restricted to `0 <= date_submitted <= 48`.
- Assessment due counts only include assessments with due dates up to day `48`.
- Final course outcomes are used only to create the target label, not as model
  features.

This creates an auditable Week 6 modeling table:

```text
outputs/task2_week6_modeling_dataset.csv
```

Materializing this table is important because it makes the no-leakage boundary
inspectable. Every model feature in that file is either known before the course
starts or observable by the Week 6 prediction point.

## Feature Engineering

The feature set combines three categories of information: early engagement,
early academic behavior, and static student/course context.

### Engagement Features

Clickstream behavior is aggregated from VLE events through Week 6. The main
features include:

- `clicks_to_week6`: total early VLE activity.
- `clicks_week_0` through `clicks_week_6`: weekly click trajectory.
- `mean_weekly_clicks`: average weekly activity.
- `std_weekly_clicks`: volatility in activity.
- `active_weeks_to_week6`: number of weeks with any VLE activity.
- `weeks_with_zero_clicks`: number of silent weeks.
- `active_days_to_week6`: number of unique active days.
- `active_sites_to_week6`: number of unique VLE resources visited.
- `activity_diversity_to_week6`: diversity of activity types.
- `click_trend_slope_week6`: direction of early activity over time.
- `days_since_last_activity_week6`: recency of last observed VLE interaction.
- `clicks_per_active_day_week6`: intensity of usage on active days.

These features are included because disengagement often appears behaviorally
before it appears in final grades. A student who stops visiting the VLE,
interacts with fewer resources, or shows a declining activity trend is more
likely to need early support.

### Assessment Features

Assessment behavior is also limited to Week 6:

- `assessments_due_to_week6`
- `submissions_to_week6`
- `late_submissions_to_week6`
- `submission_rate_to_week6`
- `late_submission_rate_to_week6`
- `mean_score_to_week6`

These features capture whether early engagement is converting into academic
progress. Missing or late submissions provide a stronger action signal than raw
click volume alone because advisors can connect outreach to a specific academic
task.

### Static Context Features

The model also uses information available before or at enrollment:

- student demographics such as age band, region, education level, disability,
  IMD band, and gender;
- academic context such as previous attempts and studied credits;
- course identifiers such as module and presentation.

These fields help the model account for different baseline risk patterns across
courses and student contexts. They are not sufficient on their own, but they
improve calibration and allow the model to compare early behavior within a
realistic course setting.

## Model Training

The implementation compares three models:

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | Alert Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hist Gradient Boosting | 0.36 | 0.7473 | 0.8385 | 0.7903 | 0.8668 | 0.5925 |
| Logistic Regression | 0.36 | 0.7418 | 0.8252 | 0.7813 | 0.8485 | 0.5874 |
| Random Forest | 0.40 | 0.7647 | 0.8111 | 0.7872 | 0.8618 | 0.5601 |

All models use a shared preprocessing approach:

- numeric features use median imputation;
- categorical features use most-frequent imputation and one-hot encoding;
- logistic regression scales numeric features;
- tree-based models use the raw numeric scale after imputation.

The selected model is calibrated histogram gradient boosting. It gives the best
combination of recall, F1, and ROC-AUC among the tested approaches while keeping
the alert volume bounded.

## Threshold Strategy

The brief asks to optimize for recall. This is appropriate because the product
cost of missing a genuinely at-risk student is higher than the cost of asking an
advisor to review an extra alert.

However, a threshold that alerts nearly every student is not operationally
useful. The implemented threshold policy therefore prioritizes recall while
also bounding the advisor queue:

```text
precision >= 0.45
recall >= 0.80
alert_rate <= 0.60
```

Within that feasible region, the threshold with the best F1 score is selected.
The final calibrated model uses threshold `0.36`.

Final test metrics:

| Metric | Value |
| --- | ---: |
| Precision | 0.7482 |
| Recall | 0.8399 |
| F1 | 0.7914 |
| ROC-AUC | 0.8664 |
| Alert rate | 0.5927 |

The confusion matrix is:

|  | Predicted No Alert | Predicted Alert |
| --- | ---: | ---: |
| Actual Pass or Distinction | 2630 | 1216 |
| Actual Withdraw or Fail | 689 | 3614 |

This means the model catches 3,614 of 4,303 disengaged students in the test
split, while missing 689. The false positives are acceptable in this framing
because the intervention is a staff review or check-in, not a punitive action.

## Calibration Analysis

The selected model is wrapped with sigmoid calibration so that predicted risks
can be interpreted as approximate probabilities. Calibration is evaluated by
binning predictions into deciles and comparing the mean predicted risk with the
actual withdraw/fail rate.

The calibration results show that the model is directionally well calibrated:

| Risk Bin | Mean Predicted Risk | Actual Withdraw/Fail Rate |
| --- | ---: | ---: |
| 0-10% | 0.0817 | 0.0594 |
| 10-20% | 0.1484 | 0.1354 |
| 20-30% | 0.2490 | 0.2797 |
| 30-40% | 0.3483 | 0.3871 |
| 40-50% | 0.4493 | 0.4608 |
| 50-60% | 0.5507 | 0.5175 |
| 60-70% | 0.6499 | 0.6394 |
| 70-80% | 0.7508 | 0.7332 |
| 80-90% | 0.8526 | 0.8698 |
| 90-100% | 0.9728 | 0.9740 |

The highest-risk bin is especially well calibrated: students predicted at
approximately 97.3% risk had an observed withdraw/fail rate of approximately
97.4%. This makes the risk score usable for alert prioritization, not just
classification.

## Model Interpretation

Feature importance is computed using permutation importance with recall as the
scoring metric. This measures how much recall drops when a feature is shuffled.

The top three drivers are:

1. `mean_score_to_week6`
   Early academic performance is the strongest recall driver. Lower early scores
   suggest the student is already struggling with course material and may need
   academic support before disengagement becomes irreversible.

2. `activity_diversity_to_week6`
   Students who interact with fewer activity types are using a narrower slice of
   the course environment. This may indicate shallow engagement or missed
   learning resources.

3. `clicks_per_active_day_week6`
   This captures the intensity of activity on days when the student is active.
   Low intensity can suggest that visits are brief or incomplete; unusually
   concentrated activity can also indicate catch-up behavior rather than steady
   study habits.

Together, these drivers show that the model is not only using grades. It
combines academic progress, breadth of engagement, and activity intensity to
detect risk.

## Staff Alert Design

The model output is translated into an advisor-facing alert rather than exposed
as a raw probability alone. Each alert includes:

- student ID;
- course module and presentation;
- calibrated risk probability;
- risk band;
- alert threshold;
- top model signals;
- concise advisor message.

Risk bands are:

| Band | Rule |
| --- | --- |
| Critical | risk >= 70% |
| High | risk >= 50% |
| Medium | risk >= operating threshold |

The recommended action is a low-stakes advisor review within three working
days. The alert should prompt the advisor to check recent activity, assessment
status, and available support options before contacting the student.

Example alert wording:

```text
Critical disengagement risk before Week 6. Risk=92%.
Review early activity and contact student within 3 working days.
```

This is intentionally framed as support triage. The model should not be used to
penalize students, block enrollment, or make automated academic decisions.

## Limitations and Next Steps

This implementation is suitable for a take-home prototype, but several
improvements would be needed before production:

- Validate the model on future course presentations rather than only a random
  held-out split.
- Monitor calibration by course because risk probabilities may drift across
  modules.
- Add advisor feedback loops so resolved alerts and false positives improve the
  model over time.
- Test fairness and disparate impact across demographic groups before launch.
- Replace generic feature importance with local explanations for each alert.

The current model is strongest as a Week 6 triage tool: it identifies a high
share of students who later withdraw or fail, provides calibrated probabilities,
and packages the prediction into an advisor workflow.
