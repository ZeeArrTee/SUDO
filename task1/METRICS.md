# Task 1 Metrics and Scoring Framework

The engagement score is a dynamic 0-100 weekly score for each
`code_module`, `code_presentation`, `id_student`, and `week`.

The framework uses only behavioral signals available up to the current week:
VLE clickstream activity and assessment submission behavior. It does not use
the final result to calculate the score. Final results are used only afterward
to provide a data-backed rationale for whether each feature separates stronger
and weaker outcomes.

## Weekly Time Index

OULAD stores activity dates as day offsets from the start of the course.

```text
week = floor(max(date, 0) / 7)
```

Negative pre-course VLE dates are excluded from weekly engagement scoring
because the score is intended to reflect in-course trajectory.

## Raw Weekly Features

### 1. Total Clicks

```text
total_clicks = sum(sum_click) per student-course-week
```

This captures weekly VLE activity volume.

### 2. Active Days

```text
active_days = count_distinct(date) per student-course-week
```

This captures consistency. A learner active across several days is usually more
engaged than a learner with one isolated burst of clicks.

### 3. Active Sites

```text
active_sites = count_distinct(id_site) per student-course-week
```

This is retained in the output as a diagnostic breadth measure. It is not
directly weighted in the final score because `activity_diversity` is more
interpretable at the product level.

### 4. Activity Diversity

```text
activity_diversity = count_distinct(activity_type) per student-course-week
```

This measures whether a student is using a range of learning resources rather
than only one VLE area.

### 5. Last Activity Day

```text
last_activity_day = max(date) per student-course-week
```

This is used to calculate recency.

### 6. Assessment Submissions To Date

```text
submissions_to_date = cumulative count of submitted assessments up to current week
```

This measures whether weekly behavioral engagement is converting into academic
work.

### 7. Assessments Due To Date

```text
assessments_due_to_date = cumulative count of assessments with due date up to current week
```

This provides the denominator for assessment completion.

### 8. Late Submissions To Date

```text
late_submissions_to_date = cumulative count(date_submitted > assessment_due_date)
```

This captures assessment timeliness.

### 9. Mean Score To Date

```text
mean_score_to_date = expanding mean(score) for submitted assessments up to current week
```

This is included as a light assessment-quality signal. It is not the dominant
component because Task 1 asks for engagement trajectory, not just grade.

### 10. Weekly Click Trend Slope

For each student-course, the script fits a simple least-squares slope over the
latest rolling window of up to four weekly `total_clicks` values.

```text
weekly_click_trend_slope = slope(total_clicks over current week and previous 3 weeks)
```

Positive values mean activity is rising; negative values mean activity is
falling.

## Normalized Score Components

Each component is converted to a 0-100 scale before weighting.

### 1. Frequency Score

```text
frequency_score = percentile_rank(total_clicks within same course-presentation-week) * 100
```

Why percentile rank: raw click counts vary by course, week, and presentation.
Percentile ranking makes the measure comparable across course contexts.

### 2. Consistency Score

```text
consistency_score = min(active_days, 7) / 7 * 100
```

A student active every day of the week receives 100. A student active on one day
receives about 14.3.

### 3. Diversity Score

```text
p90_diversity = 90th percentile of activity_diversity within same course-presentation-week
diversity_score = min(activity_diversity / p90_diversity * 100, 100)
```

Using the weekly course-level 90th percentile avoids over-penalizing students in
weeks where the course itself exposes fewer VLE activity types.

### 4. Recency Score

First:

```text
days_since_last_activity = current_week * 7 + 6 - last_activity_day
```

Then:

```text
0-2 days      -> 100
3-7 days      -> 80
8-14 days     -> 55
15-28 days    -> 25
more than 28  -> 0
```

This creates an advisor-friendly signal: long inactivity gaps immediately lower
the score.

### 5. Assessment Pattern Score

```text
completion = submissions_to_date / assessments_due_to_date
timeliness = 1 - late_submissions_to_date / submissions_to_date
score_to_date = mean_score_to_date / 100

assessment_pattern_score =
    (0.50 * completion + 0.30 * timeliness + 0.20 * score_to_date) * 100
```

Defaults:

```text
No assessments due yet -> completion = 0.5, timeliness = 0.5, score_to_date = 0.5
Assessments due but none submitted -> completion = 0, timeliness = 0
No score yet -> score_to_date = 0.5
```

The component favors completion and timeliness over grade so it remains an
engagement metric rather than a pure performance metric.

### 6. Trend Score

```text
trend_scale = 75th percentile of absolute weekly_click_trend_slope
              within same course-presentation-week

trend_score = clip(50 + 50 * tanh(weekly_click_trend_slope / trend_scale), 0, 100)
```

A flat trend is centered near 50. Rising engagement moves the score toward 100;
falling engagement moves it toward 0. `tanh` prevents extreme slopes from
dominating.

## Final Engagement Score

```text
engagement_score =
    0.25 * frequency_score
  + 0.20 * recency_score
  + 0.15 * consistency_score
  + 0.15 * diversity_score
  + 0.15 * assessment_pattern_score
  + 0.10 * trend_score
```

The result is rounded to one decimal place.

## Weight Rationale

- Frequency gets the largest weight because VLE participation is the core
  behavioral signal in OULAD.
- Recency gets high weight because inactivity is actionable for staff.
- Consistency and diversity each receive medium weight because they separate
  sustained engagement from isolated bursts.
- Assessment pattern receives medium weight because submission behavior matters,
  but it should not turn the framework into a grade score.
- Trend receives a smaller weight because it is noisier week to week, but it is
  important for trajectory.

## Data-Backed Rationale Output

`task1_feature_rationale.csv` validates each component after scoring by
comparing it against final outcomes.

For each component, the script reports:

```text
spearman_corr_with_pass_or_distinction
mean_for_pass_or_distinction
mean_for_withdraw_or_fail
```

This does not train or tune the score using final results. It simply explains
whether each behavioral feature has evidence of separating successful and
unsuccessful students.

## Archetype Selection

The script selects three representative trajectories:

### Steady Engager

```text
final_result in {Pass, Distinction}
mean engagement score is high
score volatility is low
```

### Early Dropout

```text
final_result = Withdrawn
active weeks are low
late engagement score is low
```

### Late Recoverer

```text
final_result in {Pass, Distinction}
early engagement score is low
late engagement score rises strongly
```

These archetypes are exported week by week in
`task1_archetype_trajectories.csv`.
