# Task 1: Behavioral Scoring Framework

This implementation reads the OULAD files in `data/` and creates a dynamic
weekly engagement score from 0 to 100 for every student-course enrollment.

## Run

```bash
pip install -r requirements.txt
python task1_engagement.py --data-dir ../data --output-dir outputs
```

## Outputs

- `outputs/task1_weekly_engagement_scores.csv`: one row per student-course-week.
- `outputs/task1_archetype_trajectories.csv`: week-by-week trajectories for a
  steady engager, early dropout, and late recoverer when matching students exist.
- `outputs/task1_feature_rationale.csv`: data-backed rationale table comparing
  each score component against pass/distinction outcomes.

## Project Structure

- `task1_engagement.py`: command-line entry point.
- `src/data_loading.py`: CSV loading, week indexing, and VLE/assessment
  aggregation.
- `src/features.py`: feature table assembly and rolling trend calculation.
- `src/scoring.py`: normalized score components and final 0-100 score.
- `src/reporting.py`: feature rationale, archetype selection, and output files.
- `src/config.py`: shared keys and score weights.
- `METRICS.md`: formulas and rationale for every metric.

## Score Design

The score is intentionally transparent for a product setting. It combines six
behavioral components:

- `frequency_score`: percentile-ranked weekly VLE clicks within the same course
  and week.
- `recency_score`: how recently the student last interacted with the VLE.
- `consistency_score`: number of active days in the week, capped at seven.
- `diversity_score`: breadth of VLE activity types used that week.
- `assessment_pattern_score`: cumulative assessment completion, timeliness, and
  score-to-date.
- `trend_score`: four-week clickstream trajectory slope.

Weights are defined in `score_weekly_engagement()` and can be tuned without
changing the feature pipeline.
