# Studor Admin Dashboard

This static web app gives staff a student-level view across the three screening
tasks:

- Task 1: weekly engagement score, latest behavioral stats, and engagement plot.
- Task 2: Week 6 disengagement risk output and model feature data.
- Task 3: recommended courses and historical course records.

## Run

Serve the repository root so the app can fetch the task output CSV files:

```bash
python -m http.server 8765 --bind 127.0.0.1
```

Then open:

```text
http://127.0.0.1:8765/admin_dashboard/index.html
```

## Data Sources

- `task1/outputs/task1_weekly_engagement_scores.csv`
- `task2/outputs/task2_predictions.csv`
- `task2/outputs/task2_week6_modeling_dataset.csv`
- `task3/outputs/task3_recommendations.csv`
- `task3/outputs/task3_student_course_history.csv`

Task 2 predictions come from the held-out prediction output, so students outside
that split still show Week 6 model features but may not have a prediction row.
Task 3 recommendations are available for the generated recommendation sample;
course history is available for the full student-course history output.
