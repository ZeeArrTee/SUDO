# Task 3: Course Recommendation Engine

This implementation recommends the top 3 next-semester OULAD modules for a
student using two required approaches plus a hybrid ranking:

- content-based recommendation from course profiles and student history;
- user-user collaborative filtering from similar students' successful modules;
- cold-start fallback using smoothed historical module success rates.

## Run

```bash
pip install -r ../task1/requirements.txt
python task3_recommendation.py --data-dir ../data --output-dir outputs
```

By default the final recommendation file is generated for the first 1,000
students to keep the CSV compact:

```bash
python task3_recommendation.py --data-dir ../data --output-dir outputs --sample-students 5000
```

## Outputs

- `outputs/task3_student_course_history.csv`: one row per student-course enrollment.
- `outputs/task3_course_profiles.csv`: module-level success and behavior profiles.
- `outputs/task3_recommendations.csv`: top-3 recommendations from the best evaluated method.
- `outputs/task3_cold_start_recommendations.csv`: fallback recommendations for a new student.
- `outputs/task3_evaluation_metrics.csv`: precision@3, hit-rate@3, and coverage.
- `outputs/task3_holdout_evaluation_detail.csv`: held-out-course evaluation detail.
- `outputs/TASK3_RECOMMENDATION_REPORT.md`: methodology and results writeup.
- `PROCESS_WRITEUP.md`: implementation process and decision writeup.

## Evaluation

For students with multiple modules and at least one successful completion, the
latest successful module is held out. Recommenders are trained on the remaining
history and receive credit when the held-out module appears in the top 3.
