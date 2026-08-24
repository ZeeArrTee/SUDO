# Studor PathAI Screening Project

This repository contains a data science screening project for Studor's PathAI
concept. The project uses the Open University Learning Analytics Dataset
(OULAD) to build three connected product capabilities:

1. **Behavioral engagement scoring** - a dynamic week-by-week student engagement
   score from 0 to 100.
2. **Predictive disengagement modeling** - a Week 6 model that predicts whether
   a student is likely to fail or withdraw.
3. **Course recommendation** - a top-3 course/module recommendation engine using
   content-based and collaborative filtering approaches.

The project also includes a lightweight HTML admin dashboard for looking up a
student ID and viewing their engagement, risk, and course recommendation data in
one place.

## Data Notice

The raw dataset is **not included in this GitHub repository**.

The `data/` directory is ignored by Git because the OULAD CSV files are large
raw extracts. To reproduce the project, download the Open University Learning
Analytics Dataset from Kaggle and place the CSV files in a local `data/` folder
at the repository root.

Expected local structure:

```text
SUDO/
  data/
    assessments.csv
    courses.csv
    studentAssessment.csv
    studentInfo.csv
    studentRegistration.csv
    studentVle_0.csv
    studentVle_1.csv
    ...
    studentVle_7.csv
    vle.csv
```

## Repository Structure

```text
SUDO/
  admin_dashboard/              Static admin web app
  task1/                        Behavioral scoring framework
  task2/                        Predictive disengagement model
  task3/                        Course recommendation engine
  STUDOR DS SCREENING PROJECT.* Original project brief
  VIDEO_WALKTHROUGH_SCRIPT.md   10-minute presentation script
```

## Environment Setup

Use Python 3.10+.

Install dependencies from the central requirements file:

```bash
pip install -r requirements.txt
```

The project uses:

- pandas
- numpy
- scikit-learn
- matplotlib

## Run Task 1: Behavioral Scoring

```bash
cd task1
python task1_engagement.py --data-dir ../data --output-dir outputs
```

Key outputs:

- `task1/outputs/task1_weekly_engagement_scores.csv`
- `task1/outputs/task1_archetype_trajectories.csv`
- `task1/outputs/task1_feature_rationale.csv`

Task 1 creates weekly engagement scores and representative student engagement
trajectories.

## Run Task 2: Predictive Disengagement Model

```bash
cd task2
python task2_disengagement.py --data-dir ../data --output-dir outputs
```

Key outputs:

- `task2/outputs/task2_week6_modeling_dataset.csv`
- `task2/outputs/task2_metrics.csv`
- `task2/outputs/task2_confusion_matrix.csv`
- `task2/outputs/task2_calibration_bins.csv`
- `task2/outputs/task2_feature_importance.csv`
- `task2/outputs/task2_alert_examples.csv`
- `task2/outputs/task2_model_comparison.png`
- `task2/outputs/TASK2_MODEL_REPORT.md`

Task 2 predicts whether a student will fail or withdraw using only data
available through the end of Week 6. The implementation explicitly filters raw
events before aggregation to avoid leakage.

## Run Task 3: Course Recommendation Engine

```bash
cd task3
python task3_recommendation.py --data-dir ../data --output-dir outputs
```

Key outputs:

- `task3/outputs/task3_student_course_history.csv`
- `task3/outputs/task3_course_profiles.csv`
- `task3/outputs/task3_recommendations.csv`
- `task3/outputs/task3_cold_start_recommendations.csv`
- `task3/outputs/task3_evaluation_metrics.csv`
- `task3/outputs/task3_method_comparison.png`
- `task3/outputs/TASK3_RECOMMENDATION_REPORT.md`

Task 3 compares content-based recommendation, collaborative filtering, and a
hybrid approach. The final recommendation output uses the best evaluated method.

## Run The Admin Dashboard

The dashboard is a static HTML app that reads the generated CSV outputs from the
three tasks.

From the repository root:

```bash
python -m http.server 8765 --bind 127.0.0.1
```

Then open:

```text
http://127.0.0.1:8765/admin_dashboard/index.html
```

Enter a student ID to view:

- Task 1 general engagement statistics and weekly engagement graph;
- Task 2 Week 6 predicted failure/withdrawal risk and model feature data;
- Task 3 recommended courses and course history.

## Generated Outputs

Generated output folders are ignored by Git:

```text
task1/outputs/
task2/outputs/
task3/outputs/
```

Run the task scripts locally to regenerate them.

## Notes For Reviewers

- The raw OULAD data is intentionally excluded from GitHub.
- The task outputs are reproducible from the scripts once the local `data/`
  directory is populated.
- Each task folder contains its own README and methodology/report artifacts.
