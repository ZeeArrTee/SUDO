# 10-Minute Walkthrough Script: Studor PathAI Screening Project

## 0:00-0:45 - Opening

Hi, I am going to walk through my Studor PathAI screening project.

The goal of the project was to turn student behavioral and academic data into
three product-ready outputs:

1. a dynamic student engagement score,
2. an early disengagement prediction model,
3. and a course recommendation engine.

I used the Open University Learning Analytics Dataset, or OULAD, which includes
student profiles, course enrollments, VLE clickstream behavior, assessment data,
and final outcomes such as pass, distinction, fail, and withdrawn.

The product framing I used was: how can this data help university staff identify
students who need support earlier, and how can it help students find more
suitable learning opportunities?

## 0:45-2:30 - Task 1: Behavioral Scoring Framework

For Task 1, I built a dynamic engagement score from 0 to 100.

The important design choice was that the score is weekly, not static. Instead of
summarizing a student only at the end of the semester, the pipeline builds a
week-by-week engagement trajectory.

The features come from VLE behavior and assessment behavior. The main components
are:

- frequency, based on weekly click activity;
- recency, based on how recently the student interacted with the VLE;
- consistency, based on active days;
- diversity, based on how many types of learning activities the student used;
- assessment pattern, based on submissions, lateness, and scores to date;
- and trend, based on whether click activity is rising or falling.

The score is designed to be interpretable. Each component maps to something a
staff member can understand and act on. For example, a low recency score means
the student has not interacted with the platform recently. A falling trend score
means their behavior is moving in the wrong direction even if their current
grade has not yet collapsed.

The output includes a CSV with one row per student, course, and week. I also
generated representative engagement trajectories for archetypes such as steady
engagers, early dropouts, and late recoverers.

In the admin dashboard, this appears in the Task 1 tab. When I input a student
ID, the dashboard shows their latest engagement snapshot and a graph of their
weekly engagement score over time.

## 2:30-5:15 - Task 2: Predictive Disengagement Model

For Task 2, the goal was to predict which students would fail or withdraw before
Week 6.

The binary target is:

- withdrawn or fail equals 1,
- pass or distinction equals 0.

The most important technical constraint was leakage prevention. The model can
only use data available at the prediction point. I set the cutoff as the end of
Week 6, which corresponds to day 48 in OULAD.

That means VLE events and assessment submissions are filtered before feature
aggregation. The model never sees future clicks, future assessment submissions,
or final outcome information as features.

The Week 6 feature table includes:

- total clicks through Week 6,
- active days and active weeks,
- activity diversity,
- weeks with zero clicks,
- click trend slope,
- days since last activity,
- submission rate,
- late submission rate,
- mean score to Week 6,
- and static student context such as education level, studied credits, previous
  attempts, and course module.

I compared logistic regression, random forest, and histogram gradient boosting.
The final selected model was calibrated histogram gradient boosting.

The final metrics were:

- precision: about 0.75,
- recall: about 0.84,
- F1: about 0.79,
- ROC-AUC: about 0.87.

I optimized for recall because the product cost of missing an at-risk student is
higher than the cost of asking an advisor to review an extra alert. However, I
also constrained the alert rate so the system would not simply flag almost every
student.

The final threshold was 0.36. At that operating point, the model catches most
students who later fail or withdraw while keeping the alert queue more usable.

I also performed calibration analysis. This checks whether a predicted 70
percent risk actually corresponds to roughly a 70 percent observed failure or
withdrawal rate. The model was directionally well calibrated, especially in the
highest-risk bands.

The top drivers of recall were early score, activity diversity, and clicks per
active day. That tells a useful story: the model is not only using grades, and
it is not only using click volume. It combines academic progress, breadth of
engagement, and behavioral intensity.

In the dashboard, this appears in the Task 2 tab. Staff can see the predicted
risk, whether an alert triggered, the alert threshold, and the Week 6 feature
data that fed the prediction.

## 5:15-7:30 - Task 3: Course Recommendation Engine

For Task 3, I built a course recommendation engine that recommends the top three
modules for a student.

I treated the primary user as the student, with advisors as a secondary reviewer.
So the output includes not only the recommended module, but also a score and a
plain-language reason.

The first step was to build a student-course history table. This combines:

- student demographics and profile fields,
- module and presentation information,
- VLE engagement aggregates,
- assessment behavior,
- and final course outcomes.

Successful completion is defined as pass or distinction.

I implemented two recommendation approaches.

The first is content-based recommendation. It builds profiles of students who
successfully completed each module. Then it compares a target student's profile
and prior behavior to those successful-student profiles using cosine similarity.

The second is collaborative filtering. It builds a student-module matrix where
successful completion is 1. It then finds similar students and recommends
modules that similar students completed successfully.

I also implemented a cold-start fallback. For a brand-new student with no course
history, the system recommends modules using smoothed historical success rates.
The smoothing is important because it prevents small courses from being
over-ranked because of noisy pass rates.

For evaluation, I used a holdout approach. For students with multiple module
enrollments and at least one successful completion, I hid their latest
successful module. Then I checked whether the recommender placed that hidden
module in the top three.

The content-based method performed best:

- hit-rate at 3 was about 0.31,
- precision at 3 was about 0.10,
- and coverage was 1.0.

Collaborative filtering performed worse, which makes sense for this dataset.
OULAD has a small catalog and limited repeated course histories per student, so
there is not enough overlap for collaborative filtering to perform strongly.

Because content-based recommendation performed best, I used it for the final
recommendation output.

In the dashboard, this appears in the Task 3 tab. Staff can see the student's
recommended modules, recommendation score, method used, adjusted historical
success rate, and the student's course history.

## 7:30-8:45 - Admin Dashboard Demo

I also built a lightweight HTML admin dashboard to make the outputs easier to
inspect.

The dashboard loads the CSV outputs from all three tasks. A staff member enters
a student ID and sees three tabs.

The Task 1 tab shows general engagement information and a graph of the student's
weekly engagement trajectory.

The Task 2 tab shows the Week 6 risk prediction, alert status, threshold, and
model feature data.

The Task 3 tab shows recommended courses and course history.

The purpose of the dashboard is to connect the modeling outputs to a realistic
admin workflow. A model score by itself is not enough. Staff need to understand
what changed, why the student is flagged, and what action they might take next.

## 8:45-9:30 - Key Decision

One key decision I made was to prioritize interpretability and leakage control
over model complexity.

For Task 2 especially, it would be easy to accidentally include future data and
get inflated metrics. I avoided that by explicitly materializing a Week 6
modeling dataset and filtering raw events before aggregation.

That makes the model more trustworthy. It also makes the pipeline easier to
explain to university administrators, because every feature can be traced back
to information that was actually available at the time of prediction.

## 9:30-10:00 - What I Would Improve

With more time, I would improve the project in three ways.

First, I would evaluate the predictive model on future course presentations,
not just a held-out split, to better simulate deployment.

Second, I would add fairness and bias checks across demographic groups before
using the alerts in a real university setting.

Third, I would enrich the recommendation engine with prerequisites, student
goals, and course availability rules. That would make the recommendations more
actionable for real enrollment decisions.

Overall, this project turns raw learning analytics data into three connected
PathAI-style product capabilities: engagement monitoring, early risk detection,
and course recommendation.

Thank you.
