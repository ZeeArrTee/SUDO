# Task 3 Process Writeup: Course Recommendation Engine

## 1. Starting Point

Task 3 asks for a course recommendation engine that suggests the three most
suitable courses for a student's next semester. The brief specifically requires
at least two recommendation approaches, a justified similarity metric, a
cold-start strategy, and an evaluation metric.

I treated the primary user as the student, with the assumption that advisors may
also review the recommendations. This shaped the implementation: the output is
not just a course ID list, but includes method selection, recommendation score,
historical success rate, and explanation text.

## 2. Data Preparation

The first step was to create a single student-course history table from the
OULAD files. The implementation combines:

- `studentInfo.csv` for student profile, demographics, course enrollment, and
  final outcome;
- `courses.csv` for module presentation length;
- `studentVle_*.csv` and `vle.csv` for VLE engagement behavior;
- `assessments.csv` and `studentAssessment.csv` for assessment submission and
  score behavior.

The generated table has one row per student-course enrollment and is written to:

```text
outputs/task3_student_course_history.csv
```

The target outcome used for recommendation learning is:

```text
Pass or Distinction = successful completion
Fail or Withdrawn = unsuccessful completion
```

This table is the foundation for both recommenders, so the rest of the system
does not need to repeatedly process the large raw clickstream files.

## 3. Course Profile Construction

Next, the implementation builds module-level course profiles. These summarize
historical performance and behavior by module:

- number of enrollments;
- number of successful completions;
- raw success rate;
- smoothed adjusted success rate;
- median score;
- median clicks;
- median active days.

The adjusted success rate uses smoothing so modules with smaller enrollment
counts are not over-ranked because of noisy historical outcomes. These profiles
are written to:

```text
outputs/task3_course_profiles.csv
```

They support the content-based model, cold-start recommendations, and readable
product explanations.

## 4. Content-Based Recommender

The content-based recommender compares a student's profile and prior behavior
with the profile of students who historically completed each module
successfully.

The process is:

1. Encode numeric features with median imputation and scaling.
2. Encode categorical features with most-frequent imputation and one-hot
   encoding.
3. Build a vector for each module from successful students in that module.
4. Build a vector for each target student from their prior course history.
5. Score unseen modules using cosine similarity.
6. Blend the similarity score with the module's adjusted success rate.

Cosine similarity is used because the feature vectors are mixed and sparse after
one-hot encoding. It compares the direction of profiles rather than raw
magnitude alone, which is useful when students have different course loads or
activity volumes.

## 5. Collaborative Filtering Recommender

The collaborative filtering recommender uses similar students' successful course
histories.

The process is:

1. Build a student-module matrix.
2. Store `1` when a student completed a module successfully.
3. Store `0` for unsuccessful or unseen modules.
4. Compute user-user cosine similarity.
5. For each target student, score unseen modules by weighted success among
   similar students.
6. Blend this score lightly with adjusted module success rate.

This method satisfies the collaborative filtering requirement and provides a
second perspective: instead of matching a student to course profiles, it asks
what worked for similar students.

## 6. Cold-Start Handling

For a brand-new student with no usable course history, collaborative filtering
cannot compute meaningful similar-student success patterns. The implementation
therefore falls back to the smoothed course profile ranking.

The cold-start recommendations are the modules with the strongest adjusted
historical success rates:

```text
outputs/task3_cold_start_recommendations.csv
```

This is intentionally simple and defensible. It avoids recommending obscure
modules based on small-sample noise and gives a new student a reasonable first
set of options.

## 7. Hybrid Recommender

After implementing the two required approaches, I added a hybrid scorer:

```text
hybrid_score =
0.45 * content_score
+ 0.45 * collaborative_score
+ 0.10 * adjusted_success_rate
```

The goal was to test whether combining profile fit, similar-student outcomes,
and historical course success would outperform either method alone.

The hybrid method is evaluated alongside the two base recommenders, but the
final production output does not force the hybrid if it performs worse. Instead,
the pipeline selects the best evaluated method by `hit_rate@3`.

## 8. Evaluation Design

The evaluation uses a holdout setup:

1. Find students with multiple module enrollments and at least one successful
   completion.
2. Hide the student's latest successful module.
3. Train the recommenders on the remaining history.
4. Generate top-3 recommendations.
5. Count a hit if the hidden successful module appears in the top 3.

The reported metrics are:

- `hit_rate_at_3`: share of students whose held-out module appeared in the top
  3;
- `precision_at_3`: hit rate divided by 3;
- `coverage`: share of catalog modules that appear in recommendations.

The evaluation results are:

| Method | Hit Rate@3 | Precision@3 | Coverage |
| --- | ---: | ---: | ---: |
| Content-based | 0.3115 | 0.1038 | 1.0000 |
| Collaborative filtering | 0.0392 | 0.0131 | 0.7143 |
| Hybrid | 0.1686 | 0.0562 | 1.0000 |

Content-based recommendation performed best, so the final
`task3_recommendations.csv` file uses the content-based method.

## 9. Final Output

The final recommendation output is:

```text
outputs/task3_recommendations.csv
```

Each row includes:

- `id_student`;
- `code_module`;
- `recommendation_score`;
- `recommendation_reason`;
- `adjusted_success_rate`;
- `selected_method`.

The default run generates recommendations for the first 1,000 students to keep
the CSV compact. This can be changed with:

```bash
python task3_recommendation.py --data-dir ../data --output-dir outputs --sample-students 5000
```

## 10. Why The Final Choice Makes Sense

The content-based method is the strongest choice for this dataset because OULAD
has only a small catalog of modules and relatively sparse repeated student
course histories. Collaborative filtering needs richer overlap between students'
course histories to work well. With limited overlap, it struggles to identify
reliable neighbors.

The content-based model uses more information per enrollment: demographics,
course load, previous attempts, VLE behavior, assessment behavior, and course
success profiles. That makes it more stable and explains why it achieved the
best hit-rate@3.

## 11. Limitations

The current implementation is a strong prototype, but production deployment
would need more work:

- Evaluate on future presentations rather than only a historical holdout.
- Add eligibility rules for whether a student can actually take a module next.
- Add prerequisite and progression constraints if available.
- Include student preference signals such as interests, career goals, or desired
  workload.
- Improve explanations with local feature-level reasons for each recommendation.
- Monitor recommendation diversity so the system does not over-recommend only
  historically easier modules.

## 12. Summary

The Task 3 process produced a reproducible recommendation pipeline with two
required approaches, a cold-start strategy, a holdout evaluation, and a final
student-facing recommendation output. The evaluation showed that content-based
recommendations were the best fit for the available OULAD data, so that method
is used for the final top-3 recommendation file.
