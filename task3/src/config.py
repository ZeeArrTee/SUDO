KEYS = ["code_module", "code_presentation", "id_student"]
COURSE_KEYS = ["code_module", "code_presentation"]

RANDOM_STATE = 42
TOP_K = 3
SMOOTHING_WEIGHT = 20

SUCCESS_RESULTS = ["Pass", "Distinction"]

STATIC_COLUMNS = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "num_of_prev_attempts",
    "studied_credits",
    "disability",
]

CATEGORICAL_COLUMNS = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
]

NUMERIC_COLUMNS = [
    "num_of_prev_attempts",
    "studied_credits",
    "module_presentation_length",
    "total_clicks",
    "active_days",
    "active_sites",
    "activity_diversity",
    "assessments_due",
    "submissions",
    "late_submissions",
    "submission_rate",
    "late_submission_rate",
    "mean_score",
]
