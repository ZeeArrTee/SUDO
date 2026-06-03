KEYS = ["code_module", "code_presentation", "id_student"]
COURSE_KEYS = ["code_module", "code_presentation"]

PREDICTION_WEEK = 6
CUTOFF_DAY = PREDICTION_WEEK * 7 + 6
RANDOM_STATE = 42

TARGET_COLUMN = "disengaged"
POSITIVE_RESULTS = ["Pass", "Distinction"]
NEGATIVE_RESULTS = ["Withdrawn", "Fail"]

DEMOGRAPHIC_COLUMNS = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "num_of_prev_attempts",
    "studied_credits",
    "disability",
    "code_module",
    "code_presentation",
]

CATEGORICAL_COLUMNS = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
    "code_module",
    "code_presentation",
]
