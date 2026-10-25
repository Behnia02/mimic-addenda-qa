"""Fixed settings of the modelling protocol (v1.6). Changing a value here is a protocol change.

All values are copied from the development notebooks 05-07; ``settings_dict`` is written into every results JSON
and hashed into checkpoint names, so a run with other settings never reuses another run's checkpoints.
"""

from __future__ import annotations

PROTOCOL_VERSION = "1.6"
DATA_TAG = "data-v1.1"

SEED = 20261021
N_FOLDS = 5
FOLD_SALT = "mimic-radiology-addenda-cv-v1"
CAPACITIES = (0.03, 0.05, 0.10)
N_BOOT = 1000

OUTCOMES = {
    "has_addendum": "reference",
    "has_unplanned_addendum": "c1",
    "has_unannounced_unplanned_addendum": "c3",
}
REFERENCE_OUTCOME = "has_addendum"
F5_OUTCOMES = ("has_addendum", "has_unplanned_addendum")     # F5 is never an input under c3

F5_COLUMNS = ["marker_announced", "marker_birads0", "marker_prior_retrieval", "marker_comparison_pending"]
LANGUAGE_COLUMNS = ["lang_recommendation", "lang_preliminary_read", "lang_hedging",
                    "lang_technical_limitation", "lang_clinical_correlation", "lang_communication"]

SMOOTHING_M = 20            # B1 and exam rate: weight of the overall rate
RARE_EXAM_MIN = 100         # B2: exam categories with fewer training reports are merged
AGE_CAP = 91
B2_C = 1.0
B2_MAX_ITER = 1000

B3_TEXT_COLUMN = "text_clean"
B3_MIN_DF = 5
B3_WORD_MAX = 200_000
B3_CHAR_MAX = 200_000
B3_USE_CHAR = True
B3_C = 1.0                  # confirmed by the B3 tuning (protocol section 6d)
B3_NEG_FRAC = 0.10          # all positives + 10 % of negatives with inverse-probability weights (protocol v1.2, 1.3c)
B3_BATCH = 10_000

GBM_FIXED = {"objective": "binary", "learning_rate": 0.1, "n_estimators": 2000, "subsample_freq": 1,
             "min_data_per_group": 100, "max_cat_to_onehot": 4, "verbose": -1, "n_jobs": -1}
GBM_GRID = {"num_leaves": [15, 31, 63, 127], "min_child_samples": [100, 500, 2000],
            "colsample_bytree": [0.6, 0.8, 1.0], "subsample": [0.7, 1.0],
            "reg_lambda": [0.0, 1.0, 10.0], "cat_smooth": [10, 50]}
GBM_N_CONFIGS = 12
GBM_EARLY_STOP = 50

EXPECTED_FOLD_HASH_PREFIX = "7b4d7ed69a978ca4"   # fold assignment of all committed development results


def settings_dict() -> dict:
    """All settings as a JSON-ready dict (written into results JSONs)."""
    return {
        "protocol_version": PROTOCOL_VERSION, "data_tag": DATA_TAG, "seed": SEED, "n_folds": N_FOLDS,
        "fold_salt": FOLD_SALT, "capacities": list(CAPACITIES), "n_boot": N_BOOT,
        "smoothing_m": SMOOTHING_M, "rare_exam_min": RARE_EXAM_MIN, "age_cap": AGE_CAP,
        "b2_C": B2_C, "b2_max_iter": B2_MAX_ITER, "b3_text_column": B3_TEXT_COLUMN, "b3_min_df": B3_MIN_DF,
        "b3_word_max": B3_WORD_MAX, "b3_char_max": B3_CHAR_MAX, "b3_use_char": B3_USE_CHAR, "b3_C": B3_C,
        "b3_neg_frac": B3_NEG_FRAC, "gbm_fixed": GBM_FIXED, "gbm_grid": GBM_GRID,
        "gbm_n_configs": GBM_N_CONFIGS, "gbm_early_stop": GBM_EARLY_STOP, "text_variant": "R1",
    }
