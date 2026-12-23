"""THE TRAIN / TEST SPLIT LIVES HERE.

Change the split in this file only - every script reads it from here.

Two rules are supported:

  SPLIT_MODE = "official"  -> the split published with the dataset:
                              21 volunteers for training, 9 different ones for
                              testing, exactly as the files on disk say.

  SPLIT_MODE = "custom"    -> your own split. You choose which volunteers go to
                              the test side; everyone else goes to training.
                              The 18 windows files are the same, only the rows
                              are regrouped.

Why split by volunteer and not by window: windows from the same person look
alike. If one person's windows land on both sides, the model can recognise the
person instead of the activity and the score becomes a lie.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ settings
SPLIT_MODE = "official"          # "official" or "custom"

# Used only when SPLIT_MODE == "custom".
CUSTOM_MODE = "by_subjects"      # "by_subjects" or "by_percent"
CUSTOM_TEST_SUBJECTS = [2, 4, 9, 10, 12, 13, 18, 20, 24]
CUSTOM_TEST_PERCENT = 30         # used when CUSTOM_MODE == "by_percent"
CUSTOM_RANDOM_STATE = 42

# The 30 volunteer ids in UCI HAR, and the published assignment.
ALL_SUBJECTS = list(range(1, 31))
OFFICIAL_TRAIN_SUBJECTS = [1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17,
                           19, 21, 22, 23, 25, 26, 27, 28, 29, 30]


def test_subjects() -> list[int]:
    """Which volunteer ids belong to the test side under the current setting."""
    if SPLIT_MODE == "official":
        return sorted(set(ALL_SUBJECTS) - set(OFFICIAL_TRAIN_SUBJECTS))
    if SPLIT_MODE == "custom":
        if CUSTOM_MODE == "by_subjects":
            unknown = set(CUSTOM_TEST_SUBJECTS) - set(ALL_SUBJECTS)
            if unknown:
                raise ValueError(f"unknown volunteer ids in CUSTOM_TEST_SUBJECTS: {sorted(unknown)}")
            if not CUSTOM_TEST_SUBJECTS:
                raise ValueError("CUSTOM_TEST_SUBJECTS is empty - the test set would be empty")
            return sorted(CUSTOM_TEST_SUBJECTS)
        if CUSTOM_MODE == "by_percent":
            rng = np.random.RandomState(CUSTOM_RANDOM_STATE)
            n_test = max(1, int(round(len(ALL_SUBJECTS) * CUSTOM_TEST_PERCENT / 100)))
            return sorted(rng.choice(ALL_SUBJECTS, size=n_test, replace=False).tolist())
        raise ValueError(f"unknown CUSTOM_MODE {CUSTOM_MODE!r}")
    raise ValueError(f"unknown SPLIT_MODE {SPLIT_MODE!r}")


def train_subjects() -> list[int]:
    return sorted(set(ALL_SUBJECTS) - set(test_subjects()))


def describe() -> dict:
    return {"mode": SPLIT_MODE, "train_subjects": train_subjects(),
            "test_subjects": test_subjects()}
