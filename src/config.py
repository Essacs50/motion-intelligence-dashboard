"""Central configuration for the Motion Intelligence project.

Every path, seed and grid value lives here so the pipeline is reproducible and
easy to defend in the oral discussion.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "UCI HAR Dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

for _p in (RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- constants
RANDOM_STATE = 42

ACTIVITY_NAMES = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}

# Human readable Arabic labels, used by the dashboard and the report.
ACTIVITY_NAMES_AR = {
    "WALKING": "المشي",
    "WALKING_UPSTAIRS": "صعود السلالم",
    "WALKING_DOWNSTAIRS": "نزول السلالم",
    "SITTING": "الجلوس",
    "STANDING": "الوقوف",
    "LAYING": "الاستلقاء",
}

# The 9 raw inertial channels recorded for every 2.56 s window (128 samples).
RAW_SIGNAL_CHANNELS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

CUSTOM_FEATURES = ["jerk_index", "angular_linear_coupling"]

# Winsorisation limits (percentiles) fitted on the training split only.
WINSOR_LOWER_PCT = 1.0
WINSOR_UPPER_PCT = 99.0

# Cross-validation
N_CV_SPLITS = 5

# Hyper-parameter grids (kept deliberately small so the whole thing trains on
# a CPU-only 8 GB laptop in a few minutes).
KNN_GRID = {
    "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
    "clf__weights": ["uniform", "distance"],
    "clf__p": [1, 2],
}

SVM_GRID = {
    "clf__C": [1, 10, 100],
    "clf__gamma": ["scale", 0.01],
}

PCA_OPTIONS = [60, 100, "passthrough"]
SELECT_K_OPTIONS = [120, "all"]
