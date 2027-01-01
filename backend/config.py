"""Central configuration: paths, seeds, schema and hyper-parameters."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED = 42

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
FIGURES_DIR = PROJECT_DIR / "reports" / "figures"
DATA_DIR = BACKEND_DIR / "data"
DEFAULT_DATASET = DATA_DIR / "dataset.csv"
PROTOCOLS_PATH = BACKEND_DIR / "counseling_protocols.json"

TARGET_COL = "Target"
DROPOUT_LABEL = "Dropout"
GRADUATE_LABEL = "Graduate"
ENROLLED_LABEL = "Enrolled"

# ---------------------------------------------------------------- schema ---
NOMINAL_FEATURES = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
BINARY_FEATURES = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]
NUMERIC_FEATURES = [
    "Application order", "Previous qualification (grade)", "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)", "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate", "Inflation rate", "GDP",
]
ALL_FEATURES = NOMINAL_FEATURES + BINARY_FEATURES + NUMERIC_FEATURES

# Column-name variants seen in the UCI raw file and the Kaggle mirror.
COLUMN_ALIASES = {
    "Nationality": "Nacionality",
    "Daytime/evening attendance\t": "Daytime/evening attendance",
    "Daytime/evening attendance": "Daytime/evening attendance",
    "Output": TARGET_COL,
}

# ------------------------------------------------------- hyper-parameters ---
TEST_SIZE = 0.20
VAL_SIZE = 0.10          # carved from the training split, BEFORE SMOTE
SMOTE_K_NEIGHBORS = 5
RARE_CATEGORY_MIN_FREQ = 25

MLP_HIDDEN = (128, 64, 32)
MLP_DROPOUT = 0.30
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4
MLP_BATCH_SIZE = 128
MLP_MAX_EPOCHS = 200
MLP_PATIENCE = 20
DECISION_THRESHOLD = 0.50


def set_global_seed(seed: int = SEED) -> None:
    """Fix every RNG we use so that runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # torch is optional for the pure-search modules
        pass
