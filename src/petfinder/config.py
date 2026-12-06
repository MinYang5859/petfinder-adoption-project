"""Project-wide paths and constants.

Every script imports its settings from here, so a path or a feature list only
has to be changed in one place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
TRAIN_CSV = RAW_DATA_DIR / "train.csv"
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample" / "example_listings.csv"

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
MODEL_CARD_PATH = ARTIFACT_DIR / "model_card.json"
REFERENCE_PROFILE_PATH = ARTIFACT_DIR / "reference_profile.json"

FIGURE_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# ---------------------------------------------------------------- data
TARGET = "AdoptionSpeed"
GROUP = "RescuerID"
ID_COLUMN = "PetID"
CLASSES = [0, 1, 2, 3, 4]
LONG_WAIT_CLASS = 4  # "no adoption after 100 days" in the Kaggle data description

CLASS_LABELS = {
    0: "Same day",
    1: "1-7 days",
    2: "8-30 days",
    3: "31-90 days",
    4: "Not adopted after 100 days",
}

# ---------------------------------------------------------------- split
RANDOM_STATE = 42
TEST_SIZE = 0.20  # share of rescuer groups held out, same as P2
CV_FOLDS = 5

# ---------------------------------------------------------------- features
# P2 model: the four features explored in P1.
P2_FEATURES = ["Type", "Age", "Fee", "PhotoAmt"]

# Structured listing fields named in the P1 modeling plan (all known when a
# listing is posted). Codes are kept as integers; tree models split on them.
STRUCTURED_FEATURES = [
    "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
    "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
]

# Simple profile-completeness features built from Name / Description / breed.
ENGINEERED_FEATURES = ["DescriptionWords", "HasName", "IsMixedBreed"]

FINAL_FEATURES = STRUCTURED_FEATURES + ENGINEERED_FEATURES

# Raw columns a new listing must provide to be scored by the final model.
REQUIRED_INPUT_COLUMNS = STRUCTURED_FEATURES + ["Name", "Description"]

# ---------------------------------------------------------------- decision rule
# Share of listings the coordinator can review. 20% is the planning value used
# for model selection; 10% and 30% are reported as sensitivity checks.
REVIEW_SHARE = 0.20
REVIEW_SHARES_REPORTED = [0.10, 0.20, 0.30]

MIXED_BREED_CODE = 307  # "Mixed Breed" in breed_labels.csv