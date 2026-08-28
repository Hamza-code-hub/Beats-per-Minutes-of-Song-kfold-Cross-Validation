from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DEFAULT_TARGET = "BeatsPerMinute"

RANDOM_SEED = 42
N_SPLITS = 5

MODEL_FILENAME = "best_bpm_regressor.joblib"
