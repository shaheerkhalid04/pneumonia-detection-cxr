"""Project-wide settings and path discovery.

The values under "Decision rules" were agreed before any model was trained.
Do not change them after looking at results.
"""
import os
from pathlib import Path

SEED = 42

# Patient-level split fractions (train / cross-validation / test).
SPLIT_FRACTIONS = {"train": 0.70, "cv": 0.15, "test": 0.15}

CLASS_NAMES = ("NORMAL", "PNEUMONIA")  # label 0, label 1 (positive class)

# Input sizes (height, width) per model.
LOGREG_SIZE = (64, 64)
CNN_SIZE = (150, 150)
DENSENET_SIZE = (224, 224)

# Decision rules
TARGET_BALANCED_ERROR = 0.05  # training error above this -> high bias
MAX_GENERALIZATION_GAP = 0.03  # CV error minus train error above this -> high variance
MIN_CV_RECALL = 0.98  # threshold = highest one with CV recall >= this
LEARNING_CURVE_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)  # of training patients

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ON_KAGGLE = Path("/kaggle/working").is_dir()


def output_dir() -> Path:
    """Writable folder for splits, figures, metrics and saved models."""
    default = Path("/kaggle/working/outputs") if ON_KAGGLE else PROJECT_ROOT / "outputs"
    path = Path(os.environ.get("CXR_OUTPUT_DIR", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _is_dataset_root(path: Path) -> bool:
    return all(
        (path / split / cls).is_dir()
        for split in ("train", "val", "test")
        for cls in CLASS_NAMES
    )


def find_data_root(search_in=None) -> Path:
    """Return the folder that holds train/, val/ and test/.

    Search order: the CXR_DATA_ROOT variable, then /kaggle/input or ./data.
    The Kaggle archive can contain a nested copy of itself, so the shallowest
    match wins and __MACOSX folders are ignored.
    """
    if search_in is None:
        override = os.environ.get("CXR_DATA_ROOT")
        if override:
            if not _is_dataset_root(Path(override)):
                raise FileNotFoundError(f"CXR_DATA_ROOT={override} has no train/val/test class folders.")
            return Path(override)
        search_in = Path("/kaggle/input") if ON_KAGGLE else PROJECT_ROOT / "data"

    search_in = Path(search_in)
    matches = []
    for current, dirs, _ in os.walk(search_in):
        dirs[:] = sorted(d for d in dirs if d != "__MACOSX" and d not in CLASS_NAMES)
        if _is_dataset_root(Path(current)):
            matches.append(Path(current))
    if not matches:
        raise FileNotFoundError(
            f"Chest X-ray dataset not found under {search_in}. "
            "See 'Getting the data' in README.md."
        )
    return min(matches, key=lambda p: (len(p.parts), str(p)))
