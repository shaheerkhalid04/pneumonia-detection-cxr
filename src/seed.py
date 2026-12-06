"""Reproducibility helpers."""
import json
import os
import platform
import random

import numpy as np
import tensorflow as tf

from src.config import SEED


def set_global_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Seed Python, NumPy and TensorFlow and request deterministic kernels.

    PYTHONHASHSEED only affects processes started after this call. Our code
    does not rely on hash order: file lists are always sorted.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()


def environment_report(save_to=None) -> dict:
    """Record library versions and hardware, so results can be traced."""
    report = {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": tf.keras.__version__,
        "numpy": np.__version__,
        "gpus": [
            tf.config.experimental.get_device_details(g).get("device_name", g.name)
            for g in tf.config.list_physical_devices("GPU")
        ],
    }
    if save_to is not None:
        with open(save_to, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report
