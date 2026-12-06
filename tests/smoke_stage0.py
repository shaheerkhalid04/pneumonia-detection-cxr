"""Stage 0 smoke test: seeds are reproducible and data discovery works.

Run from the project folder:  python -m tests.smoke_stage0
"""
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import CLASS_NAMES, SEED, SPLIT_FRACTIONS, find_data_root, output_dir
from src.seed import environment_report, set_global_seed


def _train_tiny(seed: int) -> np.ndarray:
    """Train a very small network with dropout on random data."""
    tf.keras.backend.clear_session()
    set_global_seed(seed)
    x = np.random.rand(64, 8, 8, 1).astype("float32")
    y = np.random.randint(0, 2, size=(64, 1))
    model = tf.keras.Sequential([
        tf.keras.Input((8, 8, 1)),
        tf.keras.layers.Conv2D(4, 3, activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    model.fit(x, y, batch_size=16, epochs=2, verbose=0)
    return np.concatenate([w.ravel() for w in model.get_weights()])


def test_seeds():
    first, second, other = _train_tiny(SEED), _train_tiny(SEED), _train_tiny(SEED + 1)
    assert np.array_equal(first, second), "same seed gave different weights"
    assert not np.array_equal(first, other), "different seeds gave identical weights"
    print("PASS  same seed -> identical weights; different seed -> different weights")


def test_find_data_root():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for base in ("chest_xray", "chest_xray/chest_xray", "chest_xray/__MACOSX/chest_xray"):
            for split in ("train", "val", "test"):
                for cls in CLASS_NAMES:
                    (tmp / base / split / cls).mkdir(parents=True)
        assert find_data_root(tmp) == tmp / "chest_xray"
    with tempfile.TemporaryDirectory() as tmp:
        try:
            find_data_root(tmp)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("empty folder should not count as a dataset")
    print("PASS  data discovery picks the top-level copy and rejects empty folders")


def main():
    assert abs(sum(SPLIT_FRACTIONS.values()) - 1.0) < 1e-9
    test_find_data_root()
    test_seeds()
    print("ENV  ", environment_report(save_to=output_dir() / "environment.json"))
    try:
        print("DATA  found at", find_data_root())
    except FileNotFoundError as err:
        print("DATA  not available yet:", err)


if __name__ == "__main__":
    main()
