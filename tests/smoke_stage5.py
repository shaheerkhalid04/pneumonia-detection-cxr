"""Stage 5 smoke test: freezing, remedy rules and a quick run.

Uses random weights, so nothing is downloaded and the numbers mean nothing.
Run from the project folder:  python -m tests.smoke_stage5
"""
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import DENSENET_SIZE, find_data_root
from src.data.pipeline import load_arrays
from src.models import densenet
from src.seed import set_global_seed
from src.training import run_densenet
from src.training.common import fit, predict


def snapshot(base, name):
    return [w.copy() for w in base.get_layer(name).get_weights()]


def changed(before, after):
    return any(not np.array_equal(a, b) for a, b in zip(before, after))


def test_freezing_and_rules():
    set_global_seed()
    model, base = densenet.build(weights=None)
    assert model.output_shape == (None, 1) and len(model.trainable_weights) == 2  # head only

    names = ("conv4_block1_1_conv", "conv5_block1_1_conv", "conv5_block1_1_bn", "bn")
    rng = np.random.default_rng(0)
    data = (rng.integers(0, 256, (8, *DENSENET_SIZE, 1)).astype(np.uint8),
            np.array([0, 1] * 4, np.int32))
    settings = {"epochs": 1, "patience": 1, "batch_size": 4}

    start = {n: snapshot(base, n) for n in names}
    fit(model, "densenet", data, data, **settings)
    assert not any(changed(start[n], snapshot(base, n)) for n in names), "base moved in phase 1"

    densenet.unfreeze_top(model, base)
    assert np.isclose(float(model.optimizer.learning_rate), densenet.FINE_TUNE_LEARNING_RATE)
    fit(model, "densenet", data, data, **settings)
    moved = {n: changed(start[n], snapshot(base, n)) for n in names}
    assert moved == {"conv4_block1_1_conv": False, "conv5_block1_1_conv": True,
                     "conv5_block1_1_bn": False, "bn": False}, moved

    def chosen(bias, variance):
        return set(run_densenet.remedies_for({"high_bias": bias, "high_variance": variance}))

    assert chosen(False, False) == set()
    assert chosen(True, False) == set(run_densenet.BIAS_REMEDIES)
    assert chosen(False, True) == set(run_densenet.VARIANCE_REMEDIES)
    print("PASS  head-only phase, top block unfrozen, BatchNorm frozen, remedies follow diagnosis")


def test_quick_run():
    try:
        data_root = find_data_root()
    except FileNotFoundError as err:
        print("SKIP  quick training run:", err)
        return
    os.environ["CXR_DENSENET_WEIGHTS"] = "none"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "a"
        run_densenet.run(data_root, out, quick=True)
        for name in ("results.json", "comparison.csv", "learning_curve.png", "model.keras",
                     "loss_baseline.png", "cv_predictions.csv"):
            assert (out / name).is_file(), name
        comparison = pd.read_csv(out / "comparison.csv")
        assert len(comparison) == 5
        predictions = pd.read_csv(out / "cv_predictions.csv")
        model = tf.keras.models.load_model(out / "model.keras")
        images, _ = load_arrays(predictions, data_root, DENSENET_SIZE)
        assert np.allclose(predict(model, images, "densenet"), predictions["p"], atol=1e-5)
    print("PASS  quick run covers every variant and the saved model matches its predictions")


if __name__ == "__main__":
    test_freezing_and_rules()
    test_quick_run()
