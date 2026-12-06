"""Stage 4 smoke test: CNN shape, augmentation, remedy rules and a quick run.

Run from the project folder:  python -m tests.smoke_stage4
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import CNN_SIZE, find_data_root
from src.data.pipeline import load_arrays
from src.models import cnn
from src.seed import set_global_seed
from src.training import run_cnn
from src.training.common import predict


def test_model_and_rules():
    set_global_seed()
    model = cnn.build()
    assert model.output_shape == (None, 1)
    assert not any(isinstance(l, tf.keras.layers.Dropout) for l in model.layers) and not model.losses
    assert any(isinstance(l, tf.keras.layers.Dropout) for l in cnn.build(dropout=0.4).layers)
    layers = cnn.xray_augmentation().layers
    assert not any("Flip" in type(l).__name__ for l in layers)
    images = tf.random.uniform((4, *CNN_SIZE, 1), 0, 255, seed=1)
    changed = cnn.xray_augmentation()(images, training=True)
    assert changed.shape == images.shape and not np.allclose(changed, images)
    assert float(tf.reduce_min(changed)) >= 0 and float(tf.reduce_max(changed)) <= 255

    def names(bias, variance):
        return set(run_cnn.remedies_for({"high_bias": bias, "high_variance": variance}))

    assert names(False, False) == set()
    assert names(True, False) == set(run_cnn.BIAS_REMEDIES)
    assert names(False, True) == set(run_cnn.VARIANCE_REMEDIES)
    assert names(True, True) == names(True, False) | names(False, True)
    print("PASS  CNN output, plain baseline, no flips, remedies follow the diagnosis")


def test_quick_run():
    try:
        data_root = find_data_root()
    except FileNotFoundError as err:
        print("SKIP  quick training run:", err)
        return
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "a"
        first = run_cnn.run(data_root, out, quick=True)
        for name in ("results.json", "comparison.csv", "learning_curve.png", "model.keras",
                     "loss_baseline.png", "cv_predictions.csv"):
            assert (out / name).is_file(), name
        assert len(pd.read_csv(out / "comparison.csv")) == 6
        predictions = pd.read_csv(out / "cv_predictions.csv")
        model = tf.keras.models.load_model(out / "model.keras")
        images, _ = load_arrays(predictions, data_root, CNN_SIZE)
        assert np.allclose(predict(model, images, "cnn"), predictions["p"], atol=1e-5)
        second = run_cnn.run(data_root, Path(tmp) / "b", quick=True)
        for stage in ("before", "after"):
            assert first[stage] == second[stage], "two runs with the same seed differ"
    print("PASS  quick run covers every variant, repeats exactly and the saved model reloads")


if __name__ == "__main__":
    test_model_and_rules()
    test_quick_run()
