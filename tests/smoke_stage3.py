"""Stage 3 smoke test: shared training tools and a quick logistic regression run.

Run from the project folder:  python -m tests.smoke_stage3
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import find_data_root
from src.data.pipeline import LOGREG_SIZE, load_arrays  # noqa: F401  (re-exported size)
from src.training import run_logreg
from src.training.common import diagnose, error_metrics, nested_subsets, predict, weighted_bce


def test_metrics_and_rules():
    y = np.array([0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.9, 0.9, 0.9, 0.9, 0.1])
    m = error_metrics(y, p)
    assert np.isclose(m["error"], 2 / 6) and np.isclose(m["balanced_error"], (0.25 + 0.5) / 2)
    assert np.isclose(weighted_bce(np.array([0, 1]), np.array([0.5, 0.5]), {0: 3.0, 1: 1.0}), np.log(2))
    assert diagnose(0.10, 0.11)["verdict"] == "high bias"
    assert diagnose(0.01, 0.08)["verdict"] == "high variance"
    assert diagnose(0.10, 0.20)["verdict"] == "high bias and high variance"
    assert diagnose(0.01, 0.02)["verdict"].startswith("neither")
    table = pd.DataFrame({"group_id": np.repeat(np.arange(40), 3), "y": np.repeat([0, 1] * 20, 3)})
    parts = nested_subsets(table, (0.25, 0.5, 1.0))
    assert set(parts[0.25]) < set(parts[0.5]) < set(parts[1.0]) and len(parts[1.0]) == 120
    for rows in parts.values():
        chosen = table.iloc[rows]
        assert (chosen.groupby("group_id").size() == 3).all() and set(chosen["y"]) == {0, 1}
    print("PASS  metrics, diagnosis rules and nested patient subsets")


def test_quick_run():
    try:
        data_root = find_data_root()
    except FileNotFoundError as err:
        print("SKIP  quick training run:", err)
        return
    with tempfile.TemporaryDirectory() as tmp:
        first = run_logreg.run(data_root, Path(tmp) / "a", quick=True)
        second = run_logreg.run(data_root, Path(tmp) / "b", quick=True)
        out = Path(tmp) / "a"
        for name in ("results.json", "l2_sweep.csv", "learning_curve.csv", "model.keras",
                     "loss_before.png", "loss_after.png", "learning_curve.png", "l2_sweep.png"):
            assert (out / name).is_file(), name
        assert json.loads((out / "results.json").read_text())["quick_run"] is True
        for stage in ("before", "after"):
            assert first[stage] == second[stage], "two runs with the same seed differ"
        # best_epoch must be the epoch whose weights were restored
        history = pd.read_csv(out / "history_after.csv")
        assert np.isclose(history["cv_loss"].min(), first["after"]["cv_loss"], atol=1e-5)
        predictions = pd.read_csv(out / "cv_predictions.csv")
        assert not predictions["path"].duplicated().any()
        splits = pd.read_csv(Path(run_logreg.__file__).parents[1] / "data" / "splits.csv")
        assert set(predictions["path"]) <= set(splits.loc[splits["split"] == "cv", "path"])
        model = tf.keras.models.load_model(out / "model.keras")
        images, _ = load_arrays(predictions, data_root, LOGREG_SIZE)
        assert np.allclose(predict(model, images, "logreg"), predictions["p"], atol=1e-5)
    print("PASS  quick run writes all outputs, repeats exactly, restores the best epoch,"
          " and the saved model reloads")


if __name__ == "__main__":
    test_metrics_and_rules()
    test_quick_run()
