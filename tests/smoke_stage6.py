"""Stage 6 smoke test: threshold rule, metrics and a wiring run.

Uses untrained models, so the numbers mean nothing. The wiring run reads a few
CV images only; the test set is not touched.
Run from the project folder:  python -m tests.smoke_stage6
"""
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import find_data_root
from src.data.pipeline import MODEL_SIZES, load_arrays
from src.data.split import load_split
from src.evaluation import run_evaluation
from src.evaluation.metrics import choose_threshold, threshold_metrics
from src.models import cnn, densenet, logreg
from src.seed import set_global_seed
from src.training.common import nested_subsets, predict


def test_threshold_and_metrics():
    y = np.array([1] * 100 + [0] * 4)
    p = np.concatenate([np.arange(1, 101) / 101, [0.001, 0.02, 0.5, 0.99]])
    t = choose_threshold(y, p, 0.98)
    assert np.isclose(t, 3 / 101), t  # exactly 98 of 100 caught
    assert threshold_metrics(y, p, t)["recall"] == 0.98
    higher = np.nextafter(t, 1)
    assert threshold_metrics(y, p, higher)["recall"] < 0.98  # nothing higher qualifies

    m = threshold_metrics([1, 1, 1, 0, 0], [0.9, 0.8, 0.1, 0.7, 0.2], 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 1)
    assert np.isclose(m["precision"], 2 / 3) and np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["f1"], 2 / 3)
    assert run_evaluation.subtype("train/PNEUMONIA/person1_virus_6.jpeg") == "virus"
    print("PASS  threshold rule, metrics and subtype parsing")


def add_newer_keras_entry(path):
    """Imitate a file from a newer Keras: empty quantization_config on Dense."""
    def mark(entry):
        if entry.get("class_name") == "Dense":
            entry["config"]["quantization_config"] = None
        return entry

    with zipfile.ZipFile(path) as source:
        content = {name: source.read(name) for name in source.namelist()}
    content["config.json"] = json.dumps(
        json.loads(content["config.json"], object_hook=mark)).encode()
    with zipfile.ZipFile(path, "w") as target:
        for name, data in content.items():
            target.writestr(name, data)


def test_wiring():
    try:
        data_root = find_data_root()
    except FileNotFoundError as err:
        print("SKIP  wiring run:", err)
        return
    splits = load_split(data_root)
    cv = splits[splits["split"] == "cv"].reset_index(drop=True)
    cv = cv.iloc[nested_subsets(cv, [0.08])[0.08]].reset_index(drop=True)
    with tempfile.TemporaryDirectory() as tmp:
        for kind, size in MODEL_SIZES.items():
            set_global_seed()
            images, _ = load_arrays(cv, data_root, size)
            if kind == "logreg":
                model = logreg.build(images.reshape(len(images), -1) / 255.0, 1e-3)
            elif kind == "cnn":
                model = cnn.build()
            else:
                model = densenet.build(weights=None)[0]
            folder = Path(tmp) / f"{kind}_quick"
            folder.mkdir()
            model.save(folder / "model.keras")
            add_newer_keras_entry(folder / "model.keras")
            cv[["path", "y"]].assign(p=predict(model, images, kind)).to_csv(
                folder / "cv_predictions.csv", index=False)

        results = run_evaluation.run(data_root, models_dir=tmp, quick=True)
        out = Path(tmp) / "evaluation_quick"
        assert results["evaluated_on"] == "CV stand-in"
        table = pd.read_csv(out / "comparison.csv")
        assert len(table) == 3 and (table[["tn", "fp", "fn", "tp"]].sum(axis=1) == len(cv)).all()
        assert (table["recall"] >= 0.98).all()
        used = pd.read_csv(out / "test_predictions.csv")["path"]
        assert set(used) <= set(splits.loc[splits["split"] == "cv", "path"])
        for kind in MODEL_SIZES:
            for name in ("false_negatives", "false_positives"):
                assert (out / f"{name}_{kind}.png").is_file()
    print("PASS  wiring run on CV only, newer-Keras files load, all outputs written")


if __name__ == "__main__":
    test_threshold_and_metrics()
    test_wiring()
