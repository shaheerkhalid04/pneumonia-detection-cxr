"""Stage 6: thresholds on CV, one evaluation on test, error analysis.

1. Load each saved model and recompute its CV predictions. They must agree with
   the ones saved at training time, which shows the right model was loaded.
2. Choose each threshold on CV: the highest one with CV recall >= 98%.
   All thresholds are written to disk before any test image is read.
3. Score the test set: precision, recall, F1 and confusion matrix.
4. Error analysis: false negatives and false positives shown separately.

Nothing is tuned on test. With --quick, part of CV stands in for the test set,
so wiring checks never read test images.

Run from the project folder:
    python -m src.evaluation.run_evaluation [--models-dir outputs/kaggle_v3]
"""
import argparse
import json
import re
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from src.config import CLASS_NAMES, MIN_CV_RECALL, find_data_root, output_dir
from src.data.pipeline import MODEL_SIZES, load_arrays
from src.data.split import load_split
from src.evaluation.metrics import choose_threshold, threshold_metrics
from src.seed import environment_report, set_global_seed
from src.training.common import predict

MODELS = {"logreg": "Logistic regression", "cnn": "Small CNN", "densenet": "DenseNet121"}
GALLERY_SIZE = 12
MAX_PREDICTION_DRIFT = 0.01  # CPU and GPU differ only by round-off


def load_saved_model(path):
    """Load a .keras file, also one written by a newer Keras (as on Kaggle).

    Newer versions store `"quantization_config": null` on Dense layers, which
    older ones reject. Only such empty entries are removed; weights are untouched.
    """
    try:
        return tf.keras.models.load_model(path, compile=False)
    except TypeError:
        def drop_empty(entry):
            if entry.get("quantization_config", 0) is None:
                del entry["quantization_config"]
            return entry

        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "model.keras"
            with zipfile.ZipFile(path) as source, zipfile.ZipFile(copy, "w") as target:
                for name in source.namelist():
                    data = source.read(name)
                    if name == "config.json":
                        data = json.dumps(json.loads(data, object_hook=drop_empty)).encode()
                    target.writestr(name, data)
            return tf.keras.models.load_model(copy, compile=False)


def subtype(path: str) -> str:
    """Pneumonia subtype written in the filename (normal images have none)."""
    found = re.search(r"_(bacteria|virus)_", Path(path).name)
    return found.group(1) if found else "normal"


def plot_confusions(rows, save_to, split_name):
    fig, axes = plt.subplots(1, len(rows), figsize=(4 * len(rows), 3.8))
    for ax, row in zip(np.atleast_1d(axes), rows):
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        shares = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]}\n{shares[i, j]:.1%}", ha="center", va="center",
                        color="white" if shares[i, j] > 0.5 else "black")
        ax.set(xticks=(0, 1), yticks=(0, 1), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
               xlabel="predicted", ylabel="true",
               title=f"{row['model']}\n{split_name}, threshold {row['threshold']:.3g}")
    fig.tight_layout()
    fig.savefig(save_to, dpi=110)
    plt.close(fig)


def plot_gallery(errors, data_root, save_to, title):
    """Show the original X-rays of the given mistakes, most confident first."""
    shown = errors.head(GALLERY_SIZE)
    columns = 4
    rows = max(1, int(np.ceil(len(shown) / columns)))
    fig, axes = plt.subplots(rows, columns, figsize=(3.6 * columns, 3.2 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, item) in zip(axes.ravel(), shown.iterrows()):
        with Image.open(Path(data_root) / item["path"]) as image:
            gray = image.convert("L")
        gray.thumbnail((500, 500))
        ax.imshow(gray, cmap="gray")
        ax.set_title(f"{Path(item['path']).name}\np(pneumonia) = {item['p']:.3f}", fontsize=8)
    fig.suptitle(f"{title}: {len(shown)} of {len(errors)} shown, most confident first")
    fig.tight_layout()
    fig.savefig(save_to, dpi=90)
    plt.close(fig)


def run(data_root=None, models_dir=None, out_dir=None, quick: bool = False) -> dict:
    set_global_seed()
    data_root = Path(data_root) if data_root else find_data_root()
    models_dir = Path(models_dir) if models_dir else output_dir()
    suffix = "_quick" if quick else ""
    out = Path(out_dir) if out_dir else models_dir / ("evaluation" + suffix)
    out.mkdir(parents=True, exist_ok=True)
    splits = load_split(data_root)
    cv_all = splits[splits["split"] == "cv"]

    # Step 1 and 2: CV only.
    models, chosen = {}, {}
    for kind, title in MODELS.items():
        folder = models_dir / (kind + suffix)
        saved = pd.read_csv(folder / "cv_predictions.csv")
        assert set(saved["path"]) <= set(cv_all["path"]), f"{kind}: non-CV images in cv_predictions"
        assert quick or len(saved) == len(cv_all), f"{kind}: CV predictions are incomplete"
        images, labels = load_arrays(saved, data_root, MODEL_SIZES[kind])
        models[kind] = load_saved_model(folder / "model.keras")
        p = predict(models[kind], images, kind)
        drift = float(np.max(np.abs(p - saved["p"].to_numpy())))
        assert drift <= MAX_PREDICTION_DRIFT, f"{kind}: CV predictions differ by up to {drift:.3g}"
        threshold = choose_threshold(labels, p)
        chosen[kind] = {"model": title, "threshold": threshold, "max_cv_drift": drift,
                        "cv": threshold_metrics(labels, p, threshold),
                        "cv_default_0.5": threshold_metrics(labels, p, 0.5)}
        print(f"{kind}: threshold {threshold:.6g}, CV recall {chosen[kind]['cv']['recall']:.4f}, "
              f"CV precision {chosen[kind]['cv']['precision']:.4f}, max drift {drift:.1e}", flush=True)
    rule = f"highest threshold with CV recall >= {MIN_CV_RECALL:.0%}"
    (out / "thresholds.json").write_text(
        json.dumps({"rule": rule, "models": chosen}, indent=2), encoding="utf-8")

    # Step 3: test (in a quick run, the CV rows stand in for it).
    if quick:
        split_name = "CV stand-in"
        test = splits.set_index("path").loc[saved["path"]].reset_index()
    else:
        split_name = "test"
        test = splits[splits["split"] == "test"].reset_index(drop=True)
    predictions = test[["path", "y", "group_id"]].copy()
    predictions["subtype"] = predictions["path"].map(subtype)
    table = []
    for kind, title in MODELS.items():
        images, labels = load_arrays(test, data_root, MODEL_SIZES[kind])
        p = predict(models[kind], images, kind)
        threshold = chosen[kind]["threshold"]
        predictions[f"p_{kind}"] = p
        predictions[f"wrong_{kind}"] = (p >= threshold) != (labels == 1)
        table.append({"model": title, "threshold": threshold,
                      **threshold_metrics(labels, p, threshold)})
    comparison = pd.DataFrame(table)
    comparison.to_csv(out / "comparison.csv", index=False)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    plot_confusions(table, out / "confusion_matrices.png", split_name)

    # Step 4: error analysis.
    recall_rows = []
    for kind, title in MODELS.items():
        wrong = predictions[predictions[f"wrong_{kind}"]].rename(columns={f"p_{kind}": "p"})
        missed = wrong[wrong["y"] == 1].sort_values("p")
        alarms = wrong[wrong["y"] == 0].sort_values("p", ascending=False)
        for name, errors, label in (("false_negatives", missed, "false negatives (missed pneumonia)"),
                                    ("false_positives", alarms, "false positives (false alarms)")):
            errors[["path", "subtype", "p"]].to_csv(out / f"{name}_{kind}.csv", index=False)
            plot_gallery(errors, data_root, out / f"{name}_{kind}.png", f"{title}, {label}")
        for group in ("bacteria", "virus"):
            total = int((predictions["subtype"] == group).sum())
            lost = int((missed["subtype"] == group).sum())
            recall_rows.append({"model": title, "subtype": group, "images": total,
                                "missed": lost, "recall": 1 - lost / total if total else np.nan})
    by_subtype = pd.DataFrame(recall_rows)
    by_subtype.to_csv(out / "recall_by_subtype.csv", index=False)

    wrong_count = predictions[[f"wrong_{kind}" for kind in MODELS]].sum(axis=1)
    all_wrong = predictions[wrong_count == len(MODELS)]
    results = {"quick_run": quick, "evaluated_on": split_name, "rule": rule,
               "images": len(test), "pneumonia_images": int((test["y"] == 1).sum()),
               "thresholds": {k: v["threshold"] for k, v in chosen.items()},
               "comparison": table,
               "wrong_in_all_models": {"missed_pneumonia": int((all_wrong["y"] == 1).sum()),
                                       "false_alarms": int((all_wrong["y"] == 0).sum())},
               "environment": environment_report()}
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(comparison.to_string(index=False))
    print(by_subtype.to_string(index=False))
    print("wrong in all three models:", results["wrong_in_all_models"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", help="folder holding logreg/, cnn/ and densenet/")
    parser.add_argument("--quick", action="store_true", help="CV stand-in, wiring check only")
    arguments = parser.parse_args()
    run(models_dir=arguments.models_dir, quick=arguments.quick)
