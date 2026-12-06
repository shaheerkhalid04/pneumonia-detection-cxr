"""Stage 4: train and diagnose the small CNN.

1. "Before": plain network, no dropout, L2 or augmentation.
2. Diagnose it. Remedies are tried only for the problem found:
     high variance -> augmentation, then + dropout, then + L2
     high bias     -> wider network, deeper network
3. "After": the run (baseline included) with the lowest CV balanced error.
4. Learning curve with that setup on nested patient subsets.

Only train and CV images are loaded; the test set is not touched.

Run from the project folder:  python -m src.training.run_cnn [--quick]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.config import (CNN_SIZE, LEARNING_CURVE_FRACTIONS, TARGET_BALANCED_ERROR,
                        find_data_root, output_dir)
from src.data.pipeline import load_arrays
from src.data.split import load_split
from src.models import cnn
from src.seed import environment_report, set_global_seed
from src.training import plots
from src.training.common import diagnose, evaluate, fit, nested_subsets, predict

SETTINGS = {"epochs": 60, "patience": 8, "batch_size": 32}
BASELINE = {"filters": cnn.BASE_FILTERS, "dropout": 0.0, "l2": 0.0, "augment": False}
VARIANCE_REMEDIES = {
    "augment": {"augment": True},
    "augment_dropout": {"augment": True, "dropout": 0.4},
    "augment_dropout_l2": {"augment": True, "dropout": 0.4, "l2": 1e-4},
}
BIAS_REMEDIES = {
    "wider": {"filters": (64, 128, 256, 256)},
    "deeper": {"filters": (32, 64, 128, 128, 256)},
}


def remedies_for(diagnosis: dict) -> dict:
    """Variants to try, chosen by the baseline diagnosis (none if it is fine)."""
    chosen = {}
    if diagnosis["high_bias"]:
        chosen.update(BIAS_REMEDIES)
    if diagnosis["high_variance"]:
        chosen.update(VARIANCE_REMEDIES)
    return {name: {**BASELINE, **change} for name, change in chosen.items()}


def _train_once(train, cv, config, settings):
    tf.keras.backend.clear_session()
    set_global_seed()
    model = cnn.build(config["filters"], config["dropout"], config["l2"])
    augment = cnn.xray_augmentation() if config["augment"] else None
    history = fit(model, "cnn", train, cv, augment=augment, **settings)
    record = {"epochs_run": len(history),
              "best_epoch": int(history.loc[history["cv_loss"].idxmin(), "epoch"]),
              **evaluate(model, "cnn", train, cv)}
    record["hit_epoch_limit"] = len(history) == settings["epochs"]
    return model, history, record


def run(data_root=None, out_dir=None, quick: bool = False) -> dict:
    data_root = Path(data_root) if data_root else find_data_root()
    out = Path(out_dir) if out_dir else output_dir() / ("cnn_quick" if quick else "cnn")
    out.mkdir(parents=True, exist_ok=True)

    splits = load_split(data_root)
    tables = {name: splits[splits["split"] == name].reset_index(drop=True)
              for name in ("train", "cv")}
    fractions, settings = LEARNING_CURVE_FRACTIONS, SETTINGS
    if quick:  # wiring check only: the numbers mean nothing
        for name, share in (("train", 0.03), ("cv", 0.08)):
            rows = nested_subsets(tables[name], [share])[share]
            tables[name] = tables[name].iloc[rows].reset_index(drop=True)
        fractions, settings = (0.5, 1.0), {**SETTINGS, "epochs": 2}

    cache = None if quick else out.parent / "cache"
    train, cv = (load_arrays(tables[n], data_root, CNN_SIZE, cache_dir=cache, name=n)
                 for n in ("train", "cv"))

    runs, configs = {}, {"baseline": BASELINE}

    def execute(name):
        model, history, record = _train_once(train, cv, configs[name], settings)
        record["diagnosis"] = diagnose(record["train_balanced_error"], record["cv_balanced_error"])
        runs[name] = (model, history, record)
        history.to_csv(out / f"history_{name}.csv", index=False)
        plots.loss_curve(history, out / f"loss_{name}.png", f"Small CNN: {name}")
        print(f"{name}: train balanced error {record['train_balanced_error']:.4f}, "
              f"CV {record['cv_balanced_error']:.4f}, {record['diagnosis']['verdict']}, "
              f"best epoch {record['best_epoch']}/{record['epochs_run']}", flush=True)

    execute("baseline")
    # The quick run tries every remedy so that all code paths are exercised.
    verdict = ({"high_bias": True, "high_variance": True} if quick
               else runs["baseline"][2]["diagnosis"])
    configs.update(remedies_for(verdict))
    for name in list(configs)[1:]:
        execute(name)

    selected = min(runs, key=lambda name: runs[name][2]["cv_balanced_error"])

    curve = []
    for fraction, rows in nested_subsets(tables["train"], fractions).items():
        record = _train_once((train[0][rows], train[1][rows]), cv, configs[selected], settings)[2]
        curve.append({"fraction": fraction, "train_images": len(rows), **record})
        print(f"learning curve {fraction:.0%}: train balanced error "
              f"{record['train_balanced_error']:.4f}, CV {record['cv_balanced_error']:.4f}", flush=True)
    curve = pd.DataFrame(curve)
    curve.to_csv(out / "learning_curve.csv", index=False)
    plots.learning_curve(curve, out / "learning_curve.png", f"Small CNN ({selected})",
                         TARGET_BALANCED_ERROR)

    comparison = pd.DataFrame([
        {"run": name, **{k: v for k, v in configs[name].items()},
         **{k: v for k, v in runs[name][2].items() if k != "diagnosis"},
         "verdict": runs[name][2]["diagnosis"]["verdict"]}
        for name in runs])
    comparison.to_csv(out / "comparison.csv", index=False)

    results = {"quick_run": quick, "train_images": len(train[1]), "cv_images": len(cv[1]),
               "settings": {**settings, "learning_rate": cnn.LEARNING_RATE},
               "selected": selected, "selected_config": configs[selected],
               "before": runs["baseline"][2], "after": runs[selected][2],
               "environment": environment_report()}
    model = runs[selected][0]
    model.save(out / "model.keras")
    tables["cv"][["path", "y"]].assign(p=predict(model, cv[0], "cnn")).to_csv(
        out / "cv_predictions.csv", index=False)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small subset, wiring check only")
    print(json.dumps(run(quick=parser.parse_args().quick), indent=2))
