"""Stage 5: train and diagnose DenseNet121.

Every run has two phases: (1) train the head with the base frozen, (2) unfreeze
the top dense block at a low learning rate, BatchNorm still frozen.

1. "Before": no dropout, L2 or augmentation.
2. Diagnose the fine-tuned model. Remedies only for the problem found:
     high variance -> augmentation, then + dropout, then + L2 on the head
     high bias     -> unfreeze one more dense block
3. "After": the run (baseline included) with the lowest CV balanced error.
4. Learning curve with that setup on nested patient subsets.

Only train and CV images are loaded; the test set is not touched.
ImageNet weights are downloaded by Keras, so Kaggle needs Internet turned on.

Run from the project folder:  python -m src.training.run_densenet [--quick]
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.config import (DENSENET_SIZE, LEARNING_CURVE_FRACTIONS, TARGET_BALANCED_ERROR,
                        find_data_root, output_dir)
from src.data.pipeline import load_arrays
from src.data.split import load_split
from src.models import cnn, densenet
from src.seed import environment_report, set_global_seed
from src.training import plots
from src.training.common import diagnose, evaluate, fit, nested_subsets, predict

HEAD = {"epochs": 30, "patience": 5}
FINE_TUNE = {"epochs": 30, "patience": 6}
BATCH_SIZE = 32
BASELINE = {"unfrozen": densenet.TOP_BLOCKS, "dropout": 0.0, "l2": 0.0, "augment": False}
VARIANCE_REMEDIES = {
    "augment": {"augment": True},
    "augment_dropout": {"augment": True, "dropout": 0.4},
    "augment_dropout_l2": {"augment": True, "dropout": 0.4, "l2": 1e-4},
}
BIAS_REMEDIES = {"more_unfrozen": {"unfrozen": ("conv4_", "conv5_")}}


def remedies_for(diagnosis: dict) -> dict:
    """Variants to try, chosen by the baseline diagnosis (none if it is fine)."""
    chosen = {}
    if diagnosis["high_bias"]:
        chosen.update(BIAS_REMEDIES)
    if diagnosis["high_variance"]:
        chosen.update(VARIANCE_REMEDIES)
    return {name: {**BASELINE, **change} for name, change in chosen.items()}


def _train_once(train, cv, config, head, fine_tune, weights):
    tf.keras.backend.clear_session()
    set_global_seed()
    model, base = densenet.build(weights, config["dropout"], config["l2"])
    augment = cnn.xray_augmentation() if config["augment"] else None
    common = {"batch_size": BATCH_SIZE, "augment": augment}

    first = fit(model, "densenet", train, cv, **head, **common)
    head_record = evaluate(model, "densenet", train, cv)
    densenet.unfreeze_top(model, base, config["unfrozen"])
    second = fit(model, "densenet", train, cv, **fine_tune, **common)

    best = int(second.loc[second["cv_loss"].idxmin(), "epoch"])
    record = {"head_epochs": len(first), "fine_tune_epochs": len(second),
              "best_epoch": len(first) + best, **evaluate(model, "densenet", train, cv),
              **{f"head_only_{k}": head_record[k]
                 for k in ("train_balanced_error", "cv_balanced_error", "cv_loss")},
              "hit_epoch_limit": len(second) == fine_tune["epochs"]}
    second["epoch"] += len(first)
    history = pd.concat([first.assign(phase="head"), second.assign(phase="fine_tune")],
                        ignore_index=True)
    return model, history, record


def run(data_root=None, out_dir=None, quick: bool = False) -> dict:
    data_root = Path(data_root) if data_root else find_data_root()
    out = Path(out_dir) if out_dir else output_dir() / ("densenet_quick" if quick else "densenet")
    out.mkdir(parents=True, exist_ok=True)

    weights = os.environ.get("CXR_DENSENET_WEIGHTS", "imagenet")
    if weights == "none":
        if not quick:
            raise ValueError("random weights are allowed only in the quick wiring check")
        weights = None
    elif not quick:  # fail early if the weights cannot be downloaded
        densenet.build(weights)

    splits = load_split(data_root)
    tables = {name: splits[splits["split"] == name].reset_index(drop=True)
              for name in ("train", "cv")}
    fractions, head, fine_tune = LEARNING_CURVE_FRACTIONS, HEAD, FINE_TUNE
    if quick:  # wiring check only: the numbers mean nothing
        for name, share in (("train", 0.01), ("cv", 0.03)):
            rows = nested_subsets(tables[name], [share])[share]
            tables[name] = tables[name].iloc[rows].reset_index(drop=True)
        fractions = (0.5, 1.0)
        head, fine_tune = {**HEAD, "epochs": 1}, {**FINE_TUNE, "epochs": 1}

    cache = None if quick else out.parent / "cache"
    train, cv = (load_arrays(tables[n], data_root, DENSENET_SIZE, cache_dir=cache, name=n)
                 for n in ("train", "cv"))

    runs, configs = {}, {"baseline": BASELINE}

    def execute(name):
        model, history, record = _train_once(train, cv, configs[name], head, fine_tune, weights)
        record["diagnosis"] = diagnose(record["train_balanced_error"], record["cv_balanced_error"])
        history.to_csv(out / f"history_{name}.csv", index=False)
        plots.loss_curve(history, out / f"loss_{name}.png",
                         f"DenseNet121: {name} (fine-tuning from epoch {record['head_epochs'] + 1})")
        # Keep weights only: holding whole models would fill the GPU memory.
        runs[name] = (model.get_weights(), history, record)
        print(f"{name}: head only CV balanced error {record['head_only_cv_balanced_error']:.4f}; "
              f"fine-tuned train {record['train_balanced_error']:.4f}, "
              f"CV {record['cv_balanced_error']:.4f}, {record['diagnosis']['verdict']}", flush=True)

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
        record = _train_once((train[0][rows], train[1][rows]), cv, configs[selected],
                             head, fine_tune, weights)[2]
        curve.append({"fraction": fraction, "train_images": len(rows), **record})
        print(f"learning curve {fraction:.0%}: train balanced error "
              f"{record['train_balanced_error']:.4f}, CV {record['cv_balanced_error']:.4f}", flush=True)
    curve = pd.DataFrame(curve)
    curve.to_csv(out / "learning_curve.csv", index=False)
    plots.learning_curve(curve, out / "learning_curve.png", f"DenseNet121 ({selected})",
                         TARGET_BALANCED_ERROR)

    pd.DataFrame([
        {"run": name, **configs[name],
         **{k: v for k, v in runs[name][2].items() if k != "diagnosis"},
         "verdict": runs[name][2]["diagnosis"]["verdict"]}
        for name in runs]).to_csv(out / "comparison.csv", index=False)

    results = {"quick_run": quick, "weights": weights or "random",
               "train_images": len(train[1]), "cv_images": len(cv[1]),
               "settings": {"head": {**head, "learning_rate": densenet.HEAD_LEARNING_RATE},
                            "fine_tune": {**fine_tune,
                                          "learning_rate": densenet.FINE_TUNE_LEARNING_RATE},
                            "batch_size": BATCH_SIZE},
               "selected": selected, "selected_config": configs[selected],
               "before": runs["baseline"][2], "after": runs[selected][2],
               "environment": environment_report()}
    tf.keras.backend.clear_session()
    config = configs[selected]
    model, base = densenet.build(None, config["dropout"], config["l2"])
    densenet.unfreeze_top(model, base, config["unfrozen"])
    model.set_weights(runs[selected][0])
    model.save(out / "model.keras")
    tables["cv"][["path", "y"]].assign(p=predict(model, cv[0], "densenet")).to_csv(
        out / "cv_predictions.csv", index=False)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small subset, wiring check only")
    print(json.dumps(run(quick=parser.parse_args().quick), indent=2))
