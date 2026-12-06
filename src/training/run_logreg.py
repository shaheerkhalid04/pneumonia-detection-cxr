"""Stage 3: train and diagnose the logistic regression baseline.

1. "Before": weak L2 (1e-4).
2. Sweep L2 on a log grid and keep the lowest CV balanced error ("after").
   The grid goes both ways, so it can answer high bias (less L2) or high
   variance (more L2).
3. Learning curve with the selected L2 on nested patient subsets.

Only train and CV images are loaded; the test set is not touched.

Run from the project folder:  python -m src.training.run_logreg [--quick]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import (LEARNING_CURVE_FRACTIONS, LOGREG_SIZE, TARGET_BALANCED_ERROR,
                        find_data_root, output_dir)
from src.data.pipeline import load_arrays
from src.data.split import load_split
from src.models import logreg
from src.seed import environment_report, set_global_seed
from src.training import plots
from src.training.common import diagnose, evaluate, fit, nested_subsets, predict

BASELINE_L2 = 1e-4
L2_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
SETTINGS = {"epochs": 100, "patience": 10, "batch_size": 128}


def _train_once(train, cv, l2, settings):
    """Seed, build, fit and score one model, so every run is repeatable."""
    tf.keras.backend.clear_session()
    set_global_seed()
    features = train[0].reshape(len(train[0]), -1).astype(np.float32) / 255.0
    model = logreg.build(features, l2)
    history = fit(model, "logreg", train, cv, **settings)
    record = {"l2": l2, "epochs_run": len(history),
              "best_epoch": int(history.loc[history["cv_loss"].idxmin(), "epoch"]),
              **evaluate(model, "logreg", train, cv)}
    return model, history, record


def run(data_root=None, out_dir=None, quick: bool = False) -> dict:
    data_root = Path(data_root) if data_root else find_data_root()
    out = Path(out_dir) if out_dir else output_dir() / ("logreg_quick" if quick else "logreg")
    out.mkdir(parents=True, exist_ok=True)

    splits = load_split(data_root)
    tables = {name: splits[splits["split"] == name].reset_index(drop=True)
              for name in ("train", "cv")}
    grid, fractions, settings = L2_GRID, LEARNING_CURVE_FRACTIONS, SETTINGS
    if quick:  # wiring check only: the numbers mean nothing
        for name, share in (("train", 0.06), ("cv", 0.15)):
            rows = nested_subsets(tables[name], [share])[share]
            tables[name] = tables[name].iloc[rows].reset_index(drop=True)
        grid, fractions = (BASELINE_L2, 1e-1), (0.5, 1.0)
        settings = {**SETTINGS, "epochs": 3}

    cache = None if quick else out.parent / "cache"
    train, cv = (load_arrays(tables[n], data_root, LOGREG_SIZE, cache_dir=cache, name=n)
                 for n in ("train", "cv"))

    runs = {}
    for l2 in grid:
        runs[l2] = _train_once(train, cv, l2, settings)
        r = runs[l2][2]
        print(f"l2={l2:g}: train balanced error {r['train_balanced_error']:.4f}, "
              f"CV {r['cv_balanced_error']:.4f}, best epoch {r['best_epoch']}/{r['epochs_run']}")
    sweep = pd.DataFrame([runs[l2][2] for l2 in grid])
    # Lowest CV balanced error; on a tie prefer the stronger regularization.
    selected = min(grid, key=lambda l2: (runs[l2][2]["cv_balanced_error"], -l2))

    subsets = nested_subsets(tables["train"], fractions)
    curve = []
    for fraction, rows in subsets.items():
        part = (train[0][rows], train[1][rows])
        record = _train_once(part, cv, selected, settings)[2]
        curve.append({"fraction": fraction, "train_images": len(rows),
                      "train_groups": int(tables["train"].iloc[rows]["group_id"].nunique()), **record})
        print(f"learning curve {fraction:.0%}: train balanced error "
              f"{record['train_balanced_error']:.4f}, CV {record['cv_balanced_error']:.4f}")
    curve = pd.DataFrame(curve)

    results = {"quick_run": quick, "train_images": len(train[1]), "cv_images": len(cv[1]),
               "settings": {**settings, "learning_rate": logreg.LEARNING_RATE},
               "selected_l2": selected,
               "environment": environment_report()}
    for stage, l2 in (("before", BASELINE_L2), ("after", selected)):
        _, history, record = runs[l2]
        results[stage] = {**record, "diagnosis": diagnose(record["train_balanced_error"],
                                                          record["cv_balanced_error"])}
        history.to_csv(out / f"history_{stage}.csv", index=False)
        plots.loss_curve(history, out / f"loss_{stage}.png",
                         f"Logistic regression, {stage} (L2={l2:g})")

    sweep.to_csv(out / "l2_sweep.csv", index=False)
    curve.to_csv(out / "learning_curve.csv", index=False)
    plots.sweep_curve(sweep, "l2", out / "l2_sweep.png", "Logistic regression: L2 sweep", "L2 strength")
    plots.learning_curve(curve, out / "learning_curve.png", "Logistic regression",
                         TARGET_BALANCED_ERROR)

    model = runs[selected][0]
    model.save(out / "model.keras")
    tables["cv"][["path", "y"]].assign(p=predict(model, cv[0], "logreg")).to_csv(
        out / "cv_predictions.csv", index=False)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small subset, wiring check only")
    print(json.dumps(run(quick=parser.parse_args().quick), indent=2))
