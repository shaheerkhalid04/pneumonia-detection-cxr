"""Training tools shared by all three models.

Error definitions (at a fixed 0.5 threshold; thresholds are tuned only in
Stage 6, on the CV set):
  error           share of images classified wrongly
  balanced error  mean of the error on normal and the error on pneumonia

Loss curves use class-weighted cross-entropy without any L2 penalty, computed
the same way on train and CV, so the two lines are directly comparable.

Training and diagnosis code never receives test images.
"""
import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import MAX_GENERALIZATION_GAP, SEED, TARGET_BALANCED_ERROR
from src.data.pipeline import make_dataset
from src.data.split import class_weights

THRESHOLD = 0.5


def predict(model, images, kind: str) -> np.ndarray:
    labels = np.zeros(len(images), np.int32)
    return model.predict(make_dataset(images, labels, kind, batch_size=256), verbose=0).ravel()


def weighted_bce(y, p, weights: dict) -> float:
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    w = np.where(y == 1, weights[1], weights[0])
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def error_metrics(y, p, threshold: float = THRESHOLD) -> dict:
    predicted = (p >= threshold).astype(int)
    missed = float(np.mean(predicted[y == 1] == 0))        # false negative rate
    false_alarm = float(np.mean(predicted[y == 0] == 1))   # false positive rate
    return {"error": float(np.mean(predicted != y)),
            "balanced_error": (missed + false_alarm) / 2,
            "false_negative_rate": missed,
            "false_positive_rate": false_alarm}


class CurveMonitor(tf.keras.callbacks.Callback):
    """After each epoch, score train and CV with identical definitions.

    Must come before EarlyStopping in the callback list.
    """

    def __init__(self, sets: dict, kind: str, weights: dict):
        super().__init__()
        self.sets, self.kind, self.weights = sets, kind, weights
        self.history = []

    def on_epoch_end(self, epoch, logs=None):
        row = {"epoch": epoch + 1}
        for name, (images, labels) in self.sets.items():
            p = predict(self.model, images, self.kind)
            row[f"{name}_loss"] = weighted_bce(labels, p, self.weights)
            row[f"{name}_balanced_error"] = error_metrics(labels, p)["balanced_error"]
        self.history.append(row)
        if logs is not None:
            logs.update({k: v for k, v in row.items() if k != "epoch"})


def fit(model, kind, train, cv, *, epochs, patience, batch_size, augment=None, verbose=0):
    """Fit with balanced class weights and early stopping on CV loss.

    train and cv are (images, labels). The weights of the best CV epoch are
    restored. Returns the per-epoch history.
    """
    weights = class_weights(train[1])
    monitor = CurveMonitor({"train": train, "cv": cv}, kind, weights)
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="cv_loss", mode="min", patience=patience, restore_best_weights=True)
    model.fit(make_dataset(*train, kind, training=True, batch_size=batch_size, augment=augment),
              epochs=epochs, class_weight=weights, callbacks=[monitor, stop], verbose=verbose)
    return pd.DataFrame(monitor.history)


def evaluate(model, kind, train, cv) -> dict:
    """Train and CV errors of a fitted model, flattened into one record."""
    weights = class_weights(train[1])
    record = {}
    for name, (images, labels) in (("train", train), ("cv", cv)):
        p = predict(model, images, kind)
        record[f"{name}_loss"] = weighted_bce(labels, p, weights)
        record.update({f"{name}_{k}": v for k, v in error_metrics(labels, p).items()})
    return record


def diagnose(train_balanced_error: float, cv_balanced_error: float) -> dict:
    """Apply the decision rules fixed in src/config.py."""
    gap = cv_balanced_error - train_balanced_error
    high_bias = train_balanced_error > TARGET_BALANCED_ERROR
    high_variance = gap > MAX_GENERALIZATION_GAP
    verdict = {(True, True): "high bias and high variance",
               (True, False): "high bias",
               (False, True): "high variance",
               (False, False): "neither: within target and gap"}[(high_bias, high_variance)]
    return {"train_balanced_error": round(train_balanced_error, 4),
            "cv_balanced_error": round(cv_balanced_error, 4),
            "gap": round(gap, 4), "high_bias": bool(high_bias),
            "high_variance": bool(high_variance), "verdict": verdict}


def nested_subsets(table: pd.DataFrame, fractions, seed: int = SEED) -> dict:
    """Row positions for growing training subsets, sampled by patient group.

    Each class is sampled separately, and every smaller subset is contained in
    the larger ones, so only the amount of data changes along the curve.
    """
    rng = np.random.default_rng(seed)
    order = {label: rng.permutation(np.sort(part["group_id"].unique()))
             for label, part in table.groupby("y")}
    groups = table["group_id"].to_numpy()
    subsets = {}
    for fraction in fractions:
        chosen = np.concatenate([g[: int(np.ceil(fraction * len(g)))] for g in order.values()])
        subsets[fraction] = np.flatnonzero(np.isin(groups, chosen))
    return subsets
