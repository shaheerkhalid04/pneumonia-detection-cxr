"""Decision thresholds and test metrics. PNEUMONIA (1) is the positive class."""
import math

import numpy as np

from src.config import MIN_CV_RECALL


def choose_threshold(y, p, min_recall: float = MIN_CV_RECALL) -> float:
    """Highest threshold t such that predicting `p >= t` reaches min_recall.

    Recall only changes at the scores of pneumonia images, so t is the k-th
    highest of those scores, where k is the number of cases that must be caught.
    Call this with CV data only.
    """
    positives = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    needed = math.ceil(min_recall * len(positives) - 1e-9)  # guard against 0.98*100 -> 98.000001
    return float(positives[needed - 1])


def threshold_metrics(y, p, threshold: float) -> dict:
    """Precision, recall, F1 and the confusion matrix at one threshold."""
    y, predicted = np.asarray(y), np.asarray(p) >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "accuracy": (tp + tn) / len(y), "tn": tn, "fp": fp, "fn": fn, "tp": tp}
