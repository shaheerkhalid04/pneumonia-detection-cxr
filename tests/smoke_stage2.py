"""Stage 2 smoke test: split integrity, crop geometry and preprocessing.

Run from the project folder:  python -m tests.smoke_stage2
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from src.config import SEED, find_data_root
from src.data.pipeline import (CROP_ASPECT, MAX_WIDTH_CUT, MODEL_SIZES, crop_box,
                               load_arrays, make_dataset)
from src.data.split import SPLITS_FILE, check_split, class_weights, describe, load_split, make_split
from src.seed import set_global_seed


def _fake_audit(n_groups=600):
    rng = np.random.default_rng(SEED)
    rows = []
    for group in range(n_groups):
        label = "PNEUMONIA" if rng.random() < 0.6 else "NORMAL"
        for k in range(int(rng.integers(1, 6 if label == "PNEUMONIA" else 3))):
            rows.append({"path": f"{label}/{group}_{k}.jpeg", "label": label,
                         "patient_id": f"p{group}", "group_id": group,
                         "pixel_md5": f"{group}-{k}", "keep": True})
    rows.append({**rows[0], "path": "dropped.jpeg", "keep": False})
    return pd.DataFrame(rows)


def test_split():
    audit = _fake_audit()
    first, again = make_split(audit), make_split(audit.sample(frac=1, random_state=1))
    check_split(first)
    pd.testing.assert_frame_equal(first, again)
    assert "dropped.jpeg" not in set(first["path"])
    summary = describe(first)
    for name, target in (("train", 0.70), ("cv", 0.15), ("test", 0.15)):
        assert abs(summary.loc[name, "share_of_data"] - target) < 0.02, summary
    assert summary["pneumonia_share"].max() - summary["pneumonia_share"].min() < 0.03, summary
    broken = first.copy()
    # Move one image of a multi-image group into a different set.
    row = broken.index[broken["group_id"].duplicated()][0]
    broken.loc[row, "split"] = "test" if broken.loc[row, "split"] != "test" else "train"
    try:
        check_split(broken)
    except AssertionError:
        pass
    else:
        raise AssertionError("check_split accepted a leaking split")
    weights = class_weights([0, 1, 1, 1])
    assert weights == {0: 2.0, 1: 4 / 6}
    print("PASS  split keeps groups whole, is repeatable, ~70/15/15 and stratified; leaks are caught")


def test_crop_and_preprocessing():
    for height, width in ((800, 1280), (1000, 1000), (1200, 900), (400, 500)):
        top, left, h, w = (int(v) for v in crop_box(height, width))
        assert abs(w / h - CROP_ASPECT) < 0.005 and h <= height and w <= width
        assert h == height or w == width  # largest possible box
        assert w >= width * (1 - MAX_WIDTH_CUT)
    for height, width in ((800, 1600), (300, 1001)):  # too wide to reach the target
        top, left, h, w = (int(v) for v in crop_box(height, width))
        assert h == height and top == 0 and w / h > CROP_ASPECT
        assert width * (1 - MAX_WIDTH_CUT) <= w <= width * (1 - MAX_WIDTH_CUT) + 1
        assert abs(left - (width - w - left)) <= 1
    for height, width in ((800, 1280), (1000, 1000), (1200, 900), (400, 500)):
        top, left, h, w = (int(v) for v in crop_box(height, width))
        assert abs(top - (height - h - top)) <= 1 and abs(left - (width - w - left)) <= 1

    with tempfile.TemporaryDirectory() as tmp:
        # White centre with black side bars that the crop must remove completely.
        canvas = np.zeros((400, 640, 3), np.uint8)
        canvas[:, 70:570] = 200
        Image.fromarray(canvas).save(Path(tmp) / "wide.jpeg", quality=100)
        Image.fromarray(np.full((900, 600), 100, np.uint8)).save(Path(tmp) / "tall.jpeg")
        table = pd.DataFrame({"path": ["wide.jpeg", "tall.jpeg"], "y": [0, 1]})
        for model, size in MODEL_SIZES.items():
            images, labels = load_arrays(table, tmp, size, cache_dir=tmp, name="t")
            cached, _ = load_arrays(table, tmp, size, cache_dir=tmp, name="t")
            assert images.shape == (2, *size, 1) and images.dtype == np.uint8
            assert np.array_equal(images, cached)
            assert abs(float(images[0].mean()) - 200) < 3, "side bars were not cropped away"
            x, y = next(iter(make_dataset(images, labels, model)))
            assert y.shape == (2, 1)
            if model == "logreg":
                assert x.shape == (2, size[0] * size[1]) and 0 <= float(tf.reduce_min(x)) <= 1
            elif model == "cnn":
                assert x.shape == (2, *size, 1) and float(tf.reduce_max(x)) <= 1
            else:
                assert x.shape == (2, *size, 3)
                grey = float(images[1, 0, 0, 0]) / 255
                expected = (grey - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
                assert np.allclose(x[1, 0, 0].numpy(), expected, atol=1e-5)

    images = np.arange(10, dtype=np.uint8).reshape(10, 1, 1, 1)
    labels = np.zeros(10, np.int32)

    def order():
        set_global_seed()
        return [int(round(float(v) * 255)) for x, _ in
                make_dataset(images, labels, "cnn", training=True, batch_size=3) for v in tf.reshape(x, [-1])]

    assert order() == order() and sorted(order()) == list(range(10))
    plain = np.concatenate([x.numpy().ravel() for x, _ in make_dataset(images, labels, "cnn")])
    assert np.allclose(plain * 255, np.arange(10))
    print("PASS  crop is centred, capped at 25% of width; preprocessing matches each model, shuffling is repeatable")


def test_real_subset():
    try:
        data_root = find_data_root()
        table = load_split(data_root)
    except FileNotFoundError as err:
        print("SKIP  real data:", err)
        return
    subset = table.groupby(["split", "label"]).head(4)
    for model, size in MODEL_SIZES.items():
        images, labels = load_arrays(subset, data_root, size)
        x, _ = next(iter(make_dataset(images, labels, model)))
        assert np.isfinite(x.numpy()).all() and len(images) == 24 and images.std() > 20
    print("PASS  stored split matches the images; real subset flows through all three pipelines")


def main():
    set_global_seed()
    test_split()
    test_crop_and_preprocessing()
    test_real_subset()


if __name__ == "__main__":
    main()
