"""Stage 1 smoke test on a small synthetic dataset with planted problems.

Always runs on fake images. If the real dataset is present it also audits a
small subset of it (20 files per folder).

Run from the project folder:  python -m tests.smoke_stage1
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import CLASS_NAMES, SEED, find_data_root
from src.data.audit import parse_patient_id, run_audit


def test_id_parsing():
    cases = {
        "person123_bacteria_456.jpeg": ("person123", "person"),
        "person123_virus_9.jpeg": ("person123", "person"),
        "person447_virus_921_1.jpeg": ("person447", "person"),
        "IM-0115-0001.jpeg": ("IM-0115", "IM"),
        "IM-0545-0001-0002.jpeg": ("IM-0545", "IM"),
        "NORMAL2-IM-0427-0001.jpeg": ("NORMAL2-IM-0427", "NORMAL2-IM"),
        "scan (1).jpeg": ("unknown:scan (1)", "unknown"),
    }
    for filename, expected in cases.items():
        assert parse_patient_id(filename) == expected, filename
    print("PASS  patient IDs parsed for every expected naming pattern")


def _fake_xray(rng) -> Image.Image:
    """Smooth random image, so unrelated images are clearly different."""
    coarse = (rng.random((12, 12)) * 255).astype(np.uint8)
    return Image.fromarray(coarse).resize((300, 240), Image.BICUBIC)


def _build_fake_dataset(root: Path):
    rng = np.random.default_rng(SEED)
    for split in ("train", "val", "test"):
        for label in CLASS_NAMES:
            (root / split / label).mkdir(parents=True)

    def save(relative, image=None):
        (image or _fake_xray(rng)).save(root / relative, quality=95)

    save("train/PNEUMONIA/person1_bacteria_1.jpeg")
    save("train/PNEUMONIA/person1_bacteria_2.jpeg")
    save("test/PNEUMONIA/person1_virus_3.jpeg")      # same ID in another folder
    save("val/PNEUMONIA/person2_virus_4.jpeg")
    save("train/NORMAL/IM-0001-0001.jpeg")
    save("train/NORMAL/NORMAL2-IM-0001-0001.jpeg")   # same number, other series
    # exact copy under a different ID
    shutil.copy(root / "train/NORMAL/IM-0001-0001.jpeg", root / "test/NORMAL/IM-0002-0001.jpeg")
    # near duplicate: re-compressed and slightly brighter
    original = _fake_xray(rng)
    save("train/NORMAL/IM-0003-0001.jpeg", original)
    original.point(lambda v: min(v + 3, 255)).save(root / "val/NORMAL/IM-0004-0001.jpeg", quality=70)
    # identical image filed under both labels
    save("train/NORMAL/IM-0005-0001.jpeg")
    shutil.copy(root / "train/NORMAL/IM-0005-0001.jpeg", root / "train/PNEUMONIA/person9_bacteria_9.jpeg")


def test_audit_on_fake_data():
    with tempfile.TemporaryDirectory() as tmp:
        data, out = Path(tmp) / "data", Path(tmp) / "out"
        _build_fake_dataset(data)
        summary = run_audit(data, out)
        table = pd.read_csv(out / "audit.csv").set_index("path")
        group = table["group_id"]

        assert summary["images_found"] == 11
        assert group["train/PNEUMONIA/person1_bacteria_1.jpeg"] == group["test/PNEUMONIA/person1_virus_3.jpeg"]
        assert group["train/NORMAL/IM-0001-0001.jpeg"] != group["train/NORMAL/NORMAL2-IM-0001-0001.jpeg"]
        assert group["train/NORMAL/IM-0001-0001.jpeg"] == group["test/NORMAL/IM-0002-0001.jpeg"]
        assert group["train/NORMAL/IM-0003-0001.jpeg"] == group["val/NORMAL/IM-0004-0001.jpeg"]
        assert summary["dropped_by_reason"] == {"duplicate with conflicting label": 2, "exact duplicate": 1}
        assert summary["duplicate_pairs_by_kind"] == {"exact": 2, "near": 1}
        assert summary["id_reliability"]["person"]["ids_in_more_than_one_original_folder"] == 1
        assert summary["id_reliability"]["numbers_used_by_both_IM_and_NORMAL2"] == 1
        assert (out / "duplicate_pairs.png").is_file()
    print("PASS  planted ID overlap, exact, near and conflicting duplicates all detected")


def test_audit_without_duplicates():
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        for i, split in enumerate(("train", "val", "test")):
            for j, label in enumerate(CLASS_NAMES):
                (data / split / label).mkdir(parents=True)
                _fake_xray(rng).save(data / split / label / f"scan{i}{j}.jpeg")
        summary = run_audit(data, Path(tmp) / "out")
    assert summary["duplicate_pairs_by_kind"] == {} and summary["images_kept"] == 6
    print("PASS  a dataset with no duplicate pairs is handled")


def main():
    test_id_parsing()
    test_audit_on_fake_data()
    test_audit_without_duplicates()
    try:
        data_root = find_data_root()
    except FileNotFoundError:
        print("SKIP  real-data subset: dataset not available")
        return
    with tempfile.TemporaryDirectory() as tmp:
        summary = run_audit(data_root, tmp, limit_per_folder=20)
    print("PASS  real-data subset audited:", summary["images_found"], "images,",
          "unrecognised names:", len(summary["id_reliability"]["unrecognised_filenames"]))


if __name__ == "__main__":
    main()
