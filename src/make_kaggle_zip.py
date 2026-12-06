"""Pack src/ (including splits.csv) for upload as a private Kaggle dataset.

Run from the project folder:  python -m src.make_kaggle_zip
"""
import zipfile

from src.config import PROJECT_ROOT


def main():
    target = PROJECT_ROOT / "kaggle_upload" / "cxr_src.zip"
    target.parent.mkdir(exist_ok=True)
    files = sorted(p for p in (PROJECT_ROOT / "src").rglob("*")
                   if p.is_file() and p.suffix in (".py", ".csv") and "__pycache__" not in p.parts)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(PROJECT_ROOT).as_posix())
    print(f"{target} ({len(files)} files)")


if __name__ == "__main__":
    main()
