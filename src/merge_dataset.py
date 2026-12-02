"""Copy images from a downloaded dataset folder into dataset/<CLASS>/ (skips corrupt files).
Example:
  python src/merge_dataset.py --src downloads/wadaba/PET --label PET --prefix wadaba
  python src/merge_dataset.py --src downloads/roboflow/hdpe_images --label HDPE --prefix rf
"""
import argparse, shutil
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--label", required=True, choices=["PET", "HDPE", "PP", "LDPE", "PS"])
ap.add_argument("--prefix", default="ext")
a = ap.parse_args()

dest = ROOT / "dataset" / a.label
dest.mkdir(parents=True, exist_ok=True)
n = bad = 0
for p in Path(a.src).rglob("*"):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
        continue
    try:
        Image.open(p).verify()
    except Exception:
        bad += 1; continue
    shutil.copy(p, dest / f"{a.prefix}_{n}{p.suffix.lower()}")
    n += 1
print(f"Copied {n} images to {dest} ({bad} corrupt skipped)")
