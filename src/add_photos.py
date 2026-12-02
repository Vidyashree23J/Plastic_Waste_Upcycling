"""Add your own phone photos to the training data (resized, rotation fixed).
Put the photos of ONE plastic type in a folder, then run, for example:
  python src/add_photos.py --src my_pp_photos --label PP
Photos are saved as dataset/<LABEL>/own_<number>.jpg (max 800 px wide, so training stays fast).
Use JPG or PNG. Only add photos where you are sure of the plastic type (recycling number on the item)."""
import argparse, time
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--label", required=True, choices=["PET", "HDPE", "PP", "LDPE", "PS", "NOT_PLASTIC"])
a = ap.parse_args()

dest = ROOT / "dataset" / a.label
dest.mkdir(parents=True, exist_ok=True)
n = bad = 0
stamp = int(time.time())
for p in sorted(Path(a.src).rglob("*")):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
        continue
    try:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        img.thumbnail((800, 800))
        img.save(dest / f"own_{stamp}_{n}.jpg", quality=92)
        n += 1
    except Exception:
        bad += 1
print(f"Added {n} photos to {dest} ({bad} unreadable). Now run: python src/train_model.py")