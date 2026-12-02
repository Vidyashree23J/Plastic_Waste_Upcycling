"""Sort a downloaded Roboflow dataset into dataset/<CLASS>/.
Download from Roboflow in "YOLOv8" format (or a classification folder format) and unzip it.
Example:
  python src/import_roboflow.py --src downloads/wadaba --map "PET=PET,HDPE=HDPE,LDPE=LDPE,PP=PP"
  python src/import_roboflow.py --src downloads/ecosift_hdpe --map "2=HDPE" --prefix eco
--map is "name in the dataset = your class". Matching ignores upper/lower case, so
pet and PET both go to PET. Classes not in --map (like O, plastics) are skipped.
--max caps the number of images per class so the classes stay balanced."""
import argparse, shutil
from collections import Counter
from pathlib import Path
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
VALID = {"PET", "HDPE", "PP", "LDPE", "PS"}
EXT = {".jpg", ".jpeg", ".png", ".bmp"}

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--map", required=True)
ap.add_argument("--prefix", default="rf")
ap.add_argument("--max", type=int, default=400, help="max images per class in dataset/")
a = ap.parse_args()

mapping = {}
for pair in a.map.split(","):
    k, v = pair.split("=")
    assert v.strip().upper() in VALID, f"{v} is not one of {sorted(VALID)}"
    mapping[k.strip().lower()] = v.strip().upper()

src = Path(a.src)
counts = {c: len([f for f in (ROOT / "dataset" / c).glob("*") if f.suffix.lower() in EXT])
          if (ROOT / "dataset" / c).exists() else 0 for c in VALID}
copied, skipped = Counter(), 0


def add(img, target):
    global skipped
    if counts[target] >= a.max:
        skipped += 1; return
    try:
        Image.open(img).verify()
    except Exception:
        skipped += 1; return
    dest = ROOT / "dataset" / target
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(img, dest / f"{a.prefix}_{counts[target]}{img.suffix.lower()}")
    counts[target] += 1; copied[target] += 1


yaml_file = next(iter(src.rglob("data.yaml")), None)
if yaml_file:                                    # YOLO export
    names = yaml.safe_load(open(yaml_file))["names"]
    names = names if isinstance(names, list) else [names[k] for k in sorted(names)]
    id2target = {i: mapping.get(str(n).lower()) for i, n in enumerate(names)}
    for img in sorted(p for p in src.rglob("*") if p.suffix.lower() in EXT):
        label = img.parent.parent / "labels" / (img.stem + ".txt")
        if not label.exists():
            continue
        votes = Counter(id2target.get(int(l.split()[0])) for l in label.read_text().splitlines() if l.strip())
        votes.pop(None, None)
        if votes:
            add(img, votes.most_common(1)[0][0])
else:                                            # folder-per-class export
    for img in sorted(p for p in src.rglob("*") if p.suffix.lower() in EXT):
        target = mapping.get(img.parent.name.lower())
        if target:
            add(img, target)

print("Copied:", dict(copied), "| skipped:", skipped)
print("Class totals now:", {k: v for k, v in counts.items() if v})
