"""Hold a plastic item in front of the webcam and see its type live.
Run from project root:  python src/live_detect.py          (press s to save a detection)
                        python src/live_detect.py --auto   (saves automatically when a type is confirmed)
Keys: s = save this detection, q = quit.   Needs a trained model (python src/train_model.py first).
Saved files:  results/detections/<TYPE>/...jpg   (clean photo, useful for review or retraining)
              results/screenshots/...jpg         (photo with the label drawn on it, for your report)
              results/detections.csv             (time, type, confidence, file)
If the model has a NOT_PLASTIC class (metal, glass, paper...), the screen shows NOT PLASTIC for it."""
import argparse, csv, json, time
from collections import deque
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from recommend import recommend

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.70      # below this the app says it is not sure
SMOOTH = 8            # average the last 8 predictions so the label does not flicker
STABLE_FRAMES = 20    # --auto: same type this many frames in a row before saving
COOLDOWN = 3.0        # --auto: minimum seconds between two saves

ap = argparse.ArgumentParser()
ap.add_argument("--camera", type=int, default=0)
ap.add_argument("--auto", action="store_true", help="save automatically when a type is confirmed")
args = ap.parse_args()

model = tf.keras.models.load_model(ROOT / "models" / "plastic_model.keras")
labels = json.load(open(ROOT / "models" / "labels.json"))
history = deque(maxlen=SMOOTH)

OUT = ROOT / "results"
(OUT / "screenshots").mkdir(parents=True, exist_ok=True)
LOG = OUT / "detections.csv"
if not LOG.exists():
    LOG.write_text("time,type,confidence,file\n")


def save(raw, shown, ptype, conf):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    folder = OUT / "detections" / ptype
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{ptype}_{conf:.2f}_{stamp}.jpg"
    cv2.imwrite(str(folder / name), raw)
    cv2.imwrite(str(OUT / "screenshots" / name), shown)
    with open(LOG, "a", newline="") as f:
        csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), ptype, f"{conf:.3f}", f"detections/{ptype}/{name}"])
    print(f"Saved {ptype} {conf:.0%} -> results/detections/{ptype}/{name}")


cam = cv2.VideoCapture(args.camera)
frame_no, stable_type, stable_count, last_save, toast_until = 0, None, 0, 0.0, 0.0
current = None                                  # (type, confidence) when sure, else None
while True:
    ok, frame = cam.read()
    if not ok:
        print("Camera not found"); break
    raw = frame.copy()                          # clean copy for saving
    frame_no += 1
    if frame_no % 2 == 0:                       # classify every 2nd frame to stay smooth
        img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)
        history.append(model(img[None], training=False).numpy()[0])
    current = None
    if history:
        probs = np.mean(history, axis=0)
        i = int(np.argmax(probs)); conf = float(probs[i]); ptype = labels[i]
        sure = conf >= THRESHOLD
        color = (0, 200, 0) if sure else (0, 165, 255)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 95), (0, 0, 0), -1)
        if sure and ptype == "NOT_PLASTIC":     # metal, glass, paper, empty background
            current = (ptype, conf)
            color = (0, 0, 255)
            cv2.putText(frame, "NOT PLASTIC", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(frame, f"Metal or other material ({conf:.0%}). Keep out of the plastic bins", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        elif sure:                              # one of the plastic types
            current = (ptype, conf)
            rec = recommend(ptype, 1.0)
            build = rec.get("warning") or (rec["best"]["product"] if rec.get("best") else "no suggestion")
            cv2.putText(frame, f"{ptype}  {conf:.0%}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(frame, f"Can build: {build}", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        else:                                   # not sure
            cv2.putText(frame, "Hold the item steady...", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.putText(frame, f"Best guess: {ptype} {conf:.0%} (not sure)", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        for k, (name, p) in enumerate(zip(labels, probs)):      # probability bars
            y = 115 + k * 26
            cv2.putText(frame, name, (10, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.rectangle(frame, (150, y), (150 + int(p * 200), y + 16), color if k == i else (150, 150, 150), -1)
    if args.auto:                               # auto-save when the same type stays confirmed
        if current and current[0] == stable_type:
            stable_count += 1
        else:
            stable_type, stable_count = (current[0] if current else None), (1 if current else 0)
        if current and stable_count >= STABLE_FRAMES and time.time() - last_save > COOLDOWN:
            save(raw, frame, *current); last_save, stable_count, toast_until = time.time(), 0, time.time() + 1.0
    cv2.putText(frame, "s = save   q = quit" + ("   AUTO" if args.auto else ""), (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if time.time() < toast_until:
        cv2.putText(frame, "SAVED", (frame.shape[1] - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
    cv2.imshow("Plastic type detector (s = save, q = quit)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s"):
        if current:
            save(raw, frame, *current); toast_until = time.time() + 1.0
        else:
            print("Nothing confident to save yet. Hold the item steady first.")
cam.release(); cv2.destroyAllWindows()