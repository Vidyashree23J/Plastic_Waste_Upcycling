"""Evaluate the trained classifier for your report.
Put test images (NOT used in training) in folders:  test_images/<CLASS>/*.jpg
Run:  python src/evaluate.py --dir test_images
Prints accuracy, per-class report, confusion matrix and average inference time; saves results/eval.txt"""
import argparse, json, time
from pathlib import Path
import cv2, numpy as np, tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="test_images"); a = ap.parse_args()
model = tf.keras.models.load_model(ROOT / "models" / "plastic_model.keras")
labels = json.load(open(ROOT / "models" / "labels.json"))
y_true, y_pred, times = [], [], []
for ci, c in enumerate(labels):
    for p in (Path(a.dir) / c).glob("*"):
        img = cv2.imread(str(p))
        if img is None:
            continue
        x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)[None]
        t0 = time.time(); pred = int(np.argmax(model.predict(x, verbose=0)[0])); times.append((time.time() - t0) * 1000)
        y_true.append(ci); y_pred.append(pred)
acc = float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0
out = (f"Images: {len(y_true)}\nAccuracy: {acc:.1%}\nAvg inference: {np.mean(times):.0f} ms\n\n"
       + classification_report(y_true, y_pred, labels=range(len(labels)), target_names=labels, zero_division=0)
       + "\nConfusion matrix:\n" + str(confusion_matrix(y_true, y_pred, labels=range(len(labels)))))
print(out)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "eval.txt").write_text(out)
