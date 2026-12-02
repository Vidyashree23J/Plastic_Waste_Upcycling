"""Train the plastic-type classifier.  Run from the project root:  python src/train_model.py
Uses every dataset/<CLASS>/ folder that contains images (start with PET, HDPE, PP)."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA, IMG, BATCH = ROOT / "dataset", 224, 32
EXT = {".jpg", ".jpeg", ".png", ".bmp"}

classes = sorted(d.name for d in DATA.iterdir()
                 if d.is_dir() and any(f.suffix.lower() in EXT for f in d.iterdir()))
print("Training on classes:", classes)
if len(classes) < 2:
    raise SystemExit("Need images in at least 2 class folders inside dataset/")

kw = dict(validation_split=0.2, seed=42, image_size=(IMG, IMG), batch_size=BATCH, class_names=classes)
train_ds = tf.keras.utils.image_dataset_from_directory(DATA, subset="training", **kw)
val_ds = tf.keras.utils.image_dataset_from_directory(DATA, subset="validation", shuffle=False, **kw)
(ROOT / "models").mkdir(exist_ok=True)
json.dump(classes, open(ROOT / "models" / "labels.json", "w"))

base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = False
model = models.Sequential([
    layers.Input((IMG, IMG, 3)),
    layers.RandomFlip("horizontal"), layers.RandomRotation(0.1), layers.RandomZoom(0.1),
    layers.Rescaling(1 / 127.5, offset=-1),
    base, layers.GlobalAveragePooling2D(), layers.Dropout(0.3),
    layers.Dense(len(classes), activation="softmax")])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=10)

base.trainable = True
for l in base.layers[:-30]:
    l.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=5)

model.save(ROOT / "models" / "plastic_model.keras")
print("Saved models/plastic_model.keras and models/labels.json")

y_true, y_pred = [], []
for x, y in val_ds:
    y_true += list(y.numpy()); y_pred += list(np.argmax(model.predict(x, verbose=0), axis=1))
try:
    ids = list(range(len(classes)))
    print(classification_report(y_true, y_pred, labels=ids, target_names=classes, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred, labels=ids))
except Exception as e:
    print("Report failed:", type(e).__name__, e)
    print("Validation accuracy:", float(np.mean(np.array(y_true) == np.array(y_pred))))