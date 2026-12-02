"""Phone-friendly page: take a photo with your phone and see the plastic type.
Run from the project root:   streamlit run src/phone_app.py --server.address 0.0.0.0
Then open on your phone (same Wi-Fi):   http://<laptop-ip>:8501
The laptop runs the model; the phone is only the camera and the screen.
Every photo is saved to results/phone_uploads/<TYPE>/ and logged in results/phone_uploads.csv"""
import csv, hashlib, json
from datetime import datetime
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from recommend import recommend

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.70
st.set_page_config(page_title="Plastic type checker", page_icon="♻️")


@st.cache_resource
def load():
    model = tf.keras.models.load_model(ROOT / "models" / "plastic_model.keras")
    return model, json.load(open(ROOT / "models" / "labels.json"))


model, labels = load()
st.title("Plastic type checker")
st.write("Tap the box below, choose **Camera** (or Take Photo), and photograph one item on a plain background.")
file = st.file_uploader("Take or choose a photo", type=["jpg", "jpeg", "png"])

if file:
    data = file.getvalue()
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    shown = img.copy(); shown.thumbnail((800, 800))
    st.image(shown)
    x = np.array(img.resize((224, 224))).astype(np.float32)
    probs = model(x[None], training=False).numpy()[0]
    i = int(np.argmax(probs)); conf = float(probs[i]); ptype = labels[i]
    if conf >= THRESHOLD:
        st.success(f"{ptype}  ({conf:.0%} sure)")
        rec = recommend(ptype, 1.0)
        if rec.get("warning"):
            st.error(rec["warning"])
        elif rec.get("best"):
            st.write("**Can be built:** " + ", ".join(o["product"] for o in rec["options"]))
    else:
        st.warning(f"Not sure. Best guess: {ptype} ({conf:.0%}). Try a plain background and move closer.")
    st.bar_chart({n: float(p) for n, p in zip(labels, probs)})
    key = hashlib.md5(data).hexdigest()                     # save each new photo once
    if st.session_state.get("saved") != key:
        folder = ROOT / "results" / "phone_uploads" / ptype
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{ptype}_{conf:.2f}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        shown.save(folder / name)
        log = ROOT / "results" / "phone_uploads.csv"
        new = not log.exists()
        with open(log, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "type", "confidence", "file"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), ptype, f"{conf:.3f}", f"phone_uploads/{ptype}/{name}"])
        st.session_state["saved"] = key
    st.caption("Photo saved on the laptop in results/phone_uploads/")