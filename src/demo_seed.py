"""Fill the dashboard with demo data (no camera or ESP32 needed).
Start the backend first, then:  python src/demo_seed.py"""
import random, requests
API = "http://localhost:8000"
random.seed(1)
for _ in range(40):
    t = random.choice(["PET", "PET", "HDPE", "HDPE", "PP", "LDPE", "PS"])
    conf = round(random.uniform(0.55, 0.99), 2)
    b = t if (conf >= 0.7 and t in ("PET", "HDPE", "PP", "LDPE")) else "MANUAL"
    requests.post(f"{API}/sorted", json={"plastic_type": t, "confidence": conf, "bin": b})
for name, fill in [("PET", 72), ("HDPE", 35), ("PP", 91), ("LDPE", 20)]:
    requests.post(f"{API}/bin", json={"bin": name, "fill_percent": fill})
print("Demo data sent. Open the dashboard.")
