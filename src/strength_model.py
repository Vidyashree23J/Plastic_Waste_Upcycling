"""Predict compressive strength of plastic-sand blocks.  Run: python src/strength_model.py
Put REAL data in data/strength_data.csv (columns: plastic_type,plastic_percent,temperature_c,strength_mpa)
collected from published papers or your own tests. Without it, SYNTHETIC demo data is used."""
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "strength_data.csv"
BASE = {"HDPE": 14, "LDPE": 10, "PP": 13, "PET": 11, "PS": 8}


def load():
    if CSV.exists():
        df = pd.read_csv(CSV)
        if len(df) >= 10:
            return df
        print("WARNING: data/strength_data.csv has fewer than 10 rows, so demo data is used instead.")
    print("WARNING: synthetic demo data in use. Add data/strength_data.csv before reporting results.")
    rng = np.random.default_rng(0); rows = []
    for _ in range(400):
        t = rng.choice(list(BASE)); p = rng.uniform(20, 70); T = rng.uniform(150, 230)
        rows.append((t, p, T, max(BASE[t] - 0.004 * (p - 40) ** 2 + 0.01 * (T - 150) + rng.normal(0, 0.5), 1)))
    return pd.DataFrame(rows, columns=["plastic_type", "plastic_percent", "temperature_c", "strength_mpa"])


if __name__ == "__main__":
    df = load()
    X = pd.get_dummies(df[["plastic_type", "plastic_percent", "temperature_c"]]); y = df["strength_mpa"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=200, random_state=42).fit(Xtr, ytr)
    pred = rf.predict(Xte)
    print("RMSE:", round(float(np.sqrt(mean_squared_error(yte, pred))), 3), "MPa | R2:", round(r2_score(yte, pred), 3))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": rf, "columns": list(X.columns)}, ROOT / "models" / "strength_model.joblib")
