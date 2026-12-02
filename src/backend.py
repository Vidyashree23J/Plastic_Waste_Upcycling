"""FastAPI backend + SQLite.  Run from project root:
   uvicorn backend:app --app-dir src --host 0.0.0.0 --port 8000"""
import sqlite3
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
from recommend import recommend, AVG_ITEM_KG

DB = str(Path(__file__).resolve().parent.parent / "data" / "plastic.db")
app = FastAPI(title="Plastic Upcycler API")


def db():
    return sqlite3.connect(DB)


with db() as c:
    c.execute("CREATE TABLE IF NOT EXISTS sorted(id INTEGER PRIMARY KEY, time TEXT, plastic_type TEXT, confidence REAL, bin TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS bins(id INTEGER PRIMARY KEY, time TEXT, bin TEXT, fill_percent REAL)")


class Sorted(BaseModel):
    plastic_type: str
    confidence: float
    bin: str


class BinLevel(BaseModel):
    bin: str
    fill_percent: float


@app.post("/sorted")
def add_sorted(s: Sorted):
    with db() as c:
        c.execute("INSERT INTO sorted(time,plastic_type,confidence,bin) VALUES(?,?,?,?)",
                  (datetime.now().isoformat(timespec="seconds"), s.plastic_type, s.confidence, s.bin))
    return {"ok": True}


@app.post("/bin")
def add_bin(b: BinLevel):
    with db() as c:
        c.execute("INSERT INTO bins(time,bin,fill_percent) VALUES(?,?,?)",
                  (datetime.now().isoformat(timespec="seconds"), b.bin, b.fill_percent))
    return {"ok": True}


@app.get("/recent")
def recent(n: int = 10):
    with db() as c:
        rows = c.execute("SELECT time,plastic_type,confidence,bin FROM sorted ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    return [dict(zip(["time", "plastic_type", "confidence", "bin"], r)) for r in rows]


@app.get("/bins")
def bins():
    with db() as c:
        rows = c.execute("SELECT bin,fill_percent,time FROM bins WHERE id IN (SELECT MAX(id) FROM bins GROUP BY bin)").fetchall()
    return [dict(zip(["bin", "fill_percent", "time"], r)) for r in rows]


@app.get("/summary")
def summary():
    with db() as c:
        rows = c.execute("SELECT plastic_type, COUNT(*) FROM sorted GROUP BY plastic_type").fetchall()
    out = {}
    for t, n in rows:
        kg = n * AVG_ITEM_KG.get(t, 0.02)
        out[t] = {"items": n, "est_kg": round(kg, 3), "recommendation": recommend(t, kg)}
    return out
