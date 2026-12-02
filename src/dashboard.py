"""Streamlit dashboard.  Run from project root:  streamlit run src/dashboard.py"""
import time
import pandas as pd
import requests
import streamlit as st

API = st.sidebar.text_input("Backend URL", "http://localhost:8000")
live = st.sidebar.checkbox("Auto-refresh (3s)", True)
st.title("Plastic Sorting & Upcycling Dashboard")


def get(path):
    try:
        return requests.get(API + path, timeout=3).json()
    except Exception:
        return None


recent, bins, summary = get("/recent?n=10"), get("/bins"), get("/summary")
if recent is None:
    st.error("Backend not reachable. Start it with: uvicorn backend:app --app-dir src --port 8000")
    st.stop()

st.subheader("Live sorting")
if recent:
    last = recent[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Detected", last["plastic_type"]); c2.metric("Confidence", f"{last['confidence']:.0%}"); c3.metric("Sent to bin", last["bin"])
    if last["bin"] == "MANUAL":
        st.warning("Sent to manual-check bin (low confidence or no bin for this type)")
    st.dataframe(pd.DataFrame(recent), use_container_width=True)
else:
    st.info("No items sorted yet.")

st.subheader("Bin fill levels")
if bins:
    for col, b in zip(st.columns(len(bins)), bins):
        col.write(f"**{b['bin']}**  {b['fill_percent']:.0f}%"); col.progress(min(int(b["fill_percent"]), 100))
        if b["fill_percent"] >= 90: col.error("Ready for collection")
        elif b["fill_percent"] >= 70: col.warning("Filling up")

st.subheader("Analytics and what can be built")
if summary:
    st.bar_chart(pd.DataFrame({k: v["items"] for k, v in summary.items()}, index=["items"]).T)
    for t, v in summary.items():
        rec = v["recommendation"]
        with st.expander(f"{t}: {v['items']} items (~{v['est_kg']} kg)"):
            if rec.get("warning"):
                st.error(rec["warning"])
            elif rec.get("best"):
                b = rec["best"]; st.success(f"Best option: {b['product']}")
                if "units_possible" in b:
                    st.write(f"Can make about {b['units_possible']} {b['unit']}(s)")
                st.write(f"Estimated CO2 saved: {b['co2_saved_kg']} kg | Est. cost: Rs {b['est_cost']}")
                others = [o["product"] for o in rec["options"][1:]]
                if others:
                    st.caption("Other options: " + ", ".join(others))
if live:
    time.sleep(3); st.rerun()
