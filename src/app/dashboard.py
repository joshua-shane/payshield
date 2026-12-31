"""Streamlit live-alerts dashboard for PayShield.

Run: streamlit run src/app/dashboard.py
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.features.build import compute_features
from src.models.explain import top_reasons

DECISIONS = [(0.75, "BLOCK"), (0.40, "REVIEW"), (0.0, "ALLOW")]


@st.cache_resource
def load_artifacts():  # type: ignore[no-untyped-def]
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    test = pd.read_parquet(config.DATA_DIR / "test_sample.parquet") if (config.DATA_DIR / "test_sample.parquet").exists() else None
    return bundle, test


def decide(score: float) -> str:
    return next(lbl for thr, lbl in DECISIONS if score >= thr)


def main() -> None:
    """Simulated live stream with alert feed, KPIs and score distribution."""
    st.set_page_config(page_title="PayShield", page_icon="🛡", layout="wide")
    st.title("🛡 PayShield — live fraud alerts")
    st.caption("Synthetic PaySim stream replayed at configurable speed. Play-money data only.")

    bundle, test = load_artifacts()
    if test is None:
        st.error("Run `python -m src.app.prepare_stream` once to build the replay sample.")
        return

    speed = st.slider("Transactions per second", 1, 40, 10)
    run = st.button("▶ Start live stream", type="primary")
    if not run:
        st.info("Press **Start live stream** to replay the held-out tail of PaySim.")
        return

    history: dict = {}
    stats: dict = {}
    alerts: deque = deque(maxlen=200)
    scores: list[float] = []
    decisions = {"ALLOW": 0, "REVIEW": 0, "BLOCK": 0}

    k1, k2, k3, k4 = st.columns(4)
    c_total, c_alerts, c_block, c_rate = (
        k1.metric("Scored", 0), k2.metric("Alerts", 0), k3.metric("Blocked", 0), k4.metric("Alert rate", "0%")
    )
    feed = st.empty()
    chart = st.empty()

    for row in test.to_dict("records"):
        feats = compute_features(history, stats, row)
        x = np.array([feats[n] for n in config.FEATURES], dtype=np.float32)
        score = float(bundle["model"].predict_proba(x.reshape(1, -1))[0][1])
        dec = decide(score)
        scores.append(score)
        decisions[dec] += 1
        if dec != "ALLOW":
            reasons = top_reasons(bundle["model"], x, top_k=3)
            alerts.appendleft(
                {
                    "time": time.strftime("%H:%M:%S"), "step": row["step"], "type": row["type"],
                    "amount": round(float(row["amount"])), "score": round(score, 3), "decision": dec,
                    "why": "; ".join(r["text"] for r in reasons),
                }
            )
        if len(scores) % 25 == 0:
            total = len(scores)
            n_alerts = decisions["REVIEW"] + decisions["BLOCK"]
            c_total.metric("Scored", total)
            c_alerts.metric("Alerts", n_alerts)
            c_block.metric("Blocked", decisions["BLOCK"])
            c_rate.metric("Alert rate", f"{n_alerts / total:.1%}")
            feed.dataframe(pd.DataFrame(alerts), hide_index=True, use_container_width=True)
            hist = pd.DataFrame({"score": np.array(scores).round(1)})
            chart.altair_chart(
                alt.Chart(hist).mark_bar().encode(
                    x=alt.X("score:Q", bin=alt.Bin(maxbins=25), title="fraud score"),
                    y=alt.Y("count()", title="txns"),
                    tooltip=["score", "count"],
                ).properties(height=220),
                use_container_width=True,
            )
            time.sleep(1.0 / speed)


if __name__ == "__main__":
    main()
