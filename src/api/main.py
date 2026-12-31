"""FastAPI scoring service: POST /predict, GET /health.

Maintains a lightweight in-memory streaming feature store per sender (same
compute_features() used in training — zero train/serve skew for the demo).
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import config
from src.features.build import compute_features
from src.models.explain import top_reasons

DECISIONS = [(0.75, "BLOCK"), (0.40, "REVIEW"), (0.0, "ALLOW")]


class TransactionIn(BaseModel):
    step: int = Field(ge=1, le=744)
    type: str = Field(pattern="^(CASH-IN|CASH-OUT|DEBIT|PAYMENT|TRANSFER)$")
    amount: float = Field(gt=0, le=100_000_000)
    nameOrig: str = Field(min_length=1, max_length=20)
    oldbalanceOrg: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0, default=0.0)


def create_app(model_dir: str | Path | None = None) -> FastAPI:
    """App factory; tests can point at a temp model dir."""
    app = FastAPI(title="PayShield", version="0.1.0")
    d = Path(model_dir or config.MODELS_DIR)
    bundle = joblib.load(d / "best.joblib") if (d / "best.joblib").exists() else None
    app.state.bundle = bundle
    app.state.history = defaultdict(deque)
    app.state.stats = {}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_loaded": bundle is not None}

    @app.post("/predict")
    def predict(txn: TransactionIn) -> dict[str, Any]:
        if app.state.bundle is None:
            raise HTTPException(status_code=503, detail="model not trained; run python -m src.models.train")
        feats = compute_features(app.state.history, app.state.stats, txn.model_dump())
        x = np.array([feats[n] for n in config.FEATURES], dtype=np.float32)
        score = float(app.state.bundle["model"].predict_proba(x.reshape(1, -1))[0][1])
        decision = next(lbl for thr, lbl in DECISIONS if score >= thr)
        reasons = top_reasons(app.state.bundle["model"], x) if decision != "ALLOW" else []
        return {"score": round(score, 4), "decision": decision, "reasons": reasons, "features": feats}

    return app


app = create_app()
