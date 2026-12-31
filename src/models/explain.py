"""SHAP explanations via XGBoost's native TreeSHAP contributions."""

from __future__ import annotations

from typing import Any

import numpy as np

from src import config

TOP_K = 5

TEMPLATES = {
    "amount_log": lambda v: f"Transaction size log1p(amount) = {v:.2f}",
    "amount_dev_user": lambda v: f"Amount is {v:+.1f} std-dev from this sender's norm",
    "velocity_1h": lambda v: f"{int(v)} transactions from this sender in the last hour",
    "hour": lambda v: f"Transaction at hour {int(v)} of the simulation day",
    "is_night": lambda v: "Night-time activity (hour < 6)" if v else "Day-time activity",
    "new_account": lambda v: "Sender had zero starting balance (fresh account)",
    "dest_balance_zero": lambda v: "Recipient balance is zero (cash-out mule signal)",
    "type_CASH-OUT": lambda v: "CASH-OUT transaction type",
    "type_TRANSFER": lambda v: "TRANSFER transaction type",
    "type_DEBIT": lambda v: "DEBIT transaction type",
}


def top_reasons(xgb_model: Any, x: np.ndarray, top_k: int = TOP_K) -> list[dict[str, Any]]:
    """Ranked plain-language reasons for one feature vector."""
    from xgboost import DMatrix

    booster = xgb_model.get_booster()
    contribs = np.asarray(
        booster.predict(DMatrix(x.reshape(1, -1), feature_names=config.FEATURES), pred_contribs=True)
    ).reshape(-1)[: len(config.FEATURES)]
    order = np.argsort(-np.abs(contribs))[:top_k]
    out = []
    for i in order:
        name = config.FEATURES[int(i)]
        value = float(x[int(i)])
        out.append(
            {
                "feature": name,
                "value": round(value, 3),
                "impact": float(contribs[int(i)]),
                "text": TEMPLATES.get(name, lambda v: f"{name} = {v:.2f}")(value),
            }
        )
    return out
