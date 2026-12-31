"""Behavioural feature engineering for PaySim transactions.

Features (all computed from *prior* history of the same sender — no future
information, so offline replay equals online serving):
- amount_log, amount_dev_user (z-score vs sender's running mean/std)
- velocity_1h (sender txns in the previous 60 simulated steps; 1 step = 1 hour)
- hour / is_night (step is hourly since simulation start)
- new_account (sender started with zero balance)
- dest_balance_zero (recipient account empty — cash-out mule signal)
- transaction-type dummies

The same compute_features() is used by the training pipeline and the API's
live feature store, preventing train/serve skew.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from src import config

VELOCITY_WINDOW_STEPS = 60


def compute_features(
    history: dict[str, deque], stats: dict[str, tuple[int, float, float]], row: dict,
) -> dict[str, float]:
    """Update running state with one transaction; return its feature dict.

    history: nameOrig -> deque of recent steps (<=60 min window)
    stats:   nameOrig -> (count, running_sum, running_sumsq) BEFORE this txn
    """
    step = int(row["step"])
    amount = float(row["amount"])
    sender = str(row["nameOrig"])
    hour = step % 24

    recent = history.setdefault(sender, deque())
    while recent and step - recent[0] >= VELOCITY_WINDOW_STEPS:
        recent.popleft()
    velocity = len(recent)

    n, s, ss = stats.get(sender, (0, 0.0, 0.0))
    if n >= 3:
        mean = s / n
        var = max(ss / n - mean * mean, 0.0)
        dev = (amount - mean) / math.sqrt(var) if var > 1e-9 else 0.0
    else:
        dev = 0.0

    feats = {
        "amount_log": math.log1p(amount),
        "amount_dev_user": float(np.clip(dev, -50, 50)),
        "velocity_1h": float(velocity),
        "hour": float(hour),
        "is_night": float(hour < 6),
        "new_account": float(float(row.get("oldbalanceOrg", 0.0)) == 0.0),
        "dest_balance_zero": float(float(row.get("oldbalanceDest", 0.0)) == 0.0),
        "type_CASH-OUT": float(row["type"] == "CASH-OUT"),
        "type_TRANSFER": float(row["type"] == "TRANSFER"),
        "type_DEBIT": float(row["type"] == "DEBIT"),
    }

    recent.append(step)
    stats[sender] = (n + 1, s + amount, ss + amount * amount)
    return feats


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replay a time-sorted PaySim frame through the streaming feature state."""
    work = df.sort_values("step", kind="stable")
    history: dict[str, deque] = defaultdict(deque)
    stats: dict[str, tuple[int, float, float]] = {}
    rows = [compute_features(history, stats, r) for r in work.to_dict("records")]
    out = pd.DataFrame(rows, index=work.index)
    out["isFraud"] = work["isFraud"]
    return out
