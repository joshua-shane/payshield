"""Feature-engineering tests: windows, z-scores, causality, determinism."""

from __future__ import annotations

from collections import defaultdict, deque

from src.features.build import build_features, compute_features


def row(step: int, amount: float, sender: str = "A", **over) -> dict:
    base = {
        "step": step, "type": "TRANSFER", "amount": amount, "nameOrig": sender,
        "oldbalanceOrg": 1000.0, "oldbalanceDest": 100.0,
    }
    base.update(over)
    return base


def test_velocity_window_and_exclusion_of_self() -> None:
    history, stats = defaultdict(deque), {}
    f1 = compute_features(history, stats, row(1, 100))
    f2 = compute_features(history, stats, row(30, 100))
    f3 = compute_features(history, stats, row(61, 100))  # f1 now outside 60-step window
    assert f1["velocity_1h"] == 0
    assert f2["velocity_1h"] == 1
    assert f3["velocity_1h"] == 1


def test_amount_dev_needs_history() -> None:
    history, stats = defaultdict(deque), {}
    first = compute_features(history, stats, row(1, 999_999, sender="S1"))
    assert first["amount_dev_user"] == 0.0  # <3 prior txns -> no z-score
    for i, amt in enumerate([100, 110, 90, 105], start=2):
        compute_features(history, stats, row(i, amt, sender="S2"))
    spike = compute_features(history, stats, row(6, 100_000, sender="S2"))
    assert spike["amount_dev_user"] > 3


def test_causal_no_future_info() -> None:
    history, stats = defaultdict(deque), {}
    a = compute_features(history, stats, row(10, 500))
    b = compute_features(history, stats, row(11, 500))
    assert a["velocity_1h"] == 0 and b["velocity_1h"] == 1  # b sees a, a sees nothing later


def test_flags_and_types() -> None:
    history, stats = defaultdict(deque), {}
    f = compute_features(history, stats, row(3, 10, sender="Z", oldbalanceOrg=0.0, oldbalanceDest=0.0, type="CASH-OUT"))
    assert f["new_account"] == 1.0
    assert f["dest_balance_zero"] == 1.0
    assert f["type_CASH-OUT"] == 1.0
    assert f["is_night"] == 1.0  # step 3 -> hour 3


def test_build_features_frame() -> None:
    import pandas as pd

    df = pd.DataFrame([
        row(1, 100, isFraud=0), row(2, 120, type="TRANSFER", isFraud=0), row(70, 5000, type="CASH-OUT", isFraud=1)
    ])
    out = build_features(df)
    assert list(out.columns[-1:]) == ["isFraud"]
    assert out["velocity_1h"].tolist() == [0.0, 1.0, 0.0]  # steps 1-2 both >60 behind step 70
