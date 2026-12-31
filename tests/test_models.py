"""Model training + SHAP tests on a small synthetic PaySim-like frame."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.models.explain import top_reasons
from src.models.train import anomaly_scores, metrics, train_all


@pytest.fixture(scope="module")
def synthetic_feats() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n_legit, n_fraud = 1200, 120
    legit = pd.DataFrame({
        "amount_log": rng.uniform(3, 6, n_legit),
        "amount_dev_user": rng.normal(0, 1, n_legit),
        "velocity_1h": rng.integers(0, 2, n_legit).astype(float),
        "hour": rng.uniform(6, 22, n_legit),
        "is_night": 0.0,
        "new_account": rng.uniform(0, 1, n_legit) < 0.1,
        "dest_balance_zero": rng.uniform(0, 1, n_legit) < 0.2,
        "type_CASH-OUT": 0.0, "type_TRANSFER": rng.uniform(0, 1, n_legit) < 0.5, "type_DEBIT": 0.0,
        "isFraud": 0,
    })
    fraud = pd.DataFrame({
        "amount_log": rng.uniform(8, 11, n_fraud),
        "amount_dev_user": rng.uniform(4, 20, n_fraud),
        "velocity_1h": rng.uniform(3, 10, n_fraud),
        "hour": rng.uniform(0, 5, n_fraud),
        "is_night": 1.0,
        "new_account": 1.0,
        "dest_balance_zero": 1.0,
        "type_CASH-OUT": 1.0, "type_TRANSFER": 0.0, "type_DEBIT": 0.0,
        "isFraud": 1,
    })
    return pd.concat([legit, fraud]).sample(frac=1.0, random_state=1).reset_index(drop=True)


def test_metrics_perfect_separation() -> None:
    y = np.array([0, 0, 1, 1])
    m = metrics(y, np.array([0.05, 0.1, 0.9, 0.95]))
    assert m["precision"] == m["recall"] == m["f1"] == 1.0
    assert m["pr_auc"] > 0.99


def test_train_all_persists(tmp_path, synthetic_feats: pd.DataFrame) -> None:
    res = train_all(synthetic_feats, output_dir=tmp_path)
    for key in ("logistic_regression", "xgboost", "autoencoder", "best_model"):
        assert key in res
    assert res["xgboost"]["pr_auc"] > 0.9  # synthetic separation is easy
    for f in ("lr.joblib", "xgb.joblib", "autoencoder.joblib", "best.joblib", "metrics.json"):
        assert (tmp_path / f).exists()


def test_autoencoder_scores_in_range(tmp_path, synthetic_feats: pd.DataFrame) -> None:
    from src.models.train import train_autoencoder

    legit = synthetic_feats[synthetic_feats["isFraud"] == 0][config.FEATURES].to_numpy(np.float32)
    fraud = synthetic_feats[synthetic_feats["isFraud"] == 1][config.FEATURES].to_numpy(np.float32)
    ae = train_autoencoder(legit)
    s_legit = anomaly_scores(ae, legit[:120])
    s_fraud = anomaly_scores(ae, fraud)
    assert (s_fraud > s_legit).mean() > 0.9


def test_top_reasons(synthetic_feats: pd.DataFrame) -> None:
    from xgboost import XGBClassifier

    X = synthetic_feats[config.FEATURES].to_numpy(np.float32)
    y = synthetic_feats["isFraud"].to_numpy()
    model = XGBClassifier(n_estimators=40, max_depth=4, eval_metric="logloss", random_state=0).fit(X, y)
    reasons = top_reasons(model, X[-1])
    assert len(reasons) == 5
    assert {"feature", "impact", "text"} <= set(reasons[0])
    impacts = [abs(r["impact"]) for r in reasons]
    assert impacts == sorted(impacts, reverse=True)
