"""Model training: Logistic Regression, XGBoost, Autoencoder (+ SMOTE study).

- Temporal split (train on earlier steps, test on later) — the honest choice
  for fraud: models must generalise forward in time, not to random rows.
- Imbalance: class_weight / scale_pos_weight as the primary lever; SMOTE
  compared as an alternative.
- Autoencoder: unsupervised — fit on LEGIT training rows only; anomaly score =
  reconstruction error, thresholded at the train legit quantile.
- Metrics: precision, recall, F1, PR-AUC on the test split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config

THRESHOLD = 0.5


def metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = THRESHOLD) -> dict[str, float]:
    y_hat = (y_score >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }


def temporal_split(df: pd.DataFrame, frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = int(len(df) * frac)
    return df.iloc[:cut], df.iloc[cut:]


def train_logistic(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = config.SEED) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed).fit(X_tr, y_tr)


def train_xgb(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = config.SEED) -> XGBClassifier:
    pos = max(int(y_tr.sum()), 1)
    model = XGBClassifier(
        n_estimators=250, max_depth=5, learning_rate=0.1,
        scale_pos_weight=(len(y_tr) - pos) / pos, eval_metric="aucpr",
        tree_method="hist", random_state=seed, n_jobs=2,
    )
    return model.fit(X_tr, y_tr)


def train_smote_xgb(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = config.SEED) -> XGBClassifier:
    """SMOTE-resampled variant for the imbalance-strategy comparison."""
    from imblearn.over_sampling import SMOTE

    X_res, y_res = SMOTE(random_state=seed).fit_resample(X_tr, y_tr)
    model = XGBClassifier(
        n_estimators=250, max_depth=5, learning_rate=0.1, eval_metric="aucpr",
        tree_method="hist", random_state=seed, n_jobs=2,
    )
    return model.fit(X_res, y_res)


def train_autoencoder(X_tr_legit: np.ndarray, seed: int = config.SEED) -> dict[str, Any]:
    """Reconstruction-error detector trained on legit rows only."""
    scaler = StandardScaler().fit(X_tr_legit)
    Z = scaler.transform(X_tr_legit)
    net = MLPRegressor(
        hidden_layer_sizes=(max(len(config.FEATURES), 8), 4, max(len(config.FEATURES), 8)),
        activation="relu", max_iter=120, random_state=seed,
    ).fit(Z, Z)
    errs = np.mean((net.predict(Z) - Z) ** 2, axis=1)
    return {"scaler": scaler, "net": net, "threshold": float(np.quantile(errs, 0.995))}


def anomaly_scores(ae: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Z = ae["scaler"].transform(X)
    err = np.mean((ae["net"].predict(Z) - Z) ** 2, axis=1)
    return np.clip(err / max(ae["threshold"], 1e-9), 0, 5) / 5  # squash to ~[0,1]


def train_all(
    feats: pd.DataFrame, output_dir: str | Path = "models", seed: int = config.SEED
) -> dict[str, Any]:
    """Full pipeline: split, train three detectors + SMOTE comparison, save."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, test = temporal_split(feats)
    X_tr = train[config.FEATURES].to_numpy(dtype=np.float32)
    y_tr = train["isFraud"].to_numpy(dtype=int)
    X_te = test[config.FEATURES].to_numpy(dtype=np.float32)
    y_te = test["isFraud"].to_numpy(dtype=int)

    results: dict[str, Any] = {"rows": {"train": len(train), "test": len(test)}}

    lr = train_logistic(X_tr, y_tr, seed)
    results["logistic_regression"] = metrics(y_te, lr.predict_proba(X_te)[:, 1])

    xgb = train_xgb(X_tr, y_tr, seed)
    results["xgboost"] = metrics(y_te, xgb.predict_proba(X_te)[:, 1])

    ae = train_autoencoder(X_tr[y_tr == 0], seed)
    results["autoencoder"] = metrics(y_te, anomaly_scores(ae, X_te))

    try:
        sm = train_smote_xgb(X_tr, y_tr, seed)
        results["smote_xgboost"] = metrics(y_te, sm.predict_proba(X_te)[:, 1])
    except Exception as exc:  # imbalanced-learn optional
        results["smote_xgboost"] = {"error": str(exc)}

    joblib.dump({"model": lr, "features": config.FEATURES}, out / "lr.joblib")
    joblib.dump({"model": xgb, "features": config.FEATURES}, out / "xgb.joblib")
    joblib.dump(ae, out / "autoencoder.joblib")
    best = max(("logistic_regression", "xgboost"), key=lambda m: results[m]["pr_auc"])
    joblib.dump(
        {"model": lr if best == "logistic_regression" else xgb, "features": config.FEATURES},
        out / "best.joblib",
    )
    results["best_model"] = best
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    return results
