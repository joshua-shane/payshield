<div align="center">

# 🛡 PayShield

**Real-time fraud detection for UPI-style payments**

PaySim + Kaggle Credit Card fraud · behavioural features · LR / XGBoost / Autoencoder · SHAP reasons · FastAPI · Streamlit live alerts

![Tests](https://img.shields.io/badge/tests-13%20passing-brightgreen?logo=pytest)
![Python](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

*Research/demo project — public synthetic datasets only, no real payment data.*

</div>

---

## Problem

UPI-style payment rails move millions of tiny transactions per second; fraud
appears as rare, evolving patterns (fresh-account cash-outs, velocity bursts,
drained mule accounts) inside a **99.8%+ legitimate stream**. PayShield builds
the full loop: data → behavioural features → imbalanced learning →
explainable scores → live serving → analyst alerts.

## Datasets (fetched anonymously via kagglehub)

| Dataset | Rows | Fraud rate | Role |
|---|---|---|---|
| [PaySim](https://www.kaggle.com/datasets/moonknightmarvel/paysim) (mirror of the Lucchese et al. simulator) | 6.36M (sampled → 1.5M, all frauds kept) | ~0.13% | primary: behavioural modelling |
| [ULB Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | 284,807 | 0.17% | secondary: PCA-feature benchmark |

```bash
python -m src.data.loaders   # or: python -c "from src.data.loaders import download_all; download_all()"
```

## Architecture

```mermaid
flowchart LR
  PG[(PaySim / CreditCard<br/>Kaggle CSVs)] --> LD[src/data loaders<br/>dtype-safe sampling]
  LD --> EDA[src/data/eda.py<br/>balance, patterns]
  LD --> FE[src/features/build.py<br/>streaming feature state:<br/>velocity, amount z-score,<br/>night, fresh/mule flags]
  FE --> M1[Logistic Regression<br/>class_weight=balanced]
  FE --> M2[XGBoost<br/>scale_pos_weight]
  FE --> M3[Autoencoder<br/>legit-only, recon error]
  FE --> M4[SMOTE + XGBoost<br/>comparison]
  M2 --> SH[SHAP top-5 reasons<br/>native TreeSHAP]
  M1 & M2 & M3 --> EV[precision / recall / F1 / PR-AUC<br/>temporal holdout]
  M2 --> API[FastAPI /predict<br/>live feature store]
  SH --> API
  API --> DASH[Streamlit live alerts]
```

## Approach & decisions

- **Streaming features, identical offline/online** — `compute_features()`
  maintains per-sender history (60-step velocity window, running
  mean/stddev for the amount z-score) and is used both to replay training
  data and to serve live requests. No train/serve skew by construction.
- **Causality** — every feature uses only *prior* transactions of the sender;
  unit tests assert a row never sees later rows.
- **Temporal split** (first 80% of simulation time → train, last 20% → test):
  fraud models must survive forward time, not random shuffles.
- **Imbalance**: class weights are the primary lever; SMOTE is trained as a
  measured alternative, not folklore.
- **Autoencoder** as an unsupervised baseline: fit on legit rows only,
  anomaly = reconstruction error vs. the 99.5% training quantile — catches
  pattern drift the labels never taught.
- **Explanations**: XGBoost native TreeSHAP contributions → plain-language
  reasons attached to every REVIEW/BLOCK decision.

## Results

PaySim sample: 1.5M rows (all 8,213 frauds), temporal 80/20 split, metrics on
the 300k-row held-out future window at threshold 0.5:

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Logistic Regression (balanced) | 0.096 | 0.837 | 0.172 | 0.371 |
| **XGBoost (scale_pos_weight)** | 0.208 | **0.850** | **0.335** | 0.704 |
| XGBoost + SMOTE | **0.210** | 0.857 | 0.337 | **0.713** |
| Autoencoder (unsupervised) | **0.862** | 0.151 | 0.257 | 0.268 |

Honest reading (and the viva answer): PaySim fraud *mimics* legitimate
TRANSFER/CASH-OUT flows, so precision is structurally low at high recall —
this is a triage system, not an auto-blocker. Note the **complementary
autoencoder**: 86% precision but only 15% recall — it catches a different,
narrower slice of anomalies than the supervised models, which is exactly why
production stacks run both. SMOTE gives a marginal PR-AUC gain (+0.009) over
pure cost-weighting — measured, not assumed.

## Layout

```
payshield/
├── src/
│   ├── config.py            # seeds, dataset refs, feature contract
│   ├── data/{loaders,eda}.py
│   ├── features/build.py    # streaming feature engine (shared offline/online)
│   ├── models/{train,explain}.py
│   ├── api/main.py          # FastAPI /predict /health
│   └── app/{dashboard,prepare_stream}.py   # Streamlit live alerts
├── tests/                   # 13 tests: features, models, API
├── Dockerfile · requirements.txt · README.md
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data.loaders            # download datasets (~250 MB, anonymous)
python -m src.models.train            # trains all models -> models/ (~5 min)
python -m src.app.prepare_stream      # builds the dashboard replay sample
uvicorn src.api.main:app --port 8000  # scoring API
streamlit run src/app/dashboard.py    # live alerts dashboard
```

Docker: `docker build -t payshield . && docker run -p 8000:8000 payshield`

## Limitations

- PaySim is a *simulator* — transfer-learning to real PSP data is required
  before any production claim; thresholds here are demo values.
- In-memory feature store is single-process (production: Redis, as in my
  [risklens](https://github.com/joshua-shane/risklens) service).
- The autoencoder threshold is a quantile heuristic, not calibrated
  probability.

## License

MIT
