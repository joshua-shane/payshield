"""PayShield configuration: seeds, paths, dataset refs, feature contracts."""

from __future__ import annotations

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# Kaggle refs (anonymous via kagglehub; mirrors of the originals)
PAYSIM_SLUG = "moonknightmarvel/paysim"
PAYSIM_FILE = "paysim.csv"
CC_SLUG = "mlg-ulb/creditcardfraud"
CC_FILE = "creditcard.csv"

PAYSIM_RAW = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud",
]
PAYSIM_TYPES = ["CASH-IN", "CASH-OUT", "DEBIT", "PAYMENT", "TRANSFER"]

# Engineered features for the PaySim model
FEATURES = [
    "amount_log",
    "amount_dev_user",      # z-score of amount vs sender history
    "velocity_1h",          # sender txns in preceding 60 min
    "hour",
    "is_night",
    "new_account",          # oldbalanceOrg == 0 (fresh mule account signal)
    "dest_balance_zero",    # payout accounts often drained to 0
    "type_CASH-OUT",
    "type_TRANSFER",
    "type_DEBIT",
]

CC_V = [f"V{i}" for i in range(1, 29)]
