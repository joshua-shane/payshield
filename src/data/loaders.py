"""Dataset loaders: download docs, memory-safe sampling, schema checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def download_all(dest: Path | None = None) -> dict[str, Path]:
    """Fetch both Kaggle datasets anonymously via kagglehub."""
    import shutil

    import kagglehub

    dest = dest or config.DATA_DIR
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, slug, fn in (
        ("paysim", config.PAYSIM_SLUG, config.PAYSIM_FILE),
        ("creditcard", config.CC_SLUG, config.CC_FILE),
    ):
        cached = Path(kagglehub.dataset_download(slug))
        src = next(cached.rglob(fn), None)
        if src is None:
            raise FileNotFoundError(f"{fn} not in {slug}")
        target = dest / fn
        if not target.exists():
            shutil.copyfile(src, target)
        out[name] = target
    return out


def load_paysim(total: int = 1_500_000, seed: int = config.SEED) -> pd.DataFrame:
    """PaySim with all frauds kept + stratified normal sample (6.3M -> ~1.5M).

    Memory-safe: dtype-downcast numeric columns at read time.
    """
    path = config.DATA_DIR / config.PAYSIM_FILE
    if not path.exists():
        download_all()
    df = pd.read_csv(
        path,
        dtype={
            "step": "int16", "type": "category", "amount": "float32",
            "oldbalanceOrg": "float32", "newbalanceOrig": "float32",
            "oldbalanceDest": "float32", "newbalanceDest": "float32",
            "isFraud": "int8",
        },
    )
    fraud = df[df["isFraud"] == 1]
    rng = np.random.default_rng(seed)
    n_normal = max(total - len(fraud), 1)
    idx = rng.choice(df.index[df["isFraud"] == 0], size=min(n_normal, int((df["isFraud"] == 0).sum())), replace=False)
    sample = pd.concat([fraud, df.loc[idx]]).sort_values("step").reset_index(drop=True)
    return sample


def load_creditcard() -> pd.DataFrame:
    """Kaggle credit-card fraud set (284k rows, PCA features V1..V28)."""
    path = config.DATA_DIR / config.CC_FILE
    if not path.exists():
        download_all()
    return pd.read_csv(path)
