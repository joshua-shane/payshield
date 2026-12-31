"""EDA summary for both datasets: balance, distributions, key fraud signals.

Run: python -m src.data.eda   (prints a report; plots go to notebooks/figures/)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.data.loaders import load_creditcard, load_paysim


def paysim_report(df: pd.DataFrame) -> dict[str, object]:
    by_type = df.groupby("type", observed=True)["isFraud"].agg(["count", "sum", "mean"])
    return {
        "rows": len(df),
        "fraud_rate": float(df["isFraud"].mean()),
        "by_type": by_type.round(5).to_dict("index"),
        "amount_by_label": df.groupby("isFraud")["amount"].describe().round(1).to_dict("index"),
        "fraud_hours": df[df.isFraud == 1]["step"].mod(24).value_counts().sort_index().to_dict(),
    }


def creditcard_report(df: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": len(df),
        "fraud_rate": float(df["Class"].mean()),
        "amount_by_class": df.groupby("Class")["Amount"].describe().round(1).to_dict("index"),
        "top_abs_v_by_class": {
            v: round(abs(df[df.Class == 1][v].mean() - df[df.Class == 0][v].mean()), 3)
            for v in config.CC_V
        },
    }


def plots(paysim: pd.DataFrame, cc: pd.DataFrame, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(paysim.loc[paysim.isFraud == 0, "amount"].clip(upper=50_000), bins=60, alpha=0.6, label="legit")
    ax.hist(paysim.loc[paysim.isFraud == 1, "amount"].clip(upper=50_000), bins=60, alpha=0.6, label="fraud")
    ax.set_yscale("log")
    ax.legend()
    ax.set_title("PaySim amounts by class (clipped, log-y)")
    p = out_dir / "paysim_amounts.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p))

    fig, ax = plt.subplots(figsize=(8, 4))
    top_v = sorted(creditcard_report(cc)["top_abs_v_by_class"], key=lambda k: -creditcard_report(cc)["top_abs_v_by_class"][k])[:8]
    means = cc.groupby("Class")[top_v].mean().T
    means.plot.bar(ax=ax)
    ax.set_title("Credit-card: mean V-feature separation by class")
    p2 = out_dir / "cc_v_features.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p2))
    return paths


def main() -> None:
    paysim = load_paysim(total=400_000)  # lighter sample for the report
    cc = load_creditcard()
    print("=== PaySim ===")
    print(pd.Series(paysim_report(paysim), dtype=object).to_string()[:1500])
    print("\n=== Credit card ===")
    r = creditcard_report(cc)
    print(f"rows {r['rows']} | fraud rate {r['fraud_rate']:.5f}")
    top = sorted(r["top_abs_v_by_class"].items(), key=lambda kv: -kv[1])[:6]
    print("most separated V-features:", top)
    figs = plots(paysim, cc, Path("notebooks/figures"))
    print("figures:", figs)


if __name__ == "__main__":
    main()
