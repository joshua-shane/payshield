"""Build the small held-out replay sample used by the dashboard."""

from __future__ import annotations

from src import config
from src.data.loaders import load_paysim


def main() -> None:
    df = load_paysim(total=1_500_000)
    tail = df.iloc[int(len(df) * 0.8) :].sample(n=20_000, random_state=config.SEED)
    out = config.DATA_DIR / "test_sample.parquet"
    tail.to_parquet(out, index=False)
    print(f"wrote {len(tail)} rows -> {out}")


if __name__ == "__main__":
    main()
