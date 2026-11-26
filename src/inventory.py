"""Phase 1.4 — data inventory of the CLEAN data (status == ok in data/raw/manifest.csv).

Usage: python -m src.inventory      -> prints table, writes reports/data_inventory.csv
Run src.validate_raw first.
"""
from __future__ import annotations

import pandas as pd

from src import utils


def main() -> None:
    cfg = utils.load_config()
    df = pd.read_csv(utils.ROOT / "data" / "raw" / "manifest.csv")
    df = df[df["status"] == "ok"]

    inv = (df.groupby("class")
           .agg(recordings=("file", "size"),
                minutes=("duration_s", lambda s: round(s.sum() / 60, 1)),
                recordists=("recordist", "nunique"),
                india=("country", lambda c: int((c == "India").sum())),
                xeno_canto=("source", lambda s: int((s == "xeno-canto").sum())),
                birdclef=("source", lambda s: int((s == "birdclef").sum())),
                esc50=("source", lambda s: int((s == "esc50").sum())))
           .reindex(utils.class_names(cfg)))
    inv.loc["TOTAL"] = inv.sum(numeric_only=True)
    inv.loc["TOTAL", "recordists"] = df["recordist"].nunique()
    inv = inv.astype({c: int for c in inv.columns if c != "minutes"})

    out = utils.path(cfg, "reports") / "data_inventory.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out)
    print(inv.to_string())
    print(f"\n(noise 'recordists' = distinct ESC-50 source recordings)  saved {out.relative_to(utils.ROOT)}")


if __name__ == "__main__":
    main()
