"""Phase 2.5-2.6 — split by recording (not clip), balance the train split, class weights.

Usage (from birdcount/):
    python -m src.split                  # writes data/splits.csv (refuses to overwrite)
    python -m src.split --force          # only BEFORE training has started
    python -m src.split --check          # verify an existing splits.csv, change nothing

* StratifiedGroupKFold: whole recordings go to one split; every class in every split.
* group_by: recording (default) or recordist (stricter, from config.yaml).
* Train balance: birds capped at max_train_per_class, unknown/noise capped relative
  to the mean bird class; selection is round-robin across recordings (keeps diversity).
  Val/test are never subsampled.
* splits.csv is FROZEN once training starts — never regenerate it after that.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

from src import utils


def one_fold(df: pd.DataFrame, groups: pd.Series, frac: float, seed: int) -> np.ndarray:
    """Boolean mask of a ~frac held-out part, grouped and stratified by class."""
    n_splits = max(2, int(round(1 / frac)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best, best_err = None, np.inf
    # pick the fold whose per-class share is closest to frac (more even across classes)
    for _, hold in sgkf.split(df, df["class"], groups):
        mask = np.zeros(len(df), bool)
        mask[hold] = True
        share = df.assign(m=mask).groupby("class")["m"].mean()
        err = float(((share - frac) ** 2).sum())
        if err < best_err:
            best, best_err = mask, err
    return best


def round_robin(g: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.Index:
    """Take n clips cycling over recordings, so every recording contributes evenly."""
    if len(g) <= n:
        return g.index
    buckets = [list(rng.permutation(b.index.to_numpy())) for _, b in g.groupby("group_id")]
    rng.shuffle(buckets)
    out = []
    while len(out) < n:
        for b in buckets:
            if b:
                out.append(b.pop())
                if len(out) >= n:
                    break
    return pd.Index(out)


def summarise(sp: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = {}
    for cls in utils.class_names(cfg):
        g = sp[sp["class"] == cls]
        r = {}
        for s in ("train", "val", "test"):
            gs = g[g["split"] == s]
            r[f"{s}_recs"] = gs["group_id"].nunique()
            r[f"{s}_clips"] = len(gs)
        r["train_used"] = int(g.loc[g["split"] == "train", "use"].sum())
        rows[cls] = r
    t = pd.DataFrame(rows).T
    t.loc["TOTAL"] = t.sum()
    return t[["train_recs", "val_recs", "test_recs", "train_clips", "train_used", "val_clips", "test_clips"]]


def check(sp: pd.DataFrame, cfg: dict) -> None:
    owners = sp.groupby("group_id")["split"].nunique()
    leaks = owners[owners > 1]
    assert leaks.empty, f"{len(leaks)} recordings appear in more than one split: {list(leaks.index[:5])}"
    for s in ("train", "val", "test"):
        missing = set(utils.class_names(cfg)) - set(sp.loc[sp["split"] == s, "class"])
        assert not missing, f"split {s} is missing classes {missing}"
    if cfg["split"]["group_by"] == "recordist":
        r = sp[sp["class"] != "noise"].groupby("recordist")["split"].nunique()
        assert (r == 1).all(), "a recordist appears in more than one split"
    if "audio_md5" in sp:
        h = sp.groupby("audio_md5")["split"].nunique()
        assert (h == 1).all(), f"{int((h > 1).sum())} identical clips appear in more than one split"
    print("checks passed: no recording/recordist in two splits, no identical audio across splits, "
          "every class in every split")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite splits.csv (before training only)")
    ap.add_argument("--check", action="store_true", help="verify existing splits.csv")
    args = ap.parse_args()

    cfg = utils.load_config()
    out = utils.path(cfg, "splits")
    if args.check:
        sp = pd.read_csv(out)
        check(sp, cfg)
        print(summarise(sp, cfg).to_string())
        return
    if out.exists() and not args.force:
        raise SystemExit(f"{out.relative_to(utils.ROOT)} exists and is frozen. Use --force only before training.")

    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    classes = utils.class_names(cfg)
    df = pd.read_csv(utils.path(cfg, "clips_csv")).reset_index(drop=True)

    # exact duplicate clip audio (same recording uploaded twice under two IDs): keep one copy
    df["audio_md5"] = [hashlib.md5(sf.read(str(utils.ROOT / p), dtype="int16")[0].tobytes()).hexdigest()
                       for p in tqdm(df["clip_path"], desc="hashing clips", unit="clip")]
    dup = df["audio_md5"].duplicated(keep="first")
    if dup.any():
        df.loc[dup, ["clip_path", "class", "recording_id", "audio_md5"]].to_csv(
            utils.ROOT / "data" / "duplicate_clips_removed.csv", index=False)
        print(f"removed {int(dup.sum())} exact-duplicate clips (listed in data/duplicate_clips_removed.csv)")
    df = df[~dup].reset_index(drop=True)

    # grouping unit: whole recordings, or whole recordists (noise keeps its own groups)
    if cfg["split"]["group_by"] == "recordist":
        groups = np.where(df["class"] == "noise", df["group_id"], "rec::" + df["recordist"].astype(str))
        groups = pd.Series(groups, index=df.index)
    else:
        groups = df["group_id"]

    test = one_fold(df, groups, cfg["split"]["test_frac"], seed)
    rest = df[~test]
    val_frac_of_rest = cfg["split"]["val_frac"] / (1 - cfg["split"]["test_frac"])
    val_rest = one_fold(rest, groups[~test], val_frac_of_rest, seed + 1)
    split = np.full(len(df), "train", dtype=object)
    split[test] = "test"
    split[np.flatnonzero(~test)[val_rest]] = "val"
    df["split"] = split
    df["label"] = df["class"].map({c: i for i, c in enumerate(classes)})

    # ---- balance the TRAIN split (val/test untouched)
    b = cfg["balance"]
    tr = df[df["split"] == "train"]
    birds = [s["code"] for s in cfg["species"]]
    capped = {c: min(int((tr["class"] == c).sum()), b["max_train_per_class"]) for c in birds}
    mean_bird = float(np.mean(list(capped.values())))
    capped["unknown"] = int(min((tr["class"] == "unknown").sum(), round(b["unknown_ratio"] * mean_bird)))
    capped["noise"] = int(min((tr["class"] == "noise").sum(), round(b["noise_ratio"] * mean_bird)))
    df["use"] = df["split"] != "train"
    for cls, n in capped.items():
        keep = round_robin(tr[tr["class"] == cls], n, rng)
        df.loc[keep, "use"] = True

    cols = ["clip_path", "class", "label", "split", "use", "recording_id", "group_id",
            "recordist", "source", "species", "start_s", "audio_md5"]
    sp = df[cols]
    check(sp, cfg)
    sp.to_csv(out, index=False)

    # ---- class weights from the train clips actually used
    used = sp[(sp["split"] == "train") & sp["use"]]
    w = compute_class_weight("balanced", classes=np.arange(len(classes)), y=used["label"].to_numpy())
    weights = {"classes": classes, "weights": [round(float(x), 4) for x in w],
               "by_class": {c: round(float(x), 4) for c, x in zip(classes, w)}}
    with open(utils.path(cfg, "class_weights"), "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)

    summ = summarise(sp, cfg)
    summ.to_csv(utils.path(cfg, "reports") / "split_summary.csv")
    print(summ.to_string())
    low = [c for c, n in capped.items() if c in birds and n < b["min_train_per_class"]]
    if low:
        print(f"\nbelow {b['min_train_per_class']} train clips (augmentation + class weight will compensate): {low}")
    print("\nclass weights:", weights["by_class"])
    print(f"\nwrote {out.relative_to(utils.ROOT)} (FROZEN from now on) and "
          f"{utils.path(cfg, 'class_weights').relative_to(utils.ROOT)}")


if __name__ == "__main__":
    main()
