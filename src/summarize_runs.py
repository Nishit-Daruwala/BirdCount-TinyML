"""Phase 4 — summarise training runs (mean +- std over seeds), per-class F1, portability check.

Usage (from birdcount/):  python -m src.summarize_runs [--runs runs/kaggle/runs]
Writes reports/phase4_summary.csv and reports/figures/tradeoff_params_f1.png
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import utils
from src.features import load_split, to_model_input


def load_model(run_dir: str, row: pd.Series, n_cls: int):
    from src.models import build

    m = build(row["kind"], n_cls, int(row["width"]) or 48, int(row["n_blocks"]) or 4,
              early_stride=str(row.get("early_stride", False)).lower() == "true")
    w = np.load(os.path.join(run_dir, "weights.npz"))
    m.set_weights([w[f"arr_{i}"] for i in range(len(w.files))])
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/kaggle/runs")
    a = ap.parse_args()
    cfg = utils.load_config()
    classes = utils.class_names(cfg)
    df = pd.read_csv(os.path.join(a.runs, "runs.csv"))
    real = df[df["sanity"].isna()].copy()
    mx = (real["mixup"].astype(str).str.lower() == "true") if "mixup" in real else pd.Series(False, index=real.index)
    real["config"] = np.where(real["kind"] == "tiny",
                              "tiny_w" + real["width"].astype(str) + "_b" + real["n_blocks"].astype(str), "reference")
    es = (real["early_stride"].astype(str).str.lower() == "true") if "early_stride" in real else False
    real["config"] = real["config"] + np.where(es, "_es", "") + np.where(mx, "_mx", "")
    if "epochs" in real:
        real["config"] = real["config"] + real["epochs"].map(lambda e: f"_e{int(e)}" if pd.notna(e) and int(e) != 60 else "")

    print("Sanity checks:")
    for _, r in df[df["sanity"].notna()].iterrows():
        verdict = ("PASS" if r["val_acc"] >= 0.98 else "FAIL") if r["sanity"] == "overfit" else \
                  ("PASS" if r["val_macro_f1"] < 0.2 else "FAIL")
        print(f"  {r['sanity']:8s} acc {r['val_acc']:.3f} macroF1 {r['val_macro_f1']:.3f}  {verdict}")

    g = real.groupby("config").agg(params=("params", "first"), seeds=("seed", "count"),
                                   f1_mean=("val_macro_f1", "mean"), f1_std=("val_macro_f1", "std"),
                                   acc_mean=("val_acc", "mean"), best_epoch=("best_epoch", "mean"))
    g = g.sort_values("params")
    print("\nValidation (mean +- std over seeds):")
    print(g.round(4).to_string())
    g.to_csv(utils.path(cfg, "reports") / "phase4_summary.csv")

    # per-class F1 averaged over seeds
    pc = {}
    for cfg_name, grp in real.groupby("config"):
        vals = []
        for run in grp["run"]:
            rep = json.load(open(os.path.join(a.runs, run, "val_report.json")))
            vals.append([rep["per_class"][c]["f1-score"] for c in classes])
        pc[cfg_name] = np.mean(vals, axis=0)
    pcd = pd.DataFrame(pc, index=classes)[g.index]
    print("\nPer-class validation F1 (mean over seeds):")
    print(pcd.round(3).to_string())

    # portability: Kaggle weights -> local TF, recompute val F1
    val = load_split("val")
    xv, yv = to_model_input(val["X"]), val["y"]
    print("\nPortability (weights trained on Kaggle, evaluated with local TF):")
    for cfg_name in g.index:
        r = real[real["config"] == cfg_name].iloc[0]
        m = load_model(os.path.join(a.runs, r["run"]), r, len(classes))
        f1 = f1_score(yv, m.predict(xv, batch_size=1024, verbose=0).argmax(1), average="macro")
        print(f"  {r['run']:18s} kaggle {r['val_macro_f1']:.4f}  local {f1:.4f}  "
              f"{'OK' if abs(f1 - r['val_macro_f1']) < 2e-3 else 'MISMATCH'}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for cfg_name, r in g.iterrows():
        ax.errorbar(r["params"], r["f1_mean"], yerr=r["f1_std"], fmt="o", capsize=4)
        ax.annotate(cfg_name, (r["params"], r["f1_mean"]), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("parameters (log)"); ax.set_ylabel("val macro F1 (mean ± sd, 3 seeds)")
    ax.axhline(0.80, ls="--", c="grey", lw=1); ax.set_title("Size vs accuracy")
    fig.tight_layout(); fig.savefig(utils.path(cfg, "reports") / "figures" / "tradeoff_params_f1.png", dpi=110)


if __name__ == "__main__":
    main()
