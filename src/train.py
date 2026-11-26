"""Phase 4.3-4.5 — training (runs the same locally and on the Kaggle GPU).

Usage (from birdcount/ or the Kaggle dataset root):
    python -m src.train --kind tiny --width 48 --seed 0 --out runs
    python -m src.train --sanity overfit      # 50 clips -> train acc should reach ~100 %
    python -m src.train --sanity shuffle      # shuffled labels -> val macro F1 ~ chance
    python -m src.train --plan all --out runs # sanity + widths x seeds + reference

Recipe (plan 4.3): categorical cross-entropy, label smoothing 0.1, class weights,
Adam 1e-3 with cosine decay, batch 64, 60 epochs, early stopping on VAL MACRO F1
(patience 10, best weights kept). Each epoch draws one random augmented version of
every train clip from the precomputed bank, then applies SpecAugment.
Every run appends a row to <out>/runs.csv and saves weights.npz (framework-neutral),
model.h5, history.csv and val_report.json in <out>/<run_name>/.
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src import utils
from src.features import load_split, spec_augment


def load_data(cfg: dict):
    bank = np.load(utils.feature_file(cfg, "train_aug", bank=True))
    val = load_split("val")  # also checks features are not stale
    cw = np.array(json.loads(utils.path(cfg, "class_weights").read_text())["weights"], np.float32)
    Xb, yb, Xv, yv = bank["X"], bank["y"].astype(int), val["X"], val["y"].astype(int)
    n_cls = len(utils.class_names(cfg))
    if n_cls < len(cw):            # ablation without `unknown` (the last index): drop those clips
        kb, kv = yb < n_cls, yv < n_cls
        Xb, yb, Xv, yv, cw = Xb[kb], yb[kb], Xv[kv], yv[kv], cw[:n_cls]
    return Xb, yb, Xv, yv, cw


def to_input(q: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) / 128.0)[..., None]


def mixup(x: np.ndarray, Y: np.ndarray, sw: np.ndarray, rng: np.random.Generator,
          alpha: float, p: float):
    """Mix a fraction p of samples with a random partner: features, one-hot labels and weights."""
    n = len(x)
    sel = rng.random(n) < p
    partner = rng.permutation(n)
    lam = np.where(sel, rng.beta(alpha, alpha, n), 1.0).astype(np.float32)
    lx = lam[:, None, None, None]
    x = lx * x + (1 - lx) * x[partner]
    Y = lam[:, None] * Y + (1 - lam[:, None]) * Y[partner]
    sw = lam * sw + (1 - lam) * sw[partner]
    return x.astype(np.float32), Y.astype(np.float32), sw.astype(np.float32)


def run(kind: str, width: int, n_blocks: int, seed: int, out: str, sanity: str | None = None,
        epochs: int | None = None, use_mixup: bool = False, patience: int | None = None,
        early_stride: bool = False, overlay: str | None = None) -> dict:
    """overlay: ablation config name (configs/ablation_<overlay>.yaml merged over config.yaml)."""
    prev = os.environ.get("BIRDCOUNT_OVERLAY")
    if overlay:
        os.environ["BIRDCOUNT_OVERLAY"] = overlay
    else:
        os.environ.pop("BIRDCOUNT_OVERLAY", None)
    from src import features
    features._cfg.cache_clear()
    try:
        return _run(kind, width, n_blocks, seed, out, sanity, epochs, use_mixup, patience, early_stride, overlay)
    finally:
        if prev is None:
            os.environ.pop("BIRDCOUNT_OVERLAY", None)
        else:
            os.environ["BIRDCOUNT_OVERLAY"] = prev
        features._cfg.cache_clear()


def _run(kind, width, n_blocks, seed, out, sanity, epochs, use_mixup, patience, early_stride, overlay) -> dict:
    import tensorflow as tf

    from src.models import build

    cfg = utils.load_config()
    t_cfg = cfg["train"]
    classes = utils.class_names(cfg)
    n_cls = len(classes)
    utils.set_seed(seed)
    rng = np.random.default_rng(seed)

    Xb, yb, Xv, yv, cw = load_data(cfg)
    epochs = epochs or t_cfg["epochs"]
    patience = patience or t_cfg["patience"]
    dropout = t_cfg["dropout"]
    use_aug = True
    if sanity == "overfit":       # 50 clean clips, no aug/dropout: must memorise them
        idx = rng.choice(len(yb), 50, replace=False)
        Xb, yb = Xb[idx, :1], yb[idx]
        epochs, patience, dropout, use_aug = max(epochs, 150), 10 ** 6, 0.0, False
    elif sanity == "shuffle":     # labels carry no information: val must fall to chance
        yb = rng.permutation(yb)
        epochs, patience = min(epochs, 15), 10 ** 6

    mx = "_mx" if use_mixup else ""
    es = "_es" if early_stride else ""
    ep = f"_e{epochs}" if epochs != t_cfg["epochs"] and not sanity else ""
    ab = f"_abl-{overlay}" if overlay else ""
    name = (f"sanity_{sanity}" if sanity else
            (f"tiny_w{width}_b{n_blocks}{es}{mx}{ep}{ab}_s{seed}" if kind == "tiny" else f"ref{mx}{ep}{ab}_s{seed}"))
    run_dir = os.path.join(out, name)
    os.makedirs(run_dir, exist_ok=True)

    model = build(kind, n_cls, width, n_blocks, dropout, early_stride, input_shape=(*Xb.shape[2:], 1))
    n_params = int(model.count_params())
    bs = t_cfg["batch_size"]
    steps = int(np.ceil(len(yb) / bs)) * epochs
    lr = tf.keras.optimizers.schedules.CosineDecay(t_cfg["learning_rate"], steps)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=t_cfg["label_smoothing"]),
                  metrics=["accuracy"])
    Y = np.eye(n_cls, dtype=np.float32)[yb]
    sw = cw[yb]
    xv = to_input(Xv)

    best = {"f1": -1.0, "epoch": -1, "weights": None}
    hist, wait, t0 = [], 0, time.time()
    for ep in range(epochs):
        ver = rng.integers(0, Xb.shape[1], len(yb)) if use_aug else np.zeros(len(yb), int)
        Xe = Xb[np.arange(len(yb)), ver]
        if use_aug:
            Xe = np.stack([spec_augment(q, rng) for q in Xe])
        xe, Ye, swe = to_input(Xe), Y, sw
        if use_mixup:
            xe, Ye, swe = mixup(xe, Y, sw, rng, t_cfg["mixup_alpha"], t_cfg["mixup_p"])
        h = model.fit(xe, Ye, sample_weight=swe, batch_size=bs, epochs=1, shuffle=True, verbose=0)
        if sanity == "overfit":
            pv, yref = model.predict(to_input(Xb[:, 0]), verbose=0).argmax(1), yb
        else:
            pv, yref = model.predict(xv, batch_size=1024, verbose=0).argmax(1), yv
        f1 = f1_score(yref, pv, average="macro")
        acc = accuracy_score(yref, pv)
        hist.append({"epoch": ep + 1, "loss": h.history["loss"][0], "train_acc": h.history["accuracy"][0],
                     "val_acc": acc, "val_macro_f1": f1})
        print(f"[{name}] ep {ep + 1:3d} loss {h.history['loss'][0]:.3f} train_acc {h.history['accuracy'][0]:.3f} "
              f"{'fit' if sanity == 'overfit' else 'val'}_acc {acc:.3f} macroF1 {f1:.3f}", flush=True)
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": ep + 1, "weights": model.get_weights()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    train_min = (time.time() - t0) / 60

    model.set_weights(best["weights"])
    pd.DataFrame(hist).to_csv(os.path.join(run_dir, "history.csv"), index=False)
    np.savez(os.path.join(run_dir, "weights.npz"), *best["weights"])
    model.save(os.path.join(run_dir, "model.h5"))

    pv = model.predict(xv, batch_size=1024, verbose=0).argmax(1)
    rep = classification_report(yv, pv, labels=list(range(n_cls)), target_names=classes,
                                output_dict=True, zero_division=0)
    report = {"run": name, "kind": kind, "width": width, "n_blocks": n_blocks, "seed": seed,
              "sanity": sanity, "mixup": use_mixup, "patience": patience,
              "early_stride": early_stride, "epochs": epochs, "overlay": overlay,
              "params": n_params, "best_epoch": best["epoch"],
              "val_acc": accuracy_score(yv, pv), "val_macro_f1": f1_score(yv, pv, average="macro"),
              "per_class": {c: rep[c] for c in classes},
              "confusion": confusion_matrix(yv, pv, labels=list(range(n_cls))).tolist(),
              "classes": classes, "train_minutes": round(train_min, 2), "epochs_run": len(hist),
              "train_cfg": t_cfg}
    if sanity == "overfit":
        report["overfit_train_acc"] = hist[-1]["val_acc"] if hist else None
        report["overfit_best_acc"] = max(h["val_acc"] for h in hist)
    with open(os.path.join(run_dir, "val_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    row = {k: report[k] for k in ("run", "kind", "width", "n_blocks", "seed", "sanity", "mixup", "patience",
                                  "early_stride", "epochs", "overlay", "params", "best_epoch", "epochs_run", "val_acc", "val_macro_f1",
                                  "train_minutes")}
    if sanity == "overfit":
        row["val_acc"] = report["overfit_best_acc"]  # here "val" = the 50 memorised clips
    runs_csv = os.path.join(out, "runs.csv")
    pd.DataFrame([row]).to_csv(runs_csv, mode="a", header=not os.path.exists(runs_csv), index=False)
    print(f"[{name}] DONE params={n_params} best_ep={best['epoch']} val_macroF1={report['val_macro_f1']:.4f} "
          f"({train_min:.1f} min)", flush=True)
    tf.keras.backend.clear_session()
    return report


def plan_jobs(cfg: dict, which: str) -> list[dict]:
    t = cfg["train"]
    jobs = []
    if which in ("all", "sanity"):
        jobs += [dict(kind="tiny", width=48, n_blocks=4, seed=0, sanity="overfit"),
                 dict(kind="tiny", width=48, n_blocks=4, seed=0, sanity="shuffle")]
    if which in ("all", "tiny"):
        jobs += [dict(kind="tiny", width=w, n_blocks=4, seed=s) for w in t["widths"] for s in t["seeds"]]
    if which in ("all", "ref"):
        jobs += [dict(kind="ref", width=0, n_blocks=0, seed=s) for s in t["seeds"]]
    if which == "sweep":
        sw = cfg["sweep"]
        jobs += [dict(kind="tiny", width=w, n_blocks=b, seed=s, use_mixup=m, patience=sw["patience"])
                 for w in sw["widths"] for b in sw["blocks"] for m in sw["mixup"] for s in sw["seeds"]]
    if which == "round3":
        r3 = cfg["round3"]
        jobs += [dict(kind="tiny", width=c["width"], n_blocks=c["blocks"], early_stride=c["early_stride"],
                      use_mixup=True, seed=s, epochs=r3["epochs"], patience=r3["patience"])
                 for c in r3["configs"] for s in r3["seeds"]]
    if which == "ablation":        # plan 7.4, on the deployed config (w80 b4 early stride + mixup, 90 ep)
        ab, r3 = cfg["ablation"], cfg["round3"]
        jobs += [dict(kind="tiny", width=ab["width"], n_blocks=ab["blocks"], early_stride=ab["early_stride"],
                      use_mixup=True, seed=s, epochs=r3["epochs"], patience=r3["patience"], overlay=o)
                 for o in ab["overlays"] for s in r3["seeds"]]
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="tiny", choices=["tiny", "ref"])
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--sanity", choices=["overfit", "shuffle"])
    ap.add_argument("--plan", choices=["all", "sanity", "tiny", "ref", "sweep", "round3", "ablation"])
    ap.add_argument("--overlay", help="ablation config name (configs/ablation_<name>.yaml)")
    ap.add_argument("--mixup", action="store_true")
    ap.add_argument("--early-stride", action="store_true")
    ap.add_argument("--patience", type=int)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.plan:
        for j in plan_jobs(utils.load_config(), a.plan):
            run(out=a.out, epochs=a.epochs, **j)
    else:
        run(a.kind, a.width, a.blocks, a.seed, a.out, a.sanity, a.epochs, a.mixup, a.patience, a.early_stride,
            a.overlay)


if __name__ == "__main__":
    main()
