"""Phase 4.1 - baseline "floor" model: MFCC averages + logistic regression.

Answers "is deep learning even needed?". Uses the SAME int8 log-mel features as the
DS-CNN (so the comparison is about the model, not the front end):
    MFCC = DCT-II (ortho) over the 40 mel bands -> first 13 coefficients per frame,
    clip vector = mean + std over the 49 frames (+ mean |delta|)  -> 39 dims.
Trained on the clean balanced train clips (the same clips the CNN sees, version 0 of the
augmentation bank), class-weighted, evaluated on val and test.

Usage (from birdcount/):  python -m src.baseline
Writes reports/baseline_report.json
"""
from __future__ import annotations

import json

import numpy as np
from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import utils
from src.features import load_split

N_MFCC = 13


def mfcc_stats(q: np.ndarray) -> np.ndarray:
    """q: int8 [N, 49, 40] log-mel -> [N, 39] MFCC summary."""
    m = dct(q.astype(np.float32), type=2, axis=2, norm="ortho")[:, :, :N_MFCC]
    d = np.abs(np.diff(m, axis=1)).mean(1)
    return np.concatenate([m.mean(1), m.std(1), d], axis=1)


def main() -> None:
    cfg = utils.load_config()
    classes = utils.class_names(cfg)
    bank = np.load(utils.path(cfg, "features") / "train_aug.npz")
    Xtr, ytr = mfcc_stats(bank["X"][:, 0]), bank["y"].astype(int)   # version 0 = clean
    cw = np.array(json.loads(utils.path(cfg, "class_weights").read_text())["weights"])

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    clf.fit(Xtr, ytr, logisticregression__sample_weight=cw[ytr])

    out = {"model": "MFCC(13) mean/std/|delta| + logistic regression", "n_features": Xtr.shape[1]}
    for split in ("val", "test"):
        d = load_split(split)
        y, p = d["y"].astype(int), clf.predict(mfcc_stats(d["X"]))
        rep = classification_report(y, p, labels=list(range(len(classes))), target_names=classes,
                                    output_dict=True, zero_division=0)
        out[split] = {"acc": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
                      "per_class_f1": {c: rep[c]["f1-score"] for c in classes}}
        print(f"{split}: acc {out[split]['acc']:.4f}  macro F1 {out[split]['macro_f1']:.4f}")
    print("per-class val F1:", {c: round(v, 3) for c, v in out["val"]["per_class_f1"].items()})
    (utils.path(cfg, "reports") / "baseline_report.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
