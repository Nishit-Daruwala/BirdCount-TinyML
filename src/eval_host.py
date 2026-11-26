"""Phase 6 L1 - host inference of the deployed int8 model on every test clip.

Usage (from birdcount/):  python -m src.eval_host [--split test]

Quantizes inputs exactly like the firmware (q_in = round(x / scale) + zero_point,
clipped to [-128, 127]; with scale 1/128, zp 0 this is the int8 feature itself),
runs birdcount_int8.tflite and birdcount_float32.tflite, and reports accuracy,
macro F1, per-class precision/recall/F1, confusion matrices and float-vs-int8
agreement. Also times 1,000 single-clip int8 inferences on this laptop (a reference
only, not the device latency).
Writes reports/l1_host_eval.json, reports/figures/l1_confusion_<split>.png
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src import utils
from src.features import load_split
from src.quantize import interpreter, tflite_predict


def plot_confusion(cm: np.ndarray, classes: list[str], title: str, path) -> None:
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, f"{cmn[i, j]:.2f}\n{cm[i, j]}", ha="center", va="center", fontsize=6.5,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def time_int8(model_bytes: bytes, q: np.ndarray, n: int = 1000) -> dict:
    it = interpreter(model_bytes)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    s, z = inp["quantization"]
    x = np.clip(np.round(q.astype(np.float32) / 128.0 / s) + z, -128, 127).astype(np.int8)[..., None]
    for i in range(20):                                    # warm-up
        it.set_tensor(inp["index"], x[i % len(x)][None]); it.invoke()
    t = []
    for i in range(n):
        t0 = time.perf_counter()
        it.set_tensor(inp["index"], x[i % len(x)][None]); it.invoke()
        t.append(time.perf_counter() - t0)
    t = np.array(t) * 1e3
    return {"n": n, "mean_ms": float(t.mean()), "p50_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()
    cfg = utils.load_config()
    classes = utils.class_names(cfg)
    labels = list(range(len(classes)))
    int8_b = (utils.ROOT / cfg["deploy"]["int8_tflite"]).read_bytes()
    f32_b = (utils.ROOT / cfg["deploy"]["float_tflite"]).read_bytes()

    d = load_split(a.split)
    q, y = d["X"], d["y"].astype(int)
    p8, pf = tflite_predict(int8_b, q).argmax(1), tflite_predict(f32_b, q).argmax(1)

    out = {"model": cfg["deploy"]["run"], "split": a.split, "n_clips": int(len(y))}
    for name, p in (("float32", pf), ("int8", p8)):
        rep = classification_report(y, p, labels=labels, target_names=classes, output_dict=True, zero_division=0)
        cm = confusion_matrix(y, p, labels=labels)
        out[name] = {"acc": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro")),
                     "per_class": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                                   for c in classes},
                     "confusion": cm.tolist()}
        plot_confusion(cm, classes, f"L1 host, {name}, {a.split} (macro F1 {out[name]['macro_f1']:.3f})",
                       utils.path(cfg, "reports") / "figures" / f"l1_confusion_{a.split}_{name}.png")
    out["agreement_float_int8"] = float((p8 == pf).mean())
    out["laptop_timing_int8"] = time_int8(int8_b, q)

    print(f"L1 host eval on {a.split} ({len(y)} clips), model {out['model']}")
    for name in ("float32", "int8"):
        print(f"  {name:7s} acc {out[name]['acc']:.4f}  macro F1 {out[name]['macro_f1']:.4f}")
    print(f"  float-vs-int8 agreement {100 * out['agreement_float_int8']:.2f}%")
    print("\n  int8 per class      precision  recall   F1    n")
    for c in classes:
        r = out["int8"]["per_class"][c]
        print(f"  {c:18s} {r['precision']:.3f}     {r['recall']:.3f}  {r['f1-score']:.3f}  {int(r['support'])}")
    t = out["laptop_timing_int8"]
    print(f"\n  laptop int8 latency (1,000 runs): mean {t['mean_ms']:.3f} ms, p95 {t['p95_ms']:.3f} ms")
    (utils.path(cfg, "reports") / f"l1_host_eval_{a.split}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
