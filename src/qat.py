"""Phase 7.4 ablation - post-training quantization (PTQ) vs quantization-aware training (QAT).

Usage (from birdcount/):  python -m src.qat [--epochs 12]

Takes the deployed float model (deploy.run), wraps it with
tfmot.quantization.keras.quantize_model, fine-tunes 10-15 epochs at lr 1e-4 with the same
recipe as training (bank version + SpecAugment + mixup, class weights, label smoothing,
best epoch by val macro F1), converts to full int8 and compares with the PTQ model.
The deployed model stays the PTQ one (its int8 drop is already < 0.5 points); this run
only answers "would QAT have helped?".
Writes models/birdcount_int8_qat.tflite, reports/phase7/qat_vs_ptq.json
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score

from src import utils
from src.features import load_split, spec_augment, to_model_input
from src.quantize import load_keras, representative, tflite_predict
from src.train import load_data, mixup, to_input


def main() -> None:
    import tensorflow_model_optimization as tfmot

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    cfg = utils.load_config()
    t = cfg["train"]
    classes = utils.class_names(cfg)
    utils.set_seed(0)
    rng = np.random.default_rng(0)

    base, rep = load_keras(cfg["deploy"]["run"], len(classes))
    qmodel = tfmot.quantization.keras.quantize_model(base)
    qmodel.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                   loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=t["label_smoothing"]),
                   metrics=["accuracy"])
    Xb, yb, Xv, yv, cw = load_data(cfg)
    Y, sw, xv = np.eye(len(classes), dtype=np.float32)[yb], cw[yb], to_input(Xv)

    f1_0 = f1_score(yv, qmodel.predict(xv, batch_size=1024, verbose=0).argmax(1), average="macro")
    print(f"QAT wrapper before fine-tuning (fake-quant) val macro F1 {f1_0:.4f}")
    best = (f1_0, 0, qmodel.get_weights())
    for ep in range(a.epochs):
        ver = rng.integers(0, Xb.shape[1], len(yb))
        Xe = np.stack([spec_augment(q, rng) for q in Xb[np.arange(len(yb)), ver]])
        xe, Ye, swe = mixup(to_input(Xe), Y, sw, rng, t["mixup_alpha"], t["mixup_p"])
        qmodel.fit(xe, Ye, sample_weight=swe, batch_size=t["batch_size"], epochs=1, shuffle=True, verbose=0)
        f1 = f1_score(yv, qmodel.predict(xv, batch_size=1024, verbose=0).argmax(1), average="macro")
        print(f"  QAT ep {ep + 1:2d} val macro F1 {f1:.4f}", flush=True)
        if f1 > best[0]:
            best = (f1, ep + 1, qmodel.get_weights())
    qmodel.set_weights(best[2])

    conv = tf.lite.TFLiteConverter.from_keras_model(qmodel)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    rset = representative(cfg, 400, cfg["seed"], pin_range=True)
    conv.representative_dataset = lambda: ([x[None]] for x in rset)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    qat_bytes = conv.convert()
    (utils.path(cfg, "models") / "birdcount_int8_qat.tflite").write_bytes(qat_bytes)
    ptq_bytes = (utils.ROOT / cfg["deploy"]["int8_tflite"]).read_bytes()

    out = {"base_run": cfg["deploy"]["run"], "qat_epochs": a.epochs, "qat_best_epoch": best[1],
           "qat_bytes": len(qat_bytes), "ptq_bytes": len(ptq_bytes)}
    for split in ("val", "test"):
        d = load_split(split)
        q, y = d["X"], d["y"].astype(int)
        f = lambda p: float(f1_score(y, p.argmax(1), average="macro"))
        out[split] = {"float": f(base.predict(to_model_input(q), batch_size=1024, verbose=0)),
                      "ptq_int8": f(tflite_predict(ptq_bytes, q)),
                      "qat_int8": f(tflite_predict(qat_bytes, q))}
        r = out[split]
        print(f"{split}: float {r['float']:.4f}  PTQ int8 {r['ptq_int8']:.4f}  QAT int8 {r['qat_int8']:.4f}")
    d = utils.path(cfg, "reports") / "phase7"
    d.mkdir(exist_ok=True)
    (d / "qat_vs_ptq.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
