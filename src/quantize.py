"""Phase 5.1 / 5.4 - full-integer post-training quantization + budget checks.

Usage (from birdcount/):
    python -m src.quantize                       # deploy.run from config.yaml
    python -m src.quantize --run runs/<...>/<run_name>   # any other run

Steps
  1. Rebuild the Keras model from weights.npz (framework-neutral, trained on Kaggle).
  2. Representative set: N clean train clips drawn evenly from every class (incl. noise).
     The device feeds the int8 log-mel q straight into the model, and training used
     x = q / 128, so the ideal input quantization is scale = 1/128, zero_point = 0
     (int8 input == q, no requantization on the MCU). The calibrator takes the input
     range from the representative min/max, so one representative sample carries the
     full feature range [-128, 127] (two pixels of a real clip) to pin that mapping.
  3. Convert to full int8 (weights, activations, input, output) + a float32 reference.
  4. Checks: every op TFLM-supported and int8 (int32 bias only), model <= 100 KB,
     MACs <= 5 M, tensor arena estimate (TFLM greedy planner) <= 64 KB,
     float vs int8 macro F1 on val + test (drop <= 2 points) and agreement.
Writes models/birdcount_int8.tflite, models/birdcount_float32.tflite,
models/birdcount_weights.npz, reports/phase5_quant.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from src import utils
from src.features import load_split, to_model_input
from src.models import build

TFLM_OPS = {"CONV_2D", "DEPTHWISE_CONV_2D", "MEAN", "AVERAGE_POOL_2D", "FULLY_CONNECTED",
            "SOFTMAX", "RESHAPE", "RELU", "QUANTIZE", "DEQUANTIZE"}
BUDGET = {"model_kb": 100, "arena_kb": 64, "macs_m": 5.0, "max_drop_pts": 2.0}


def interpreter(model_bytes: bytes) -> tf.lite.Interpreter:
    # no XNNPACK delegate: it fuses ops into one DELEGATE node (hides the real graph and
    # tensor lifetimes) and uses different kernels than TFLite Micro
    return tf.lite.Interpreter(
        model_content=model_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)


# ------------------------------------------------------------------ model + data
def load_keras(run_dir: str, n_cls: int):
    rep = json.load(open(os.path.join(run_dir, "val_report.json")))
    n_ch = utils.load_config()["features"]["frontend"]["num_channels"]   # 32 under the mel32 overlay
    m = build(rep["kind"], n_cls, int(rep["width"]), int(rep["n_blocks"]),
              early_stride=bool(rep.get("early_stride", False)), input_shape=(49, n_ch, 1))
    w = np.load(os.path.join(run_dir, "weights.npz"))
    m.set_weights([w[f"arr_{i}"] for i in range(len(w.files))])
    return m, rep


def representative(cfg: dict, n: int, seed: int, pin_range: bool) -> np.ndarray:
    bank = np.load(utils.path(cfg, "features") / "train_aug.npz")
    X, y = bank["X"][:, 0], bank["y"].astype(int)   # version 0 = clean clips
    rng = np.random.default_rng(seed)
    per = int(np.ceil(n / len(np.unique(y))))
    idx = np.concatenate([rng.choice(np.where(y == c)[0], per, replace=False) for c in np.unique(y)])
    q = X[rng.permutation(idx)[:n]].copy()
    if pin_range:
        q[0, 0, 0], q[0, 0, 1] = 127, -128
    return to_model_input(q)


def convert(model, rep: np.ndarray | None) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if rep is not None:
        def rep_data():
            for x in rep:
                yield [x[None]]
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_data
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


# ------------------------------------------------------------------ inference
def tflite_predict(model_bytes: bytes, q: np.ndarray, batch: int = 512) -> np.ndarray:
    """q: int8 features [N,49,40]. Returns dequantized probabilities [N, C]."""
    it = interpreter(model_bytes)
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    x = to_model_input(q)
    if inp["dtype"] == np.int8:
        s, z = inp["quantization"]
        x = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8)
    probs = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        it.resize_tensor_input(inp["index"], xb.shape)
        it.allocate_tensors()
        it.set_tensor(inp["index"], xb)
        it.invoke()
        y = it.get_tensor(out["index"])
        if out["dtype"] == np.int8:
            s, z = out["quantization"]
            y = (y.astype(np.float32) - z) * s
        probs.append(y)
    return np.concatenate(probs)


# ------------------------------------------------------------------ graph checks
def graph_report(model_bytes: bytes) -> dict:
    it = interpreter(model_bytes)
    it.allocate_tensors()
    ops = it._get_ops_details()
    tens = {t["index"]: t for t in it.get_tensor_details()}
    produced = {o for op in ops for o in op["outputs"]}
    graph_in = {d["index"] for d in it.get_input_details()}
    op_names = [op["op_name"] for op in ops]

    bad_ops = sorted(set(op_names) - TFLM_OPS)
    float_tensors = []
    for op in ops:
        for t in list(op["inputs"]) + list(op["outputs"]):
            if t < 0:
                continue
            dt = np.dtype(tens[t]["dtype"]).name
            if dt not in ("int8", "int32"):
                float_tensors.append(f"{op['op_name']}:{tens[t]['name']}:{dt}")

    # activation buffers + lifetimes, then TFLM GreedyMemoryPlanner (largest first, lowest fit)
    life = {}
    for i, op in enumerate(ops):
        for t in op["inputs"]:
            if t in produced or t in graph_in:
                life.setdefault(t, [i, i])[1] = i
        for t in op["outputs"]:
            life.setdefault(t, [i, i])[1] = max(life.get(t, [i, i])[1], i)
            life[t][0] = min(life[t][0], i)
    def nbytes(t):
        return int(np.prod(tens[t]["shape"])) * np.dtype(tens[t]["dtype"]).itemsize
    bufs = sorted(((t, (nbytes(t) + 15) // 16 * 16, *life[t]) for t in life), key=lambda b: -b[1])
    placed = []  # (offset, size, first, last)
    for t, size, a, b in bufs:
        clash = sorted((o, s) for o, s, pa, pb in placed if not (pb < a or b < pa))
        off = 0
        for o, s in clash:
            if off + size <= o:
                break
            off = max(off, o + s)
        placed.append((off, size, a, b))
    plan_bytes = max(o + s for o, s, _, _ in placed)
    peak_live = max(sum(s for _, s, a, b in placed if a <= i <= b) for i in range(len(ops)))
    largest = max(nbytes(t) for t in life)
    return {"ops": op_names, "op_counts": {k: op_names.count(k) for k in sorted(set(op_names))},
            "unsupported_ops": bad_ops, "non_int8_tensors": float_tensors,
            "n_tensors": len(tens), "activation_plan_bytes": plan_bytes, "peak_live_bytes": peak_live,
            "largest_activation_bytes": largest,
            "input": {k: it.get_input_details()[0][k] for k in ("shape", "dtype", "quantization")},
            "output": {k: it.get_output_details()[0][k] for k in ("shape", "dtype", "quantization")}}


def count_macs(model) -> int:
    macs = 0
    for l in model.layers:
        cls = type(l).__name__
        if cls == "DepthwiseConv2D":
            _, h, w, c = l.output.shape
            macs += h * w * c * l.kernel_size[0] * l.kernel_size[1]
        elif cls == "Conv2D":
            _, h, w, co = l.output.shape
            macs += h * w * co * l.kernel_size[0] * l.kernel_size[1] * l.input.shape[-1]
        elif cls == "Dense":
            macs += l.input.shape[-1] * l.units
    return int(macs)


# ------------------------------------------------------------------ main
def evaluate(name: str, probs: dict, y: np.ndarray) -> dict:
    return {k: {"acc": float(accuracy_score(y, p.argmax(1))),
                "macro_f1": float(f1_score(y, p.argmax(1), average="macro"))} for k, p in probs.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="training run dir (default: deploy.run in config.yaml)")
    ap.add_argument("--n-rep", type=int, default=400)
    ap.add_argument("--no-pin", action="store_true", help="let the calibrator choose the input range")
    a = ap.parse_args()

    cfg = utils.load_config()
    a.run = a.run or cfg["deploy"]["run"]
    classes = utils.class_names(cfg)
    mdir = utils.path(cfg, "models")
    mdir.mkdir(exist_ok=True)
    model, train_rep = load_keras(a.run, len(classes))
    print(f"model {train_rep['run']}  params {model.count_params()}  "
          f"(Kaggle val macro F1 {train_rep['val_macro_f1']:.4f})")

    rep = representative(cfg, a.n_rep, cfg["seed"], pin_range=not a.no_pin)
    int8_bytes, f32_bytes = convert(model, rep), convert(model, None)
    (mdir / "birdcount_int8.tflite").write_bytes(int8_bytes)
    (mdir / "birdcount_float32.tflite").write_bytes(f32_bytes)
    shutil.copy(os.path.join(a.run, "weights.npz"), mdir / "birdcount_weights.npz")

    g = graph_report(int8_bytes)
    s_in, z_in = g["input"]["quantization"]
    print(f"\nint8 graph: {g['op_counts']}")
    print(f"  input  {g['input']['dtype'].__name__} scale {s_in:.6f} (1/{1 / s_in:.2f}) zp {z_in}")
    print(f"  output {g['output']['dtype'].__name__} scale {g['output']['quantization'][0]:.6f} "
          f"zp {g['output']['quantization'][1]}")

    results = {}
    for split in ("val", "test"):
        d = load_split(split)
        q, y = d["X"], d["y"].astype(int)
        probs = {"keras_float": model.predict(to_model_input(q), batch_size=1024, verbose=0),
                 "tflite_float32": tflite_predict(f32_bytes, q),
                 "tflite_int8": tflite_predict(int8_bytes, q)}
        r = evaluate(split, probs, y)
        r["agreement_float_int8"] = float((probs["keras_float"].argmax(1) ==
                                           probs["tflite_int8"].argmax(1)).mean())
        r["drop_pts"] = 100 * (r["keras_float"]["macro_f1"] - r["tflite_int8"]["macro_f1"])
        results[split] = r
        print(f"\n{split}: keras {r['keras_float']['macro_f1']:.4f}  tflite-f32 {r['tflite_float32']['macro_f1']:.4f}"
              f"  int8 {r['tflite_int8']['macro_f1']:.4f}  drop {r['drop_pts']:+.2f} pts  "
              f"agreement {100 * r['agreement_float_int8']:.2f}%")

    macs = count_macs(model)
    size_kb = len(int8_bytes) / 1024
    arena_kb = g["activation_plan_bytes"] / 1024
    checks = {
        "int8_drop_val": results["val"]["drop_pts"] <= BUDGET["max_drop_pts"],
        "int8_drop_test": results["test"]["drop_pts"] <= BUDGET["max_drop_pts"],
        "ops_tflm_supported": not g["unsupported_ops"],
        "all_int8": not g["non_int8_tensors"],
        "model_size": size_kb <= BUDGET["model_kb"],
        "macs": macs / 1e6 <= BUDGET["macs_m"],
        "arena_estimate": arena_kb <= BUDGET["arena_kb"],
        "input_identity": abs(s_in - 1 / 128) < 1e-7 and z_in == 0,
    }
    print(f"\nsize {size_kb:.1f} KB (float32 {len(f32_bytes) / 1024:.1f} KB)  MACs {macs / 1e6:.2f} M  "
          f"arena (activations, greedy plan) {arena_kb:.1f} KB  largest tensor "
          f"{g['largest_activation_bytes'] / 1024:.1f} KB")
    if g["non_int8_tensors"]:
        print("non-int8 tensors:", g["non_int8_tensors"][:10])
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")

    out = {"run": train_rep["run"], "params": int(model.count_params()), "n_rep": a.n_rep,
           "pinned_input_range": not a.no_pin, "model_bytes": len(int8_bytes),
           "float32_bytes": len(f32_bytes), "macs": macs, "graph": {k: v for k, v in g.items() if k != "ops"},
           "results": results, "checks": checks, "budget": BUDGET,
           "arena_note": "activation buffers only (TFLM GreedyMemoryPlanner replica); TFLM adds "
                         "a few KB of tensor/node structs + kernel scratch. Measure on device / Renode."}
    out["graph"]["input"]["dtype"] = g["input"]["dtype"].__name__
    out["graph"]["output"]["dtype"] = g["output"]["dtype"].__name__
    (utils.path(cfg, "reports") / "phase5_quant.json").write_text(json.dumps(
        out, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


if __name__ == "__main__":
    main()
