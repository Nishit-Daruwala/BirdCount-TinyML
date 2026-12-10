"""L2 counting with the latency MEASURED on the ESP32 instead of the estimate.

A window can only start when the device has finished the previous one, so a slow board
skips windows (and the calls in them). This replays the test soundscapes through the
same device loop as src/stream_sim.py with est_latency_ms = the ESP32's measured time
per window, keeping the thresholds tuned on val.

    python -m src.esp32_realtime                    # latency from reports/esp32/parity_audio.json
    python -m src.esp32_realtime --latency-ms 3036
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd
import soundfile as sf

from src import utils
from src.stream_sim import Int8Model, pooled, prf, run_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency-ms", type=float, default=None)
    a = ap.parse_args()
    cfg = utils.load_config()
    out = utils.path(cfg, "reports") / "esp32"
    lat = a.latency_ms
    if lat is None:
        lat = json.loads((out / "parity_audio.json").read_text())["total_latency_mean_ms"]
    classes = utils.class_names(cfg)
    skip = {classes.index("noise"), classes.index("unknown")}
    targets = [i for i in range(len(classes)) if i not in skip]
    tj = json.loads((utils.path(cfg, "reports") / "l2_thresholds.json").read_text())
    thr = np.array(tj["thresholds"])
    model = Int8Model((utils.ROOT / cfg["deploy"]["int8_tflite"]).read_bytes())
    d = utils.path(cfg, "soundscapes") / "test"
    sr = cfg["audio"]["sample_rate"]

    res = {"latency_ms": lat, "hop_ms": cfg["audio"]["hop_sec"] * 1000, "thresholds": "reports/l2_thresholds.json"}
    for name, latency in (("estimate_150ms", cfg["stream"]["est_latency_ms"]), ("esp32_measured", lat)):
        c = copy.deepcopy(cfg)
        c["stream"]["est_latency_ms"] = latency
        c["stream"]["smooth_windows"] = tj["smooth_windows"]
        scapes = []
        for sc in cfg["soundscape"]["scenarios"]:
            audio, _ = sf.read(d / f"{sc}.wav", dtype="int16")
            times, probs, skipped = run_device(audio, model, c)
            scapes.append({"name": sc, "times": times, "probs": probs, "skipped": skipped,
                           "hours": len(audio) / sr / 3600, "truth": pd.read_csv(d / f"{sc}_truth.csv")})
        per_scape = {}
        for s in scapes + [None]:
            group = scapes if s is None else [s]
            tot = pooled(group, thr, c, classes, targets, skip)
            hours = sum(g["hours"] for g in group)
            f1s = [prf(v["tp"], v["fp"], v["fn"])[2] for v in tot.values()]
            has_birds = any(v["n_true"] for v in tot.values())
            per_scape["ALL (pooled)" if s is None else s["name"]] = {
                "macro_event_f1": round(float(np.mean(f1s)), 3) if has_birds else None,
                "recall": round(sum(v["tp"] for v in tot.values()) / max(sum(v["n_true"] for v in tot.values()), 1), 3),
                "false_alarms_per_hour": round(sum(v["fp"] for v in tot.values()) / hours, 1),
                "windows": int(sum(len(g["times"]) for g in group)),
                "skipped_windows": int(sum(g["skipped"] for g in group))}
        res[name] = {"latency_ms": latency, "scenarios": per_scape}
        print(name, json.dumps(per_scape["ALL (pooled)"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "realtime_l2.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / "realtime_l2.json")


if __name__ == "__main__":
    main()
