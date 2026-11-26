"""Phase 6 L2 steps 2-5 - streaming device simulator + BirdCount counting rules.

Usage (from birdcount/):
    python -m src.stream_sim                  # tune thresholds on VAL soundscapes, score TEST
    python -m src.stream_sim --cheap-mic      # + 7 kHz low-pass, extra noise, 12-bit audio

Device loop (copies the firmware): 512-sample "DMA" chunks fill a 1 s int16 ring buffer;
every 8,000 new samples (0.5 s) the SAME features.extract() runs on the ring, then the
int8 model (input q, output dequantized softmax). If the estimated device latency is
longer than the hop, windows that arrive while the device is busy are skipped.

Counting rules (plan L2 step 3):
  smoothing  : average the last 3 window outputs (1.5 s)
  event      : top smoothed class is a target species with p >= its threshold, at the
               START of a run above threshold (one long song = one event)
  refractory : the same species is not counted again within 2 s
  thresholds : per class, tuned on the VAL soundscapes (coordinate ascent on event F1)
Window outputs are stored once per soundscape, so threshold tuning just replays the rules.

Scoring: a detection matches an unmatched true call of the same species if its timestamp
lies in [onset - 1 s, offset + 1 s]. Reports event precision / recall / F1 per species,
count error per species, false alarms per hour (noise_only) and events per species per
hour (an ACTIVITY INDEX, not a number of individual birds).
Writes reports/l2/<split>_<scenario>_birdcount_log.csv, reports/l2_thresholds.json,
reports/l2_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfilt

from src import utils
from src.features import extract
from src.quantize import interpreter


# ------------------------------------------------------------------ device loop
class Int8Model:
    def __init__(self, model_bytes: bytes):
        self.bytes = model_bytes
        self.it = interpreter(model_bytes)
        self.it.allocate_tensors()
        self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]
        self.s_in, self.z_in = self.inp["quantization"]
        self.s_out, self.z_out = self.out["quantization"]

    def __call__(self, q: np.ndarray) -> np.ndarray:
        x = np.clip(np.round(q.astype(np.float32) / 128.0 / self.s_in) + self.z_in, -128, 127).astype(np.int8)
        self.it.set_tensor(self.inp["index"], x[None, ..., None])
        self.it.invoke()
        return (self.it.get_tensor(self.out["index"])[0].astype(np.float32) - self.z_out) * self.s_out


def cheap_mic(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Cheaper microphone: 7 kHz low-pass, +noise at -55 dBFS, 12-bit resolution."""
    f = sosfilt(butter(4, 7000, btype="lowpass", fs=sr, output="sos"), y.astype(np.float32) / 32768)
    f = f + rng.normal(0, 10 ** (-55 / 20), len(f))
    f = np.round(np.clip(f, -1, 1 - 1 / 2048) * 2048) / 2048
    return np.clip(np.round(f * 32768), -32768, 32767).astype(np.int16)


def run_device(audio: np.ndarray, model: Int8Model, cfg: dict, progress=None) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns window end times (s), raw window probabilities [N, C], skipped windows."""
    sr, st = cfg["audio"]["sample_rate"], cfg["stream"]
    win, hop, chunk = int(sr * cfg["audio"]["window_sec"]), int(sr * cfg["audio"]["hop_sec"]), st["chunk_samples"]
    latency = st["est_latency_ms"] / 1000
    ring = np.zeros(win, np.int16)
    new, filled, busy_until, skipped = 0, 0, -1.0, 0
    times, probs = [], []
    for pos in range(0, len(audio), chunk):
        c = audio[pos:pos + chunk]
        ring = np.roll(ring, -len(c))
        ring[-len(c):] = c
        new += len(c)
        filled += len(c)
        if new >= hop and filled >= win:
            new = 0
            t = (pos + len(c)) / sr
            if t < busy_until:                 # device still busy with the previous window
                skipped += 1
                continue
            busy_until = t + latency
            times.append(t)
            probs.append(model(extract(ring)))
            if progress and len(times) % 20 == 0:
                progress(min(1.0, (pos + len(c)) / len(audio)))
    return np.array(times), np.array(probs), skipped


# ------------------------------------------------------------------ counting rules
def count_events(times: np.ndarray, probs: np.ndarray, thr: np.ndarray, cfg: dict,
                 skip: set[int]) -> list[tuple[float, int, float]]:
    st = cfg["stream"]
    scores = deque(maxlen=st["smooth_windows"])
    last = {}
    active = -1
    dets = []
    for t, p in zip(times, probs):
        scores.append(p)
        avg = np.mean(scores, axis=0)
        c = int(avg.argmax())
        if c in skip or avg[c] < thr[c]:
            active = -1
            continue
        if c != active and t - last.get(c, -1e9) >= st["refractory_sec"]:
            dets.append((float(t), c, float(avg[c])))
            last[c] = t
        active = c
    return dets


def match(dets: list, truth: pd.DataFrame, classes: list[str], targets: list[int], tol: float) -> dict:
    """Greedy one-to-one matching per species -> tp / fp / fn / n_true / n_det."""
    out = {}
    for c in targets:
        tr = truth[truth["class"] == classes[c]][["onset_s", "offset_s"]].to_numpy()
        used = np.zeros(len(tr), bool)
        tp = fp = 0
        for t, cls, _ in dets:
            if cls != c:
                continue
            ok = np.where(~used & (tr[:, 0] - tol <= t) & (t <= tr[:, 1] + tol))[0] if len(tr) else []
            if len(ok):
                used[ok[np.argmin(np.abs(tr[ok, 0] - t))]] = True
                tp += 1
            else:
                fp += 1
        out[c] = {"tp": tp, "fp": fp, "fn": int((~used).sum()), "n_true": len(tr), "n_det": tp + fp}
    return out


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def pooled(scapes: list, thr: np.ndarray, cfg: dict, classes, targets, skip) -> dict:
    tot = {c: {"tp": 0, "fp": 0, "fn": 0, "n_true": 0, "n_det": 0} for c in targets}
    for s in scapes:
        m = match(count_events(s["times"], s["probs"], thr, cfg, skip), s["truth"], classes, targets,
                  cfg["stream"]["match_tol_sec"])
        for c in targets:
            for k in tot[c]:
                tot[c][k] += m[c][k]
    return tot


def tune_thresholds(scapes: list, cfg: dict, classes, targets, skip) -> np.ndarray:
    lo, hi, step = cfg["stream"]["threshold_grid"]
    grid = np.round(np.arange(lo, hi + 1e-9, step), 3)
    thr = np.full(len(classes), cfg["stream"]["default_threshold"])
    for _ in range(3):                         # coordinate ascent; classes interact via argmax only
        for c in targets:
            best = (-1.0, thr[c])
            for g in grid:
                thr[c] = g
                tp, fp, fn = (pooled(scapes, thr, cfg, classes, [c], skip)[c][k] for k in ("tp", "fp", "fn"))
                f = prf(tp, fp, fn)[2]
                if f > best[0] + 1e-9:
                    best = (f, g)
            thr[c] = best[1]
    return thr


# ------------------------------------------------------------------ main
def load_scapes(split: str, cfg: dict, model: Int8Model, mic: bool) -> list[dict]:
    import hashlib

    d = utils.path(cfg, "soundscapes") / split
    out = []
    rng = np.random.default_rng(0)
    loop = {k: cfg["stream"][k] for k in ("chunk_samples", "est_latency_ms")}
    key = hashlib.sha256(model.bytes + json.dumps(loop, sort_keys=True).encode()).hexdigest()[:12]
    for name in cfg["soundscape"]["scenarios"]:
        cache = d / f"{name}{'_cheapmic' if mic else ''}_windows.npz"
        wav = d / f"{name}.wav"
        if cache.exists() and str(np.load(cache)["key"]) == key and cache.stat().st_mtime > wav.stat().st_mtime:
            z = np.load(cache)            # window outputs depend only on audio + model + device loop
            times, probs, skipped = z["times"], z["probs"], int(z["skipped"])
        else:
            audio, sr = sf.read(wav, dtype="int16")
            if mic:
                audio = cheap_mic(audio, sr, rng)
            times, probs, skipped = run_device(audio, model, cfg)
            np.savez(cache, times=times, probs=probs, skipped=skipped, key=key)
        sr = cfg["audio"]["sample_rate"]
        out.append({"name": name, "split": split, "times": times, "probs": probs, "skipped": skipped,
                    "hours": sf.info(wav).frames / sr / 3600, "truth": pd.read_csv(d / f"{name}_truth.csv")})
        print(f"  {split}/{name}: {len(times)} windows ({skipped} skipped)", flush=True)
    return out


def report(scapes: list, thr: np.ndarray, cfg: dict, classes, targets, skip, tag: str) -> dict:
    res = {}
    for s in scapes + [None]:
        group = scapes if s is None else [s]
        name = "ALL (pooled)" if s is None else s["name"]
        tot = pooled(group, thr, cfg, classes, targets, skip)
        hours = sum(g["hours"] for g in group)
        per = {}
        for c in targets:
            p, r, f = prf(tot[c]["tp"], tot[c]["fp"], tot[c]["fn"])
            n_t, n_d = tot[c]["n_true"], tot[c]["n_det"]
            per[classes[c]] = {**tot[c], "precision": p, "recall": r, "f1": f,
                               "count_error": (n_d - n_t) / n_t if n_t else None,
                               "events_per_hour": n_d / hours}
        fa = sum(v["fp"] for v in per.values())
        res[name] = {"hours": hours, "macro_event_f1": float(np.mean([v["f1"] for v in per.values()]))
                     if any(v["n_true"] for v in per.values()) else None,
                     "false_alarms_per_hour": fa / hours, "per_species": per,
                     "skipped_windows": sum(g["skipped"] for g in group)}
    print(f"\n[{tag}] event-level results (thresholds {dict(zip([classes[c] for c in targets], thr[targets].round(2)))})")
    print(f"  {'scenario':16s} {'hours':>5s} {'macroF1':>8s} {'FA/h':>6s}")
    for k, v in res.items():
        mf = f"{v['macro_event_f1']:.3f}" if v["macro_event_f1"] is not None else "   -"
        print(f"  {k:16s} {v['hours']:5.2f} {mf:>8s} {v['false_alarms_per_hour']:6.1f}")
    print(f"\n  per species (pooled, excl. noise_only for count error)  P / R / F1 / count error")
    allp = res["ALL (pooled)"]["per_species"]
    for sp, v in allp.items():
        ce = f"{100 * v['count_error']:+.0f}%" if v["count_error"] is not None else "-"
        print(f"  {sp:8s} {v['precision']:.3f} / {v['recall']:.3f} / {v['f1']:.3f}  "
              f"true {v['n_true']:3d} det {v['n_det']:3d}  count err {ce}")
    return res


def recall_vs_snr(scapes: list, thr: np.ndarray, cfg: dict, classes, targets, skip) -> dict:
    tol = cfg["stream"]["match_tol_sec"]
    rows = []
    for s in scapes:
        dets = count_events(s["times"], s["probs"], thr, cfg, skip)
        for _, r in s["truth"][s["truth"]["class"] != "unknown"].iterrows():
            c = classes.index(r["class"])
            hit = any(cls == c and r["onset_s"] - tol <= t <= r["offset_s"] + tol for t, cls, _ in dets)
            rows.append((r["local_snr_db"], hit))
    df = pd.DataFrame(rows, columns=["snr", "hit"])
    bins = pd.cut(df["snr"], [-np.inf, 0, 5, 10, 15, 20, np.inf])
    out = df.groupby(bins, observed=True)["hit"].agg(["mean", "count"])
    print("\n  recall vs local SNR (dB):", {str(k): (round(v["mean"], 2), int(v["count"])) for k, v in out.iterrows()})
    return {str(k): {"recall": float(v["mean"]), "n": int(v["count"])} for k, v in out.iterrows()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cheap-mic", action="store_true")
    a = ap.parse_args()
    cfg = utils.load_config()
    classes = utils.class_names(cfg)
    skip = {classes.index("noise"), classes.index("unknown")}
    targets = [i for i in range(len(classes)) if i not in skip]
    model = Int8Model((utils.ROOT / cfg["deploy"]["int8_tflite"]).read_bytes())
    tag = "_cheapmic" if a.cheap_mic else ""
    rdir = utils.path(cfg, "reports")
    (rdir / "l2").mkdir(exist_ok=True)

    print("running device loop on soundscapes ...")
    val = load_scapes("val", cfg, model, a.cheap_mic)
    test = load_scapes("test", cfg, model, a.cheap_mic)

    import copy

    plan_cfg = cfg                               # plan defaults: 3-window smoothing, threshold 0.6
    thr_file = rdir / "l2_thresholds.json"
    if a.cheap_mic and thr_file.exists():        # same device settings; only the microphone changes
        saved = json.loads(thr_file.read_text())
        thr, smooth = np.array(saved["thresholds"]), saved["smooth_windows"]
    else:                                        # tune smoothing length + per-class thresholds on VAL
        best = None
        for k in cfg["stream"]["smooth_candidates"]:
            ck = copy.deepcopy(cfg)
            ck["stream"]["smooth_windows"] = k
            th = tune_thresholds(val, ck, classes, targets, skip)
            tot = pooled(val, th, ck, classes, targets, skip)
            f = float(np.mean([prf(v["tp"], v["fp"], v["fn"])[2] for v in tot.values()]))
            print(f"  val: smooth {k} -> pooled macro event F1 {f:.3f}")
            if best is None or f > best[0]:
                best = (f, k, th)
        _, smooth, thr = best
        thr_file.write_text(json.dumps({"smooth_windows": smooth, "thresholds": thr.tolist(), "classes": classes,
                                        "tuned_on": "val soundscapes"}, indent=2))
    cfg = copy.deepcopy(cfg)
    cfg["stream"]["smooth_windows"] = smooth
    default = np.full(len(classes), plan_cfg["stream"]["default_threshold"])

    summary = {"model": cfg["deploy"]["run"], "cheap_mic": a.cheap_mic, "smooth_windows": smooth,
               "thresholds": dict(zip(classes, thr.tolist())), "est_latency_ms": cfg["stream"]["est_latency_ms"],
               "val_tuned": report(val, thr, cfg, classes, targets, skip, f"VAL, tuned (smooth {smooth})"),
               "test_plan_default": report(test, default, plan_cfg, classes, targets, skip,
                                           "TEST, plan default (smooth 3, threshold 0.6)"),
               "test_tuned": report(test, thr, cfg, classes, targets, skip, f"TEST, tuned (smooth {smooth})")}
    summary["test_recall_vs_snr"] = recall_vs_snr(test, thr, cfg, classes, targets, skip)

    for s in test:
        dets = count_events(s["times"], s["probs"], thr, cfg, skip)
        pd.DataFrame([(round(t, 2), classes[c], round(p, 3)) for t, c, p in dets],
                     columns=["timestamp", "species", "confidence"]).to_csv(
            rdir / "l2" / f"test_{s['name']}{tag}_birdcount_log.csv", index=False)
    (rdir / f"l2_summary{tag}.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
