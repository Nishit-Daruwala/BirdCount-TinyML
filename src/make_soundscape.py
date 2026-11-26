"""Phase 6 L2 step 1 - synthetic campus soundscapes with ground truth.

Usage (from birdcount/):  python -m src.make_soundscape [--split test|val|both]

For each scenario in config.yaml `soundscape.scenarios`:
  background  = ESC-50 recordings of the chosen categories whose clips are in THIS split
                only (never train), shuffled and cross-faded end to end (looped if the
                split has less audio than the scenario length) + a -70 dBFS noise floor
  bird calls  = 1 s clips of THIS split only, at Poisson times (calls_per_min, >= 2 s
                apart), 80 % target species / 20 % `unknown`, each scaled to
                background + SNR (SNR ~ U(snr_db)); background RMS = bird level - mean SNR,
                so birds stay near the trained loudness (the frontend has no AGC)
Writes data/soundscapes/<split>/<scenario>.wav (int16 16 kHz) and <scenario>_truth.csv
(onset_s, offset_s, class, snr_db, clip_path). Val soundscapes tune the thresholds;
test soundscapes are only used for the final numbers.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import soundfile as sf

from src import utils
from src.audio import load_mono, to_int16


def db_to_amp(db: float) -> float:
    return 10 ** (db / 20)


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)


def background(files: list, n: int, sr: int, rng: np.random.Generator, xfade: int) -> tuple[np.ndarray, int]:
    out, pos, used = np.zeros(n, np.float32), 0, 0
    order = []
    while pos < n:
        if not order:
            order = list(rng.permutation(len(files)))
        y = load_mono(files[order.pop()], sr) * db_to_amp(rng.uniform(-3, 3))
        used += 1
        if pos and len(y) > 2 * xfade:          # cross-fade into the previous piece
            ramp = np.linspace(0, 1, xfade, dtype=np.float32)
            y[:xfade] *= ramp
            out[pos - xfade:pos] *= ramp[::-1]
            pos -= xfade
        k = min(len(y), n - pos)
        out[pos:pos + k] += y[:k]
        pos += k
    return out, used


def make(split: str, name: str, sc: dict, cfg: dict, clips: pd.DataFrame, noise_files: pd.DataFrame,
         rng: np.random.Generator) -> dict:
    s_cfg, sr = cfg["soundscape"], cfg["audio"]["sample_rate"]
    n = int(sc["minutes"][split] * 60 * sr)
    cats = sc["categories"]
    nf = noise_files if cats == "all" else noise_files[noise_files["category"].isin(cats)]
    bg, used = background(list(nf["path"]), n, sr, rng, xfade=int(0.05 * sr))
    snr_lo, snr_hi = sc["snr_db"]
    bg_level = s_cfg["bird_level_dbfs"] - (snr_lo + snr_hi) / 2
    bg *= db_to_amp(bg_level) / rms(bg)
    bg += rng.normal(0, db_to_amp(s_cfg["floor_dbfs"]), n).astype(np.float32)
    mix = bg.copy()

    rows, t = [], 0.0
    species = [s["code"] for s in cfg["species"]]
    fade = int(s_cfg["fade_ms"] * sr / 1000)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    rate = sc["calls_per_min"] / 60
    while rate > 0:
        t += s_cfg["min_gap_sec"] + rng.exponential(1 / rate)
        if t + 1.0 >= n / sr:
            break
        cls = "unknown" if rng.random() < s_cfg["unknown_frac"] else species[rng.integers(len(species))]
        pool = clips[clips["class"] == cls]
        row = pool.iloc[rng.integers(len(pool))]
        y, _ = sf.read(row["clip_path"], dtype="float32")
        y = y[:sr].copy()
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
        snr = rng.uniform(snr_lo, snr_hi)
        a = int(round(t * sr))
        local_bg = rms(bg[a:a + len(y)])
        y *= db_to_amp(bg_level + snr) / rms(y)
        mix[a:a + len(y)] += y
        rows.append({"onset_s": round(a / sr, 4), "offset_s": round((a + len(y)) / sr, 4), "class": cls,
                     "snr_db": round(snr, 2), "local_snr_db": round(20 * np.log10(rms(y) / local_bg), 2),
                     "clip_path": row["clip_path"]})

    clipped = int((np.abs(mix) > 1.0).sum())
    d = utils.path(cfg, "soundscapes") / split
    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / f"{name}.wav", to_int16(mix), sr, subtype="PCM_16")
    truth = pd.DataFrame(rows, columns=["onset_s", "offset_s", "class", "snr_db", "local_snr_db", "clip_path"])
    truth.to_csv(d / f"{name}_truth.csv", index=False)
    return {"split": split, "scenario": name, "minutes": sc["minutes"][split], "calls": len(truth),
            "targets": int((truth["class"] != "unknown").sum()), "bg_dbfs": round(bg_level, 1),
            "bg_files_used": used, "bg_files_unique": len(nf), "clipped_samples": clipped}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both", choices=["val", "test", "both"])
    a = ap.parse_args()
    cfg = utils.load_config()
    splits = pd.read_csv(utils.path(cfg, "splits"))
    meta = pd.read_csv(utils.path(cfg, "raw_noise") / "metadata.csv")
    meta["rid"] = "esc50_" + meta["file"].map(lambda f: f.rsplit("/", 1)[-1].rsplit(".", 1)[0])
    meta["path"] = meta["file"].map(lambda f: str(utils.ROOT / f))
    summary = []
    for i, split in enumerate(["val", "test"] if a.split == "both" else [a.split]):
        sp = splits[splits["split"] == split]
        noise_files = meta[meta["rid"].isin(set(sp.loc[sp["class"] == "noise", "recording_id"]))]
        birds = sp[sp["class"] != "noise"]
        rng = np.random.default_rng(cfg["soundscape"]["seed"] + (split == "test"))
        for name, sc in cfg["soundscape"]["scenarios"].items():
            summary.append(make(split, name, sc, cfg, birds, noise_files, rng))
            print(summary[-1], flush=True)
    pd.DataFrame(summary).to_csv(utils.path(cfg, "soundscapes") / "summary.csv", index=False)


if __name__ == "__main__":
    main()
