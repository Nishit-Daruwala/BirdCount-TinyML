"""Phase 2.1-2.3 — turn clean raw recordings into 1 s, 16 kHz clips that contain calls.

Usage (from birdcount/):
    python -m src.make_clips                 # all ok recordings in data/raw/manifest.csv
    python -m src.make_clips --limit 20      # quick test on a few recordings per class

Birds / unknown : standardise -> event detection (1-8 kHz band energy,
                  median + k*MAD) -> 1 s windows centred on events (slide over long ones)
                  -> best <= 30 per recording
Noise           : standardise (no trim) -> uniform 1 s cuts, near-silent windows dropped
Output          : data/clips/<class>/<recording_id>_<nnn>.wav (int16) + data/clips.csv
"""
from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from tqdm import tqdm

from src import utils
from src.audio import standardise, to_int16


# ------------------------------------------------------------------ event detection
def band_energy_db(y: np.ndarray, sr: int, frame: int, band: tuple[float, float]) -> np.ndarray:
    n_fft = 512
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    pad = np.pad(y, (n_fft // 2, n_fft // 2), mode="reflect")
    n = 1 + (len(pad) - n_fft) // frame
    idx = np.arange(n_fft)[None, :] + frame * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(pad[idx] * np.hanning(n_fft), axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    sel = (freqs >= band[0]) & (freqs <= band[1])
    return 10 * np.log10(spec[:, sel].sum(axis=1) + 1e-10)


def find_events(e_db: np.ndarray, c: dict, frame_sec: float) -> list[tuple[int, int]]:
    med = np.median(e_db)
    mad = np.median(np.abs(e_db - med)) + 1e-6
    active = e_db > med + c["threshold_mad_k"] * mad
    # runs of active frames
    edges = np.flatnonzero(np.diff(np.concatenate([[0], active.astype(int), [0]])))
    runs = list(zip(edges[::2], edges[1::2]))  # [start, end)
    merged: list[list[int]] = []
    gap = int(round(c["merge_gap_sec"] / frame_sec))
    for s, e in runs:
        if merged and s - merged[-1][1] < gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    min_len = int(round(c["min_event_sec"] / frame_sec))
    return [(s, e) for s, e in merged if e - s >= min_len]


def detection_band(cfg: dict, cls: str, species: str) -> tuple[float, float]:
    ov = cfg["clips"].get("band_overrides_hz") or {}
    return tuple(ov.get(cls) or ov.get(species) or cfg["clips"]["event_band_hz"])


def event_windows(y: np.ndarray, sr: int, cfg: dict,
                  band: tuple[float, float] | None = None) -> list[tuple[int, float]]:
    """Return [(start_sample, score_db)] for 1 s windows on detected calls."""
    c = cfg["clips"]
    win = int(cfg["audio"]["window_sec"] * sr)
    frame = int(round(c["frame_sec"] * sr))
    if len(y) < win:
        return []
    e_db = band_energy_db(y, sr, frame, band or tuple(c["event_band_hz"]))
    events = find_events(e_db, c, c["frame_sec"])
    thr = np.median(e_db)
    hop = int(c["long_event_hop_sec"] * sr)
    cands = []
    for s, e in events:
        s_smp, e_smp = s * frame, min(e * frame, len(y))
        score = float(e_db[s:e].max() - thr)  # prominence above background
        if e_smp - s_smp <= win:
            starts = [(s_smp + e_smp) // 2 - win // 2]
        else:
            starts = list(range(s_smp, e_smp - win + 1, hop)) or [s_smp]
        for st in starts:
            st = int(min(max(st, 0), len(y) - win))
            fs, fe = st // frame, (st + win) // frame
            cands.append((st, float(e_db[fs:fe].max() - thr) if fe > fs else score))
    # best first, keep windows that don't start too close to an already kept one
    min_gap = int(c["min_start_gap_sec"] * sr)
    kept: list[tuple[int, float]] = []
    for st, sc in sorted(cands, key=lambda t: -t[1]):
        if sc < c["min_prominence_db"]:  # sorted best-first: everything after is weaker
            break
        if all(abs(st - k) >= min_gap for k, _ in kept):
            kept.append((st, sc))
        if len(kept) >= c["max_clips_per_recording"]:
            break
    return sorted(kept)


def noise_windows(y: np.ndarray, sr: int, cfg: dict) -> list[tuple[int, float]]:
    win = int(cfg["audio"]["window_sec"] * sr)
    out = []
    for st in range(0, len(y) - win + 1, win):
        w = y[st:st + win]
        rms_db = 20 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-12)
        # ESC-50 pads with exact zeros; a real mic never outputs digital silence
        silent_frac = float(np.mean(np.abs(w) < 10 ** (-90 / 20)))
        if rms_db >= cfg["clips"]["noise_min_rms_db"] and silent_frac <= cfg["clips"]["noise_max_silent_frac"]:
            out.append((st, float(rms_db)))
    return out


# ------------------------------------------------------------------ per recording
def process(row: dict, cfg: dict) -> tuple[list[dict], str | None]:
    sr = cfg["audio"]["sample_rate"]
    win = int(cfg["audio"]["window_sec"] * sr)
    is_noise = row["class"] == "noise"
    try:
        y = standardise(utils.ROOT / row["file"], cfg, trim=not is_noise)
        windows = (noise_windows(y, sr, cfg) if is_noise else
                   event_windows(y, sr, cfg, detection_band(cfg, row["class"], row["species"])))
        out_dir = utils.path(cfg, "clips") / row["class"]
        out_dir.mkdir(parents=True, exist_ok=True)
        clips = []
        for n, (st, score) in enumerate(windows):
            name = f"{row['recording_id']}_{n:03d}.wav"
            sf.write(str(out_dir / name), to_int16(y[st:st + win]), sr, subtype="PCM_16")
            clips.append({
                "clip_path": f"{cfg['paths']['clips']}/{row['class']}/{name}",
                "class": row["class"], "recording_id": row["recording_id"],
                "group_id": row["group_id"], "source": row["source"], "species": row["species"],
                "recordist": row["recordist"], "start_s": round(st / sr, 3),
                "score_db": round(score, 2),
            })
        return clips, None
    except Exception as e:
        return [], f"{row['file']}: {type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="max recordings per class (quick test)")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    cfg = utils.load_config()
    man = pd.read_csv(utils.path(cfg, "manifest"))
    man = man[man["status"] == "ok"]
    if args.limit:
        man = man.groupby("class").head(args.limit)

    clips_dir = utils.path(cfg, "clips")
    if clips_dir.exists():  # derived data: always rebuilt from scratch
        shutil.rmtree(clips_dir)
    clips_dir.mkdir(parents=True)

    rows = man.to_dict("records")
    results = Parallel(n_jobs=args.jobs, batch_size=4)(
        delayed(process)(r, cfg) for r in tqdm(rows, desc="recordings", unit="rec"))

    clips, errors = [], []
    per_rec = []
    for r, (c, err) in zip(rows, results):
        clips.extend(c)
        per_rec.append({"class": r["class"], "n": len(c)})
        if err:
            errors.append(err)

    df = pd.DataFrame(clips)
    df.to_csv(utils.path(cfg, "clips_csv"), index=False)

    pr = pd.DataFrame(per_rec)
    summary = pr.groupby("class").agg(
        recordings=("n", "size"), with_clips=("n", lambda s: int((s > 0).sum())),
        clips=("n", "sum"), mean_per_rec=("n", lambda s: round(s.mean(), 1)),
        at_cap=("n", lambda s: int((s >= cfg["clips"]["max_clips_per_recording"]).sum())),
    ).reindex(utils.class_names(cfg))
    print(summary.to_string())
    print(f"\nTotal clips: {len(df)}  ->  {utils.path(cfg, 'clips_csv').relative_to(utils.ROOT)}")
    if errors:
        print(f"\n{len(errors)} recordings failed:")
        for e in errors[:20]:
            print("  ", e)


if __name__ == "__main__":
    main()
