"""Phase 2.4 — quality check of the clips.

Usage (from birdcount/):
    python -m src.qc_clips                # grids + listening sheet
    python -m src.qc_clips --detections   # also: detection overlay per class

Outputs
  reports/figures/qc_<class>.png        20 random clip spectrograms per class
  reports/figures/detect_<class>.png    one recording with energy, threshold and chosen windows
  reports/qc_listen.csv                 the same 20 clips per class: fill `verdict`
                                        (ok / no_call / wrong_bird / mostly_noise)
"""
from __future__ import annotations

import argparse

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

from src import utils
from src.audio import standardise
from src.make_clips import band_energy_db, detection_band, event_windows, find_events

N_PER_CLASS = 20


def logmel(y: np.ndarray, cfg: dict) -> np.ndarray:
    f = cfg["features"]
    m = librosa.feature.melspectrogram(
        y=y, sr=cfg["audio"]["sample_rate"], n_fft=f["n_fft"], win_length=f["win_length"],
        hop_length=f["hop_length"], n_mels=f["n_mels"], fmin=f["fmin"], fmax=f["fmax"])
    return librosa.power_to_db(m, ref=1.0, top_db=80)


def clip_grid(cls: str, sample: pd.DataFrame, cfg: dict, out) -> None:
    fig, axes = plt.subplots(4, 5, figsize=(15, 10))
    for ax, (_, r) in zip(axes.flat, sample.iterrows()):
        y, _ = sf.read(str(utils.ROOT / r["clip_path"]), dtype="float32")
        ax.imshow(logmel(y, cfg), origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)
        ax.set_title(f"{r['recording_id']} @{r['start_s']:.1f}s", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in list(axes.flat)[len(sample):]:
        ax.axis("off")
    fig.suptitle(f"{cls}: {len(sample)} random clips (log-mel, 40 bands 300-8000 Hz, 1 s)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def detection_plot(cls: str, row: pd.Series, cfg: dict, out) -> None:
    sr = cfg["audio"]["sample_rate"]
    c = cfg["clips"]
    frame = int(round(c["frame_sec"] * sr))
    y = standardise(utils.ROOT / row["file"], cfg, trim=True)
    y = y[: 30 * sr]  # first 30 s keeps the figure readable
    band = detection_band(cfg, cls, row["species"])
    e_db = band_energy_db(y, sr, frame, band)
    med = np.median(e_db)
    thr = med + c["threshold_mad_k"] * (np.median(np.abs(e_db - med)) + 1e-6)
    events = find_events(e_db, c, c["frame_sec"])
    wins = event_windows(y, sr, cfg, band)
    t = np.arange(len(e_db)) * c["frame_sec"]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    S = logmel(y, cfg)
    a1.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0,
              extent=[0, len(y) / sr, 0, S.shape[0]])
    for st, _ in wins:
        a1.axvspan(st / sr, st / sr + 1.0, color="cyan", alpha=0.18)
    a1.set_ylabel("mel band")
    a1.set_title(f"{cls} — {row['recording_id']} ({row['species']}): {len(wins)} clips (cyan)")
    a2.plot(t, e_db, lw=0.8, label=f"{band[0]:.0f}-{band[1]:.0f} Hz energy (dB)")
    a2.axhline(thr, color="r", ls="--", lw=1, label="threshold = median + k·MAD")
    for s, e in events:
        a2.axvspan(s * c["frame_sec"], e * c["frame_sec"], color="orange", alpha=0.25)
    a2.set_xlabel("time (s)"); a2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detections", action="store_true")
    args = ap.parse_args()
    cfg = utils.load_config()
    rng = np.random.default_rng(cfg["seed"])
    figs = utils.path(cfg, "reports") / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    clips = pd.read_csv(utils.path(cfg, "clips_csv"))
    listen = []
    for cls in utils.class_names(cfg):
        g = clips[clips["class"] == cls]
        if g.empty:
            continue
        sample = g.sample(min(N_PER_CLASS, len(g)), random_state=int(rng.integers(1 << 31)))
        clip_grid(cls, sample, cfg, figs / f"qc_{cls}.png")
        for _, r in sample.iterrows():
            listen.append({"class": cls, "clip_path": r["clip_path"], "recording_id": r["recording_id"],
                           "start_s": r["start_s"], "verdict": "", "note": ""})
        print(f"{cls:8s} grid -> reports/figures/qc_{cls}.png")

    out = utils.path(cfg, "reports") / "qc_listen.csv"
    if out.exists():
        print(f"{out.relative_to(utils.ROOT)} exists, not overwriting your verdicts")
    else:
        pd.DataFrame(listen).to_csv(out, index=False)
        print(f"listening sheet -> {out.relative_to(utils.ROOT)}")

    if args.detections:
        man = pd.read_csv(utils.path(cfg, "manifest"))
        man = man[(man["status"] == "ok") & (man["class"] != "noise")]
        for cls in utils.class_names(cfg):
            g = man[man["class"] == cls]
            if g.empty:
                continue
            row = g.sample(1, random_state=int(rng.integers(1 << 31))).iloc[0]
            detection_plot(cls, row, cfg, figs / f"detect_{cls}.png")
            print(f"{cls:8s} detection -> reports/figures/detect_{cls}.png")


if __name__ == "__main__":
    main()
