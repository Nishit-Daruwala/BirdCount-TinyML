"""Phase 1 final step — validate every raw recording and write ONE clean manifest.

Usage (from birdcount/):
    python -m src.validate_raw

Reads the metadata of every source (Xeno-canto targets, BirdCLEF top-up, unknown,
noise), fully decodes every file, and writes data/raw/manifest.csv with
status = ok | dropped and a reason. Phase 2 (make_clips.py) reads ONLY ok rows.

Drop rules
  unreadable        file does not decode (corrupt / truncated download)
  low_sr            sample rate < 16 kHz (cannot hold the 0-8 kHz band)
  silent            peak amplitude ~ 0
  too_short         < 1 s of audio
  truncated         decoded length < 90 % of the length the source lists (broken download)
  duplicate_audio   identical file bytes already seen under another id
  bg_target         a *different* target species is listed in the background
                    (its clips could be labelled with the wrong class)
Flag only
  clipped           > 1 % of samples at full scale (distorted, but usable)
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from src import utils

MIN_SR = 16000
MIN_DUR = 1.0
SILENT_PEAK = 1e-4
CLIP_FRAC = 0.01


def probe(file: str) -> dict:
    path = utils.ROOT / file
    out = {"file": file, "readable": False, "sr": None, "channels": None, "duration_s": None,
           "peak": None, "rms_db": None, "clipped_frac": None, "md5": None, "error": None}
    try:
        out["md5"] = hashlib.md5(path.read_bytes()).hexdigest()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                y, sr = sf.read(str(path), dtype="float32", always_2d=True)
            except Exception:
                import librosa  # fallback decoder (audioread / ffmpeg)

                utils.setup_ffmpeg()
                y, sr = librosa.load(str(path), sr=None, mono=False)
                y = np.atleast_2d(y).T
        mono = y.mean(axis=1)
        out.update(readable=True, sr=int(sr), channels=int(y.shape[1]),
                   duration_s=round(len(mono) / sr, 3),
                   peak=float(np.abs(mono).max()) if len(mono) else 0.0,
                   rms_db=float(20 * np.log10(np.sqrt(np.mean(mono ** 2)) + 1e-12)) if len(mono) else -240.0,
                   clipped_frac=float(np.mean(np.abs(y) >= 0.999)) if len(mono) else 0.0)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return out


def gather(cfg: dict) -> pd.DataFrame:
    frames = []
    for key, source in (("raw_xc", "xeno-canto"), ("raw_birdclef", "birdclef"), ("raw_unknown", "xeno-canto")):
        meta = utils.path(cfg, key) / "metadata.csv"
        if not meta.exists():
            continue
        m = pd.read_csv(meta)
        frames.append(pd.DataFrame({
            "recording_id": "xc_" + m["id"].astype(str),
            "group_id": "xc_" + m["id"].astype(str),
            "class": m["class"], "species": m["gen"] + " " + m["sp"], "source": source,
            "file": m["file"], "quality": m["q"].astype(str), "recordist": m["rec"],
            "country": m["country"], "lic": m["lic"], "url": m["url"],
            "also": m["also"].fillna(""), "listed_s": m["length_s"]}))
    noise_meta = utils.path(cfg, "raw_noise") / "metadata.csv"
    if noise_meta.exists():
        n = pd.read_csv(noise_meta)
        frames.append(pd.DataFrame({
            "recording_id": n["source"] + "_" + n["file"].map(lambda f: f.rsplit("/", 1)[-1].rsplit(".", 1)[0]),
            "group_id": n["recording_id"],  # ESC-50 clips cut from the same source -> one group
            "class": "noise", "species": n["category"], "source": n["source"], "file": n["file"],
            "quality": "", "recordist": n["recording_id"], "country": None, "lic": n["lic"],
            "url": "", "also": "", "listed_s": n["length_s"]}))
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("file")


def main() -> None:
    cfg = utils.load_config()
    df = gather(cfg)
    targets = {s["scientific"]: s["code"] for s in cfg["species"]}

    missing = ~df["file"].map(lambda f: (utils.ROOT / f).exists())
    print(f"Probing {len(df)} files ({int(missing.sum())} listed but missing on disk) ...")
    probes = Parallel(n_jobs=-1, verbose=0)(delayed(probe)(f) for f in df.loc[~missing, "file"])
    df = df.merge(pd.DataFrame(probes), on="file", how="left")

    reasons = []
    seen_md5: set[str] = set()
    # deterministic order so the kept copy of a duplicate is always the same one
    df = df.sort_values(["class", "source", "recording_id"]).reset_index(drop=True)
    for _, r in df.iterrows():
        bg = {s.strip() for s in str(r["also"]).split(";") if s.strip()}
        bg_targets = {targets[s] for s in bg if s in targets} - {r["class"]}
        if not (utils.ROOT / r["file"]).exists():
            reason = "missing"
        elif not r["readable"]:
            reason = "unreadable"
        elif r["sr"] < MIN_SR:
            reason = "low_sr"
        elif r["peak"] < SILENT_PEAK:
            reason = "silent"
        elif r["duration_s"] < MIN_DUR:
            reason = "too_short"
        elif pd.notna(r["listed_s"]) and r["duration_s"] < 0.9 * r["listed_s"] - 1.0:
            reason = "truncated"
        elif r["md5"] in seen_md5:
            reason = "duplicate_audio"
        elif bg_targets:
            reason = "bg_target:" + ",".join(sorted(bg_targets))
        else:
            reason = ""
        if r["readable"] and r["md5"]:
            seen_md5.add(r["md5"])
        reasons.append(reason)
    df["reason"] = reasons
    df["status"] = np.where(df["reason"] == "", "ok", "dropped")
    df["clipped"] = df["clipped_frac"].fillna(0) > CLIP_FRAC

    out = utils.ROOT / "data" / "raw" / "manifest.csv"
    df.to_csv(out, index=False)

    order = utils.class_names(cfg)
    print("\nPer class (all sources):")
    summ = (df.groupby("class")
            .agg(total=("file", "size"),
                 ok=("status", lambda s: int((s == "ok").sum())),
                 dropped=("status", lambda s: int((s == "dropped").sum())),
                 clipped_kept=("clipped", lambda s: int(s[df.loc[s.index, "status"] == "ok"].sum())),
                 ok_minutes=("duration_s", lambda s: round(s[df.loc[s.index, "status"] == "ok"].sum() / 60, 1)))
            .reindex(order))
    print(summ.to_string())
    dropped = df[df["status"] == "dropped"]
    if len(dropped):
        print("\nDrop reasons:")
        print(dropped.groupby(["class", dropped["reason"].str.split(":").str[0]]).size()
              .rename("n").to_string())
        bad = dropped[dropped["reason"].isin(["unreadable", "missing"])]
        for _, r in bad.head(10).iterrows():
            print(f"  {r['reason']:10s} {r['file']}  {r['error']}")
    print("\nSample rates (ok):", df.loc[df.status == "ok", "sr"].value_counts().to_dict())
    print(f"\nManifest: {out.relative_to(utils.ROOT)}  ({int((df.status == 'ok').sum())} ok / {len(df)})")


if __name__ == "__main__":
    main()
