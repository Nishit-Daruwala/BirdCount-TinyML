"""Phase 4 prep — precompute K augmented feature versions of every used TRAIN clip.

Usage (from birdcount/):
    python -m src.make_aug_bank            # K from config (train.aug_versions)

Why: waveform augmentation + frontend costs ~33 ms/clip on one core, i.e. ~6.6 h per
60-epoch run if done live. Precomputing K versions in parallel takes minutes; training
then draws a random version per clip per epoch and adds SpecAugment live (cheap).

Output: data/features/train_aug.npz
  X    int8 [N, K+1, 49, 40]   version 0 = clean, 1..K = augmented
  y    int16 [N]; clip_path [N]
"""
from __future__ import annotations

import json
import random
import time

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from src import utils


def work(chunk_id: int, paths: list[str], k: int, seed: int) -> np.ndarray:
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from src.augment import augment_clip, build_augmenter
    from src.features import extract, extract_float_audio

    cfg = utils.load_config()
    sp = pd.read_csv(utils.path(cfg, "splits"))
    aug = build_augmenter(cfg, sp)
    random.seed(seed + chunk_id)       # audiomentations uses both RNGs
    np.random.seed(seed + chunk_id)
    out = np.empty((len(paths), k + 1, 49, cfg["features"]["frontend"]["num_channels"]), np.int8)
    for i, p in enumerate(paths):
        y16, _ = sf.read(str(utils.ROOT / p), dtype="int16")
        out[i, 0] = extract(y16)
        y = y16.astype(np.float32) / 32768.0
        for j in range(1, k + 1):
            out[i, j] = extract_float_audio(augment_clip(aug, y, 16000))
    return out


def main() -> None:
    cfg = utils.load_config()
    k = int(cfg["train"]["aug_versions"])
    sp = pd.read_csv(utils.path(cfg, "splits"))
    tr = sp[(sp["split"] == "train") & sp["use"]].reset_index(drop=True)
    paths = tr["clip_path"].tolist()
    n_jobs = max(1, (__import__("os").cpu_count() or 2) - 1)
    chunks = np.array_split(np.arange(len(paths)), n_jobs * 4)
    print(f"{len(paths)} train clips x {k} augmented versions on {n_jobs} workers ...")
    t = time.perf_counter()
    parts = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(work)(ci, [paths[i] for i in idx], k, cfg["seed"]) for ci, idx in enumerate(chunks))
    X = np.concatenate(parts)
    out = utils.feature_file(cfg, "train_aug", bank=True)
    np.savez(out, X=X, y=tr["label"].to_numpy(np.int16), clip_path=np.array(paths, dtype=str))
    meta = utils.feature_file(cfg, "meta", ".json")
    m = json.loads(meta.read_text())
    m[out.stem] = {"n": len(paths), "versions": k + 1, "seed": cfg["seed"], "augment": cfg["augment"]}
    meta.write_text(json.dumps(m, indent=2))
    changed = float(np.mean(X[:, 1:] != X[:, :1]))
    print(f"done in {(time.perf_counter() - t) / 60:.1f} min -> {out.relative_to(utils.ROOT)} "
          f"{X.shape} {X.nbytes / 1e6:.0f} MB; {changed:.0%} of augmented values differ from clean")


if __name__ == "__main__":
    main()
