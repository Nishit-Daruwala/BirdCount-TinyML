"""Phase 3.4 — precompute int8 features for every clip, the parity golden set and a figure.

Usage (from birdcount/):
    python -m src.precompute_features

Outputs
  data/features/{train,val,test}.npz   X int8 [N,49,40], y int16, clip_path, use, group_id
  data/features/meta.json              frontend settings + config fingerprint (stale check)
  data/features/parity/parity_set.npz  20 test clips: int16 audio + expected int8 features
                                       (compiled into the firmware for the L3 parity test)
  reports/figures/features_per_class.png  3 example feature maps per class
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from src import utils
from src.features import N_CHANNELS, N_FRAMES, config_fingerprint, extract, frontend_uint16

N_PARITY = 20


def read_int16(path) -> np.ndarray:
    y, sr = sf.read(str(utils.ROOT / path), dtype="int16")
    assert sr == 16000 and y.ndim == 1, (path, sr, y.shape)
    return y


def main() -> None:
    cfg = utils.load_config()
    classes = utils.class_names(cfg)
    out_dir = utils.path(cfg, "features")
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(utils.path(cfg, "splits"))

    n_ch = cfg["features"]["frontend"]["num_channels"]
    overlay = bool(cfg["paths"].get("feature_suffix"))   # ablation features: no parity set / figure
    stats = {}
    t0 = time.perf_counter()
    for split in ("train", "val", "test"):
        g = sp[sp["split"] == split].reset_index(drop=True)
        X = np.empty((len(g), N_FRAMES, n_ch), np.int8)
        for i, p in enumerate(tqdm(g["clip_path"], desc=split, unit="clip")):
            X[i] = extract(read_int16(p))
        np.savez(utils.feature_file(cfg, split), X=X, y=g["label"].to_numpy(np.int16),
                 clip_path=g["clip_path"].to_numpy(str), use=g["use"].to_numpy(bool),
                 group_id=g["group_id"].to_numpy(str))
        stats[split] = {"n": int(len(g)), "min": int(X.min()), "max": int(X.max()),
                        "mean": round(float(X.mean()), 2),
                        "frac_at_-128": round(float((X == -128).mean()), 4),
                        "frac_at_127": round(float((X == 127).mean()), 6)}
    elapsed = time.perf_counter() - t0

    meta = {"config_fingerprint": config_fingerprint(cfg), "classes": classes,
            "shape": [N_FRAMES, n_ch], "dtype": "int8",
            "frontend": cfg["features"]["frontend"],
            "int8_formula": "d = max(v - 256, 0); q = min((d*256 + 384)//768 - 128, 127)",
            "model_input": "float32 x = q / 128", "stats": stats}
    utils.feature_file(cfg, "meta", ".json").write_text(json.dumps(meta, indent=2))
    if overlay:
        print(json.dumps(stats, indent=1), f"\n-> {utils.feature_file(cfg, 'train').parent} (overlay {cfg['overlay']})")
        return

    # ---- parity golden set: ~2 test clips per class, deterministic
    test = sp[sp["split"] == "test"]
    per = max(1, N_PARITY // len(classes))
    pick = test.groupby("class").sample(per, random_state=cfg["seed"])
    extra = test.drop(pick.index).sample(N_PARITY - len(pick), random_state=cfg["seed"])
    pick = pd.concat([pick, extra]).sort_values(["label", "clip_path"])
    audio = np.stack([read_int16(p) for p in pick["clip_path"]])
    u16 = np.stack([frontend_uint16(a) for a in audio])
    feats = np.stack([extract(a) for a in audio])
    pdir = out_dir / "parity"
    pdir.mkdir(exist_ok=True)
    np.savez(pdir / "parity_set.npz", audio=audio, frontend_uint16=u16, features=feats,
             label=pick["label"].to_numpy(np.int16), clip_path=pick["clip_path"].to_numpy(str))
    pick[["clip_path", "class", "label"]].to_csv(pdir / "parity_set.csv", index=False)

    # ---- figure: 3 test examples per class
    fig, axes = plt.subplots(len(classes), 3, figsize=(9, 2.0 * len(classes)))
    Xt = np.load(out_dir / "test.npz")["X"]
    yt = np.load(out_dir / "test.npz")["y"]
    rng = np.random.default_rng(cfg["seed"])
    for r, cls in enumerate(classes):
        idx = rng.choice(np.flatnonzero(yt == r), 3, replace=False)
        for c, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(Xt[i].T, origin="lower", aspect="auto", cmap="viridis", vmin=-128, vmax=127)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(cls, rotation=0, ha="right", va="center", fontsize=10)
    fig.suptitle("int8 features (TFLite Micro frontend): x = 49 frames (1 s), y = 40 channels 300-7999 Hz")
    fig.tight_layout()
    fig.savefig(utils.path(cfg, "reports") / "figures" / "features_per_class.png", dpi=90)
    plt.close(fig)

    print(json.dumps(stats, indent=1))
    print(f"\n{sum(s['n'] for s in stats.values())} clips in {elapsed:.0f} s -> {out_dir.relative_to(utils.ROOT)}")
    print(f"parity set: {len(pick)} test clips -> {pdir.relative_to(utils.ROOT)}")


if __name__ == "__main__":
    main()
