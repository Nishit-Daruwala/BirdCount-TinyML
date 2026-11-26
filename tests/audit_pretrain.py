"""Pre-training audit of everything produced in Phases 0-3.  Run: python -m tests.audit_pretrain

Prints PASS / WARN / FAIL per check and a summary. Read-only: changes nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import soundfile as sf

from src import utils

cfg = utils.load_config()
R = utils.ROOT
results: list[tuple[str, str, str]] = []


def rep(level: str, name: str, detail: str = "") -> None:
    results.append((level, name, detail))
    print(f"  {level:4s}  {name}" + (f"  --  {detail}" if detail else ""))


def section(t: str) -> None:
    print(f"\n== {t}")


# ------------------------------------------------------------------ 0. environment
section("0. Environment")
import tensorflow as tf
from importlib.metadata import version

rep("PASS" if sys.version_info[:2] == (3, 13) else "WARN", "python", sys.version.split()[0])
rep("PASS", "tensorflow", tf.__version__)
legacy = "tf_keras" in tf.keras.__name__
rep("PASS" if legacy else "FAIL", "tf.keras is legacy Keras 2 (needed by tfmot)", tf.keras.__name__)
try:
    import tensorflow_model_optimization as tfmot  # noqa: F401
    rep("PASS", "tensorflow-model-optimization", version("tensorflow-model-optimization"))
except Exception as e:
    rep("FAIL", "tensorflow-model-optimization import", str(e))
gpus = tf.config.list_physical_devices("GPU")
rep("WARN" if not gpus else "PASS", "GPU for training", "none - CPU only (fine for a ~50k-param model)" if not gpus else str(gpus))
for k in ("XC_API_KEY", "KAGGLE_API_TOKEN"):
    v = os.environ.get(k, "")
    rep("PASS" if v and not v.startswith("your_") else "WARN", f".env {k} set")
gi = (R / ".gitignore").read_text()
rep("PASS" if all(s in gi for s in (".env", "data/", ".venv/")) else "FAIL", ".gitignore covers .env, data/, .venv/")
rep("PASS" if (R / ".git").exists() else "FAIL", "git repository exists")

# ------------------------------------------------------------------ 1. config
section("1. Config")
classes = utils.class_names(cfg)
codes = [s["code"] for s in cfg["species"]]
rep("PASS" if len(set(codes)) == len(codes) == 7 else "FAIL", "7 unique species codes", ", ".join(codes))
rep("PASS" if classes[-2:] == ["noise", "unknown"] and len(classes) == 9 else "FAIL", "9 classes, noise+unknown last")
a, f = cfg["audio"], cfg["features"]
n_frames = 1 + (int(a["sample_rate"] * a["window_sec"]) - f["win_length"]) // f["hop_length"]
rep("PASS" if n_frames == f["n_frames"] == 49 else "FAIL", "49 frames from 1 s / 30 ms / 20 ms", str(n_frames))
fe = f["frontend"]
rep("PASS" if (fe["window_size_ms"] * a["sample_rate"] // 1000 == f["win_length"] and
               fe["window_step_ms"] * a["sample_rate"] // 1000 == f["hop_length"] and
               fe["num_channels"] == f["n_mels"]) else "FAIL", "frontend params == feature params")
unk_overlap = {s["scientific"] for s in cfg["species"]} & set(cfg["unknown_species"])
rep("PASS" if not unk_overlap else "FAIL", "no target species inside unknown list", str(unk_overlap or ""))

# ------------------------------------------------------------------ 2. raw data
section("2. Raw data (manifest)")
man = pd.read_csv(utils.path(cfg, "manifest"))
ok = man[man["status"] == "ok"]
missing = [p for p in ok["file"] if not (R / p).exists()]
rep("PASS" if not missing else "FAIL", f"{len(ok)} ok recordings exist on disk", f"{len(missing)} missing")
dup_md5 = ok["md5"].duplicated().sum()
rep("PASS" if dup_md5 == 0 else "FAIL", "no duplicate audio files among ok recordings", str(dup_md5))
xc_ok = ok[ok["source"] != "esc50"]
dup_ids = xc_ok["recording_id"].duplicated().sum()
rep("PASS" if dup_ids == 0 else "FAIL", "each Xeno-canto ID used once (XC vs BirdCLEF dedup)", str(dup_ids))
tgt = {s["scientific"]: s["code"] for s in cfg["species"]}
wrong_sp = xc_ok[(xc_ok["class"] != "unknown") & (xc_ok["species"].map(tgt) != xc_ok["class"])]
rep("PASS" if wrong_sp.empty else "FAIL", "target recordings: species matches class label", str(len(wrong_sp)))
unk_tgt = xc_ok[(xc_ok["class"] == "unknown") & xc_ok["species"].isin(tgt)]
rep("PASS" if unk_tgt.empty else "FAIL", "unknown recordings contain no target species", str(len(unk_tgt)))
lic_missing = xc_ok["lic"].isna().sum() + xc_ok["recordist"].isna().sum()
rep("PASS" if lic_missing == 0 else "WARN", "licence + recordist present for credits", str(lic_missing))

# ------------------------------------------------------------------ 3. clips
section("3. Clips")
clips = pd.read_csv(utils.path(cfg, "clips_csv"))
on_disk = {p.relative_to(R).as_posix() for p in utils.path(cfg, "clips").rglob("*.wav")}
listed = set(clips["clip_path"])
rep("PASS" if listed == on_disk else "FAIL", f"{len(listed)} clips in csv == wav files on disk",
    f"missing {len(listed - on_disk)}, orphans {len(on_disk - listed)}")
rep("PASS" if set(clips["recording_id"]) <= set(ok["recording_id"]) else "FAIL", "every clip comes from an ok recording")
folder_ok = (clips["clip_path"].str.split("/").str[2] == clips["class"]).all()
rep("PASS" if folder_ok else "FAIL", "clip folder == class label")
bad_fmt, hashes = [], {}
for p in clips["clip_path"]:
    info = sf.info(str(R / p))
    if not (info.samplerate == 16000 and info.channels == 1 and info.frames == 16000 and info.subtype == "PCM_16"):
        bad_fmt.append(p)
rep("PASS" if not bad_fmt else "FAIL", "all clips 16 kHz mono int16, exactly 16000 samples", f"{len(bad_fmt)} bad")

# ------------------------------------------------------------------ 4. split + leakage
section("4. Split and leakage")
sp = pd.read_csv(utils.path(cfg, "splits"))
dup_file = R / "data" / "duplicate_clips_removed.csv"
removed = set(pd.read_csv(dup_file)["clip_path"]) if dup_file.exists() else set()
rep("PASS" if set(sp["clip_path"]) == listed - removed and not (set(sp["clip_path"]) & removed) else "FAIL",
    "splits.csv covers exactly the clips minus removed duplicates", f"{len(removed)} duplicates removed")
rep("PASS" if cfg["split"]["group_by"] == "recordist" and
    (sp[sp["class"] != "noise"].groupby("recordist")["split"].nunique() == 1).all() else "FAIL",
    "grouped by recordist: no recordist in two splits")
rep("PASS" if (sp["label"] == sp["class"].map({c: i for i, c in enumerate(classes)})).all() else "FAIL",
    "label index == class order in config")
own = sp.groupby("group_id")["split"].nunique()
rep("PASS" if (own == 1).all() else "FAIL", "no recording in two splits", str(int((own > 1).sum())))
for s in ("train", "val", "test"):
    miss = set(classes) - set(sp.loc[sp["split"] == s, "class"])
    rep("PASS" if not miss else "FAIL", f"{s}: all 9 classes present", str(miss or ""))
frac = sp["split"].value_counts(normalize=True)
rep("PASS" if abs(frac["test"] - 0.15) < 0.03 and abs(frac["val"] - 0.15) < 0.03 else "WARN",
    "split proportions ~70/15/15", " / ".join(f"{k} {v:.1%}" for k, v in frac.items()))
rep("PASS" if sp.loc[sp["split"] != "train", "use"].all() else "FAIL", "val/test never subsampled")

# exact duplicate clip audio across splits (same sound uploaded twice under different IDs)
for p in sp["clip_path"]:
    hashes[p] = hashlib.md5(sf.read(str(R / p), dtype="int16")[0].tobytes()).hexdigest()
sp["h"] = sp["clip_path"].map(hashes)
cross = sp.groupby("h")["split"].nunique()
n_cross = int((cross > 1).sum())
rep("PASS" if n_cross == 0 else "FAIL", "no identical clip audio in two splits", f"{n_cross} hashes shared")

# same recording SESSION (same recordist + same location) split across train and test
meta = pd.concat([pd.read_csv(utils.path(cfg, k) / "metadata.csv") for k in ("raw_xc", "raw_birdclef", "raw_unknown")])
meta["recording_id"] = "xc_" + meta["id"].astype(str)
meta["session"] = meta["rec"].astype(str) + " | " + meta["lat"].round(2).astype(str) + "," + meta["lon"].round(2).astype(str)
birds = sp[sp["class"] != "noise"].merge(meta[["recording_id", "session"]], on="recording_id", how="left")
ses = birds.groupby(["class", "session"])["split"].agg(lambda s: set(s))
leaky = ses[ses.map(lambda s: "train" in s and ("test" in s or "val" in s))]
test_clips_in_leaky = birds[birds.set_index(["class", "session"]).index.isin(leaky.index) & (birds["split"] == "test")]
share = len(test_clips_in_leaky) / max(1, (birds["split"] == "test").sum())
rep("PASS" if share < 0.05 else "WARN", "test clips from a session (same recordist+place, same class) also in train",
    f"{len(leaky)} sessions, {share:.1%} of bird test clips")

# noise: ESC-50 groups
noise = sp[sp["class"] == "noise"]
rep("PASS" if (noise.groupby("group_id")["split"].nunique() == 1).all() else "FAIL", "ESC-50 source clips not split")

# ------------------------------------------------------------------ 5. features
section("5. Features")
from src.features import extract, load_split

try:
    feats = {s: load_split(s) for s in ("train", "val", "test")}
    rep("PASS", "features fresh (config fingerprint matches)")
except RuntimeError as e:
    feats = None
    rep("FAIL", "features fresh", str(e))
if feats:
    for s, d in feats.items():
        g = sp[sp["split"] == s]
        same = (list(d["clip_path"]) == list(g["clip_path"]) and np.array_equal(d["y"], g["label"].to_numpy()) and
                np.array_equal(d["use"], g["use"].to_numpy()))
        rep("PASS" if same and d["X"].shape == (len(g), 49, 40) and d["X"].dtype == np.int8 else "FAIL",
            f"{s}.npz aligned with splits.csv", f"{d['X'].shape}")
    bank = np.load(utils.path(cfg, "features") / "train_aug.npz")
    used = sp[(sp["split"] == "train") & sp["use"]]
    rep("PASS" if list(bank["clip_path"]) == list(used["clip_path"]) and
        np.array_equal(bank["X"][:, 0], feats["train"]["X"][feats["train"]["use"]]) else "FAIL",
        "augmented bank aligned; version 0 == clean features", f"{bank['X'].shape}")
    tr = feats["train"]
    cnt = np.bincount(tr["y"][tr["use"]], minlength=9)
    rep("PASS", "train clips used per class", ", ".join(f"{c} {n}" for c, n in zip(classes, cnt)))
    const = int((feats["train"]["X"].reshape(len(tr["X"]), -1).std(axis=1) < 1).sum())
    rep("PASS" if const == 0 else "WARN", "no constant (empty) feature maps in train", str(const))
ps = np.load(utils.path(cfg, "features") / "parity" / "parity_set.npz")
rep("PASS" if set(ps["clip_path"]) <= set(sp.loc[sp["split"] == "test", "clip_path"]) else "FAIL",
    "parity set drawn from test split only")

cw = json.loads(utils.path(cfg, "class_weights").read_text())
rep("PASS" if cw["classes"] == classes and len(cw["weights"]) == 9 else "FAIL", "class_weights.json matches classes")

# ------------------------------------------------------------------ 6. training throughput
section("6. Training data pipeline")
bank_path = utils.path(cfg, "features") / "train_aug.npz"
rep("PASS" if bank_path.exists() else "FAIL", "precomputed augmented bank exists (no live augmentation needed)",
    f"{bank_path.stat().st_size / 1e6:.0f} MB" if bank_path.exists() else "")

# ------------------------------------------------------------------ 7. manual / pending items
section("7. Pending items")
ql = utils.path(cfg, "reports") / "qc_listen.csv"
filled = pd.read_csv(ql)["verdict"].notna().sum() if ql.exists() else 0
rep("PASS" if filled >= 180 else "WARN", "QC listening sheet (plan 2.4) filled", f"{filled}/180 verdicts")
import subprocess

commits = subprocess.run(["git", "rev-list", "--all", "--count"], capture_output=True, text=True, cwd=R).stdout.strip()
rep("PASS" if commits not in ("", "0") else "WARN", "code + config committed to git (plan 0.1)", f"{commits or 0} commits")

# ------------------------------------------------------------------ summary
n = {k: sum(1 for r in results if r[0] == k) for k in ("PASS", "WARN", "FAIL")}
print(f"\nSUMMARY: {n['PASS']} pass, {n['WARN']} warn, {n['FAIL']} fail")
