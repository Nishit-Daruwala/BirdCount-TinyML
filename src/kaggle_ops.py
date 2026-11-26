"""Drive Kaggle from here with the Kaggle CLI: private dataset + GPU training kernel.

Usage (from birdcount/):
    python -m src.kaggle_ops stage                 # assemble data/kaggle_upload/{dataset,kernel}
    python -m src.kaggle_ops upload                # create (first time) or version the PRIVATE dataset
    python -m src.kaggle_ops push --plan all       # push + start the GPU kernel
    python -m src.kaggle_ops status                # kernel status
    python -m src.kaggle_ops fetch                 # download kernel output -> runs/kaggle/

Only derived int8 features + code are uploaded (no raw audio; Xeno-canto licences
forbid redistribution). Dataset and kernel are PRIVATE.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from src import utils

DATASET_SLUG = "birdcount-features"
KERNEL_SLUG = "birdcount-training"
STAGE = utils.ROOT / "data" / "kaggle_upload"
SRC_FILES = ["__init__.py", "utils.py", "features.py", "models.py", "train.py"]


def kaggle(*args: str, check: bool = True) -> str:
    exe = os.path.join(os.path.dirname(sys.executable), "kaggle.exe" if os.name == "nt" else "kaggle")
    p = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    out = ((p.stdout or "") + (p.stderr or "")).strip()
    if check and p.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def username() -> str:
    for line in kaggle("kernels", "list", "--mine", "--page-size", "1").splitlines()[2:]:
        ref = line.split()[0]
        if "/" in ref:
            return ref.split("/")[0]
    raise SystemExit("could not determine Kaggle username")


def stage() -> None:
    cfg = utils.load_config()
    user = username()
    ds, kn = STAGE / "dataset", STAGE / "kernel"
    shutil.rmtree(STAGE, ignore_errors=True)
    (ds / "src").mkdir(parents=True)
    (ds / "features").mkdir()
    kn.mkdir(parents=True)

    shutil.copy(utils.ROOT / "config.yaml", ds / "config.yaml")
    for f in SRC_FILES:
        shutil.copy(utils.ROOT / "src" / f, ds / "src" / f)
    fdir = utils.path(cfg, "features")
    for pat in ("train_aug*.npz", "val*.npz", "test*.npz", "meta*.json"):   # incl. ablation variants
        for f in fdir.glob(pat):
            shutil.copy(f, ds / "features" / f.name)
    (ds / "configs").mkdir()
    for f in (utils.ROOT / "configs").glob("ablation_*.yaml"):
        shutil.copy(f, ds / "configs" / f.name)
    shutil.copy(utils.path(cfg, "class_weights"), ds / "class_weights.json")
    (ds / "dataset-metadata.json").write_text(json.dumps({
        "title": "BirdCount features (private)", "id": f"{user}/{DATASET_SLUG}",
        "licenses": [{"name": "other"}],
        "description": "Derived int8 log-mel features + code for the BirdCount TinyML project. "
                       "Private: source audio is Xeno-canto / BirdCLEF / ESC-50 under their own licences.",
    }, indent=2))

    shutil.copy(utils.ROOT / "kaggle" / "run_training.py", kn / "run_training.py")
    size = sum(p.stat().st_size for p in ds.rglob("*") if p.is_file()) / 1e6
    print(f"staged {STAGE.relative_to(utils.ROOT)} for {user}: dataset {size:.0f} MB")


def upload() -> None:
    ds = STAGE / "dataset"
    meta = json.loads((ds / "dataset-metadata.json").read_text())
    exists = DATASET_SLUG in kaggle("datasets", "list", "--mine", check=False)
    if exists:
        print(kaggle("datasets", "version", "-p", str(ds), "-m", "update features/code", "--dir-mode", "zip"))
    else:
        print(kaggle("datasets", "create", "-p", str(ds), "--dir-mode", "zip"))  # private by default
    print("dataset:", meta["id"])


def push(plan: str) -> None:
    user = username()
    kn = STAGE / "kernel"
    code = (utils.ROOT / "kaggle" / "run_training.py").read_text().replace("__PLAN__", plan)
    (kn / "run_training.py").write_text(code)
    (kn / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{KERNEL_SLUG}", "title": KERNEL_SLUG, "code_file": "run_training.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET_SLUG}"], "competition_sources": [], "kernel_sources": [],
    }, indent=2))
    print(kaggle("kernels", "push", "-p", str(kn)))


def status() -> None:
    print(kaggle("kernels", "status", f"{username()}/{KERNEL_SLUG}"))


def fetch(dest: str = "kaggle") -> None:
    out = utils.ROOT / "runs" / dest
    out.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", f"{username()}/{KERNEL_SLUG}", "-p", str(out), "--force"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage", "upload", "push", "status", "fetch"])
    ap.add_argument("--plan", default="all", choices=["all", "sanity", "tiny", "ref", "sweep", "round3", "ablation"])
    ap.add_argument("--dest", default="kaggle", help="fetch into runs/<dest>")
    a = ap.parse_args()
    {"stage": stage, "upload": upload, "status": status,
     "fetch": lambda: fetch(a.dest)}.get(a.cmd, lambda: push(a.plan))()


if __name__ == "__main__":
    main()
