"""Shared helpers: project paths, config, secrets, seeds and ffmpeg setup."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]  # .../birdcount (or the Kaggle dataset root)

# Load .env once on import so os.environ has XC_API_KEY, KAGGLE_*, TF_USE_LEGACY_KERAS
# before tensorflow or kaggle are imported anywhere. (No .env / dotenv on Kaggle: skip.)
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        base[k] = _merge(base.get(k, {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    """config.yaml, optionally deep-merged with an ablation overlay named by the
    BIRDCOUNT_OVERLAY env var (e.g. "mel32" -> configs/ablation_mel32.yaml)."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    name = os.environ.get("BIRDCOUNT_OVERLAY")
    if name:
        with open(ROOT / "configs" / f"ablation_{name}.yaml", "r", encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f))
        cfg["overlay"] = name
    return cfg


def feature_file(cfg: dict, stem: str, ext: str = ".npz", bank: bool = False) -> Path:
    """data/features/<stem><feature_suffix>[<aug_bank_suffix>]<ext>; suffixes come from ablation overlays."""
    p = cfg["paths"]
    sfx = p.get("feature_suffix", "") + (p.get("aug_bank_suffix", "") if bank else "")
    return path(cfg, "features") / f"{stem}{sfx}{ext}"


def class_names(cfg: dict) -> list[str]:
    """Model output order: species codes, then noise, unknown."""
    return [s["code"] for s in cfg["species"]] + list(cfg["extra_classes"])


def path(cfg: dict, key: str) -> Path:
    """Absolute path for an entry in config.yaml `paths`."""
    return ROOT / cfg["paths"][key]


def get_secret(name: str) -> str:
    value = os.environ.get(name, "")
    if not value or value.startswith("your_"):
        raise RuntimeError(f"{name} is not set. Put the real value in {ROOT / '.env'}")
    return value


def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def setup_ffmpeg() -> str:
    """Use the ffmpeg binary bundled in the venv (imageio-ffmpeg) for pydub/audioread."""
    import imageio_ffmpeg

    import shutil
    import sys

    # audioread/pydub look for a binary literally named "ffmpeg"; the bundled one has a
    # versioned name, so keep a copy as .venv/Scripts/ffmpeg.exe (inside the venv only).
    src = Path(imageio_ffmpeg.get_ffmpeg_exe())
    venv_bin = Path(sys.executable).parent
    exe = venv_bin / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not exe.exists():
        shutil.copy2(src, exe)
    exe = str(exe)
    os.environ["PATH"] = str(venv_bin) + os.pathsep + os.environ.get("PATH", "")
    try:
        from pydub import AudioSegment

        AudioSegment.converter = exe
    except ImportError:
        pass
    return exe
