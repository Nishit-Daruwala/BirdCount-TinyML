"""Shared audio helpers: load + standardise (Phase 2.1). Used by every stage that reads audio."""
from __future__ import annotations

import warnings
from functools import lru_cache

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from src import utils


@lru_cache(maxsize=8)
def _highpass_sos(cutoff_hz: float, sr: int):
    return butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")


def load_mono(path, sr: int) -> np.ndarray:
    """Decode any format -> mono float32 at `sr` (soxr high-quality resampling)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            y, native = sf.read(str(path), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
        except Exception:
            utils.setup_ffmpeg()
            y, native = librosa.load(str(path), sr=None, mono=True)
    if native != sr:
        y = librosa.resample(y, orig_sr=native, target_sr=sr, res_type="soxr_hq")
    return np.ascontiguousarray(y, dtype=np.float32)


def highpass(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    if len(y) < 30:  # sosfiltfilt needs some padding room
        return y
    return sosfiltfilt(_highpass_sos(float(cutoff_hz), sr), y).astype(np.float32)


def peak_normalise(y: np.ndarray, peak_dbfs: float) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak < 1e-8:
        return y
    return (y * (10 ** (peak_dbfs / 20) / peak)).astype(np.float32)


def trim_edges(y: np.ndarray, sr: int, trim_sec: float, keep_min_sec: float = 1.5) -> np.ndarray:
    """Drop recordist speech at start/end; trims less on short recordings."""
    dur = len(y) / sr
    t = min(trim_sec, max(0.0, (dur - keep_min_sec) / 2))
    n = int(round(t * sr))
    return y[n: len(y) - n] if n else y


def standardise(path, cfg: dict, trim: bool) -> np.ndarray:
    """Plan 2.1 + 2.2: mono 16 kHz -> high-pass 300 Hz -> (edge trim) -> peak -1 dBFS."""
    a = cfg["audio"]
    sr = a["sample_rate"]
    y = load_mono(path, sr)
    y = highpass(y, sr, a["highpass_hz"])
    if trim:
        y = trim_edges(y, sr, a["trim_edges_sec"])
    return peak_normalise(y, a["peak_dbfs"])


def to_int16(y: np.ndarray) -> np.ndarray:
    return np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16)
