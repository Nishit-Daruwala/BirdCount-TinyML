"""Phase 2.7 — on-the-fly waveform augmentation for the TRAIN split only.

Used by the training pipeline (Phase 4), applied to the int16/float 1 s clip BEFORE
feature extraction. SpecAugment (time/frequency masks) works on features and lives
with the feature code (Phase 3).

    from src.augment import build_augmenter
    aug = build_augmenter(cfg, splits_df)          # background noise = train noise clips only
    y_aug = aug(samples=y, sample_rate=16000)      # float32 in [-1, 1]

Background noise comes ONLY from train-split noise clips, so no val/test audio
leaks into training through augmentation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from audiomentations import (AddBackgroundNoise, AddGaussianSNR, Compose, Gain,
                             LowPassFilter, PitchShift, Shift)

from src import utils


def train_noise_paths(splits: pd.DataFrame) -> list[str]:
    g = splits[(splits["split"] == "train") & (splits["class"] == "noise")]
    return [str(utils.ROOT / p) for p in g["clip_path"]]


def build_augmenter(cfg: dict, splits: pd.DataFrame) -> Compose:
    a = cfg["augment"]
    snr_lo, snr_hi = a["bg_noise_snr_db"]
    return Compose([
        AddBackgroundNoise(sounds_path=train_noise_paths(splits), min_snr_db=snr_lo,
                           max_snr_db=snr_hi, p=a["bg_noise_p"]),
        Shift(min_shift=-a["shift_sec"], max_shift=a["shift_sec"], shift_unit="seconds",
              rollover=True, p=a["shift_p"]),
        Gain(min_gain_db=-a["gain_db"], max_gain_db=a["gain_db"], p=a["gain_p"]),
        PitchShift(min_semitones=-a["pitch_semitones"], max_semitones=a["pitch_semitones"],
                   p=a["pitch_p"]),
        Compose([  # cheap MEMS microphone: band-limited + a little hiss
            LowPassFilter(min_cutoff_freq=a["mic_lowpass_hz"], max_cutoff_freq=a["mic_lowpass_hz"], p=1.0),
            AddGaussianSNR(min_snr_db=30.0, max_snr_db=45.0, p=1.0),
        ], p=a["mic_p"]),
    ])


def augment_clip(aug: Compose, y: np.ndarray, sr: int) -> np.ndarray:
    """float32 in, float32 out, clipped to [-1, 1] (as the int16 device input would be)."""
    out = aug(samples=y.astype(np.float32), sample_rate=sr)
    return np.clip(out, -1.0, 1.0).astype(np.float32)
