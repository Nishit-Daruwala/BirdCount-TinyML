"""Phase 3 — THE feature function. Training, evaluation, L1, L2 and the parity test all use it.

    from src.features import extract
    q = extract(audio_int16)            # int8 [49, 40]
    x = to_model_input(q)               # float32 [49, 40, 1] = q / 128

Pipeline (identical to the TFLite Micro firmware):
  int16 audio (16000 samples, 1 s @ 16 kHz)
  -> TFLite Micro audio frontend: 30 ms Hann window, 20 ms stride, 512-pt FFT,
     40 mel channels 300-7999 Hz, log   (noise reduction + PCAN disabled)
     -> uint16 [49, 40]
  -> int8:  d = max(v - 256, 0);  q = min((d * 256 + 384) // 768 - 128, 127)

With noise reduction and PCAN off the frontend is STATELESS: each frame depends
only on its own 30 ms of audio (verified: a window computed fresh and the same
window inside a longer stream are identical). So features are bit-identical on
laptop and device, and a streaming device only computes the new frames per hop.
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from functools import lru_cache

import numpy as np

from src import utils

SAMPLE_RATE = 16000
N_SAMPLES = 16000
N_FRAMES = 49
N_CHANNELS = 40


@lru_cache(maxsize=1)
def _cfg() -> dict:
    return utils.load_config()


@lru_cache(maxsize=1)
def _frontend():
    import tensorflow as tf
    from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op as fe

    p = _cfg()["features"]["frontend"]
    sr = _cfg()["audio"]["sample_rate"]

    @tf.function(input_signature=[tf.TensorSpec([N_SAMPLES], tf.int16)], reduce_retracing=True)
    def run(audio):
        return fe.audio_microfrontend(
            audio, sample_rate=sr,
            window_size=p["window_size_ms"], window_step=p["window_step_ms"],
            num_channels=p["num_channels"],
            upper_band_limit=p["upper_band_limit"], lower_band_limit=p["lower_band_limit"],
            smoothing_bits=p["smoothing_bits"], even_smoothing=p["even_smoothing"],
            odd_smoothing=p["odd_smoothing"], min_signal_remaining=p["min_signal_remaining"],
            enable_pcan=p["enable_pcan"], pcan_strength=p["pcan_strength"],
            pcan_offset=p["pcan_offset"], gain_bits=p["gain_bits"],
            enable_log=p["enable_log"], scale_shift=p["scale_shift"],
            left_context=0, right_context=0, frame_stride=1, zero_padding=False,
            out_scale=1, out_type=tf.uint16)

    return run


def fit_length(audio: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    """Centre-crop or zero-pad to exactly n samples."""
    if len(audio) == n:
        return audio
    if len(audio) > n:
        s = (len(audio) - n) // 2
        return audio[s:s + n]
    out = np.zeros(n, dtype=audio.dtype)
    s = (n - len(audio)) // 2
    out[s:s + len(audio)] = audio
    return out


def float_to_int16(y: np.ndarray) -> np.ndarray:
    """float [-1, 1] -> int16, exactly as a 16-bit microphone/ADC would deliver it."""
    return np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)


def frontend_uint16(audio_int16: np.ndarray) -> np.ndarray:
    a = fit_length(np.asarray(audio_int16, dtype=np.int16))
    return _frontend()(a).numpy()


def quantize_frontend(v: np.ndarray) -> np.ndarray:
    """uint16 frontend output -> int8 with the firmware's integer formula.

    All intermediates are non-negative, so C integer division (truncation) and
    Python floor division give identical results.
    """
    f = _cfg()["features"]
    d = np.maximum(v.astype(np.int32) - f["int8_offset"], 0)
    q = (d * f["int8_mul"] + f["int8_div"] // 2) // f["int8_div"] - 128
    return np.minimum(q, 127).astype(np.int8)


def extract(audio_int16: np.ndarray) -> np.ndarray:
    """int16 audio (1 s @ 16 kHz) -> int8 features [49, 40]."""
    q = quantize_frontend(frontend_uint16(audio_int16))
    assert q.shape == (N_FRAMES, _cfg()["features"]["frontend"]["num_channels"]), q.shape
    return q


def extract_float_audio(y: np.ndarray) -> np.ndarray:
    """float [-1, 1] audio (e.g. after augmentation) -> int8 features."""
    return extract(float_to_int16(y))


def to_model_input(q: np.ndarray) -> np.ndarray:
    """int8 [..., 49, 40] -> float32 [..., 49, 40, 1] = q / 128.

    With representative data spanning [-128, 127] the int8 converter picks
    scale = 1/128, zero_point = 0, so the quantized model input equals q exactly.
    """
    return (q.astype(np.float32) / _cfg()["features"]["model_input_scale"])[..., None]


def config_fingerprint(cfg: dict) -> str:
    """Hash of the audio + feature settings that the stored features depend on."""
    import hashlib
    import json

    keys = {"audio": cfg["audio"], "features": cfg["features"]}
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:16]


def load_split(split: str) -> dict:
    """Load precomputed features; refuses features made with different audio/feature settings."""
    import json

    meta = json.loads(utils.feature_file(_cfg(), "meta", ".json").read_text())
    if meta["config_fingerprint"] != config_fingerprint(_cfg()):
        raise RuntimeError("features are stale (config.yaml audio/features changed). "
                           "Re-run: python -m src.precompute_features")
    z = np.load(utils.feature_file(_cfg(), split))
    return {k: z[k] for k in z.files}


def spec_augment(q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """SpecAugment on int8 features (train only): time and frequency masks, filled with the clip mean."""
    s = _cfg()["features"]["specaugment"]
    if rng.random() > s["p"]:
        return q
    out = q.copy()
    fill = np.int8(np.round(q.mean()))
    for _ in range(rng.integers(s["time_masks"][0], s["time_masks"][1] + 1)):
        w = int(rng.integers(1, s["max_time_width"] + 1))
        t0 = int(rng.integers(0, q.shape[0] - w + 1))
        out[t0:t0 + w, :] = fill
    for _ in range(rng.integers(s["freq_masks"][0], s["freq_masks"][1] + 1)):
        w = int(rng.integers(1, s["max_freq_width"] + 1))
        f0 = int(rng.integers(0, q.shape[1] - w + 1))
        out[:, f0:f0 + w] = fill
    return out
