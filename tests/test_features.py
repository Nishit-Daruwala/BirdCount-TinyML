"""Phase 3 checks — run:  python -m tests.test_features   (from birdcount/)

1. shape / dtype                          int8 [49, 40]
2. deterministic                          same audio -> same features
3. stateless (streaming parity)           window computed alone == same window inside a longer stream
4. C integer maths                        int8 formula re-implemented with C truncating division
5. model input identity                   x = q/128 quantized with scale 1/128, zp 0 gives q back
6. precomputed features == fresh extract  for random clips of every split (no stale cache)
7. parity golden set consistent           stored features == extract(stored audio)
8. SpecAugment keeps shape/dtype and masks something
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import soundfile as sf

from src import utils
from src.features import (N_CHANNELS, N_FRAMES, extract, frontend_uint16, load_split,
                          quantize_frontend, spec_augment, to_model_input)

cfg = utils.load_config()
rng = np.random.default_rng(0)
ok = lambda name: print(f"  PASS  {name}")


def c_quantize(v: np.ndarray) -> np.ndarray:
    """What the firmware does, written with C semantics (int division truncates)."""
    f = cfg["features"]
    out = np.empty(v.shape, np.int8)
    for i, x in np.ndenumerate(v.astype(np.int64)):
        d = x - f["int8_offset"]
        d = d if d > 0 else 0
        q = int((d * f["int8_mul"] + f["int8_div"] // 2) / f["int8_div"]) - 128  # trunc toward 0
        out[i] = 127 if q > 127 else q
    return out


def main() -> None:
    test = load_split("test")
    path = utils.ROOT / test["clip_path"][0]
    a, _ = sf.read(str(path), dtype="int16")

    q = extract(a)
    assert q.shape == (N_FRAMES, N_CHANNELS) and q.dtype == np.int8; ok("shape/dtype int8 [49, 40]")
    assert np.array_equal(q, extract(a.copy())); ok("deterministic")

    # stateless: put the clip after 1 s of other audio, take the matching frames
    other, _ = sf.read(str(utils.ROOT / test["clip_path"][100]), dtype="int16")
    stream = np.concatenate([other, a, other[:160]])  # 16000 = 50 * 320 -> frame 50 starts at the clip
    import tensorflow as tf
    from src.features import _frontend  # noqa: F401  (same op, longer input)
    from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op as fe
    p = cfg["features"]["frontend"]
    u_stream = fe.audio_microfrontend(
        tf.constant(stream), sample_rate=16000, window_size=p["window_size_ms"],
        window_step=p["window_step_ms"], num_channels=p["num_channels"],
        upper_band_limit=p["upper_band_limit"], lower_band_limit=p["lower_band_limit"],
        min_signal_remaining=p["min_signal_remaining"], enable_pcan=p["enable_pcan"],
        out_scale=1, out_type=tf.uint16).numpy()
    assert np.array_equal(u_stream[50:50 + N_FRAMES], frontend_uint16(a)); ok("stateless: window alone == window in stream")

    u = np.concatenate([frontend_uint16(sf.read(str(utils.ROOT / test["clip_path"][i]), dtype="int16")[0])
                        for i in rng.choice(len(test["X"]), 30, replace=False)])
    u = np.concatenate([u, np.array([[0, 255, 256, 257, 258, 259, 1023, 1024, 2000, 65535] * 4])])
    assert np.array_equal(quantize_frontend(u), c_quantize(u)); ok("int8 formula == C integer maths (incl. edge values)")

    x = to_model_input(q)
    assert x.shape == (N_FRAMES, N_CHANNELS, 1) and x.dtype == np.float32
    assert np.array_equal(np.clip(np.round(x[..., 0] * 128), -128, 127).astype(np.int8), q); ok("model input x = q/128 round-trips to q")

    for split in ("train", "val", "test"):
        d = load_split(split)
        for i in rng.choice(len(d["X"]), 25, replace=False):
            y, _ = sf.read(str(utils.ROOT / d["clip_path"][i]), dtype="int16")
            assert np.array_equal(d["X"][i], extract(y)), (split, d["clip_path"][i])
    ok("precomputed features == fresh extract (75 random clips, all splits)")

    ps = np.load(utils.path(cfg, "features") / "parity" / "parity_set.npz")
    assert all(np.array_equal(ps["features"][i], extract(ps["audio"][i])) for i in range(len(ps["audio"])))
    assert len(set(ps["label"].tolist())) == len(utils.class_names(cfg)); ok(f"parity golden set ({len(ps['audio'])} clips, all classes)")

    masked = [spec_augment(q, rng) for _ in range(50)]
    assert all(m.shape == q.shape and m.dtype == np.int8 for m in masked)
    assert any(not np.array_equal(m, q) for m in masked); ok("SpecAugment shape/dtype and masking")
    print("\nall feature checks passed")


if __name__ == "__main__":
    main()
