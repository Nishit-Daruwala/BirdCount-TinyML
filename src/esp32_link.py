"""BirdCount on a plain ESP32 with the laptop microphone (hardware-in-the-loop).

The laptop only moves audio: it streams 16 kHz int16 samples to the ESP32 over USB.
The ESP32 runs the TinyML part (frontend -> int8 features -> int8 model -> counting)
and sends results back. Firmware: firmware/birdcount_esp32/birdcount_esp32.ino.

    python -m src.esp32_link ports                         # find the ESP32's COM port
    python -m src.esp32_link build                         # compile the firmware
    python -m src.esp32_link build --upload --port COM6    # compile + flash
    python -m src.esp32_link build --fast --upload --port COM6   # same model, real-time firmware
    python -m src.esp32_link info --port COM6              # memory / arena report
    python -m src.esp32_link parity --port COM6 --n 450    # device vs laptop on test clips
    python -m src.esp32_link parity --port COM6 --mode features --n 0   # model only, all clips
    python -m src.esp32_link stream --port COM6 --scape busy_afternoon --minutes 5
    python -m src.esp32_link live --port COM6              # laptop mic -> ESP32, live counts

Results go to reports/esp32/.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src import utils

BAUD = 921600
FQBN = "esp32:esp32:esp32:UploadSpeed=230400"   # "ESP32 Dev Module"; faster uploads failed on our DevKit V1
SKETCH = utils.ROOT / "firmware" / "birdcount_esp32"            # library kernels, 3.04 s per window
SKETCH_FAST = utils.ROOT / "firmware" / "birdcount_esp32_fast"  # same model, fast kernels, 0.22 s per window
BUILD = utils.ROOT / "firmware" / "build"
OUT = utils.ROOT / "reports" / "esp32"


# ------------------------------------------------------------------ serial protocol
def fnv1a(b: bytes) -> int:
    h = 2166136261
    for x in b:
        h = ((h ^ x) * 16777619) & 0xFFFFFFFF
    return h


class Esp32:
    """Binary packets to the board, text lines back (see the .ino header)."""

    def __init__(self, port: str, baud: int = BAUD, boot_wait: float = 8.0):
        import serial

        self.ser = serial.Serial(port, baud, timeout=0.05)   # opening resets a DevKit (DTR/RTS)
        self.timeout = 10.0                                  # seconds to wait for a reply line
        self.rx = b""
        self.nudge = False
        self.events: list[tuple[float, str, float]] = []
        self.info = self._wait_ready(boot_wait)

    def _wait_ready(self, wait: float) -> dict:
        self.timeout = 0.5
        end = time.time() + wait
        try:
            while time.time() < end:
                line = self.readline(timeout_ok=True)      # boot ROM text at 115200 shows up as junk: ignored
                if line.startswith("I ready"):
                    return self._parse_info(line)
                if line.startswith("X "):
                    raise RuntimeError(f"ESP32 error at boot: {line[2:]}")
        finally:
            self.timeout, self.nudge = 10.0, True
        self.flush_input()
        self.send("P")                                     # no reset on open: ask directly
        return self._parse_info(self.expect("I"))

    @staticmethod
    def _parse_info(line: str) -> dict:
        kv = dict(t.split("=", 1) for t in line.split()[2:] if "=" in t)
        return {k: int(v) for k, v in kv.items()}

    def close(self) -> None:
        self.ser.close()

    def readline(self, timeout_ok: bool = False) -> str:
        end = time.time() + self.timeout
        quiet = time.time()
        while b"\n" not in self.rx:
            got = self.ser.read(self.ser.in_waiting or 1)
            now = time.time()
            if got:
                self.rx += got
                quiet = now
            elif now > end:
                if timeout_ok:
                    return ""
                raise TimeoutError("no reply from the ESP32 (wrong port, or firmware not flashed?)")
            elif self.nudge and now - quiet > 0.3:
                # The CP2102 USB chip holds back a reply of exactly 64 bytes (a full USB packet) until
                # the board sends more. A ping makes it answer with an "I" line, which callers skip.
                self.send("P")
                quiet = now
        raw, self.rx = self.rx.split(b"\n", 1)
        return raw.decode("ascii", "replace").strip()

    def flush_input(self) -> None:
        self.ser.reset_input_buffer()
        self.rx = b""

    def pending(self) -> bool:
        """True if a complete line can be read without waiting."""
        if self.ser.in_waiting:
            self.rx += self.ser.read(self.ser.in_waiting)
        return b"\n" in self.rx

    def send(self, kind: str, payload: bytes = b"") -> None:
        self.ser.write(b"BC" + kind.encode() + struct.pack("<H", len(payload)) + payload
                       + bytes([sum(payload) & 0xFF]))

    def expect(self, *prefixes: str, on_line=None) -> str:
        """Read lines until one starts with a prefix; W/E lines go to on_line."""
        while True:
            line = self.readline()
            if not line:
                continue
            tag = line.split(" ", 1)[0]
            if tag in prefixes:
                return line
            if tag == "X":
                raise RuntimeError(f"ESP32 error: {line[2:]}")
            if tag in ("W", "E") and on_line:
                on_line(line)

    # one request each
    def clip(self, audio: np.ndarray) -> tuple[int, np.ndarray, int, int]:
        self.send("C", np.asarray(audio, "<i2").tobytes())
        p = self.expect("C").split()
        return int(p[1], 16), np.array(p[2:11], np.int8), int(p[11]), int(p[12])

    def features(self, q: np.ndarray) -> tuple[np.ndarray, int]:
        self.send("F", np.asarray(q, np.int8).tobytes())
        p = self.expect("F").split()
        return np.array(p[1:10], np.int8), int(p[10])

    def reset(self) -> None:
        self.send("R")
        self.expect("K")

    def audio(self, chunk: np.ndarray, on_line) -> None:
        self.send("A", np.asarray(chunk, "<i2").tobytes())
        self.expect("K", on_line=on_line)


def parse_w(line: str) -> dict:
    p = line.split()
    return {"t": int(p[1]) / 1000, "top": p[2], "scores": np.array(p[3:12], np.int8),
            "frontend_us": int(p[12]), "model_us": int(p[13])}


def parse_e(line: str) -> tuple[float, str, float]:
    p = line.split()
    return int(p[1]) / 1000, p[2], float(p[3])


# ------------------------------------------------------------------ laptop reference (int8, same model)
class Reference:
    def __init__(self, cfg: dict):
        from src.stream_sim import Int8Model

        self.m = Int8Model((utils.ROOT / cfg["deploy"]["int8_tflite"]).read_bytes())

    def scores(self, q: np.ndarray) -> np.ndarray:
        self.m(q)                                           # runs the interpreter
        return self.m.it.get_tensor(self.m.out["index"])[0].astype(np.int8)


def stats(us: list[int]) -> dict:
    a = np.asarray(us, float) / 1000
    return {"mean_ms": round(float(a.mean()), 2), "p95_ms": round(float(np.percentile(a, 95)), 2),
            "max_ms": round(float(a.max()), 2)}


# ------------------------------------------------------------------ commands
def cmd_ports(_a) -> None:
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    for p in ports:
        hint = "  <- probably the ESP32" if any(k in (p.description + p.hwid).upper()
                                                 for k in ("CP210", "CH340", "CH910", "USB-SERIAL", "UART")) else ""
        print(f"{p.device:8s} {p.description}{hint}")
    if not ports:
        print("no serial ports: plug the ESP32 in with a DATA usb cable (and install the CP210x/CH340 driver)")


def arduino_cli() -> tuple[str, list[str]]:
    exe = shutil.which("arduino-cli") or r"C:\Program Files\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
    if not Path(exe).exists():
        sys.exit("arduino-cli not found: install the Arduino IDE 2 or put arduino-cli on PATH")
    cfg = Path.home() / ".arduinoIDE" / "arduino-cli.yaml"   # the IDE's own settings (ESP32 core, libraries)
    return exe, (["--config-file", str(cfg)] if cfg.exists() else [])


def cmd_build(a) -> None:
    exe, conf = arduino_cli()
    cmd = [exe, "compile", *conf, "--fqbn", FQBN, "--build-path", str(BUILD / ("esp32_fast" if a.fast else "esp32")),
           str(SKETCH_FAST if a.fast else SKETCH)]
    if a.upload:
        if not a.port:
            sys.exit("--upload needs --port (see: python -m src.esp32_link ports)")
        cmd += ["--upload", "-p", a.port]
    print(" ".join(cmd))
    r = subprocess.run(cmd, text=True, capture_output=True)
    out = (r.stdout + r.stderr).splitlines()
    ours = [ln for ln in out if "birdcount_esp32" in ln and ("error" in ln or "warning" in ln)]
    print("\n".join(ours + [ln for ln in out if ln.startswith(("Sketch uses", "Global variables"))
                            or "Hash of data verified" in ln or "Hard resetting" in ln]))
    if r.returncode:
        print("\n".join(out[-30:]))
        sys.exit(r.returncode)
    size = next((ln for ln in out if ln.startswith("Sketch uses")), "")
    ram = next((ln for ln in out if ln.startswith("Global variables")), "")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "build.json").write_text(json.dumps({"fqbn": FQBN, "flash": size, "static_ram": ram}, indent=2))


def cmd_info(a) -> None:
    dev = Esp32(a.port)
    print(json.dumps(dev.info, indent=2))
    dev.close()


def cmd_parity(a) -> None:
    import pandas as pd
    import soundfile as sf
    from sklearn.metrics import accuracy_score, f1_score

    from src.features import extract, load_split

    cfg = utils.load_config()
    classes = utils.class_names(cfg)
    test = load_split("test")
    y = test["y"].astype(int)
    paths = np.asarray(test["clip_path"]).astype(str)
    idx = np.arange(len(y))
    if a.n:                                                    # stratified subset
        rng = np.random.default_rng(a.seed)
        per = max(1, a.n // len(classes))
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), min(per, (y == c).sum()), replace=False)
                                      for c in range(len(classes))]))
    ref = Reference(cfg)
    dev = Esp32(a.port)
    print(f"ESP32: {dev.info}  ·  {len(idx)} test clips, mode={a.mode}")
    rows, t0 = [], time.time()
    for k, i in enumerate(idx):
        if a.mode == "audio":
            audio = sf.read(utils.ROOT / paths[i], dtype="int16")[0]
            q = extract(audio)
            h_dev, s_dev, fe_us, m_us = dev.clip(audio)
            feat_ok = h_dev == fnv1a(q.astype(np.int8).tobytes())
        else:
            q = test["X"][i]
            s_dev, m_us = dev.features(q)
            fe_us, feat_ok = 0, True
        s_ref = ref.scores(q)
        rows.append({"clip_path": paths[i], "true": classes[y[i]], "dev_pred": classes[int(s_dev.argmax())],
                     "ref_pred": classes[int(s_ref.argmax())], "features_equal": bool(feat_ok),
                     "scores_equal": bool((s_dev == s_ref).all()),
                     "max_score_diff": int(np.abs(s_dev.astype(int) - s_ref.astype(int)).max()),
                     "frontend_us": fe_us, "model_us": m_us})
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(idx)}  {time.time() - t0:.0f}s")
    dev.close()

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"parity_{a.mode}.csv", index=False)
    lab = {c: i for i, c in enumerate(classes)}
    yt, yd, yr = (df[c].map(lab).to_numpy() for c in ("true", "dev_pred", "ref_pred"))
    res = {
        "mode": a.mode, "n_clips": len(df), "board": dev.info,
        "features_bit_exact": float(df["features_equal"].mean()),
        "scores_bit_exact": float(df["scores_equal"].mean()),
        "max_score_diff": int(df["max_score_diff"].max()),
        "top1_agreement": float((yd == yr).mean()),
        "device": {"accuracy": float(accuracy_score(yt, yd)),
                   "macro_f1": float(f1_score(yt, yd, average="macro", labels=range(len(classes))))},
        "laptop": {"accuracy": float(accuracy_score(yt, yr)),
                   "macro_f1": float(f1_score(yt, yr, average="macro", labels=range(len(classes))))},
        "model_latency": stats(df["model_us"].tolist()),
        "wall_s": round(time.time() - t0, 1),
    }
    if a.mode == "audio":
        res["frontend_latency"] = stats(df["frontend_us"].tolist())
        res["total_latency_mean_ms"] = round(res["frontend_latency"]["mean_ms"] + res["model_latency"]["mean_ms"], 2)
    (OUT / f"parity_{a.mode}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def cmd_stream(a) -> None:
    import pandas as pd
    import soundfile as sf

    from src.stream_sim import count_events, match, run_device

    cfg = utils.load_config()
    classes = utils.class_names(cfg)
    d = utils.path(cfg, "soundscapes") / "test"
    audio, sr = sf.read(d / f"{a.scape}.wav", dtype="int16")
    audio = audio[: int(a.minutes * 60 * sr)]
    truth = pd.read_csv(d / f"{a.scape}_truth.csv")
    truth = truth[truth["onset_s"] < len(audio) / sr]
    tj = json.loads((utils.path(cfg, "reports") / "l2_thresholds.json").read_text())
    cfg["stream"]["smooth_windows"] = tj["smooth_windows"]
    thr = np.array(tj["thresholds"])
    skip = {classes.index("noise"), classes.index("unknown")}
    targets = [i for i in range(len(classes)) if i not in skip]

    dev = Esp32(a.port)
    dev.reset()
    wins, evs = [], []

    def on_line(line):
        if line[0] == "W":
            wins.append(parse_w(line))
        else:
            evs.append(parse_e(line))

    chunk, t0 = cfg["stream"]["chunk_samples"], time.time()
    for pos in range(0, len(audio), chunk):
        dev.audio(audio[pos:pos + chunk], on_line)
        if pos and pos % (sr * 60) < chunk:
            print(f"  {pos / sr / 60:.0f}/{a.minutes:g} min  {time.time() - t0:.0f}s  {len(evs)} events")
    dev.close()

    # laptop reference on the same audio, same rules
    ref = Reference(cfg)
    cfg["stream"]["est_latency_ms"] = 0
    times, probs, _ = run_device(audio, ref.m, cfg)
    ref_q = np.clip(np.round(probs / ref.m.s_out + ref.m.z_out), -128, 127).astype(np.int8)
    n = min(len(wins), len(times))
    dev_q = np.stack([w["scores"] for w in wins[:n]])
    ref_dets = count_events(times, probs, thr, cfg, skip)
    dev_dets = [(t, classes.index(c), s) for t, c, s in evs]

    def score(dets):
        m = match(dets, truth, classes, targets, cfg["stream"]["match_tol_sec"])
        tp, fp, fn = (sum(v[k] for v in m.values()) for k in ("tp", "fp", "fn"))
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return {"events": tp + fp, "true_calls": tp + fn, "precision": round(p, 3), "recall": round(r, 3),
                "f1": round(2 * p * r / max(p + r, 1e-9), 3)}

    res = {
        "scape": a.scape, "minutes": a.minutes, "windows_device": len(wins), "windows_laptop": len(times),
        "window_times_equal": bool(np.allclose([w["t"] for w in wins[:n]], times[:n])),
        "window_scores_bit_exact": float((dev_q == ref_q[:n]).all(1).mean()),
        "events_identical": [(round(t, 2), c) for t, c, _ in dev_dets] == [(round(t, 2), c) for t, c, _ in ref_dets],
        "device_vs_truth": score(dev_dets), "laptop_vs_truth": score(ref_dets),
        "frontend_latency": stats([w["frontend_us"] for w in wins]),
        "model_latency": stats([w["model_us"] for w in wins]),
        "wall_s": round(time.time() - t0, 1), "audio_s": round(len(audio) / sr, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"time_s": t, "species": c, "score": s} for t, c, s in evs]).to_csv(
        OUT / f"stream_{a.scape}_events.csv", index=False)
    (OUT / f"stream_{a.scape}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


class Resampler:
    """Stateful 48 kHz -> 16 kHz (low-pass + keep every 3rd sample) for mics without 16 kHz."""

    def __init__(self, sr_in: int):
        from scipy.signal import butter, sosfilt_zi

        self.k = sr_in // 16000
        self.sos = butter(8, 7600, fs=sr_in, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0
        self.phase = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import sosfilt

        y, self.zi = sosfilt(self.sos, x.astype(np.float64), zi=self.zi)
        out = y[self.phase::self.k]
        self.phase = (self.phase - len(x)) % self.k
        return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def cmd_live(a) -> None:
    import sounddevice as sd

    cfg = utils.load_config()
    names = {s["code"]: s["english"] for s in cfg["species"]}
    labels = utils.class_names(cfg)
    chunk = cfg["stream"]["chunk_samples"]
    recorded: list[np.ndarray] = []
    q: queue.Queue = queue.Queue()

    sr_in, resample = 16000, None
    try:
        sd.check_input_settings(device=a.mic, samplerate=16000, channels=1, dtype="int16")
    except Exception:
        sr_in = 48000
        resample = Resampler(sr_in)
        print("microphone has no 16 kHz mode: recording at 48 kHz and resampling on the laptop")

    def callback(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    dev = Esp32(a.port)
    dev.reset()
    mic = sd.query_devices(a.mic, kind="input")["name"]
    print(f"ESP32 ready ({dev.info.get('used', '?')} B arena used) · mic: {mic}")
    print("Listening... play bird calls near the laptop. Ctrl+C to stop.\n")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / f"live_{stamp}.csv", "w", encoding="utf-8")
    log.write("wall_time,stream_s,species,score\n")
    counts: dict[str, int] = {}
    lat: list[int] = []
    t_start, last_meter = time.time(), 0.0
    buf = np.zeros(0, np.int16)
    level = [-100.0]
    dropped, shown, glitches = [0], [0.0], [0]
    waiting = 0                            # chunks sent but not yet acknowledged

    def ahead_ok() -> bool:
        return bool(lat) and np.mean(lat[-5:]) < 400_000     # real-time firmware

    def collect(until: int) -> None:
        """Handle replies; wait until at most `until` chunks are unacknowledged."""
        nonlocal waiting
        end = time.time() + (1.5 if ahead_ok() else 10)
        while waiting > until or dev.pending():
            if time.time() > end:
                raise TimeoutError("an audio chunk was lost on the USB link")
            line = dev.readline()
            if line.startswith("K"):
                waiting = max(0, waiting - 1)
            elif line[:2] in ("W ", "E "):
                on_line(line)
            elif line.startswith("X "):
                raise RuntimeError(line[2:])


    def on_line(line):
        if line[0] == "W":
            w = parse_w(line)
            lat.append(w["frontend_us"] + w["model_us"])
            bird = w["top"] not in ("noise", "unknown")
            if a.verbose and (bird or time.time() - shown[0] > 2):      # every bird guess, else one line per 2 s
                shown[0] = time.time()
                p = (w["scores"].astype(float) + 128) / 256
                top3 = "  ".join(f"{labels[i]:7s} {100 * p[i]:3.0f}%" for i in np.argsort(-p)[:3])
                print(f"  {datetime.now():%H:%M:%S}  ESP32 hears: {top3}   (mic {level[0]:5.1f} dBFS)")
            return
        t, c, s = parse_e(line)
        counts[c] = counts.get(c, 0) + 1
        now = datetime.now().strftime("%H:%M:%S")
        print(f"[{now}]  {names.get(c, c):22s} score {s:.2f}   (total {counts[c]})")
        log.write(f"{now},{t:.2f},{c},{s:.3f}\n")
        log.flush()

    try:
        with sd.InputStream(device=a.mic, samplerate=sr_in, channels=1, dtype="int16",
                            blocksize=chunk * (sr_in // 16000), callback=callback):
            while a.minutes <= 0 or time.time() - t_start < a.minutes * 60:
                x = q.get()
                x = resample(x) if resample else x
                if a.save_audio:
                    recorded.append(x)
                buf = np.concatenate([buf, x])
                try:
                    # Fast firmware: send ahead while the ESP32 computes (its serial buffer holds 1 s).
                    # Slow firmware (3 s per window): one chunk at a time, so old sound never piles up.
                    ahead = 16 if ahead_ok() else 0
                    if len(buf) + q.qsize() * chunk > int(1.5 * 16000):
                        # The board fell behind: drop stale audio, tell it how much was skipped,
                        # and send only the newest second.
                        collect(0)
                        while not q.empty():
                            y = q.get()
                            y = resample(y) if resample else y
                            if a.save_audio:
                                recorded.append(y)
                            buf = np.concatenate([buf, y])
                        keep = 16000
                        if len(buf) > keep:
                            dev.send("S", struct.pack("<I", len(buf) - keep))
                            waiting += 1
                            collect(0)
                            dropped[0] += len(buf) - keep
                            buf = buf[-keep:]
                    while len(buf) >= chunk:
                        c, buf = buf[:chunk], buf[chunk:]
                        level[0] = 20 * np.log10(np.sqrt(np.mean(c.astype(float) ** 2)) / 32768 + 1e-9)
                        dev.send("A", c.astype("<i2").tobytes())
                        waiting += 1
                        collect(ahead)
                except (RuntimeError, TimeoutError) as e:
                    glitches[0] += 1
                    print(f"  (USB glitch: {e}; continuing)")
                    time.sleep(0.5 if ahead_ok() else 3.2)     # let the board's own packet timeout pass
                    dev.flush_input()
                    waiting = 0
                if time.time() - last_meter > 10:
                    last_meter = time.time()
                    l_ms = f"{np.mean(lat[-20:]) / 1000:.0f} ms/window on ESP32" if lat else "warming up"
                    print(f"  · mic level {level[0]:5.1f} dBFS · {l_ms} · backlog {q.qsize()} blocks")
    except KeyboardInterrupt:
        pass
    finally:
        dev.close()
        log.close()
        if a.save_audio and recorded:
            import soundfile as sf

            wav = OUT / f"live_{stamp}.wav"
            sf.write(wav, np.concatenate(recorded), 16000, subtype="PCM_16")
            print(f"mic audio saved: {wav}")
    mins = (time.time() - t_start) / 60
    print(f"\n{mins:.1f} min listened. Calls counted:")
    for c, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {names.get(c, c):22s} {n:4d}   ({n / max(mins, 1e-9) * 60:.0f} per hour)")
    if lat:
        heard = 1 - dropped[0] / max(mins * 60 * 16000, 1)
        print(f"ESP32 time per window: mean {np.mean(lat) / 1000:.0f} ms, max {np.max(lat) / 1000:.0f} ms "
              f"(budget: 500 ms hop) · {len(lat)} windows analysed · {100 * heard:.0f}% of the audio reached the model"
              + (f" · {glitches[0]} USB glitches" if glitches[0] else ""))
    print(f"log: {OUT / f'live_{stamp}.csv'}")


def main() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ports")
    b = sub.add_parser("build")
    b.add_argument("--upload", action="store_true")
    b.add_argument("--port")
    b.add_argument("--fast", action="store_true", help="real-time firmware (fast kernels)")
    for name in ("info", "parity", "stream", "live"):
        p = sub.add_parser(name)
        p.add_argument("--port", required=True)
        if name == "parity":
            p.add_argument("--mode", choices=["audio", "features"], default="audio")
            p.add_argument("--n", type=int, default=450, help="clips (stratified); 0 = all 2,880")
            p.add_argument("--seed", type=int, default=0)
        if name == "stream":
            p.add_argument("--scape", default="busy_afternoon",
                           choices=["quiet_morning", "busy_afternoon", "rain", "noise_only"])
            p.add_argument("--minutes", type=float, default=5)
        if name == "live":
            p.add_argument("--minutes", type=float, default=0, help="0 = until Ctrl+C")
            p.add_argument("--mic", type=int, default=None, help="input device index (default mic)")
            p.add_argument("--verbose", action="store_true", help="print the top-3 guesses for every window")
            p.add_argument("--save-audio", action="store_true", help="save what the mic heard to reports/esp32/")
    a = ap.parse_args()
    {"ports": cmd_ports, "build": cmd_build, "info": cmd_info, "parity": cmd_parity,
     "stream": cmd_stream, "live": cmd_live}[a.cmd](a)


if __name__ == "__main__":
    main()
