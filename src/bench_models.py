"""Measure several trained model sizes on the real ESP32: size, accuracy, memory, latency.

Usage (from birdcount/, ESP32 plugged in):  python -m src.bench_models --port COM6
For every run: int8 conversion (same steps as src/quantize.py), val/test macro F1 on the laptop,
then build + flash a temporary sketch (firmware/build/bench/) with the library kernels and with
the fast kernels, and time the same test clips on the board. Both must give the same scores on the
board; the laptop may differ by small rounding, so its top answer is compared.
Nothing in models/ or firmware/birdcount_esp32*/ changes. Writes reports/esp32/models_on_device.{json,csv}.
Afterwards the board holds the last benchmark model: flash the demo firmware again with
`python -m src.esp32_link build --fast --upload --port COM6`.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess

import numpy as np

from src import utils
from src.quantize import (convert, count_macs, graph_report, interpreter, load_keras, representative,
                          tflite_predict)

RUNS = ["runs/kaggle/runs/tiny_w32_b4_s0", "runs/kaggle/runs/tiny_w48_b4_s0",
        "runs/kaggle_r3/runs/tiny_w80_b4_es_mx_e90_s0"]


def make_sketch(model: bytes, g: dict, fast: bool):
    from src.esp32_link import BUILD, SKETCH_FAST
    from src.export_c_array import ARENA_OVERHEAD, c_bytes

    d = BUILD / "bench" / "birdcount_bench"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for f in ("fast_kernels.h", "model_data.h"):
        shutil.copy(SKETCH_FAST / f, d / f)
    ino = (SKETCH_FAST / "birdcount_esp32_fast.ino").read_text(encoding="utf-8")
    if not fast:
        assert "MicroInterpreter(model, fast_resolver," in ino
        ino = ino.replace("MicroInterpreter(model, fast_resolver,", "MicroInterpreter(model, resolver,")
    # bigger models need one large free block: allocate the arena before the two 32 KB audio buffers
    start = ino.index("  g_packet = (uint8_t*)heap_caps_malloc")
    end = ino.index('Fail("out of memory");', start) + len('Fail("out of memory");')
    buffers, ino = ino[start:end], ino[:start] + ino[end:]
    mark = "  g_input = g_interpreter->input(0);"
    assert ino.count(mark) == 1
    ino = ino.replace(mark, buffers + "\n" + mark)
    (d / "birdcount_bench.ino").write_text(ino, encoding="utf-8")
    arena = -(-(g["activation_plan_bytes"] + ARENA_OVERHEAD) // 1024) * 1024
    h = (SKETCH_FAST / "model_settings.h").read_text(encoding="utf-8")
    h, n = re.subn(r"kTensorArenaSize = \d+", f"kTensorArenaSize = {arena}", h)
    assert n == 1
    (d / "model_settings.h").write_text(h, encoding="utf-8")
    (d / "model_data.cpp").write_text('#include "model_data.h"\n\nalignas(16) const unsigned char g_model[] = {\n  '
                                      f"{c_bytes(model)}\n}};\nconst unsigned int g_model_len = {len(model)};\n")
    return d


def flash(sketch, port: str) -> None:
    from src.esp32_link import BUILD, FQBN, arduino_cli

    exe, conf = arduino_cli()
    r = subprocess.run([exe, "compile", *conf, "--fqbn", FQBN, "--build-path", str(BUILD / "bench" / "out"),
                        "--upload", "-p", port, str(sketch)], text=True, capture_output=True, timeout=600)
    if r.returncode:
        raise RuntimeError("\n".join((r.stdout + r.stderr).splitlines()[-15:]))


def time_on_board(port: str, model: bytes, n: int) -> tuple[dict, np.ndarray]:
    import pandas as pd
    import soundfile as sf

    from src.esp32_link import Esp32
    from src.features import extract

    it = interpreter(model)
    it.allocate_tensors()
    i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    clips = pd.read_csv(utils.ROOT / "reports/esp32/parity_audio.csv")["clip_path"]
    dev, fe, mo, scores, same = Esp32(port), [], [], [], 0
    for p in clips.iloc[np.linspace(0, len(clips) - 1, n).astype(int)]:
        audio = sf.read(utils.ROOT / p, dtype="int16")[0]
        _, s, f, m = dev.clip(audio)
        it.set_tensor(i_in, extract(audio).astype(np.int8)[None, :, :, None])
        it.invoke()
        same += int(it.get_tensor(i_out)[0].argmax() == s.argmax())
        scores.append(s)
        fe.append(f)
        mo.append(m)
    info = dev.info
    dev.close()
    return {"arena_used_bytes": info["used"], "free_heap_bytes": info["heap"], "clips": n, "same_answer_as_laptop": same,
            "frontend_ms": round(np.mean(fe) / 1000, 1), "model_ms": round(np.mean(mo) / 1000, 1),
            "total_ms": round((np.mean(fe) + np.mean(mo)) / 1000, 1),
            "max_total_ms": round(float(np.max(np.add(fe, mo))) / 1000, 1)}, np.array(scores)


def main() -> None:
    import pandas as pd
    from sklearn.metrics import f1_score

    from src.features import load_split

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--clips", type=int, default=18)
    a = ap.parse_args()

    cfg = utils.load_config()
    rep = representative(cfg, 400, cfg["seed"], pin_range=True)
    data = {s: load_split(s) for s in ("val", "test")}
    out = utils.path(cfg, "reports") / "esp32"
    rows = []
    for run in a.runs:
        model, tr = load_keras(str(utils.ROOT / run), len(utils.class_names(cfg)))
        tfl = convert(model, rep)
        g = graph_report(tfl)
        s_in, z_in = g["input"]["quantization"]
        assert abs(s_in - 1 / 128) < 1e-7 and z_in == 0, "input is not the identity mapping"
        row = {"run": tr["run"], "deployed": run == cfg["deploy"]["run"], "params": int(model.count_params()),
               "int8_kb": round(len(tfl) / 1024, 1), "macs_m": round(count_macs(model) / 1e6, 2)}
        for s, d in data.items():
            row[f"{s}_f1_int8"] = round(float(f1_score(d["y"].astype(int), tflite_predict(tfl, d["X"]).argmax(1),
                                                       average="macro")), 4)
        scores = {}
        for name, fast in (("library", False), ("fast", True)):
            try:
                flash(make_sketch(tfl, g, fast), a.port)
                row[name], scores[name] = time_on_board(a.port, tfl, a.clips)
            except RuntimeError as e:                       # e.g. the model does not fit in the RAM
                row[name] = {"error": str(e)[-200:]}
        if len(scores) == 2:
            row["fast_equals_library"] = bool((scores["library"] == scores["fast"]).all())
        rows.append(row)
        print(json.dumps(row), flush=True)
        (out / "models_on_device.json").write_text(json.dumps(rows, indent=2))
    pd.json_normalize(rows, sep="_").to_csv(out / "models_on_device.csv", index=False)


if __name__ == "__main__":
    main()
