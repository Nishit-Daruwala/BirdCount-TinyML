"""Play held-out test clips through the laptop speakers, species by species, for the live ESP32 demo.

Run `python -m src.esp32_link live --port COM6 --verbose` in one terminal, then this in another:
    python -m src.play_demo [--species cobbar houcro ...] [--seconds 8] [--gap 5]
The clips are from the test split (never used in training).
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import numpy as np
import pandas as pd
import sounddevice as sd
import soundfile as sf

from src import utils

ORDER = ["cobbar", "houcro", "asikoe", "commyn", "rebbul", "roripa", "purs"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--species", nargs="+", default=ORDER)
    ap.add_argument("--seconds", type=int, default=8, help="seconds of calls per species")
    ap.add_argument("--gap", type=float, default=5, help="seconds of silence between species")
    ap.add_argument("--wait", type=float, default=5, help="seconds of silence before the first species")
    a = ap.parse_args()

    cfg = utils.load_config()
    names = {s["code"]: s["english"] for s in cfg["species"]}
    clips = pd.read_csv(utils.ROOT / "reports/esp32/parity_audio.csv")
    time.sleep(a.wait)
    for sp in a.species:
        paths = clips.loc[clips["true"] == sp, "clip_path"].head(a.seconds)
        x = np.concatenate([sf.read(utils.ROOT / p, dtype="float32")[0] for p in paths])
        x = x / (np.abs(x).max() + 1e-9) * 0.8
        print(f"{datetime.now():%H:%M:%S}  playing {names.get(sp, sp)} ({len(x) / 16000:.0f} s)", flush=True)
        sd.play(x, 16000, blocking=True)
        time.sleep(a.gap)
    print("done")


if __name__ == "__main__":
    main()
