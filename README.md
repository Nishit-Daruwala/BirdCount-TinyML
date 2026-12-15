# BirdCount: a TinyML bird call counter

BirdCount listens to 1-second windows of audio and tells which of **7 common Indian campus
birds** is calling, plus `noise` (no bird) and `unknown` (some other bird). Counting the
detections over time gives an activity index per species per hour, a low-cost tool for
biodiversity monitoring (UN SDG 15, *Life on Land*).

The model is a 33 k-parameter int8 depthwise-separable CNN that fits a microcontroller
(Arduino Nano 33 BLE Sense class). The project is **simulation-first**: everything is
validated on a laptop before any hardware is involved.

| | Result | Budget |
|---|---|---|
| Test macro F1 (int8, 9 classes, unseen recordists) | **0.770** (top-2 accuracy 0.891) | ≥ 0.80 (val 0.807) |
| int8 accuracy drop vs float | **+0.3 points** (no loss) | ≤ 2 points |
| Model size (int8 `.tflite`) | **56.4 KB** | ≤ 100 KB |
| Tensor arena (**measured on ESP32**) | **57.0 KB** | ≤ 64 KB |
| Compute | **4.30 M MACs** per window | ≤ 5 M |
| Latency (estimated, 64 MHz Cortex-M4) | **~144 ms** per window | ≤ 200 ms |
| Latency (**measured, ESP32**, fast firmware) | **218 ms** per window, real time (hop 500 ms) | ≤ 200 ms |
| Latency (measured, ESP32, library kernels) | 3.04 s per window | ≤ 200 ms |
| ESP32 vs laptop on 90 test clips | same prediction on **90 / 90**; features bit-exact on 87 / 90 | |
| Streaming event F1 on synthetic soundscapes | **0.650** | |
| False alarms on bird-free audio | **9 per hour** | |

Project video (3 min): [BirdCount_Video.mp4](https://github.com/Nishit-Daruwala/BirdCount-TinyML/releases/download/v1.0/BirdCount_Video.mp4) · all submission files: [release v1.0](https://github.com/Nishit-Daruwala/BirdCount-TinyML/releases/tag/v1.0)

Start here: [notebook with outputs](notebooks/BirdCount_TinyML.ipynb) · [slides](BirdCount_Presentation.pptx) · deployed model: [birdcount_int8.tflite](models/birdcount_int8.tflite)

Full results: [docs/report.md](docs/report.md) · data: [docs/dataset_card.md](docs/dataset_card.md) ·
recordist credits: [CREDITS.md](CREDITS.md) · tables: [reports/phase7/results.md](reports/phase7/results.md)

## Species

| Code | Species | | Code | Species |
|---|---|---|---|---|
| `houcro` | House Crow | | `purs` | Purple Sunbird |
| `asikoe` | Asian Koel | | `cobbar` | Coppersmith Barbet |
| `commyn` | Common Myna | | `noise` | no bird (ESC-50 sounds) |
| `rebbul` | Red-vented Bulbul | | `unknown` | 14 other local birds |
| `roripa` | Rose-ringed Parakeet | | | |

## How it works

```
16 kHz audio ─► 1 s window (0.5 s hop) ─► TFLite Micro audio frontend ─► int8 49×40 log-mel
            ─► int8 DS-CNN (stem + 4 DS blocks, width 80) ─► 9 class scores
            ─► per-class threshold + 2 s refractory ─► events ─► counts per species per hour
```

- **One feature function everywhere.** Training, evaluation and the device use the same TFLite
  Micro frontend C code (noise reduction and PCAN off, so it is stateless and bit-exact).
- **Validation levels.** L1 = int8 model on every test clip on the host. L2 = a streaming
  simulator that feeds long synthetic soundscapes in 512-sample chunks, exactly as the
  firmware would, and scores detected events against ground truth. L3 (Renode emulation of
  the real firmware) is an optional stretch goal and not done yet.

## Setup (Windows, everything inside `.venv`)

```powershell
cd birdcount
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # exact versions: requirements-lock.txt
copy .env.example .env                    # then put your own keys in .env (never commit it)
```

- Python 3.13, TensorFlow 2.20. `TF_USE_LEGACY_KERAS=1` (in `.env`) makes TF use `tf_keras`,
  which the TF Model Optimization Toolkit needs.
- `XC_API_KEY` (Xeno-canto API v3) is needed only to download audio; `KAGGLE_API_TOKEN` only
  to train on Kaggle GPUs. `src/utils.py` loads `.env` automatically.
- ffmpeg comes from the `imageio-ffmpeg` package; nothing is installed system-wide.

## Quick start (uses the models already in this repo)

The repository has the trained models but **no audio** (licences, see below). The dashboard
and the L1/L2 scripts need the audio and features, which you rebuild with the steps in the
next section. If you already have `data/`:

```powershell
streamlit run dashboard.py                # http://localhost:8501
python -m tests.test_features             # 8 feature checks
python -m tests.audit_pretrain            # data / split / leakage audit
```

Dashboard tabs: **Count birds** (run the device simulator on a test soundscape or your own
WAV/MP3, compare with ground truth, listen to detections, download a CSV log), **Single clip**,
**Model** (metrics, confusion matrix, robustness) and **Resources** (TinyML budget).

## Run it on an ESP32 (laptop microphone)

A plain ESP32 DevKit V1 / WROOM-32 runs the TinyML part. The laptop only records audio
and streams it over USB; the ESP32 computes the features, runs the int8 model, counts
the calls and sends the results back (`firmware/birdcount_esp32/`, `src/esp32_link.py`).

Needs the Arduino IDE 2 with the **esp32** board package and the **TensorFlowLite_ESP32**
library, and a USB *data* cable.

```powershell
python -m src.esp32_link ports                          # find the board's COM port
python -m src.esp32_link build --fast --upload --port COM6   # real-time firmware (recommended)
python -m src.esp32_link build --upload --port COM6     # first version, library kernels (3 s per window)
python -m src.esp32_link info --port COM6               # arena / heap actually used
python -m src.esp32_link parity --port COM6             # 450 test clips: ESP32 vs laptop, bit for bit
python -m src.esp32_link stream --port COM6 --minutes 5 # soundscape through the ESP32 vs ground truth
python -m src.esp32_link live --port COM6               # laptop mic -> ESP32 -> live bird counts
```

Turn off Windows "Audio enhancements" for the microphone so the ESP32 hears the raw
signal. With enhancements on, echo cancellation also removes sound from the laptop's own
speakers. Add `--verbose` to see the ESP32's top 3 guesses for every window, and
`--save-audio` to keep the microphone audio for checking. Results are written to
`reports/esp32/`.

In a test, held-out clips played from the laptop speakers were counted correctly for
6 of 7 species with no false alarms (`reports/esp32/live_speakers_test.log`). Recordings
from other sources played through a phone speaker were not recognised reliably (see
report §4.7).

Measured on an ESP32-D0WD-V3 (240 MHz): arena 57.0 KB, 3.04 s per window (29 ms frontend +
3.01 s model). That is correct but too slow for a 0.5 s hop, so live mode analyses the newest
second whenever the board is free. `python -m src.esp32_realtime` shows the effect on the
soundscapes (event F1 0.65 → 0.27). Uploading works at 230,400 baud; faster upload speeds
failed on this board.

**Real-time firmware** (`firmware/birdcount_esp32_fast/`): the same model with rewritten Conv2D and
DepthwiseConv2D steps (`fast_kernels.h`). The library works out 4-D array positions for every
multiplication; the fast version walks straight through memory with the same arithmetic. Result:
218 ms per window (29 ms frontend + 189 ms model), and identical features and scores on 90 / 90 clips.
Live through the air it found 6 of 7 and then 7 of 7 species with 100% of the audio analysed, plus 4 to 5
wrong counts per run (`reports/esp32/live_realtime_test.log`).

| Model (int8) | Size | Test macro F1 | Arena | Library kernels | Fast kernels |
|---|---|---|---|---|---|
| 32 filters | 20.7 KB | 0.716 | 35.7 KB | 1,063 ms | 115 ms |
| 48 filters | 30.6 KB | 0.733 | 52.4 KB | 2,018 ms | 171 ms |
| **80 filters (deployed)** | **56.4 KB** | **0.770** | **57.0 KB** | 3,036 ms | **218 ms** |

Measured with `python -m src.bench_models --port COM6`.

## Reproduce everything

All commands run from `birdcount/` inside the venv. Settings live in `config.yaml`; every
script reads it, so there are no hidden parameters.

| Step | Command | Output |
|---|---|---|
| 1. Download bird audio (Xeno-canto API v3) | `python -m src.download_xc` | `data/raw/xc/`, `data/raw/unknown/` |
| 2. Extra Coppersmith Barbet from BirdCLEF 2024 | `python -m src.prepare_birdclef` | `data/raw/birdclef/` |
| 3. Background noise (ESC-50) | `python -m src.download_noise` | `data/raw/noise/` |
| 4. Check, convert, inventory | `python -m src.validate_raw` then `python -m src.inventory` | `data/raw/manifest.csv`, `reports/data_inventory.csv` |
| 5. Cut 1 s event clips | `python -m src.make_clips` | `data/clips/`, `data/clips.csv` |
| 6. Quality-check sheets | `python -m src.qc_clips` | `reports/figures/qc_*.png`, `reports/qc_listen.csv` |
| 7. Recordist-grouped split | `python -m src.split` (then `--check`) | `data/splits.csv` (frozen) |
| 8. Features | `python -m src.precompute_features` | `data/features/*.npz` |
| 9. Augmented training bank | `python -m src.make_aug_bank` | `data/features/train_aug.npz` |
| 10. Baseline (MFCC + logistic regression) | `python -m src.baseline` | `reports/baseline_report.json` |
| 11. Train (local) | `python -m src.train --plan all --out runs` | `runs/` |
| 11b. Train on Kaggle GPU | `python -m src.kaggle_ops stage` → `upload` → `push --plan round3` → `status` → `fetch --dest kaggle_r3` | `runs/kaggle_r3/` |
| 12. Compare runs | `python -m src.summarize_runs --runs runs/kaggle_r3/runs` | `reports/phase4_summary.csv` |
| 13. int8 quantization | `python -m src.quantize` | `models/birdcount_int8.tflite`, `reports/phase5_quant.json` |
| 14. Firmware C array | `python -m src.export_c_array` | `firmware/birdcount_nano33/model_data.cc`, `model_settings.h` |
| 15. L1 host evaluation | `python -m src.eval_host` | `reports/l1_host_eval_test.json` |
| 16. Synthetic soundscapes | `python -m src.make_soundscape` | `data/soundscapes/{val,test}/` |
| 17. L2 streaming simulator | `python -m src.stream_sim` (and `--cheap-mic`) | `reports/l2_*.json`, `reports/l2/*.csv` |
| 18. QAT comparison | `python -m src.qat` | `reports/phase7/qat_vs_ptq.json` |
| 19. Phase 7 evaluation | `python -m src.evaluate` | `reports/phase7/results.md` |
| 20. Ablations (Kaggle) | `push --plan ablation`, `fetch --dest kaggle_ablation`, `python -m src.evaluate --only-ablations` | `reports/phase7/results.md` |
| 21. Error analysis after listening | fill `reports/phase7/error_analysis_listen.csv`, then `python -m src.error_listen` | `reports/phase7/error_listen_summary.json` |
| 22. Credits | `python -m src.make_credits` | `CREDITS.md`, `reports/licence_summary.csv` |

Which run is deployed is set by `deploy.run` in `config.yaml`
(`tiny_w80_b4_es_mx_e90_s0`). Ablations use overlays in `configs/` via the
`BIRDCOUNT_OVERLAY` environment variable.

## Repository layout

```
config.yaml          single source of truth (species, audio, features, training, L2 rules)
configs/             ablation overlays (no noise aug, no unknown class, 32 mels)
src/                 pipeline scripts (one per step above)
tests/               feature checks and pre-training audit
kaggle/              Kaggle GPU training entry point and watcher
dashboard.py         Streamlit demo
models/              float32, int8 (PTQ) and int8 (QAT) .tflite + weights
firmware/birdcount_nano33/   model_data.cc/.h and model_settings.h for TFLite Micro
reports/             metrics (JSON/CSV), figures, L2 logs, Phase 7 results
docs/                report and dataset card
data/  runs/         audio, features, soundscapes, training runs (git-ignored)
```

## Data and licences

Audio comes from [Xeno-canto](https://xeno-canto.org) (1,219 recordings, 207 recordists),
partly via the BirdCLEF 2024 Kaggle dataset, and from [ESC-50](https://github.com/karolpiczak/ESC-50).
Most licences are Creative Commons **NonCommercial**, many also **NoDerivatives**, so this
repository contains **no audio and no audio-derived datasets**: only code, trained models and
results. Every recording is credited in [CREDITS.md](CREDITS.md). Training features on Kaggle
are kept in a private dataset.

## Limitations

- Test macro F1 is 0.770, below the 0.80 target (validation 0.807). Listening to the 20 worst
  errors showed 13 were weak-label errors in the source data, so the true accuracy is
  somewhat higher, but the gap is real for Common Myna, Red-vented Bulbul and Rose-ringed Parakeet.
- The real-time firmware hears everything, and so also makes a few wrong counts in a noisy room. The
  laptop still supplies the microphone; a digital mic on the ESP32 is the next step.
- Soundscapes are synthetic; a real campus recording set would show the real-world gap.
- Counts are detection events, an activity index, not numbers of individual birds.
