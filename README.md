# BirdCount — TinyML bird call counter (simulation-first)

Tiny int8 audio classifier for 7 campus bird species + `noise` + `unknown`,
validated by host inference (L1), a streaming device simulator (L2) and
optional Renode MCU emulation (L3). See `../BirdCount_TinyML_Implementation_Plan.pdf`.

## Setup (Windows, everything inside `.venv`)

```powershell
cd birdcount
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your real keys in .env
```

- Python 3.13 + TensorFlow 2.20; `TF_USE_LEGACY_KERAS=1` (set in `.env`) makes
  TF use `tf_keras` so TF Model Optimization Toolkit works.
- ffmpeg comes from the `imageio-ffmpeg` package; call `utils.setup_ffmpeg()`.
- `src/utils.py` loads `.env` automatically on import.

## Layout

```
config.yaml        species, audio and feature settings (single source of truth)
data/raw/          xc/, birdclef/, noise/, unknown/, campus_test/   (git-ignored)
data/clips/        1 s 16 kHz WAV clips per class
data/features/     precomputed .npy features
data/soundscapes/  synthetic soundscapes + ground truth
src/               pipeline scripts
firmware/          Arduino sketch (TFLite Micro)
renode/            Renode script + Robot test
models/ reports/ notebooks/
```
