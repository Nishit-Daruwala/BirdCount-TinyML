# BirdCount: counting campus birds with a 56 KB int8 model

*TinyML project report. Simulation-first: the model was built and evaluated on a laptop
and Kaggle GPUs, then verified on a real ESP32 microcontroller (§4.7).*

## 1. Problem and motivation

Bird activity is a cheap, sensitive indicator of the health of urban green spaces. On a
university campus, knowing *which* common birds call *how often* through the day, across
seasons, shows whether trees, water and quiet areas are supporting wildlife. Doing this by
hand needs trained observers; doing it with a phone or a cloud service needs power,
connectivity and sends raw audio off-site.

BirdCount runs the whole pipeline on a microcontroller-class device: it listens, classifies
each second of audio, and keeps a per-species count, so only small summaries leave the
device. This supports **UN SDG 15 (Life on Land)**, in particular target 15.5 (halt
biodiversity loss) and the monitoring needed for it, with low-cost sensors that can be
spread across a campus.

**Goal:** classify 1 s windows into 7 common campus birds plus `noise` and `unknown`, and
turn the detections into counts, within the TinyML budget below.

| Requirement | Target |
|---|---|
| Clip-level macro F1 (test, unseen recordists) | ≥ 0.80 |
| int8 accuracy drop vs float | ≤ 2 points |
| Model size | ≤ 100 KB |
| Tensor arena (RAM) | ≤ 64 KB |
| Compute | ≤ 5 M MACs per window |
| Latency per window | ≤ 200 ms (64 MHz Cortex-M4) |

## 2. Data

Full details in the [dataset card](dataset_card.md); credits in [CREDITS.md](../CREDITS.md).

- **Species:** House Crow, Asian Koel, Common Myna, Red-vented Bulbul, Rose-ringed
  Parakeet, Purple Sunbird and Coppersmith Barbet. `unknown` pools 14 other local birds,
  including sound-alikes (Large-billed Crow, Red-whiskered Bulbul, Purple-rumped Sunbird,
  White-cheeked Barbet), so that the model learns to say "not one of mine".
  `noise` is 31 non-animal ESC-50 categories.
- **Sources:** 1,219 Xeno-canto recordings by 207 recordists (38 via BirdCLEF 2024) and
  1,203 ESC-50 clips: 21,195 one-second clips in total.
- **Clips:** an energy detector in each species' frequency band finds the calls, and 1 s
  windows are cut around them (at most 30 per recording, 53 duplicates removed).
- **Split by recordist,** not by clip or recording: an audit found same-session uploads by
  one recordist (even identical audio) that would otherwise leak between train and test.
  Test results are therefore on **people and places the model has never heard**.

![features per class](../reports/figures/features_per_class.png)

## 3. Method

### 3.1 Features

The same **TFLite Micro audio frontend** C code is used for training, evaluation and the
device: 30 ms window, 20 ms hop, 40 mel channels (300 Hz–8 kHz), log, giving an int8 49 × 40
matrix per second. Noise reduction and PCAN were turned **off**: they adapt over 0.5–1 s, so
the features of a window depended on the audio before it (up to 648 of 666 values changed).
Without them the frontend is stateless and bit-exact, and a streaming device only has to
compute the new frames each hop. Eight feature tests (`tests/test_features.py`) check this.

### 3.2 Model

**BirdCount-Tiny** is a depthwise-separable CNN in the style of the TFLite Micro keyword-spotting
models: a 5 × 3 stride-2 convolution stem, 4 depthwise-separable blocks, global average
pooling and a softmax layer. Every layer is a TFLite Micro built-in int8 op (CONV_2D,
DEPTHWISE_CONV_2D, MEAN, FULLY_CONNECTED, SOFTMAX).

Training: Adam with cosine decay, label smoothing 0.1, class weights, early stopping on
validation macro F1, and augmentation (background noise at 0–20 dB SNR, shift, gain, pitch,
cheap-microphone low-pass, mixup). Each configuration was trained with 3 seeds on Kaggle
GPUs; the training data there is a private dataset of features only.

**Model search in three rounds:**

| Round | What changed | Best val macro F1 | Outcome |
|---|---|---|---|
| 1 | width 32 / 48 / 64, reference CNN (2.1 M params) | 0.784 (w48), reference 0.831 | tiny models ~5 points below the ceiling |
| 2 | 4 vs 5 blocks × mixup, longer patience (24 runs) | **0.812 ± 0.003** (w64, 4 blocks, mixup) | meets 0.80 on val, but its arena was 62.5 KB of activations, ≈ 66–69 KB with TFLM overhead (> 64 KB) |
| 3 | stride 2 moved into the first block ("early stride"), width 80, 90 epochs | 0.801 ± 0.008 (w80 early stride) | arena 49.2 KB, fits; costs ~1 test point vs round 2 |

The deployed model is **tiny_w80_b4_es_mx (seed 0)**: 33,289 parameters. Moving the
stride earlier shrinks the largest pair of live tensors from 2 × (25 × 20 × W) to
25 × 20 × W + 13 × 10 × W bytes, and the extra width wins back most of the accuracy.

![params vs F1](../reports/figures/tradeoff_params_f1.png)

### 3.3 Quantization and deployment files

Full-integer post-training quantization (PTQ) with 400 representative training clips.
The representative set is pinned so the input scale is exactly 1/128 with zero point 0,
so the frontend's int8 output feeds the model directly with no rescaling. The arena is
estimated with a replica of the TFLM greedy memory planner (the `tflite-micro` Python
package has no Windows build). `src/export_c_array.py` writes `model_data.cc` (16-byte
aligned and round-trip checked) and `model_settings.h` with the frontend constants, labels,
quantization parameters and `kTensorArenaSize` = 56 KB.

### 3.4 Validation levels

- **L1, host:** the int8 `.tflite` on all 2,880 test clips, compared with float.
- **L2, streaming simulator:** long synthetic soundscapes (test: 3 × 30 min with birds plus
  60 min with no birds) built only from val/test clips with known call times. Audio is fed
  in 512-sample chunks into a 1 s ring buffer, classified every 0.5 s exactly as the
  firmware would, then the counting rules run: optional smoothing, per-class thresholds, an
  event starts when the class crosses its threshold, 2 s refractory. Detections are matched
  to true calls within ±1 s. Smoothing and thresholds were tuned on the **val** soundscapes only.
- **L3, real hardware:** instead of Renode emulation, the firmware runs on a plain **ESP32**
  (DevKit V1, ESP32-D0WD-V3, 240 MHz) with the laptop microphone streaming audio over USB.
  The ESP32 runs the frontend, the int8 model and the counting rules (§4.7).

## 4. Results

### 4.1 Model comparison (test split)

| Model | Params | Size (KB) | Macro F1 float (3 seeds) | Macro F1 int8 | Arena (KB) | MACs (M) | Est. latency (ms) |
|---|---|---|---|---|---|---|---|
| Baseline (MFCC + logistic regression) | 360 | – | 0.610 | – | – | – | – |
| Tiny w32 (round 1) | 7,177 | 20.7 | 0.725 ± 0.021 | 0.716 | 31.2 | 1.41 | 54 |
| Tiny w48 (round 1) | 13,833 | 30.6 | 0.746 ± 0.016 | 0.733 | 46.9 | 2.80 | 97 |
| Tiny w64 (round 1) | 22,537 | 42.5 | 0.752 ± 0.016 | 0.762 | 62.5 | 4.64 | 155 |
| Tiny w64 + mixup (round 2) | 22,537 | 42.5 | 0.778 ± 0.006 | 0.777 | 62.5 ✗ | 4.64 | 155 |
| **Tiny w80 early stride + mixup (deployed)** | **33,289** | **56.5** | **0.768 ± 0.008** | **0.770** | **49.2** | **4.30** | **144** |
| Reference CNN | 2,134,089 | 8,336 | 0.800 ± 0.016 | – | – | – | – |

The tiny model is 16 points better than the classic MFCC baseline and 3 points below a
model 64× larger. int8 numbers, size, arena and MACs are for the seed with the best
**validation** F1 (the test set was not used to choose).

### 4.2 Clip level (L1, deployed int8 model)

Accuracy 0.797 · macro F1 **0.770** · top-2 accuracy **0.891** · float/int8 agreement
99.0 % · 6.4 ms per clip on a laptop CPU.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| House Crow | 0.795 | 0.857 | 0.825 |
| Asian Koel | 0.847 | 0.851 | 0.849 |
| Common Myna | 0.606 | 0.603 | 0.604 |
| Red-vented Bulbul | 0.670 | 0.710 | 0.689 |
| Rose-ringed Parakeet | 0.532 | 0.851 | 0.655 |
| Purple Sunbird | 0.674 | 0.727 | 0.700 |
| Coppersmith Barbet | 0.985 | 0.939 | 0.961 |
| noise | 0.969 | 0.955 | 0.962 |
| unknown | 0.768 | 0.614 | 0.682 |

Coppersmith Barbet, Asian Koel and noise are easy. Common Myna (a mimic with a very varied
repertoire) and Red-vented Bulbul are the hardest. Rose-ringed Parakeet has high recall but
low precision: other birds' harsh calls are pulled into it.

![int8 confusion matrix](../reports/figures/l1_confusion_test_int8.png)

### 4.3 Quantization

| | Val macro F1 | Test macro F1 |
|---|---|---|
| float32 | 0.809 | 0.767 |
| int8 PTQ (deployed) | 0.807 | 0.770 |
| int8 QAT (12 epochs fine-tuning) | 0.804 | 0.771 |

PTQ loses 0.2 points on val and none on test, well within the 2-point budget, so
quantization-aware training brings no benefit here. The pinned 1/128 input scale is what makes
PTQ this clean.

### 4.4 Robustness to noise

Test bird clips mixed with unseen test-split noise:

| SNR | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| Macro F1 | 0.751 | 0.755 | 0.755 | 0.719 | 0.669 |

Accuracy holds down to 10 dB and degrades gracefully after that.

![F1 vs SNR](../reports/figures/p7_f1_vs_snr.png)

### 4.5 Counting (L2 streaming simulator, test soundscapes)

| Scenario | Event macro F1 | False alarms / h |
|---|---|---|
| quiet morning (10–20 dB) | 0.688 | 22 |
| busy afternoon (0–10 dB) | 0.635 | 58 |
| rain (0–15 dB) | 0.664 | 30 |
| noise only (no birds) | – | **9** |
| **all, pooled** | **0.650** | 25.6 |
| same, plan defaults (3-window smoothing, threshold 0.6) | 0.320 | 4.8 |
| same, cheap microphone (7 kHz low-pass, extra noise, 12-bit) | 0.685 | 23.6 |

False alarms in bird scenarios include detections with the wrong species, so they are
higher than in the bird-free audio.

- **Tuning matters.** The plan's default 3-window smoothing averaged short 1 s calls away
  (F1 0.32). Tuning on val chose **no smoothing** and per-class thresholds (0.35 for parakeet
  up to 0.70 for koel), which doubled event F1.
- **No microphone penalty.** The cheap-microphone simulation scored slightly *higher*
  (0.685), thanks to the microphone augmentation in training.
- **Count error** (pooled over 1.5 h): Purple Sunbird −3 %, House Crow −18 %, Asian Koel
  −27 %, Coppersmith Barbet −27 %, Common Myna −37 %, Red-vented Bulbul −43 %, and
  Rose-ringed Parakeet **+40 %**. Most species are under-counted (missed quiet calls); the
  parakeet is over-counted because other birds are mistaken for it. Recall rises from
  0.37 below 0 dB to 0.72 at 10–15 dB.

Counts are detection *events*, an activity index, not the number of individual birds.

### 4.6 Ablations (w80 early stride, 3 seeds each)

All four variants were scored on the same clips: non-`unknown` test clips, macro F1 over the
7 species + noise.

| Variant | Test macro F1 | `unknown` birds called a target |
|---|---|---|
| deployed (noise aug, `unknown` class, 40 mels) | 0.824 ± 0.018 | **33.9 %** |
| without background-noise augmentation | 0.818 ± 0.009 | 34.1 % |
| without the `unknown` class | 0.840 ± 0.004 | **96.8 %** |
| 32 mel channels instead of 40 | 0.822 ± 0.016 | 30.7 % |

| On noisy test clips | 0 dB | 5 dB | 10 dB |
|---|---|---|---|
| with noise augmentation | **0.668** ± 0.009 | **0.725** ± 0.006 | **0.745** ± 0.007 |
| without | 0.499 ± 0.033 | 0.626 ± 0.043 | 0.696 ± 0.029 |

- **Noise augmentation** barely changes clean accuracy but is worth **+17 points at 0 dB**.
- **The `unknown` class** costs 1.6 points on target birds, but without it the model calls
  97 % of other birds one of the targets. On a real campus, where most calls are from other
  species, the counts would be useless. This is the most important design decision.
- **32 mels** are as good as 40 (−0.2 points) and would save a little compute; kept at 40.

### 4.7 On a real microcontroller: plain ESP32 (hardware-in-the-loop)

Setup: ESP32 DevKit V1 (dual-core Xtensa LX6, 240 MHz, 520 KB SRAM, 4 MB flash) on USB.
The laptop only moves audio: it streams 16 kHz int16 samples (or test clips) to the
board at 921,600 baud. The ESP32 runs the TFLite Micro frontend, the int8 model
(TensorFlowLite_ESP32 library, reference kernels) and the counting rules, and sends back
scores, events and its own timings (`firmware/birdcount_esp32/`, `src/esp32_link.py`).

| Measurement | Result |
|---|---|
| Firmware size | 401 KB flash (30 % of the app partition), 19 KB static RAM |
| **Tensor arena, measured** (`arena_used_bytes`) | **58,404 B = 57.0 KB** (estimate was 49.2 KB activations + 6 KB overhead); fits the 64 KB budget |
| Free heap while running | 136 KB |
| Features: ESP32 vs laptop, 90 test clips (10 per class) | **bit-exact on 87 / 90** |
| Predicted class: ESP32 vs laptop | **identical on 90 / 90**; same accuracy (0.789) and macro F1 (0.776) |
| Raw int8 scores | differ by up to 32 / 256 levels (older TFLM kernels round differently), never enough to change the answer |
| Counting, 1 min of busy-afternoon soundscape | same 116 windows at the same times; ESP32 counted 4 events (4 correct), the laptop 5 (4 correct + 1 false alarm) |
| **Time per window, measured** | frontend **29 ms** + model **3,007 ms** = **3.04 s** |

**First version: correct but too slow (solved below).** A new window arrives every 0.5 s,
but the plain ESP32 needs 3.04 s per window: about 1.4 M MAC/s, or ~170 clock cycles per
multiply-accumulate. TFLite Micro's portable reference kernels have no SIMD on the
ESP32's LX6 core; the 144 ms estimate assumed an optimised Cortex-M4 (≈ 0.5 MAC/cycle).
Replaying the test soundscapes with the measured latency (`src/esp32_realtime.py`) shows
the cost. The board can only analyse 1 window in 6, so event macro F1 falls from **0.650 to
0.270** (recall 59 % → 16 %). In live mode the laptop therefore always sends the newest
second of audio, and 36 % of the audio reaches the model.

**Real-time version.** `firmware/birdcount_esp32_fast/fast_kernels.h` replaces the library's Conv2D and
DepthwiseConv2D. The library works out a 4-D array position for every multiplication; the new code
walks straight through memory with the same arithmetic. Measured on the same board and model:

| Model (int8) | Size | Test macro F1 | Arena | Library kernels | Fast kernels |
|---|---|---|---|---|---|
| 32 filters | 20.7 KB | 0.716 | 35.7 KB | 1,063 ms | 115 ms |
| 48 filters | 30.6 KB | 0.733 | 52.4 KB | 2,018 ms | 171 ms |
| **80 filters (deployed)** | **56.4 KB** | **0.770** | **57.0 KB** | 3,036 ms | **218 ms** |

Features and scores are identical to the first version on 90 / 90 clips, and 218 ms is under the 500 ms
hop. The smaller models lose 4 to 5 points, so the 80-filter model stays. The float32 model needs 197 KB
for its activations and does not fit. Two live runs through the air analysed 100 % of the audio and found
6 of 7 and 7 of 7 species, with 4 to 5 wrong counts per run from similar calls and room noise
(`reports/esp32/live_realtime_test.log`, `python -m src.bench_models`).

Other ways to gain speed: an **ESP32-S3**, whose vector unit
the ESP-NN kernels use (typically several times to over 10× faster); a smaller model for
this board (for example width 32 with early stride, ≈ 0.9 M MACs); `-O2` builds (blocked here
by an internal compiler error in the 2021 ESP32 toolchain); or running two interpreters
on the two cores on alternate windows.

**Live test through the air, first version.** Held-out test clips (8 s per species, 5 s of silence between)
were played from the laptop speakers while the ESP32 classified the laptop-microphone audio.
The ESP32 counted **6 of the 7 species correctly**, one event each, with scores of 0.38–0.93.
Common Myna peaked at 0.55, just under its 0.60 threshold. The silent gaps produced no
false alarms (`reports/esp32/live_speakers_test.log`).

The microphone path mattered more than the model:

- With Windows *Audio enhancements* on, the microphone array's echo cancellation removed
  sound from the laptop's own speakers (−90 dBFS reached the model). Turning enhancements
  off fixed this.
- A barbet recording played from a phone failed. Its notes sat at ≈ 640 Hz instead of the
  ≈ 770 Hz typical of the training clips, it carried strong extra energy near 2 kHz, and
  its level jumped by ≈ 20 dB between blocks. The laptop model, run on the saved audio,
  also found almost no barbet (4 of 114 windows), so the cause was the audio, not the
  device. The model then counted those false events as Red-vented Bulbul.

This is the real-world domain gap. The model has only heard Xeno-canto-style recordings, and
recordings of varied origin played through phone speakers fall outside that range.

## 5. Error analysis

The 20 most confident int8 mistakes on the test set were **listened to by ear** and grouped
(`reports/phase7/error_analysis_listen.csv`).

| Label → model | Clips | Recordings | By ear |
|---|---|---|---|
| Purple Sunbird → House Crow | 7 | 2 | label error |
| Coppersmith Barbet → unknown | 4 | 1 | label error |
| Common Myna → unknown | 1 | 1 | label error |
| Rose-ringed Parakeet → Common Myna | 1 | 1 | label error |
| unknown (Indian Robin) → Rose-ringed Parakeet | 5 | 1 | confusable species |
| unknown (Indian Robin) → Red-vented Bulbul | 1 | 1 | confusable species |
| Rose-ringed Parakeet → Purple Sunbird | 1 | 1 | confusable species |
| **Total** | **20** | **8** | **13 label error, 7 confusable** |

![error examples](../reports/figures/p7_error_examples_listened.png)

1. **Sunbird labelled, crow heard** (left; XC651998, 0.98 confidence). By ear the clip is a
   crow's harsh "caw", visible as a broad harmonic band around mel channels 10–20, not a
   sunbird. The Xeno-canto entry itself lists a crow (*Corvus macrorhynchos*, Large-billed
   Crow) as a background species. The label is wrong. The model said House Crow, so it
   heard a crow correctly, though the background crow may be the Large-billed one.
2. **Indian Robin called a parakeet** (middle; XC1085969, 0.95). A real confusion: a series
   of short, sweeping notes that resemble parakeet calls within a 1 s window. This explains
   much of the parakeet's low precision and its +40 % over-count.
3. **Barbet labelled, other bird heard** (right; XC459293, 0.98). By ear this is not the
   barbet's repeated "tuk"; the spectrogram shows a long steady tone and higher notes rather
   than evenly spaced pulses. Label error again.

**What this means.** Two-thirds of the most confident "mistakes" are errors in the
**labels**, not in the model: a 1 s clip inherits its recording's species even when another
bird is louder in that second. All five recordings behind the label errors are Xeno-canto quality B, and
the errors cluster in a few recordings (8 recordings produce all 20 errors). So the measured
test F1 of 0.770 is a **slight underestimate**, and the real weakness is narrower than it
looks: rejecting sound-alike birds such as the Indian Robin.

**Fixes:** (1) listen-check or drop clips from quality-B recordings that list background
species; (2) add more sound-alike `unknown` examples, especially Indian Robin; (3) raise the
parakeet threshold or require two consecutive windows for it only.

## 6. TinyML budget

| | Deployed model | Budget | Status | How it was obtained |
|---|---|---|---|---|
| Model size | 56.4 KB | 100 KB | ✅ | measured (`.tflite` bytes) |
| Tensor arena | **57.0 KB** (58,404 B) | 64 KB | ✅ | **measured on the ESP32** (estimate was 49.2 KB + overhead) |
| Compute | 4.30 M MACs | 5 M | ✅ | counted from the graph |
| Latency, Cortex-M4 @ 64 MHz | ~144 ms | 200 ms | ✅ (estimate) | 4.30 M MACs ÷ (64 MHz × 0.5 MAC/cycle) + 10 ms frontend |
| Latency, plain ESP32 @ 240 MHz | **3.04 s** (29 ms frontend + 3.01 s model) | 200 ms | ❌ | **measured** (reference kernels, no SIMD; §4.7) |
| Latency, ESP32, fast kernels | **218 ms** | 200 ms (real time: 500 ms) | ❌ by 18 ms, real time ✅ | **measured** (§4.7) |
| int8 drop | −0.2 val / +0.3 test | ≤ 2 points | ✅ | measured (L1) |
| All ops int8, TFLM built-ins | yes | | ✅ | checked in the graph |
| Test macro F1 | 0.770 (val 0.807) | 0.80 | ❌ by 3 points | measured (L1) |

On an optimised Cortex-M4 the model would need ~144 ms of every 500 ms (about 29 % CPU
duty), leaving room to sleep between windows. With the library kernels the ESP32 is 20× slower than that
estimate; with the fast kernels it takes 218 ms and keeps up with the 0.5 s hop (§4.7).

## 7. Limitations

- **Accuracy target missed on test** (0.770 vs 0.80; validation 0.807). Part of the gap is
  label noise (§5). Some of it is the stricter split: the test set contains only recordists
  never seen in training.
- **Wrong counts in a live room.** The real-time firmware analyses everything, and made 4 to 5 wrong
  counts per two-minute run. Speed is no longer the limit; the model and its training data are.
- **Hardware-in-the-loop, not standalone:** the ESP32 used the laptop's microphone over USB.
- **Synthetic soundscapes.** Real campus audio has overlapping birds, wind on the microphone,
  people and reverberation. No campus recordings have been tested yet.
- **Geography.** Fewer than half of the target-species recordings are from India.
- **Counts are an activity index**, not a census of individuals.
- The listening check of training clips (`reports/qc_listen.csv`) has not been done.

## 8. Hardware roadmap

Because the model, frontend and constants are already exported as firmware files, moving
to hardware mostly means replacing the test-audio source with a microphone.

1. **Done: plain ESP32, hardware-in-the-loop** (§4.7). Firmware builds and runs, features
   and predictions match the laptop, and the arena is measured. Next: a faster board.
   An **ESP32-S3** (for example a XIAO ESP32S3 Sense with its built-in microphone) runs ESP-NN
   vector kernels and is standalone; the Arduino Nano 33 BLE Sense (Cortex-M4F + CMSIS-NN)
   is the board the original latency estimate assumed.
2. **Board:** flash the unchanged TFLite Micro `micro_speech` example to confirm the PDM
   microphone, then BirdCount with the real audio provider; play test clips from a speaker
   at 1 m and compare with L2.
3. **Feature parity:** record 10 minutes on the board and compare its features with the
   Python frontend on the same audio.
4. **Measure** latency with `micros()` around the frontend and inference, and power with a
   USB meter; add sleep between windows.
5. **Field trial:** a weatherproof box and power bank for a few hours on campus, next to a
   human observer logging birds, then fine-tune on 50–100 board-recorded clips if needed.
   An ESP32-S3 + INMP441 I2S microphone with `esp-tflite-micro` is an alternative board.

## 9. Conclusion

A 33 k-parameter int8 network (56 KB) recognises 7 campus bird species, rejects other birds
and noise, and counts calls in a streaming simulation within every TinyML resource budget. On a real
ESP32 it produced the same features and the same predictions as the laptop in a measured
57 KB arena, and with rewritten convolution kernels it needs 218 ms per window, so it counts in
real time. A microphone on the board itself is the next step.
Clip-level macro F1 is 0.770 on recordists it has never heard (0.807 on validation, 0.891
top-2), 16 points above a classic MFCC baseline and 3 points below a model 64 times larger.
Background-noise augmentation and an explicit `unknown` class were the two decisions that
mattered most for real-world use. Listening to the errors showed that the largest remaining
problem is weak labels in the source data, followed by sound-alike species, both of which
can be fixed with data rather than a bigger model.

## Reproducibility

Every number in this report comes from a script in `src/` with settings in `config.yaml`;
the README lists the commands in order. Results files: `reports/phase7/results.md` and
`results.json`, `reports/l1_host_eval_test.json`, `reports/l2_summary*.json`,
`reports/phase5_quant.json`, `reports/phase7/error_listen_summary.json`.

## Acknowledgements

Recordings from Xeno-canto (207 recordists, listed in [CREDITS.md](../CREDITS.md)), the
BirdCLEF 2024 Kaggle competition, and ESC-50 (K. J. Piczak, 2015). Built on TensorFlow,
TensorFlow Lite Micro and the TF Model Optimization Toolkit.
