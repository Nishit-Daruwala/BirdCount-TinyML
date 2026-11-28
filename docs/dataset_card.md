# BirdCount dataset card

## Summary

| | |
|---|---|
| Task | 9-class audio classification of 1 s windows: 7 bird species + `noise` + `unknown` |
| Audio | 16 kHz mono, 1.0 s clips, 300 Hz high-pass, peak-normalised to −1 dBFS |
| Size | 21,195 clips from 2,422 recordings (1,219 bird recordings by 207 recordists + 1,203 ESC-50 clips) |
| Split | train / val / test ≈ 70 / 15 / 15 %, grouped by **recordist** |
| Sources | Xeno-canto API v3, BirdCLEF 2024 (Kaggle, Xeno-canto subset), ESC-50 |
| Licences | Creative Commons, mostly NonCommercial (see below) |
| Distribution | **Not redistributed.** Rebuild it with the scripts in `src/` (see README). |

## Classes

Target species were chosen as common, vocal birds on Indian university campuses.

| Code | Species | Recordings | Of which from India | Recordists | Clips |
|---|---|---|---|---|---|
| `houcro` | House Crow (*Corvus splendens*) | 120 | 58 | 56 | 1,517 |
| `asikoe` | Asian Koel (*Eudynamys scolopaceus*) | 116 | 84 | 64 | 1,411 |
| `commyn` | Common Myna (*Acridotheres tristis*) | 128 | 47 | 51 | 1,502 |
| `rebbul` | Red-vented Bulbul (*Pycnonotus cafer*) | 134 | 61 | 49 | 1,651 |
| `roripa` | Rose-ringed Parakeet (*Psittacula krameri*) | 126 | 54 | 49 | 1,297 |
| `purs` | Purple Sunbird (*Cinnyris asiaticus*) | 137 | 77 | 32 | 1,702 |
| `cobbar` | Coppersmith Barbet (*Psilopogon haemacephalus*) | 110 | 38 | 64 | 1,950 |
| `unknown` | 14 other local birds (below) | 348 | 348 | 76 | 4,980 |
| `noise` | ESC-50 environmental sounds (no birds) | 1,203 | – | – | 5,185 |

**`unknown` species** (all recorded in India). They include look-alikes and sound-alikes of
the targets so that the model learns to reject them: Black Drongo, White-cheeked Barbet,
Red-whiskered Bulbul, Purple-rumped Sunbird, Indian Robin, Large-billed Crow, Ashy Prinia,
Spotted Dove, Jungle Babbler, Common Tailorbird, Red-wattled Lapwing, Greater Coucal,
White-throated Kingfisher, Indian Grey Hornbill.

**`noise`**: the 31 non-animal ESC-50 categories (rain, wind, engines, footsteps, human
sounds, household sounds and so on). All animal categories are excluded, so `noise` never
contains a bird. Near-silent windows and windows with more than 20 % digital silence
are dropped.

## How clips were made

1. **Download.** Xeno-canto quality A and B recordings; 40 extra Coppersmith Barbet
   recordings came from BirdCLEF 2024 (the rarest class). Every file is fully decoded and
   checked (`src/validate_raw.py`), and duplicates by MD5 are removed.
2. **Trim.** 2.5 s are cut from each end (recordist speech is common there).
3. **Find calls.** The band energy (1–8 kHz; 400–1500 Hz for the low-pitched barbet) is
   computed in 20 ms frames. A call is where it rises above median + 2 × MAD, the window
   peak is at least 10 dB above the recording's median, and the event is at least 0.1 s long.
4. **Cut windows.** 1 s windows are centred on the events (sliding by 0.5 s over long
   events), at least 0.25 s apart, and at most 30 per recording so a few long recordings
   cannot dominate.
5. **Deduplicate.** 53 clips with identical audio across recordings were removed.

Labels are **weak**: a clip inherits the species of the recording it was cut from. If a
different bird is louder in that second (for example a crow behind a sunbird), the clip
is mislabelled. The Phase 7 listening check found this in 13 of the 20 most confident
model errors (see the report).

## Split

- Grouped by **recordist** with `StratifiedGroupKFold`, so all recordings by one person go
  to one split. An audit found that grouping by recording alone let same-session uploads
  (the same bird, consecutive Xeno-canto IDs, even identical audio) cross between train and test.
- Every class appears in every split. `data/splits.csv` was frozen before training.
- **Train balancing** (train only): birds capped at 1,500 clips, `unknown` at 1.5× and
  `noise` at 2× the mean bird class, picked round-robin across recordings. Val and test are
  never subsampled.

| Split | Recordings | Recordists | Clips |
|---|---|---|---|
| train | 1,744 | 823 | 15,281 (11,969 used after balancing) |
| val | 341 | 156 | 3,034 |
| test | 337 | 167 | 2,880 |

(ESC-50 clips are grouped by their Freesound source, which counts as the recordist here.)

Clips per class and split: `reports/split_summary.csv`.

## Features

The TFLite Micro audio frontend (the same C code as on the microcontroller): 30 ms windows,
20 ms hop, 40 mel channels from 300 Hz to 8 kHz, log scale, noise reduction and PCAN off,
mapped to int8. One 1 s clip gives a 49 × 40 int8 matrix. On-the-fly augmentation for
training: background noise from train-split noise clips (0–20 dB SNR), time shift,
gain, small pitch shift, a cheap-microphone low-pass, and mixup.

## Synthetic soundscapes (L2)

Built from **val** and **test** clips only (`src/make_soundscape.py`, seed 7). Calls are
placed on noise beds with at least 2 s gaps, and 20 % of the calls are `unknown` birds.

| Scenario | Val | Test | Calls / min | SNR |
|---|---|---|---|---|
| quiet morning | 20 min | 30 min | 4 | 10–20 dB |
| busy afternoon | 20 min | 30 min | 6 | 0–10 dB |
| rain | 20 min | 30 min | 3 | 0–15 dB |
| noise only | 20 min | 60 min | 0 | – |

## Licences

| Source | Licence | Recordings |
|---|---|---|
| Xeno-canto | CC BY-NC-SA 4.0 / 3.0 | 761 |
| Xeno-canto | CC BY-NC-ND 4.0 / 3.0 / 2.5 | 397 |
| Xeno-canto | CC BY-SA, CC BY, CC0 | 23 |
| BirdCLEF 2024 (Xeno-canto) | CC BY-NC-SA 4.0 / 3.0 | 38 |
| ESC-50 | CC BY-NC 3.0 | 1,203 |

Exact per-recording licences: `reports/licence_summary.csv` and [CREDITS.md](../CREDITS.md).
Because most licences are NonCommercial and many are NoDerivatives, no audio, clips or
features are published. The Kaggle training dataset is private.

## Known issues

- **Weak labels**, as described above. Most of these are in quality-B recordings.
- **Geography.** Only 48 % of the target-species recordings come from India. Calls, dialects
  and background sounds may differ on a real campus.
- **Clean source audio.** Xeno-canto recordings are made with good microphones aimed at the
  bird, so real campus audio will be noisier. Noise augmentation and the cheap-microphone
  test in L2 only partly cover this.
- **Coppersmith Barbet** has the most clips but the fewest Indian recordings; its repetitive
  "tuk" is easy for the model (F1 0.96), so its score may be optimistic.
- The listening check of 180 clips (`reports/qc_listen.csv`) has not been done yet.
