# BirdCount - Phase 7 results

## Model comparison (test split, clips from recordists never seen in training)

| Model | Params | Size (KB) | Macro F1 float (mean ± sd, 3 seeds) | Macro F1 int8 | Arena (KB) | MACs (M) | Est. latency (ms) |
|---|---|---|---|---|---|---|---|
| Baseline (MFCC + LR) | 360 | n/a | 0.610 | n/a | n/a | n/a | n/a |
| BirdCount-Tiny w32 (r1) | 7,177 | 20.7 | 0.725 ± 0.021 | 0.716 | 31.2 | 1.41 | 54 |
| BirdCount-Tiny w48 (r1) | 13,833 | 30.6 | 0.746 ± 0.016 | 0.733 | 46.9 | 2.80 | 97 |
| BirdCount-Tiny w64 (r1) | 22,537 | 42.5 | 0.752 ± 0.016 | 0.762 | 62.5 | 4.64 | 155 |
| Tiny w64 + mixup (r2) | 22,537 | 42.5 | 0.778 ± 0.006 | 0.777 | 62.5 | 4.64 | 155 |
| Tiny w80 early-stride + mixup (r3, DEPLOYED) | 33,289 | 56.5 | 0.768 ± 0.008 | 0.770 | 49.2 | 4.30 | 144 |
| Reference CNN | 2,134,089 | 8336.3 | 0.800 ± 0.016 | n/a | n/a | n/a | n/a |

int8 / size / arena / MACs / latency: the seed with the best VALIDATION F1. Arena = activation buffers (TFLM greedy planner replica). Latency = ESTIMATE from MACs, not measured.

## Clip level, deployed int8 model (test)

accuracy 0.797 · macro F1 0.770 · top-2 accuracy 0.891

| Class | Precision | Recall | F1 |
|---|---|---|---|
| houcro | 0.795 | 0.857 | 0.825 |
| asikoe | 0.847 | 0.851 | 0.849 |
| commyn | 0.606 | 0.603 | 0.604 |
| rebbul | 0.670 | 0.710 | 0.689 |
| roripa | 0.532 | 0.851 | 0.655 |
| purs | 0.674 | 0.727 | 0.700 |
| cobbar | 0.985 | 0.939 | 0.961 |
| noise | 0.969 | 0.955 | 0.962 |
| unknown | 0.768 | 0.614 | 0.682 |

## Robustness (bird test clips + test-split noise)

| SNR | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| macro F1 | 0.751 | 0.755 | 0.755 | 0.719 | 0.669 |

## Count error per species per soundscape (test soundscapes, tuned thresholds)

| Scenario | Species | True | Counted | Abs. error | Rel. error % |
|---|---|---|---|---|---|
| quiet_morning | houcro | 8 | 7 | -1 | -12.5 |
| quiet_morning | asikoe | 10 | 6 | -4 | -40.0 |
| quiet_morning | commyn | 13 | 6 | -7 | -53.8 |
| quiet_morning | rebbul | 16 | 11 | -5 | -31.2 |
| quiet_morning | roripa | 8 | 8 | +0 | 0.0 |
| quiet_morning | purs | 11 | 10 | -1 | -9.1 |
| quiet_morning | cobbar | 16 | 13 | -3 | -18.8 |
| busy_afternoon | houcro | 18 | 14 | -4 | -22.2 |
| busy_afternoon | asikoe | 22 | 20 | -2 | -9.1 |
| busy_afternoon | commyn | 15 | 8 | -7 | -46.7 |
| busy_afternoon | rebbul | 27 | 15 | -12 | -44.4 |
| busy_afternoon | roripa | 17 | 24 | +7 | 41.2 |
| busy_afternoon | purs | 19 | 13 | -6 | -31.6 |
| busy_afternoon | cobbar | 13 | 9 | -4 | -30.8 |
| rain | houcro | 12 | 10 | -2 | -16.7 |
| rain | asikoe | 13 | 7 | -6 | -46.2 |
| rain | commyn | 10 | 9 | -1 | -10.0 |
| rain | rebbul | 8 | 3 | -5 | -62.5 |
| rain | roripa | 13 | 18 | +5 | 38.5 |
| rain | purs | 5 | 6 | +1 | 20.0 |
| rain | cobbar | 8 | 5 | -3 | -37.5 |
| ALL (pooled) | houcro | 38 | 31 | -7 | -18.4 |
| ALL (pooled) | asikoe | 45 | 33 | -12 | -26.7 |
| ALL (pooled) | commyn | 38 | 24 | -14 | -36.8 |
| ALL (pooled) | rebbul | 51 | 29 | -22 | -43.1 |
| ALL (pooled) | roripa | 38 | 53 | +15 | 39.5 |
| ALL (pooled) | purs | 35 | 34 | -1 | -2.9 |
| ALL (pooled) | cobbar | 37 | 27 | -10 | -27.0 |

Counts are detection events per species: an activity index, not a number of individual birds.

## Ablations (w80 early-stride, 3 seeds, mean ± sd)

| Variant | Val macro F1 | Test macro F1 | Test 'unknown' clips called a target |
|---|---|---|---|
| deployed (all augs, unknown class, 40 mels) | 0.848 ± 0.010 | 0.824 ± 0.018 | 33.9% |
| nonoise | 0.846 ± 0.002 | 0.818 ± 0.009 | 34.1% |
| nounknown | 0.859 ± 0.006 | 0.840 ± 0.004 | 96.8% |
| mel32 | 0.847 ± 0.012 | 0.822 ± 0.016 | 30.7% |

Shared footing: clips that are not `unknown`, macro F1 over the 7 species + noise.

With vs without background-noise augmentation on the same noisy test clips (float, 3 seeds):

| Model | 0 dB | 5 dB | 10 dB |
|---|---|---|---|
| deployed (noise aug) | 0.668 ± 0.009 | 0.725 ± 0.006 | 0.745 ± 0.007 |
| no noise aug | 0.499 ± 0.033 | 0.626 ± 0.043 | 0.696 ± 0.029 |

| Quantization | Val macro F1 | Test macro F1 |
|---|---|---|
| float | 0.809 | 0.767 |
| ptq_int8 | 0.807 | 0.770 |
| qat_int8 | 0.804 | 0.771 |

## Error analysis: 20 most confident int8 mistakes (auto tags; listen and confirm in error_analysis_listen.csv)

- confusable species: 9
- other bird called a target: 6
- target called other bird: 5

After listening (20 of 20 clips checked by ear):

| True → predicted | Clips | Recordings | Listen group |
|---|---|---|---|
| purs → houcro | 7 | 2 | label error |
| unknown → roripa | 5 | 1 | confusable species |
| cobbar → unknown | 4 | 1 | label error |
| commyn → unknown | 1 | 1 | label error |
| roripa → commyn | 1 | 1 | label error |
| roripa → purs | 1 | 1 | confusable species |
| unknown → rebbul | 1 | 1 | confusable species |

Totals: label error 13, confusable species 7

