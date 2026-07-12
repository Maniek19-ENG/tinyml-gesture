# Design notes — TinyML from scratch

## Goals

1. No ML runtime on the target: the "model" is two const arrays and ~60
   lines of integer C.
2. Bit-exact reproducibility: anyone can rerun `make retrain && make` and
   get identical weights, vectors and results (fixed seed, deterministic
   pipeline).
3. Honest engineering: measured numbers only, synthetic-data disclaimer,
   saturation edge cases in the test suite.

## Quantisation scheme

**Inputs.** Each int32 feature `f` maps to int8 with per-feature affine
parameters chosen from training statistics (offset = mean, 3σ → ±100):

    x_q = sat8( round((f - offset) * mult / 2^16) )

**Hidden layer.** Weights use symmetric per-tensor int8
(`s_w1 = max|W1| / 127`); biases are int32 in the accumulator scale
(`b / s_w1`). After ReLU the int32 accumulator is rescaled to the int8
activation scale `s_h` (calibrated as `max h / 127` on the training set)
with a fixed-point multiplier:

    M1 = round(s_w1 / s_h * 2^24)
    h_q = sat8( round_half_away(acc * M1 / 2^24) )

The multiply uses an int64 intermediate, so it is exact for any int32
accumulator. Rounding is half-away-from-zero — chosen because it is
symmetric (no bias toward negative values) and cheap in C.

**Output layer.** No requantisation at all: argmax over the int32
accumulators equals argmax over the real-valued logits because the scale
`s_w2 * s_h` is positive. One less operation, one less approximation.

**Training on quantised inputs.** The float network is trained directly
on the int8 feature values (as floats). This folds the input quantisation
into training, so post-training weight quantisation is the only source of
error — measured at 0.0 pp on this task.

## Why these features?

Raw-waveform networks need convolutions and far more parameters. Eight
per-axis statistics separate the four gesture classes almost linearly:
shake = high energy + many zero crossings; circle = high energy + strong
positive lag-1 autocorrelation (smooth waveform); flick = large
peak-to-peak with low average energy; idle = everything small. The MLP
mostly learns thresholds and pairwise interactions, which is why 16
hidden units suffice.

## Bit-exactness strategy

Two implementations of the same integer algorithm (Python + C) can drift
apart through three subtle differences, all handled explicitly:

| Pitfall                  | Handling                                     |
|--------------------------|----------------------------------------------|
| `/` truncates toward zero in C, floors in Python | `tdiv()` helper in the trainer mirrors C |
| rounding in requantisation | identical round-half-away-from-zero in both |
| overflow                 | int64 accumulators where products exceed int32; edge-case vectors (all ±32767/-32768) in the test suite prove no UB (also run under UBSan) |

The test suite compares C against the Python reference at three stages
(quantised features, hidden activations, predicted class), so any drift
is localised immediately.

## Measured footprint (Cortex-M3, -Os)

| Component            | Flash  | RAM (static) |
|----------------------|--------|--------------|
| tinynn.c             | 590 B  | 0            |
| gesture_features.c   | 296 B  | 0            |
| weights + params     | 528 B  | 0 (const)    |
| **Total**            | **1414 B** | **0**    |

Working memory lives on the stack: 24 int32 features + 24+16 int8
activations ≈ 140 B peak.

Per inference: 24·16 + 16·4 = 448 multiply-accumulates plus feature
extraction (~64·3 passes) — well under 50 µs at 72 MHz.

## Possible extensions

- Real dataset capture via the STM32 MPU-6050 driver (same feature code
  runs on both sides — see examples/stm32_integration.md).
- Quantisation-aware training for harder tasks where PTQ costs accuracy.
- CMSIS-NN backend comparison (SMLAD dual-MAC) for cycle benchmarks.
