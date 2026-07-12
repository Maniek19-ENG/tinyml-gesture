# TinyML Gesture Recognition — an int8 neural network in 1.4 KB of pure C

A complete TinyML pipeline built **from scratch, with zero ML libraries on
the target**: a Python/NumPy trainer produces an int8-quantised MLP, and a
dependency-free C99 inference engine runs it in **886 bytes of Cortex-M3
code + 528 bytes of weights**, using integer arithmetic only — no
TensorFlow Lite, no CMSIS-NN, no malloc, no floating point.

```
 IMU window (64×3 int16) ─▶ integer features (24) ─▶ int8 MLP 24-16-4 ─▶ gesture
                                                     idle / shake / circle / flick
```

## Why it's interesting

- **Bit-exact by construction** — the Python trainer contains an integer
  reference of the C inference path (same truncation, same rounding, same
  saturation). The test suite proves the C engine reproduces it **exactly**
  at three checkpoints (features → hidden layer → class) on 64 vectors.
- **Genuinely microcontroller-sized** — measured with `size` on a
  Cortex-M3 build: 590 B (inference) + 296 B (features) of code,
  528 B of parameters, **0 B of static RAM** (stack-only, ~120 B).
  Runs on the smallest STM32/ESP32/AVR-class parts.
- **Honest quantisation** — post-training symmetric int8 with fixed-point
  requantisation (int64 intermediate, round-half-away-from-zero). Measured
  cost of quantisation: **0.0 pp** (float 99.2% → int8 99.2% on the test set).

## Results (fully reproducible: seed 7, `make retrain`)

| Metric                      | Value                       |
|-----------------------------|-----------------------------|
| Test accuracy (float)       | 99.2 % (400 windows)        |
| Test accuracy (int8)        | 99.2 % (400 windows)        |
| Bit-exactness vs reference  | 64/64 vectors, 3 stages     |
| Code size (Cortex-M3, -Os)  | 886 B                       |
| Weights                     | 528 B                       |
| Static RAM                  | 0 B                         |
| Multiply-accumulates/inference | 448                      |

## Quick start

```bash
make            # build + run the full test suite (gcc)
make sanitize   # same tests under AddressSanitizer + UBSan
make demo       # classify one example window of each gesture
make retrain    # regenerate weights & vectors (python3 + numpy)

# cross-compile the core for ARM:
make cortex-m3                          # with arm-none-eabi-gcc
make cortex-m3 CC_ARM="python3 -m ziglang cc" \
     ARM_FLAGS="-target thumb-freestanding-eabi -mcpu=cortex_m3"
```

Expected test output:

```
bit-exactness : OK (64 vectors, 3 checkpoints each)
accuracy      : 98.3% on 60 held-out windows
== ALL TESTS PASSED ==
```

## How it works

1. **Features** (`src/gesture_features.c`) — 8 integer statistics per axis
   (mean, MAD, min/max, zero-crossings, energy, peak-to-peak, lag-1
   autocorrelation) over a 64-sample window. All arithmetic is int32/int64
   with C truncation semantics, mirrored line-by-line in the trainer.
2. **Network** (`src/tinynn.c`) — dense int8 layers with int32
   accumulators. Hidden layer requantises through a fixed-point multiplier
   (`(int64)acc * M >> S`); the output layer skips requantisation entirely
   because argmax is scale-invariant.
3. **Training** (`tools/train.py`) — NumPy MLP (Adam, 400 epochs) trained
   directly on the quantised int8 feature values, then per-tensor
   symmetric weight quantisation. The trainer exports `model_weights.h`
   and 64 test vectors (60 held-out windows + 4 saturation edge cases).

Full derivation and design decisions: [docs/DESIGN.md](docs/DESIGN.md).

## Data disclaimer (honesty matters)

The dataset is **synthetic** — four gesture classes generated with
physically-plausible models (gravity + oscillation/quadrature/impulse +
sensor noise). That makes results reproducible and CI-friendly, but real
sensor data is messier; expect lower accuracy on hardware without
retraining. `examples/stm32_integration.md` shows how to feed real
MPU-6050 samples from my [stm32-driver](https://github.com/Maniek19-ENG/stm32-driver)
project and collect a real dataset with the same feature pipeline.

## Project layout

```
├── include/tinynn.h            int8 inference API
├── include/gesture_features.h  feature extraction API
├── include/model_weights.h     GENERATED weights + quant parameters
├── src/tinynn.c                dense layers, requantisation
├── src/gesture_features.c      integer feature extraction
├── tools/train.py              trainer + bit-exact integer reference
├── tests/test_main.c           bit-exactness + accuracy + unit tests
├── tests/test_vectors.h        GENERATED reference vectors
├── examples/demo.c             CLI demo
├── examples/stm32_integration.md
└── docs/DESIGN.md              quantisation math & design write-up
```

## License

MIT — see [LICENSE](LICENSE).
