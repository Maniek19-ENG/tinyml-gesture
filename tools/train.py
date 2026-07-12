#!/usr/bin/env python3
"""
train.py - trains the gesture classifier and exports int8 weights to C.

Pipeline (all deterministic, seed=7):
  1. generate a synthetic IMU gesture dataset (4 classes, int16 milli-g)
  2. extract integer features EXACTLY like src/features.c (trunc division)
  3. train a float MLP 24 -> 16 (ReLU) -> 4 with Adam
  4. post-training quantisation to int8 (per-tensor, symmetric)
  5. run a bit-exact integer reference of the C inference path
  6. export include/model_weights.h and tests/test_vectors.h

Usage:  python3 tools/train.py
Author: Mariusz Swistak | License: MIT
"""
import numpy as np

rng = np.random.default_rng(7)

WIN, AXES = 64, 3
NFEAT = 24
HIDDEN = 16
CLASSES = ["idle", "shake", "circle", "flick"]
NC = len(CLASSES)
G = 1000  # 1 g in milli-g

# ------------------------------------------------------------------ #
# 1. synthetic dataset                                                #
# ------------------------------------------------------------------ #
def gen_window(cls):
    t = np.arange(WIN) / 100.0
    x = np.zeros((WIN, AXES))
    x[:, 2] = G                                   # gravity on Z
    if cls == 0:    # idle: sensor noise + slow drift
        x += rng.normal(0, 15, (WIN, AXES))
        x[:, 0] += 40 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6))
    elif cls == 1:  # shake: strong high-frequency oscillation on X/Y
        f = rng.uniform(4.5, 7.5)
        a = rng.uniform(500, 1100)
        x[:, 0] += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6))
        x[:, 1] += 0.7 * a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6))
        x += rng.normal(0, 40, (WIN, AXES))
    elif cls == 2:  # circle: quadrature low-frequency on X/Y
        f = rng.uniform(1.0, 2.0)
        a = rng.uniform(300, 700)
        ph = rng.uniform(0, 6)
        x[:, 0] += a * np.sin(2 * np.pi * f * t + ph)
        x[:, 1] += a * np.cos(2 * np.pi * f * t + ph)
        x += rng.normal(0, 30, (WIN, AXES))
    else:           # flick: single sharp spike + ringing
        c = rng.integers(12, 48)
        a = rng.uniform(900, 1800) * rng.choice([-1, 1])
        pulse = a * np.exp(-0.5 * ((np.arange(WIN) - c) / 2.2) ** 2)
        ring = 0.3 * a * np.exp(-(np.arange(WIN) - c) / 8.0) \
                     * np.sin(2 * np.pi * 8 * t)
        ring[:c] = 0
        x[:, rng.integers(0, 2)] += pulse + ring
        x += rng.normal(0, 25, (WIN, AXES))
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)

def make_set(n_per_class):
    X, y = [], []
    for c in range(NC):
        for _ in range(n_per_class):
            X.append(gen_window(c)); y.append(c)
    return np.array(X), np.array(y)

Xtr_raw, ytr = make_set(300)
Xte_raw, yte = make_set(100)

# ------------------------------------------------------------------ #
# 2. integer features - EXACT mirror of src/features.c                #
# ------------------------------------------------------------------ #
def tdiv(a, b):
    """C-style integer division (truncation toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q

def features(win):
    f = []
    for axis in range(AXES):
        col = [int(v) for v in win[:, axis]]
        s = sum(col)
        mean = tdiv(s, WIN)
        maxv, minv = max(col), min(col)
        mad = zc = 0
        energy = lag1 = 0
        prev = 0
        for i, v in enumerate(col):
            d = v - mean
            mad += d if d >= 0 else -d
            energy += d * d
            if i > 0:
                lag1 += d * prev
                if (d > 0 > prev) or (d < 0 < prev):
                    zc += 1
            prev = d
        f += [mean, tdiv(mad, WIN), maxv, minv, zc,
              tdiv(tdiv(energy, WIN), 16), maxv - minv,
              tdiv(tdiv(lag1, WIN), 16)]
    return f

Ftr = np.array([features(w) for w in Xtr_raw], dtype=np.int64)
Fte = np.array([features(w) for w in Xte_raw], dtype=np.int64)

# ------------------------------------------------------------------ #
# 2b. feature quantisation params (offset/mult, shared shift)         #
# ------------------------------------------------------------------ #
FEAT_SHIFT = 16
feat_off = np.round(Ftr.mean(axis=0)).astype(np.int64)
sigma = np.maximum(Ftr.std(axis=0), 1.0)
feat_mult = np.clip(np.round(100.0 * (1 << FEAT_SHIFT) / (3.0 * sigma)),
                    1, 2**31 - 1).astype(np.int64)

def requant(acc, mult, shift):
    """EXACT mirror of tnn_requant(): round half away from zero, saturate."""
    p = int(acc) * int(mult)
    half = 1 << (shift - 1)
    q = (p + half) >> shift if p >= 0 else -((-p + half) >> shift)
    return max(-128, min(127, q))

def quant_feats(F):
    Q = np.zeros_like(F, dtype=np.int64)
    for r in range(F.shape[0]):
        for i in range(NFEAT):
            Q[r, i] = requant(F[r, i] - feat_off[i], feat_mult[i], FEAT_SHIFT)
    return Q

Qtr = quant_feats(Ftr).astype(np.float64)   # train on the int8 values
Qte = quant_feats(Fte).astype(np.float64)

# ------------------------------------------------------------------ #
# 3. float MLP training (24 -> 16 ReLU -> 4), Adam, cross-entropy     #
# ------------------------------------------------------------------ #
def init(shape, fan_in):
    return rng.normal(0, np.sqrt(2.0 / fan_in), shape)

W1, b1 = init((HIDDEN, NFEAT), NFEAT), np.zeros(HIDDEN)
W2, b2 = init((NC, HIDDEN), HIDDEN), np.zeros(NC)
params = [W1, b1, W2, b2]
m = [np.zeros_like(p) for p in params]
v = [np.zeros_like(p) for p in params]

Y1h = np.eye(NC)[ytr]
lr, beta1, beta2, eps = 0.01, 0.9, 0.999, 1e-8
Xin = Qtr / 1.0

for epoch in range(1, 401):
    z1 = Xin @ W1.T + b1
    h = np.maximum(z1, 0)
    z2 = h @ W2.T + b2
    z2 -= z2.max(axis=1, keepdims=True)
    p = np.exp(z2); p /= p.sum(axis=1, keepdims=True)

    dz2 = (p - Y1h) / len(Xin)
    gW2, gb2 = dz2.T @ h, dz2.sum(axis=0)
    dh = dz2 @ W2
    dz1 = dh * (z1 > 0)
    gW1, gb1 = dz1.T @ Xin, dz1.sum(axis=0)

    for i, g in enumerate([gW1, gb1, gW2, gb2]):
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * g * g
        mh = m[i] / (1 - beta1 ** epoch)
        vh = v[i] / (1 - beta2 ** epoch)
        params[i] -= lr * mh / (np.sqrt(vh) + eps)
W1, b1, W2, b2 = params

def float_acc(Q, y):
    h = np.maximum(Q @ W1.T + b1, 0)
    return (np.argmax(h @ W2.T + b2, axis=1) == y).mean()

print(f"float accuracy   train {float_acc(Qtr, ytr)*100:5.1f}%  "
      f"test {float_acc(Qte, yte)*100:5.1f}%")

# ------------------------------------------------------------------ #
# 4. post-training quantisation (symmetric per-tensor)                #
# ------------------------------------------------------------------ #
s_w1 = np.abs(W1).max() / 127.0
W1q = np.clip(np.round(W1 / s_w1), -127, 127).astype(np.int64)
b1q = np.round(b1 / s_w1).astype(np.int64)

h_float = np.maximum(Qtr @ W1.T + b1, 0)
s_h = max(h_float.max() / 127.0, 1e-6)

S1 = 24
M1 = int(round(s_w1 / s_h * (1 << S1)))
assert 0 < M1 < 2**31

s_w2 = np.abs(W2).max() / 127.0
W2q = np.clip(np.round(W2 / s_w2), -127, 127).astype(np.int64)
b2q = np.round(b2 / (s_w2 * s_h)).astype(np.int64)

# ------------------------------------------------------------------ #
# 5. bit-exact integer reference of the C inference                   #
# ------------------------------------------------------------------ #
def int_infer(feat_row):
    x = [requant(int(feat_row[i]) - int(feat_off[i]),
                 int(feat_mult[i]), FEAT_SHIFT) for i in range(NFEAT)]
    hq = []
    for o in range(HIDDEN):
        acc = int(b1q[o]) + sum(int(W1q[o, i]) * x[i] for i in range(NFEAT))
        if acc < 0: acc = 0
        hq.append(requant(acc, M1, S1))
    scores = []
    for o in range(NC):
        acc = int(b2q[o]) + sum(int(W2q[o, i]) * hq[i] for i in range(HIDDEN))
        scores.append(acc)
    return x, hq, int(np.argmax(scores))

pred_tr = np.array([int_infer(f)[2] for f in Ftr])
pred_te = np.array([int_infer(f)[2] for f in Fte])
acc_tr = (pred_tr == ytr).mean() * 100
acc_te = (pred_te == yte).mean() * 100
print(f"int8  accuracy   train {acc_tr:5.1f}%  test {acc_te:5.1f}%")
assert acc_te >= 90.0, "quantised accuracy regression"

# ------------------------------------------------------------------ #
# 6. export C headers                                                 #
# ------------------------------------------------------------------ #
def carr(name, ctype, vals, per_line=12):
    lines = []
    vals = list(vals)
    for i in range(0, len(vals), per_line):
        lines.append("    " + ", ".join(str(int(x)) for x in vals[i:i+per_line]))
    return f"static const {ctype} {name}[{len(vals)}] = {{\n" + ",\n".join(lines) + "\n};\n"

hdr = f"""/* model_weights.h - GENERATED by tools/train.py. Do not edit.
 *
 * Gesture classifier: {NFEAT} features -> {HIDDEN} (ReLU) -> {NC} classes
 * Classes: {", ".join(f"{i}={c}" for i, c in enumerate(CLASSES))}
 * Quantised accuracy: train {acc_tr:.1f}%, test {acc_te:.1f}% (seed 7)
 */
#ifndef MODEL_WEIGHTS_H
#define MODEL_WEIGHTS_H

#include <stdint.h>
#include "tinynn.h"
#include "gesture_features.h"

#define MODEL_HIDDEN {HIDDEN}
#define MODEL_CLASSES {NC}
#define FEAT_SHIFT {FEAT_SHIFT}
#define MODEL_M1 {M1}
#define MODEL_S1 {S1}

static const char * const model_class_names[{NC}] =
    {{ {", ".join(chr(34)+c+chr(34) for c in CLASSES)} }};

{carr("model_feat_offset", "int32_t", feat_off)}
{carr("model_feat_mult", "int32_t", feat_mult)}
{carr("model_w1", "int8_t", W1q.flatten())}
{carr("model_b1", "int32_t", b1q)}
{carr("model_w2", "int8_t", W2q.flatten())}
{carr("model_b2", "int32_t", b2q)}
static const tnn_dense_t model_layer1 = {{
    GESTURE_NFEAT, MODEL_HIDDEN, model_w1, model_b1, MODEL_M1, MODEL_S1, 1
}};
static const tnn_dense_t model_layer2 = {{
    MODEL_HIDDEN, MODEL_CLASSES, model_w2, model_b2, 0, 0, 0
}};

#endif /* MODEL_WEIGHTS_H */
"""
open("include/model_weights.h", "w").write(hdr)

# --- test vectors: 15 per class from the test set + 4 edge cases ---- #
sel = []
for c in range(NC):
    idx = np.where(yte == c)[0][:15]
    sel.extend(idx.tolist())

edge = [np.zeros((WIN, AXES), np.int16),
        np.full((WIN, AXES), 32767, np.int16),
        np.full((WIN, AXES), -32768, np.int16),
        np.tile(np.array([[32767, -32768, 32767]], np.int16), (WIN, 1))]
edge[3][::2] *= -1

vec_windows, vec_true, vec_pred, vec_featq, vec_hidden = [], [], [], [], []
for i in sel:
    x, hq, pred = int_infer(Fte[i])
    vec_windows.append(Xte_raw[i]); vec_true.append(int(yte[i]))
    vec_pred.append(pred); vec_featq.append(x); vec_hidden.append(hq)
for w in edge:
    f = features(w)
    x, hq, pred = int_infer(np.array(f))
    vec_windows.append(w); vec_true.append(-1)   # -1 = no ground truth
    vec_pred.append(pred); vec_featq.append(x); vec_hidden.append(hq)

NV = len(vec_windows)
tv = f"""/* test_vectors.h - GENERATED by tools/train.py. Do not edit.
 * {NV} vectors: 60 held-out test windows (15/class) + 4 edge cases.
 * expected_class = bit-exact prediction of the Python integer reference;
 * true_class = ground-truth label (-1 for synthetic edge cases).
 */
#ifndef TEST_VECTORS_H
#define TEST_VECTORS_H
#include <stdint.h>

#define TV_COUNT {NV}

{carr("tv_true", "int8_t", vec_true)}
{carr("tv_expected", "int8_t", vec_pred)}
{carr("tv_windows", "int16_t", np.array(vec_windows).flatten(), 16)}
{carr("tv_featq", "int8_t", np.array(vec_featq).flatten(), 24)}
{carr("tv_hidden", "int8_t", np.array(vec_hidden).flatten(), 16)}

#endif /* TEST_VECTORS_H */
"""
open("tests/test_vectors.h", "w").write(tv)

int_match = (pred_te == np.array([int_infer(f)[2] for f in Fte])).all()
print(f"exported {NV} test vectors; reference self-consistency: {int_match}")
print(f"model size: w1 {W1q.size} + w2 {W2q.size} int8, "
      f"b {b1q.size + b2q.size} int32 = "
      f"{W1q.size + W2q.size + 4*(b1q.size + b2q.size)} bytes of parameters")
