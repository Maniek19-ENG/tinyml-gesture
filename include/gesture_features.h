/**
 * gesture_features.h - integer feature extraction for IMU gesture windows.
 *
 * Input : window of GESTURE_WIN samples x 3 axes, int16 (milli-g)
 * Output: GESTURE_NFEAT int32 features, later quantised to int8 with the
 *         per-feature (offset, mult, shift) parameters baked at training.
 *
 * Everything is integer arithmetic with C truncation semantics; the
 * Python trainer replicates it operation-for-operation so the exported
 * test vectors are bit-exact.
 *
 * Author: Mariusz Swistak | License: MIT
 */
#ifndef GESTURE_FEATURES_H
#define GESTURE_FEATURES_H

#include <stdint.h>

#define GESTURE_WIN        64   /* samples per window (0.64 s @ 100 Hz) */
#define GESTURE_AXES        3
#define FEAT_PER_AXIS       8
#define GESTURE_NFEAT      (GESTURE_AXES * FEAT_PER_AXIS)

/** Extract GESTURE_NFEAT int32 features from a raw window.
 *  `window` is sample-major: window[s*3 + axis]. */
void features_extract(const int16_t *window, int32_t *feat);

/** Quantise int32 features to int8 net inputs using baked parameters. */
void features_quantise(const int32_t *feat,
                       const int32_t *offset, const int32_t *mult,
                       int8_t shift, int8_t *out);

#endif /* GESTURE_FEATURES_H */
