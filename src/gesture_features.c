/**
 * gesture_features.c - see gesture_features.h. Eight features per axis:
 *   0 mean            1 mean abs deviation   2 max        3 min
 *   4 zero crossings  5 energy (var-like)    6 peak-peak  7 lag-1 autocorr
 *
 * Author: Mariusz Swistak | License: MIT
 */
#include "gesture_features.h"
#include "tinynn.h"   /* tnn_requant for the quantisation step */

/* C-style truncation is native here; helpers keep intent obvious. */
static int32_t tdiv32(int32_t a, int32_t b) { return a / b; }
static int32_t tdiv64(int64_t a, int32_t b) { return (int32_t)(a / b); }

void features_extract(const int16_t *window, int32_t *feat)
{
    for (int axis = 0; axis < GESTURE_AXES; ++axis) {
        int32_t sum = 0, maxv = INT32_MIN, minv = INT32_MAX;

        for (int s = 0; s < GESTURE_WIN; ++s) {
            int32_t v = window[s * GESTURE_AXES + axis];
            sum += v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        int32_t mean = tdiv32(sum, GESTURE_WIN);

        int32_t mad = 0, zc = 0;
        int64_t energy = 0, lag1 = 0;
        int32_t prev = 0;

        for (int s = 0; s < GESTURE_WIN; ++s) {
            int32_t d = window[s * GESTURE_AXES + axis] - mean;
            mad    += (d >= 0) ? d : -d;
            energy += (int64_t)d * d;
            if (s > 0) {
                lag1 += (int64_t)d * prev;
                if ((d > 0 && prev < 0) || (d < 0 && prev > 0)) zc++;
            }
            prev = d;
        }

        int32_t *f = feat + axis * FEAT_PER_AXIS;
        f[0] = mean;
        f[1] = tdiv32(mad, GESTURE_WIN);
        f[2] = maxv;
        f[3] = minv;
        f[4] = zc;
        f[5] = tdiv64(energy / GESTURE_WIN, 16);  /* scale into int32 range */
        f[6] = maxv - minv;
        f[7] = tdiv64(lag1 / GESTURE_WIN, 16);
    }
}

void features_quantise(const int32_t *feat,
                       const int32_t *offset, const int32_t *mult,
                       int8_t shift, int8_t *out)
{
    for (int i = 0; i < GESTURE_NFEAT; ++i) {
        out[i] = tnn_requant(feat[i] - offset[i], mult[i], shift);
    }
}
