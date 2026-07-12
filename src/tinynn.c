/**
 * tinynn.c - int8 dense-layer inference. See tinynn.h for the contract.
 *
 * The requantisation uses a 64-bit intermediate ((int64)acc * mult) so it
 * is exact for any int32 accumulator; on Cortex-M3 the compiler lowers
 * this to a handful of instructions (SMULL + shifts).
 *
 * Author: Mariusz Swistak | License: MIT
 */
#include "tinynn.h"

int8_t tnn_requant(int32_t acc, int32_t mult, int8_t shift)
{
    int64_t p = (int64_t)acc * (int64_t)mult;
    int64_t half = (int64_t)1 << (shift - 1);

    /* round half away from zero, matching the Python reference */
    int64_t q = (p >= 0) ? ((p + half) >> shift) : (-((-p + half) >> shift));

    if (q >  127) q =  127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

void tnn_dense(const tnn_dense_t *layer, const int8_t *in, int8_t *out)
{
    const int8_t *w = layer->weights;

    for (int16_t o = 0; o < layer->out_dim; ++o) {
        int32_t acc = layer->bias[o];
        for (int16_t i = 0; i < layer->in_dim; ++i) {
            acc += (int32_t)w[i] * (int32_t)in[i];
        }
        w += layer->in_dim;

        if (layer->relu && acc < 0) acc = 0;
        out[o] = tnn_requant(acc, layer->mult, layer->shift);
    }
}

int tnn_classify(const tnn_dense_t *layer, const int8_t *in, int32_t *scores)
{
    const int8_t *w = layer->weights;
    int best = 0;
    int32_t best_score = 0;

    for (int16_t o = 0; o < layer->out_dim; ++o) {
        int32_t acc = layer->bias[o];
        for (int16_t i = 0; i < layer->in_dim; ++i) {
            acc += (int32_t)w[i] * (int32_t)in[i];
        }
        w += layer->in_dim;

        if (scores) scores[o] = acc;
        if (o == 0 || acc > best_score) { best_score = acc; best = o; }
    }
    return best;
}
