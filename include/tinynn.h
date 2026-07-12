/**
 * tinynn.h - minimal int8 neural-network inference for microcontrollers.
 *
 * Design constraints (all deliberate):
 *   - pure C99, no dependencies, no malloc, no floating point
 *   - int8 weights, int32 accumulators, fixed-point requantisation
 *   - deterministic: bit-exact against the Python reference
 *
 * Author: Mariusz Swistak | License: MIT
 */
#ifndef TINYNN_H
#define TINYNN_H

#include <stdint.h>

/** Fully-connected layer: y = requant(W x + b), optional ReLU. */
typedef struct {
    int16_t        in_dim;
    int16_t        out_dim;
    const int8_t  *weights;   /* out_dim x in_dim, row-major          */
    const int32_t *bias;      /* out_dim                              */
    int32_t        mult;      /* requant multiplier (Q0.31-ish int)   */
    int8_t         shift;     /* requant right shift                  */
    int8_t         relu;      /* 1 = apply ReLU before requant        */
} tnn_dense_t;

/**
 * Run one dense layer.
 *  in  : in_dim int8 activations
 *  out : out_dim int8 activations (requantised)
 */
void tnn_dense(const tnn_dense_t *layer, const int8_t *in, int8_t *out);

/**
 * Run the final classifier layer WITHOUT requantisation and return the
 * argmax class. Raw int32 scores are written to `scores` (may be NULL).
 * Keeping the last layer in int32 avoids a useless quantisation step -
 * argmax is scale-invariant.
 */
int tnn_classify(const tnn_dense_t *layer, const int8_t *in,
                 int32_t *scores);

/** Fixed-point requantisation helper, exposed for tests.
 *  Computes round((acc * mult) / 2^shift) with round-half-away-from-zero,
 *  saturated to [-128, 127]. */
int8_t tnn_requant(int32_t acc, int32_t mult, int8_t shift);

#endif /* TINYNN_H */
