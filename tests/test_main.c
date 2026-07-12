/**
 * test_main.c - bit-exactness and accuracy tests for the C inference path.
 *
 * For every exported vector the C pipeline must reproduce the Python
 * integer reference EXACTLY at three stages:
 *   1. quantised features (24 x int8)
 *   2. hidden activations (16 x int8)
 *   3. predicted class
 * plus an end-to-end accuracy check against ground-truth labels.
 *
 * Exit code 0 = all checks passed.
 *
 * Author: Mariusz Swistak | License: MIT
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "gesture_features.h"
#include "tinynn.h"
#include "model_weights.h"
#include "test_vectors.h"

static int failures;

#define CHECK(cond, ...) do { \
    if (!(cond)) { failures++; printf("FAIL: " __VA_ARGS__); putchar('\n'); } \
} while (0)

int main(void)
{
    int correct = 0, labelled = 0;

    for (int v = 0; v < TV_COUNT; ++v) {
        const int16_t *win = &tv_windows[(size_t)v * GESTURE_WIN * GESTURE_AXES];

        int32_t feat[GESTURE_NFEAT];
        int8_t  featq[GESTURE_NFEAT];
        int8_t  hidden[MODEL_HIDDEN];

        features_extract(win, feat);
        features_quantise(feat, model_feat_offset, model_feat_mult,
                          FEAT_SHIFT, featq);

        CHECK(memcmp(featq, &tv_featq[v * GESTURE_NFEAT],
                     GESTURE_NFEAT) == 0,
              "vector %d: quantised features differ from reference", v);

        tnn_dense(&model_layer1, featq, hidden);
        CHECK(memcmp(hidden, &tv_hidden[v * MODEL_HIDDEN],
                     MODEL_HIDDEN) == 0,
              "vector %d: hidden activations differ from reference", v);

        int pred = tnn_classify(&model_layer2, hidden, NULL);
        CHECK(pred == tv_expected[v],
              "vector %d: class %d != reference %d", v, pred, tv_expected[v]);

        if (tv_true[v] >= 0) {
            labelled++;
            if (pred == tv_true[v]) correct++;
        }
    }

    /* requant unit tests: rounding and saturation edge cases */
    CHECK(tnn_requant(0, 1, 1) == 0, "requant(0)");
    CHECK(tnn_requant(3, 1 << 24, 25) == 2, "round half away (pos)");
    CHECK(tnn_requant(-3, 1 << 24, 25) == -2, "round half away (neg)");
    CHECK(tnn_requant(2147483647, 2147483647, 31) == 127, "saturate high");
    CHECK(tnn_requant(-2147483647, 2147483647, 31) == -128, "saturate low");

    double acc = 100.0 * correct / labelled;
    printf("bit-exactness : %s (%d vectors, 3 checkpoints each)\n",
           failures ? "FAILED" : "OK", TV_COUNT);
    printf("accuracy      : %.1f%% on %d held-out windows\n", acc, labelled);

    if (acc < 90.0) { printf("FAIL: accuracy below 90%%\n"); failures++; }
    printf(failures ? "== TESTS FAILED ==\n" : "== ALL TESTS PASSED ==\n");
    return failures ? 1 : 0;
}
