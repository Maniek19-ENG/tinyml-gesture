/**
 * demo.c - tiny CLI demo: classifies one example window of each gesture.
 * Build: make demo && ./build/demo
 *
 * Author: Mariusz Swistak | License: MIT
 */
#include <stdio.h>

#include "gesture_features.h"
#include "tinynn.h"
#include "model_weights.h"
#include "../tests/test_vectors.h"

int main(void)
{
    puts("TinyML gesture demo - one window per class:\n");

    /* vectors 0,15,30,45 are the first test window of each class */
    for (int k = 0; k < 4; ++k) {
        int v = k * 15;
        const int16_t *win = &tv_windows[(size_t)v * GESTURE_WIN * GESTURE_AXES];

        int32_t feat[GESTURE_NFEAT];
        int8_t  featq[GESTURE_NFEAT], hidden[MODEL_HIDDEN];
        int32_t scores[MODEL_CLASSES];

        features_extract(win, feat);
        features_quantise(feat, model_feat_offset, model_feat_mult,
                          FEAT_SHIFT, featq);
        tnn_dense(&model_layer1, featq, hidden);
        int pred = tnn_classify(&model_layer2, hidden, scores);

        printf("true=%-7s -> predicted=%-7s  scores:",
               model_class_names[(int)tv_true[v]], model_class_names[pred]);
        for (int c = 0; c < MODEL_CLASSES; ++c)
            printf(" %s=%ld", model_class_names[c], (long)scores[c]);
        putchar('\n');
    }
    return 0;
}
