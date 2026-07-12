# Running on STM32 with real MPU-6050 data

The inference core is freestanding C99, so integration with my
[stm32-driver](https://github.com/Maniek19-ENG/stm32-driver) project is
direct — the driver already delivers int16 samples at 100 Hz:

```c
#include "mpu6050.h"          /* from stm32-driver */
#include "gesture_features.h"
#include "tinynn.h"
#include "model_weights.h"

static int16_t window[GESTURE_WIN * GESTURE_AXES];
static int     n;

void loop_step(void)
{
    mpu_sample_t s;
    if (mpu6050_poll(&s) != MPU_OK) return;

    window[n*3+0] = s.accel[0];   /* raw LSB ~ milli-g at +/-2 g */
    window[n*3+1] = s.accel[1];
    window[n*3+2] = s.accel[2];

    if (++n == GESTURE_WIN) {
        n = 0;
        int32_t feat[GESTURE_NFEAT];
        int8_t  fq[GESTURE_NFEAT], h[MODEL_HIDDEN];
        features_extract(window, feat);
        features_quantise(feat, model_feat_offset, model_feat_mult,
                          FEAT_SHIFT, fq);
        tnn_dense(&model_layer1, fq, h);
        int g = tnn_classify(&model_layer2, h, 0);
        uart_puts(model_class_names[g]); uart_puts("\n");
    }
}
```

Scale note: the model was trained on milli-g units; MPU-6050 raw LSB at
±2 g is 16384/g, so right-shift samples by 4 (`>>4` ≈ 1024/g) before
filling the window, or retrain on raw units.

To collect a real dataset, stream windows over UART (the stm32-driver log
format works), label them on the PC, and drop them into `tools/train.py`
in place of the synthetic generator — the rest of the pipeline is
unchanged.
