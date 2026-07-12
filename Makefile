# TinyML Gesture Recognition - build & test
#
#   make            -> build + run host tests (gcc)
#   make sanitize   -> tests under AddressSanitizer + UBSan
#   make demo       -> CLI demo
#   make cortex-m3  -> cross-compile the inference core for ARM Cortex-M3
#                      (arm-none-eabi-gcc, or: make cortex-m3 CC_ARM="python3 -m ziglang cc" ARM_FLAGS="-target thumb-freestanding-eabi -mcpu=cortex_m3")
#   make retrain    -> regenerate weights + test vectors (python3 + numpy)

CC      = gcc
CFLAGS  = -std=c99 -O2 -Wall -Wextra -Werror -Iinclude
BUILD   = build
CORE    = src/tinynn.c src/gesture_features.c

all: test

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/tests: $(CORE) tests/test_main.c include/model_weights.h tests/test_vectors.h | $(BUILD)
	$(CC) $(CFLAGS) -Itests $(CORE) tests/test_main.c -o $@

test: $(BUILD)/tests
	./$(BUILD)/tests

sanitize: | $(BUILD)
	$(CC) $(CFLAGS) -Itests -g -fsanitize=address,undefined \
	    $(CORE) tests/test_main.c -o $(BUILD)/tests_asan
	./$(BUILD)/tests_asan

demo: | $(BUILD)
	$(CC) $(CFLAGS) -Itests $(CORE) examples/demo.c -o $(BUILD)/demo
	./$(BUILD)/demo

CC_ARM    = arm-none-eabi-gcc
ARM_FLAGS = -mcpu=cortex-m3 -mthumb
cortex-m3: | $(BUILD)
	$(CC_ARM) $(ARM_FLAGS) -Os -std=c99 -Wall -Wextra -Werror \
	    -ffreestanding -c -Iinclude src/tinynn.c -o $(BUILD)/tinynn_m3.o
	$(CC_ARM) $(ARM_FLAGS) -Os -std=c99 -Wall -Wextra -Werror \
	    -ffreestanding -c -Iinclude src/gesture_features.c -o $(BUILD)/gfeatures_m3.o
	@echo "--- Cortex-M3 code size ---"
	@size $(BUILD)/tinynn_m3.o $(BUILD)/gfeatures_m3.o 2>/dev/null || \
	    ls -la $(BUILD)/*_m3.o

retrain:
	python3 tools/train.py

clean:
	rm -rf $(BUILD)

.PHONY: all test sanitize demo cortex-m3 retrain clean
