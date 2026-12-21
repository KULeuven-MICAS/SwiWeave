# Copyright 2026 KU Leuven.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from the HeMAiA host build by Fanchen Kong, KU Leuven, 2025.

.DELETE_ON_ERROR:
.PHONY: all clean

SW := ../../../../..
HOST := $(SW)/host/runtime
SHARED := $(SW)/shared/runtime
PLATFORM := $(SW)/shared/platform/generated
APP := build/moe_demo
CROSS := $(CVA6_GCC_ROOT)riscv64-unknown-elf-

# The CVA6 startup code enables RVV. This test runs entirely on the host.
CFLAGS := -march=rv64gcv -mabi=lp64d -mcmodel=medany -std=gnu99 -O2 \
          -ffreestanding -fno-common -fno-tree-vectorize -ffunction-sections \
          -fdata-sections -Wextra -Werror -I$(HOST) -I$(SHARED) -I$(PLATFORM) \
          $(USER_FLAGS)
LDFLAGS := -nostdlib -T$(HOST)/host.ld -Wl,--gc-sections -Wl,--no-warn-rwx-segments
SOURCES := src/main.c $(HOST)/start.S $(SHARED)/uart.c
HEADERS := $(HOST)/host.h $(wildcard $(SHARED)/*.h $(PLATFORM)/*.h)

all: $(APP).elf $(APP).bin $(APP).dump

$(APP).elf: $(SOURCES) $(HEADERS) $(HOST)/host.ld Makefile
	mkdir -p $(@D)
	$(CROSS)gcc $(CFLAGS) $(SOURCES) $(LDFLAGS) -lgcc -o $@

$(APP).bin: $(APP).elf
	$(CROSS)objcopy -O binary $< $@

$(APP).dump: $(APP).elf
	$(CROSS)objdump -D $< > $@

clean:
	rm -f $(APP).elf $(APP).bin $(APP).dump
