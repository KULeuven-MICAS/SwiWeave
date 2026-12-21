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
ELF := $(APP).elf
CROSS := $(CVA6_GCC_ROOT)riscv64-unknown-elf-

# CVA6 runs the router and dispatches the scheduler's tasks to the clusters.
CFLAGS := -march=rv64gcv -mabi=lp64d -mcmodel=medany -std=gnu99 -O2 \
          -ffreestanding -fno-common -fno-tree-vectorize -ffunction-sections -Ibuild \
          -fdata-sections -Wextra -Werror -I$(HOST) -I$(SHARED) -I$(PLATFORM) \
          $(USER_FLAGS)
LDFLAGS := -nostdlib -T$(HOST)/host.ld -Wl,--gc-sections -Wl,--no-warn-rwx-segments
SOURCES := src/main.c $(HOST)/start.S $(SHARED)/uart.c
HEADERS := build/moe_data.h src/device.h device/swiglu.h $(HOST)/host.h \
           $(wildcard $(SHARED)/*.h $(PLATFORM)/*.h)

all: $(ELF) $(APP).bin $(APP).dump

include device.mk

build/moe_data.h: src/generate.py
	mkdir -p $(@D)
	python3 $< > $@

$(ELF): $(SOURCES) $(HEADERS) $(HOST)/host.ld Makefile
	mkdir -p $(@D)
	$(CROSS)gcc $(CFLAGS) $(SOURCES) $(OBJS) $(LDFLAGS) -lgcc -o $@

$(APP).bin: $(ELF)
	$(CROSS)objcopy -O binary $< $@

$(APP).dump: $(ELF)
	$(CROSS)objdump -D $< > $@

clean: clean-device
	rm -f $(APP).elf $(APP).bin $(APP).dump build/moe_data.h
