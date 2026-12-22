# Copyright 2025 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Fanchen Kong <fanchen.kong@kuleuven.be>
#

.DELETE_ON_ERROR:
HOST := ../host/runtime
SHARED := ../shared
BINGO := $(HOST)/libbingo
ALLOC := $(SHARED)/vendor/bingo_alloc/bingo_alloc
CC := $(CVA6_GCC_ROOT)riscv64-unknown-elf-gcc
NM := $(CVA6_GCC_ROOT)riscv64-unknown-elf-nm
OBJCOPY := $(CVA6_GCC_ROOT)riscv64-unknown-elf-objcopy
CFLAGS := -march=rv64gcv_zvfh -mabi=lp64d -mcmodel=medany -O2 -std=gnu99 \
          -ffast-math -fno-common -fno-builtin-printf -fno-tree-vectorize \
          -fno-tree-loop-vectorize -fno-tree-slp-vectorize -ffunction-sections \
          -fdata-sections -Wextra -Werror -I. -I$(HOST) -I$(BINGO)/include \
          -I$(SHARED)/runtime -I$(SHARED)/platform/generated -I$(ALLOC)
LDFLAGS := -nostartfiles -T$(HOST)/host.ld -Wl,--gc-sections,--no-warn-rwx-segments -lm -lgcc
OBJS := build/main.o build/uart.o build/bingo_api.o build/bingo_alloc.o
HW_CFG := ../../../hw/swiglu/cluster.hjson
TOKENS := $(if $(MOE_TOTAL_TOKENS),--total-tokens $(MOE_TOTAL_TOKENS))
DATA := multi_cluster_MoE_data.h
GRAPH := offload_bingo_hw.h multi_cluster_MoE_config.h

.PHONY: all clean FORCE
all: build/moe_hw.bin

build:
	mkdir -p $@

build/tokens: FORCE | build
	@echo "$(MOE_TOTAL_TOKENS)" > $@.tmp
	@if cmp -s $@.tmp $@; then rm $@.tmp; else mv $@.tmp $@; fi

$(DATA) $(GRAPH): params.hjson moe_layout.py $(HW_CFG) Makefile build/tokens
$(DATA): multi_cluster_MoE_datagen.py moe_routing_cases.py
	python3 multi_cluster_MoE_datagen.py --hwcfg $(HW_CFG) $(TOKENS) > $@.tmp && mv $@.tmp $@

$(GRAPH) &: main_bingo.py moe_dynamic_slot_dfg.py $(wildcard $(BINGO)/mini_compiler/*.py)
	PYTHONHASHSEED=0 python3 main_bingo.py --hwcfg $(HW_CFG) $(TOKENS)

vpath %.c $(SHARED)/runtime $(BINGO)/src $(ALLOC)
build/main.o: $(DATA) $(GRAPH)
build/%.o: %.c Makefile | build
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

# Link once to locate the RV32 image, then embed it at that address.
build/host.elf: $(OBJS) device.S $(HOST)/start.S $(HOST)/host.ld
	$(CC) $(CFLAGS) $(OBJS) device.S $(LDFLAGS) -o $@

build/device.bin: build/host.elf FORCE
	$(MAKE) -C ../device all

build/moe_hw.elf: build/device.bin build/host.elf
	$(CC) $(CFLAGS) $(OBJS) device.S -DDEVICEBIN=\"$<\" $(LDFLAGS) -o $@
	@host=$$($(NM) $@ | awk '$$3 == "snitch_main" { print $$1 }'); \
	device=$$($(NM) build/device.elf | awk '$$3 == "_start" { print $$1 }'); \
	test -n "$$host" && test -n "$$device" && test $$((0x$$host)) -eq $$((0x$$device)) || \
	{ echo "Snitch entry mismatch: $$host / $$device" >&2; exit 1; }

build/moe_hw.bin: build/moe_hw.elf
	$(OBJCOPY) -O binary $< $@

clean:
	rm -rf build $(DATA) $(GRAPH)

-include $(OBJS:.o=.d)
