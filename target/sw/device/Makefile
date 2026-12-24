# Copyright 2025 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Fanchen Kong <fanchen.kong@kuleuven.be>


.DELETE_ON_ERROR:
include toolchain.mk
APP := apps/snax/snax-bingo-offload
BUILD := ../moe_hw/build
SW_DIR := $(abspath ..)
RUNTIME_DIR := runtime
SNRT_DIR := $(SNITCH_ROOT)/sw/snRuntime
INCDIRS := $(APP)/libsnaxkernel
INCDIRS += $(RUNTIME_DIR)/src
INCDIRS += $(RUNTIME_DIR)/api
INCDIRS += $(RUNTIME_DIR)/generated
INCDIRS += $(SNRT_DIR)/api
INCDIRS += $(SNRT_DIR)/src
INCDIRS += $(SNRT_DIR)/vendor/riscv-opcodes
INCDIRS += $(SW_DIR)/shared/platform/generated
INCDIRS += $(SW_DIR)/shared/runtime
INCDIRS += $(SNITCH_ROOT)/sw/blas
INCDIRS += $(SNRT_DIR)/../math/arch/riscv64/
INCDIRS += $(SNRT_DIR)/../math/arch/generic
INCDIRS += $(SNRT_DIR)/../math/src/include
INCDIRS += $(SNRT_DIR)/../math/src/internal
INCDIRS += $(SNRT_DIR)/../math/include/bits
INCDIRS += $(SNRT_DIR)/../math/include
INCDIRS += $(SW_DIR)/shared/vendor/bingo_alloc/bingo_alloc
INCDIRS += $(RUNTIME_DIR)/snax/xdma
INCDIRS += $(wildcard $(SNITCH_ROOT)/target/snitch_cluster/sw/snax/*/include)
INCDIRS += $(SW_DIR)/host/runtime/libbingo/include
RISCV_CFLAGS += -DOFFLOAD_BINGO_HW
RISCV_LDFLAGS += -Lruntime/build -lsnRuntime
NM := $(CVA6_GCC_ROOT)riscv64-unknown-elf-nm

.PHONY: all libs
all: libs
	$(MAKE) $(BUILD)/device.bin

libs:
	$(MAKE) -C math headers
	$(MAKE) -C runtime all

$(BUILD)/device.ld: $(BUILD)/host.elf apps/base.template.ld Makefile
	@addr=$$($(NM) $< | awk '$$3 == "snitch_main" { print $$1 }'); \
	test -n "$$addr" && sed "s/@ORIGIN@/0x$$addr/" apps/base.template.ld > $@

$(BUILD)/device.elf: $(APP)/src/snax-bingo-offload.c $(BUILD)/device.ld runtime/build/libsnRuntime.a
	$(RISCV_CC) $(RISCV_CFLAGS) -MMD -MP -MF $(BUILD)/device.d -MT $@ \
		$(RISCV_LDFLAGS) -T$(BUILD)/device.ld $< -o $@

$(BUILD)/device.bin: $(BUILD)/device.elf
	$(RISCV_OBJCOPY) -O binary $< $@

-include $(BUILD)/device.d
