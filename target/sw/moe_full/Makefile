# Copyright 2025 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Fanchen Kong <fanchen.kong@kuleuven.be>
#
# Generate inputs and the Bingo graph before linking the host and device images.
MK_DIR   := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))
HOST_APP_TYPE = offload_bingo_hw
CHIP_TYPE     = single_chip
WORKLOAD      = multi_cluster_MoE
DEV_APP       = snax-bingo-offload
SRCS = main.c
BINGO_HOST ?= 1 # True to include the bingo runtime
INCL_DEVICE_BINARY ?= 1 # True to include the device binary
DEBUG_LEVEL ?= 0

# DATA: 生成 dense individual、padded shared token 输入和 packed weights/config。
DATA_CFG ?= $(MK_DIR)/params.hjson
DATA_H = $(MK_DIR)/multi_cluster_MoE_data.h
DATAGEN_FLAGS :=
OFFLOAD_FLAGS :=
MOE_TOTAL_TOKENS ?=
ROUTING_CASES_PY = $(MK_DIR)/moe_routing_cases.py
ROUTING_DEBUG_STAMP = $(MK_DIR)/build/.routing_debug_level
TOTAL_TOKENS_STAMP = $(MK_DIR)/build/.total_tokens

ifneq ($(strip $(MOE_TOTAL_TOKENS)),)
DATAGEN_FLAGS += --total-tokens $(MOE_TOTAL_TOKENS)
OFFLOAD_FLAGS += --total-tokens $(MOE_TOTAL_TOKENS)
endif

CLUSTER_CFG_STAMP = $(MK_DIR)/build/.cluster_cfg.stamp
include $(MK_DIR)/../../../util/cluster_cfg.mk
HW_CFG ?= $(firstword $(CLUSTER_CFG_FILES))
CLUSTER_CFG_STAMP_HWCFG = $(HW_CFG)
.SECONDEXPANSION:

$(DATA_H): $(MK_DIR)/multi_cluster_MoE_datagen.py $(MK_DIR)/moe_layout.py \
		$(ROUTING_CASES_PY) $(DATA_CFG) $$(CLUSTER_CFG_INPUTS) $$(HW_CFG) \
		$(ROUTING_DEBUG_STAMP) $(TOTAL_TOKENS_STAMP)
	python3 $< -c $(DATA_CFG) --hwcfg $(HW_CFG) \
		--debug-level $(DEBUG_LEVEL) $(DATAGEN_FLAGS) > $@.tmp && mv $@.tmp $@

# Offload: 由 main_bingo.py 生成 DFG 对应的 offload 头文件
OFFLOAD_H = $(MK_DIR)/offload_bingo_hw.h
CONFIG_H = $(MK_DIR)/multi_cluster_MoE_config.h
BINGO_KERNEL_ARGS_PY = $(MK_DIR)/../host/runtime/libbingo/mini_compiler/bingo_kernel_args.py
BINGO_DFG_PY = $(MK_DIR)/../host/runtime/libbingo/mini_compiler/bingo_dfg.py
MOE_DYNAMIC_SLOT_DFG_PY = $(MK_DIR)/moe_dynamic_slot_dfg.py
$(OFFLOAD_H) $(CONFIG_H) &: $(MK_DIR)/main_bingo.py $(MK_DIR)/Makefile $(MK_DIR)/moe_layout.py \
		$(MOE_DYNAMIC_SLOT_DFG_PY) $(BINGO_DFG_PY) $(BINGO_KERNEL_ARGS_PY) \
		$(DATA_CFG) $$(CLUSTER_CFG_INPUTS) $$(HW_CFG) $(TOTAL_TOKENS_STAMP)
	PYTHONHASHSEED=0 python3 $< --cfg $(DATA_CFG) --hwcfg $(HW_CFG) --output_dir $(MK_DIR) \
		--output_offload_file_name $(notdir $(OFFLOAD_H)) $(OFFLOAD_FLAGS)

.PHONY: FORCE_ROUTING_DEBUG_STAMP
FORCE_ROUTING_DEBUG_STAMP:

$(ROUTING_DEBUG_STAMP): FORCE_ROUTING_DEBUG_STAMP
	mkdir -p $(dir $@)
	@printf '%s\n' '$(DEBUG_LEVEL)' > $@.tmp
	@if ! cmp -s $@.tmp $@; then mv $@.tmp $@; else rm -f $@.tmp; fi

.PHONY: FORCE_TOTAL_TOKENS_STAMP
FORCE_TOTAL_TOKENS_STAMP:

$(TOTAL_TOKENS_STAMP): FORCE_TOTAL_TOKENS_STAMP
	mkdir -p $(dir $@)
	@printf '%s\n' '$(strip $(MOE_TOTAL_TOKENS))' > $@.tmp
	@if ! cmp -s $@.tmp $@; then mv $@.tmp $@; else rm -f $@.tmp; fi


###############
# Build settings
###############
# Scheduler implementation selector. There are exactly two supported builds:
#   MOE_HW_SCHEDULER=1: RTL MMIO scheduler + direct lowering (production path)
#   MOE_HW_SCHEDULER=0: C scheduler
#
# From the repository root, use make full-sw [MOE_TOTAL_TOKENS=8].
# DEBUG_LEVEL=1 checks Top-2 assignments and expert counts at runtime.
# The released graph always executes the full workload.
MOE_HW_SCHEDULER ?= 1
MOE_MCYCLE_DETAIL ?= 0
ifeq ($(MOE_HW_SCHEDULER), 1)
override USER_FLAGS += -DMOE_ENABLE_HW_SCHEDULER
endif
ifeq ($(MOE_MCYCLE_DETAIL), 1)
override USER_FLAGS += -DMOE_MCYCLE_DETAIL=1
endif

SRCS += $(MK_DIR)/moe_scheduler.c
INCDIRS += $(MK_DIR)
# Add the DATA_H to partial outputs
PARTIAL_OUTPUTS += $(DATA_H)
# Add the OFFLOAD_H to partial outputs
PARTIAL_OUTPUTS += $(OFFLOAD_H)
# main_bingo.py emits the workload config together with OFFLOAD_H.
PARTIAL_OUTPUTS += $(CONFIG_H)

.PHONY: clean-data clean-offload clean

clean-data:
	rm -f $(DATA_H)

clean-offload:
	rm -f $(OFFLOAD_H)
	rm -f $(CONFIG_H)
clean: clean-data clean-offload

gen-data: $(DATA_H)

gen-offload: $(OFFLOAD_H)

HOST_DIR := $(abspath $(MK_DIR)/../host)
include ../host/apps/common.mk

# common.mk does not consume workload-generated headers from PARTIAL_OUTPUTS as
# ELF prerequisites. Attach them explicitly so changing the workload parameters cannot
# silently reuse an ELF compiled from the previous generated DFG.
$(PARTIAL_ELF) $(ELFS): $(DATA_H) $(OFFLOAD_H) $(CONFIG_H)
