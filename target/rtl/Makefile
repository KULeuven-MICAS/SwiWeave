# Copyright 2025 KU Leuven
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Yunhao Deng <yunhao.deng@kuleuven.be>
# Fanchen Kong <fanchen.kong@kuleuven.be>
# Generate the single-chip SwiWeave RTL and the Bender target list.

.DELETE_ON_ERROR:

BENDER      ?= bender
MKFILE_PATH := $(abspath $(lastword $(MAKEFILE_LIST)))
MKFILE_DIR  := $(dir $(MKFILE_PATH))
IS_CLEAN_GOAL := $(filter clean clean-%,$(MAKECMDGOALS))

#########################
# Files and directories #
#########################
ROOT                  = $(abspath $(MKFILE_DIR)../..)
SW_DIR                = $(ROOT)/target/sw
SW_HJSON_DIR          = $(SW_DIR)/shared/platform/template

TARGET_SRC_DIR        = $(ROOT)/target/rtl/src
TARGET_CLINT_DIR      = $(TARGET_SRC_DIR)/clint
TARGET_PLIC_DIR       = $(TARGET_SRC_DIR)/rv_plic
TARGET_SOCCTRL_DIR	  = $(TARGET_SRC_DIR)/soc_ctrl
TARGET_QUADPERIPH_DIR = $(TARGET_SRC_DIR)/quad_periph
HEMAIA_UTIL           = $(ROOT)/util/hemaia/util.py
SOURCE_OCCAMY_DIR     = $(ROOT)/hw/occamy
SOURCE_QUADPERIPH_DIR   = $(ROOT)/hw/occamy/quad_periph
SOURCE_SOCCTRL_DIR    = $(ROOT)/hw/occamy/soc_ctrl
SOURCE_PLIC_DIR       = $(ROOT)/hw/vendor/pulp_platform_opentitan_peripherals/src/rv_plic
HEMAIA_MEM_SYS_DIR    = $(ROOT)/hw/hemaia/hemaia_mem_system
############
# Programs #
############

OCCAMYGEN = $(ROOT)/util/occamygen/occamygen.py
ifeq ($(IS_CLEAN_GOAL),)
SNITCH_ROOT           = $(shell $(BENDER) path snitch_cluster)
SOURCE_CLINT_DIR      = $(shell $(BENDER) path clint)
REGGEN     	         = $(shell $(BENDER) path register_interface)/vendor/lowrisc_opentitan/util/regtool.py
IDMA_ROOT             = $(shell $(BENDER) path idma)
else
SNITCH_ROOT           =
SOURCE_CLINT_DIR      =
REGGEN     	         =
IDMA_ROOT             =
endif

#######################
# Config prerequisite #
#######################
CFG ?= $(ROOT)/target/rtl/cfg/hemaia_moe.hjson

include $(ROOT)/util/cluster_cfg.mk
OCCAMYGEN_INPUTS = $(CLUSTER_CFG_INPUTS) $(OCCAMYGEN) $(ROOT)/util/occamygen/occamy.py $(ROOT)/docs/schema/occamy.schema.json
.SECONDEXPANSION:

.PHONY: all clean
all: rtl

.PHONY: rtl clint plic socctrl quadperiph soc idma snax-cluster
.NOTPARALLEL:
rtl: clint plic socctrl quadperiph soc idma src/bender_targets.tmp

clean:
	rm -f $(HEMAIA_MEM_SYS_DIR)/hemaia_xdma_wrapper.sv $(HEMAIA_MEM_SYS_DIR)/hemaia_xdma.sv
	rm -rf $(TARGET_SRC_DIR)
	rm -rf .snax_cluster_occamygen_targets_group
	rm -rf .misc_occamygen_targets_group
	rm -rf .quadperiph_reggen_targets_group
	rm -rf .plic_reggen_targets_group
	rm -rf .clint_reggen_targets_group
	rm -rf .socctrl_reggen_targets_group
########
# SNAX #
########

snax-cluster: .snax_cluster_occamygen_targets_group

FP16_WIDTH_PATCH = $(ROOT)/util/hemaia/fp16_int4_width.patch
FP16_FLOAT_ROOT = $(SNITCH_ROOT)/hw/chisel_acc/subprojects/chisel-float

.snax_cluster_occamygen_targets_group: $$(CLUSTER_CFG_INPUTS) $(abspath Makefile) $(OCCAMYGEN) $(ROOT)/util/occamygen/occamy.py $(FP16_WIDTH_PATCH)
	@if git -C $(FP16_FLOAT_ROOT) apply --unidiff-zero --check $(FP16_WIDTH_PATCH) 2>/dev/null; then \
		git -C $(FP16_FLOAT_ROOT) apply --unidiff-zero $(FP16_WIDTH_PATCH); \
	else \
		git -C $(FP16_FLOAT_ROOT) apply --unidiff-zero --reverse --check $(FP16_WIDTH_PATCH); \
	fi
	@echo "[OCCAMYGEN] START Generate SNAX CLUSTERS"

	python3 $(OCCAMYGEN) --cfg $(CFG) --outdir $(TARGET_SRC_DIR)\
		--snitch           $(SNITCH_ROOT)

	@echo "[OCCAMYGEN] FINISH Generate SNAX CLUSTERS"
	@touch $@

############
# SYS iDMA #
############
# Upstream iDMA (>= 0.6.x) does not commit its generated RTL. The package's
# Bender.yml references target/rtl/idma_generated.sv (the concatenated RTL,
# pulled in by bender target `rtl`) and the target/rtl/include dir (tracer.svh).
# Delegate to iDMA's own makefile to produce them, resolving all paths via
# HeMAiA's bender so no nested dependency resolution runs inside the checkout.
IDMA_GENERATED_RTL = $(IDMA_ROOT)/target/rtl/idma_generated.sv
IDMA_TRACER_SVH    = $(IDMA_ROOT)/target/rtl/include/idma/tracer.svh

idma:
	@echo "[IDMA-GEN] Generate iDMA RTL (idma_generated.sv, tracer.svh)"
	@$(MAKE) -C $(IDMA_ROOT) -f idma.mk \
		IDMA_ROOT=$(IDMA_ROOT) \
		IDMA_REGTOOL=$(REGGEN) \
		BENDER=$(BENDER) \
		$(IDMA_GENERATED_RTL) $(IDMA_TRACER_SVH)

#######
# SOC #
#######

MISC_OCCAMYGEN_SV_TEMPLATES  = $(SOURCE_OCCAMY_DIR)/occamy_*.sv.tpl
MISC_OCCAMYGEN_SV_TEMPLATES += $(SOURCE_OCCAMY_DIR)/moe/*.sv.tpl
MISC_OCCAMYGEN_SV_TEMPLATES += $(SOURCE_OCCAMY_DIR)/hemaia.sv.tpl
MISC_OCCAMYGEN_SV_TEMPLATES += $(ROOT)/util/solder/*.sv.tpl

soc: .misc_occamygen_targets_group
.misc_occamygen_targets_group: $$(OCCAMYGEN_INPUTS) $(MISC_OCCAMYGEN_SV_TEMPLATES) $(abspath Makefile) .snax_cluster_occamygen_targets_group
	@echo "[OCCAMYGEN] Generate SwiWeave SoC"
	python3 $(OCCAMYGEN) --cfg $(CFG) --outdir $(TARGET_SRC_DIR)\
		--top-sv           $(SOURCE_OCCAMY_DIR)/occamy_top.sv.tpl \
		--soc-sv           $(SOURCE_OCCAMY_DIR)/occamy_soc.sv.tpl \
		--xdma             \
		--chip             $(SOURCE_OCCAMY_DIR)/occamy_chip.sv.tpl \
		--io               $(SOURCE_OCCAMY_DIR)/hemaia.sv.tpl \
		--pkg-sv           $(SOURCE_OCCAMY_DIR)/occamy_pkg.sv.tpl \
		--quad             $(SOURCE_OCCAMY_DIR)/occamy_quad.sv.tpl \
		--quad-ctrl        $(SOURCE_OCCAMY_DIR)/occamy_quad_ctrl.sv.tpl \
		--cva6-sv          $(SOURCE_OCCAMY_DIR)/occamy_cva6.sv.tpl
	@touch $@

###########
# SOCCTRL #
###########
$(TARGET_SOCCTRL_DIR):
	@mkdir -p $@
SOCCTRL_HJSON_DIR	    = $(SW_HJSON_DIR)/soc_ctrl
SOCCTRL_RTL_TARGET      = $(TARGET_SOCCTRL_DIR)/occamy_soc_ctrl.sv
SOCCTRL_REGGEN_TARGETS  = $(TARGET_SOCCTRL_DIR)/occamy_soc_reg_pkg.sv
SOCCTRL_REGGEN_TARGETS += $(TARGET_SOCCTRL_DIR)/occamy_soc_reg_top.sv

$(SOCCTRL_REGGEN_TARGETS): .socctrl_reggen_targets_group

# SOCCTRL RTL needs the hjson file
# Normally if you generate the SW first, the hjson file is already generated
# But if you generate the RTL first, we need to generate the hjson from the template
$(SOCCTRL_HJSON_DIR)/occamy_soc_reg.hjson: $(SOURCE_SOCCTRL_DIR)/occamy_soc_reg.hjson.tpl $$(OCCAMYGEN_INPUTS)
	@echo "[OCCAMYGEN] Generate $@"
	@python3 $(OCCAMYGEN) --cfg $(CFG) --outdir $(SOCCTRL_HJSON_DIR) --ctrl $<
# Generate the RTL file from the template
$(SOCCTRL_RTL_TARGET): $(SOURCE_SOCCTRL_DIR)/occamy_soc_ctrl.sv.tpl $$(OCCAMYGEN_INPUTS) | $(TARGET_SOCCTRL_DIR)
	@echo "[OCCAMYGEN] Generate $@"
	@python3 $(OCCAMYGEN) --cfg $(CFG) --outdir $(TARGET_SOCCTRL_DIR) --ctrl $<

socctrl: $(SOCCTRL_RTL_TARGET) $(SOCCTRL_REGGEN_TARGETS)
# Generate the reggen targets from the hjson file
.socctrl_reggen_targets_group: $(SOCCTRL_HJSON_DIR)/occamy_soc_reg.hjson | $(TARGET_SOCCTRL_DIR)
	@$(REGGEN) -r -t $(TARGET_SOCCTRL_DIR) $<
	@touch $@

###############
# QUAD PERIPH #
###############
QUADPERIPH_HJSON_DIR	    = $(SW_HJSON_DIR)/quad_periph
$(TARGET_QUADPERIPH_DIR):
	@mkdir -p $@

QUADPERIPH_REGGEN_TARGETS = $(TARGET_QUADPERIPH_DIR)/occamy_quad_periph_reg_pkg.sv
QUADPERIPH_REGGEN_TARGETS += $(TARGET_QUADPERIPH_DIR)/occamy_quad_periph_reg_top.sv

$(QUADPERIPH_HJSON_DIR)/occamy_quad_periph_reg.hjson: $(SOURCE_QUADPERIPH_DIR)/occamy_quad_periph_reg.hjson.tpl $$(OCCAMYGEN_INPUTS)
	@echo "[OCCAMYGEN] Generate $@"
	@python3 $(OCCAMYGEN) --cfg $(CFG) --outdir $(QUADPERIPH_HJSON_DIR) --ctrl $<

$(QUADPERIPH_REGGEN_TARGETS): .quadperiph_reggen_targets_group

quadperiph: $(QUADPERIPH_REGGEN_TARGETS)
# Generate the reggen targets from the hjson file
.quadperiph_reggen_targets_group: $(QUADPERIPH_HJSON_DIR)/occamy_quad_periph_reg.hjson $(SOURCE_QUADPERIPH_DIR)/occamy_quad_periph.sv | $(TARGET_QUADPERIPH_DIR)
	@$(REGGEN) -r -t $(TARGET_QUADPERIPH_DIR) $<
	@cp $(SOURCE_QUADPERIPH_DIR)/occamy_quad_periph.sv $(TARGET_QUADPERIPH_DIR)/occamy_quad_periph.sv
	@touch $@

########
# PLIC #
########

PLICGEN      = $(SOURCE_PLIC_DIR)/util/reg_rv_plic.py
# PLIC do not need the occamygen
$(TARGET_PLIC_DIR):
	@mkdir -p $@
# Must be assigned BEFORE the mkdir rule below: make expands a rule's target list at
# parse time, so an empty value here leaves that rule with no target and make silently
# drops it -- and the order-only `| $(PLIC_HJSON_DIR)` prerequisites below then have no
# rule to create the directory.
PLIC_HJSON_DIR       = $(SW_HJSON_DIR)/rv_plic

$(PLIC_HJSON_DIR):
	@mkdir -p $@
PLIC_RTL_TARGET     = $(TARGET_PLIC_DIR)/rv_plic.sv
PLIC_REGGEN_TARGETS = $(TARGET_PLIC_DIR)/rv_plic_reg_pkg.sv
PLIC_REGGEN_TARGETS += $(TARGET_PLIC_DIR)/rv_plic_reg_top.sv

$(PLIC_REGGEN_TARGETS): .plic_reggen_targets_group
# PLIC RTL needs the hjson file
# Normally if you generate the SW first, the hjson file is already generated
# But if you generate the RTL first, we need to generate the hjson from the template
$(PLIC_HJSON_DIR)/rv_plic.hjson: $(SOURCE_PLIC_DIR)/data/rv_plic.hjson.tpl $(CFG) | $(PLIC_HJSON_DIR)
	@echo "[PLICGEN] Generate $@"
	@python3 $(PLICGEN) -s 69 -t 2 -p 6 $< > $@

# Generate the RTL file from the template
$(PLIC_RTL_TARGET): $(SOURCE_PLIC_DIR)/data/rv_plic.sv.tpl | $(TARGET_PLIC_DIR)
	@echo "[PLICGEN] Generate $@"
	@python3 $(PLICGEN) -s 69 -t 2 -p 6 $< > $@

plic: $(PLIC_RTL_TARGET) $(PLIC_REGGEN_TARGETS)
# Generate the reggen targets from the hjson file
.plic_reggen_targets_group: $(PLIC_HJSON_DIR)/rv_plic.hjson | $(TARGET_PLIC_DIR)
	@$(REGGEN) -r -t $(TARGET_PLIC_DIR) $<
	@touch $@

#########
# CLINT #
#########
$(TARGET_CLINT_DIR):
	@mkdir -p $@
CLINT_HJSON_DIR	   	  = $(SW_HJSON_DIR)/clint
CLINT_RTL_TARGET     = $(TARGET_CLINT_DIR)/clint.sv
CLINT_REGGEN_TARGETS = $(TARGET_CLINT_DIR)/clint_reg_pkg.sv
CLINT_REGGEN_TARGETS += $(TARGET_CLINT_DIR)/clint_reg_top.sv

$(CLINT_REGGEN_TARGETS): .clint_reggen_targets_group

# CLINT RTL needs the hjson file
# Normally if you generate the SW first, the hjson file is already generated
# But if you generate the RTL first, we need to generate the hjson from the template
$(CLINT_HJSON_DIR)/clint.hjson: $(SOURCE_CLINT_DIR)/data/clint.hjson.tpl $$(OCCAMYGEN_INPUTS)
	@echo "[OCCAMYGEN] Generate $@"
	@python3 $(OCCAMYGEN) --cfg $(CFG) --outdir $(CLINT_HJSON_DIR) --chip $<
# Generate the RTL file from the template
$(CLINT_RTL_TARGET): $(SOURCE_CLINT_DIR)/data/clint.sv.tpl $$(OCCAMYGEN_INPUTS) | $(TARGET_CLINT_DIR)
	@echo "[OCCAMYGEN] Generate $@"
	@python3 $(OCCAMYGEN) --cfg $(CFG) --outdir $(TARGET_CLINT_DIR) --chip $<

clint: $(CLINT_RTL_TARGET) $(CLINT_REGGEN_TARGETS)
# Generate the reggen targets from the hjson file
.clint_reggen_targets_group: $(CLINT_HJSON_DIR)/clint.hjson | $(TARGET_CLINT_DIR)
	@$(REGGEN) -r -t $(TARGET_CLINT_DIR) $<
	@touch $@

src/bender_targets.tmp: $$(CLUSTER_CFG_INPUTS) $(HEMAIA_UTIL) $(ROOT)/Bender.yml
	@mkdir -p $(dir $@)
	python3 $(HEMAIA_UTIL) --cfg_path $(CFG) --get_bender_targets > $@
