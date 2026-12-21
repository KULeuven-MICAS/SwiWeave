# Copyright 2025 KU Leuven
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Yunhao Deng <yunhao.deng@kuleuven.be>
# Fanchen Kong <fanchen.kong@kuleuven.be>

# The boot ROM and the MoE example use the same SoC memory map.
.DEFAULT_GOAL := single-sw
.DELETE_ON_ERROR:
.PHONY: sw single-sw platform-headers clean

ROOT := ../..
BENDER ?= bender
CFG ?= $(ROOT)/target/rtl/cfg/hemaia_moe.hjson
APP_DIR := host/apps/host_only/single_chip/moe_demo
GEN := shared/platform/generated
TPL := shared/platform/template
OCCAMYGEN := $(ROOT)/util/occamygen/occamygen.py

ifneq ($(MAKECMDGOALS),clean)
SNITCH_ROOT := $(shell $(BENDER) path snitch_cluster)
CLINT_ROOT := $(shell $(BENDER) path clint)
IDMA_ROOT := $(shell $(BENDER) path idma)
REGGEN := $(shell $(BENDER) path register_interface)/vendor/lowrisc_opentitan/util/regtool.py
include $(ROOT)/util/cluster_cfg.mk
endif
# The host programs the scheduler via MMIO. No device GEMM library is needed.
OCCAMYGEN_INPUTS = $(CLUSTER_CFG_INPUTS) $(OCCAMYGEN) $(ROOT)/util/occamygen/occamy.py \
                   $(ROOT)/docs/schema/occamy.schema.json
.SECONDEXPANSION:

sw: single-sw

single-sw: platform-headers host/runtime/host.ld
	$(MAKE) -C $(APP_DIR) all

PLATFORM_HEADERS := $(addprefix $(GEN)/,occamy.h occamy_base_addr.h occamy_memory_map.h \
                    clint.h occamy_soc_ctrl.h occamy_quad_periph.h snitch_cluster_peripheral.h \
                    idma_reg64_1d.h)
platform-headers: $(PLATFORM_HEADERS)

$(GEN):
	mkdir -p $@

$(GEN)/occamy.h $(GEN)/occamy_memory_map.h: $(GEN)/%.h: $(TPL)/%.h.tpl $$(OCCAMYGEN_INPUTS) | $(GEN)
	python3 $(OCCAMYGEN) -c $(CFG) --outdir $(GEN) --cheader $<

$(GEN)/occamy_base_addr.h: $$(OCCAMYGEN_INPUTS) | $(GEN)
	python3 $(OCCAMYGEN) -c $(CFG) --outdir $(GEN) -D $@

host/runtime/host.ld: host/runtime/host.ld.tpl $$(OCCAMYGEN_INPUTS)
	python3 $(OCCAMYGEN) -c $(CFG) --gen-host-ld --outdir $(@D)

# Reuse the register descriptions shared with the RTL generator.
$(TPL)/clint/clint.hjson: $(CLINT_ROOT)/data/clint.hjson.tpl $$(OCCAMYGEN_INPUTS)
	python3 $(OCCAMYGEN) -c $(CFG) --outdir $(@D) --chip $<

$(TPL)/soc_ctrl/occamy_soc_reg.hjson: $(ROOT)/hw/occamy/soc_ctrl/occamy_soc_reg.hjson.tpl $$(OCCAMYGEN_INPUTS)
	python3 $(OCCAMYGEN) -c $(CFG) --outdir $(@D) --ctrl $<

$(TPL)/quad_periph/occamy_quad_periph_reg.hjson: $(ROOT)/hw/occamy/quad_periph/occamy_quad_periph_reg.hjson.tpl $$(OCCAMYGEN_INPUTS)
	python3 $(OCCAMYGEN) -c $(CFG) --outdir $(@D) --ctrl $<

# iDMA generates the register description from the chosen frontend.
IDMA_HJSON := $(IDMA_ROOT)/target/rtl/idma_reg64_1d.hjson
IDMA_TPL := $(IDMA_ROOT)/src/frontend/reg/tpl/idma_reg.hjson.tpl
$(IDMA_HJSON): $(IDMA_ROOT)/util/gen_idma.py $(IDMA_TPL)
	mkdir -p $(@D)
	python3 $< --entity reg_hjson --tpl $(IDMA_TPL) --fids reg64_1d > $@

$(GEN)/clint.h: $(TPL)/clint/clint.hjson
$(GEN)/occamy_soc_ctrl.h: $(TPL)/soc_ctrl/occamy_soc_reg.hjson
$(GEN)/occamy_quad_periph.h: $(TPL)/quad_periph/occamy_quad_periph_reg.hjson
$(GEN)/snitch_cluster_peripheral.h: $(SNITCH_ROOT)/hw/snitch_cluster/src/snitch_cluster_peripheral/snitch_cluster_peripheral_reg.hjson
$(GEN)/idma_reg64_1d.h: $(IDMA_HJSON)
$(GEN)/clint.h $(GEN)/occamy_soc_ctrl.h $(GEN)/occamy_quad_periph.h \
$(GEN)/snitch_cluster_peripheral.h $(GEN)/idma_reg64_1d.h: | $(GEN)
	python3 $(REGGEN) -D -o $@ $<

clean:
	$(MAKE) -C $(APP_DIR) clean
	rm -f $(GEN)/*.h host/runtime/host.ld
	rm -f $(TPL)/clint/clint.hjson $(TPL)/soc_ctrl/occamy_soc_reg.hjson \
	      $(TPL)/quad_periph/occamy_quad_periph_reg.hjson $(TPL)/rv_plic/rv_plic.hjson
