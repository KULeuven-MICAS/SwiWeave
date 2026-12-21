# SPDX-License-Identifier: Apache-2.0
# Run the MoE example from the root of this checkout.
.DEFAULT_GOAL := demo
.DELETE_ON_ERROR:
PYTHON ?= python3
VERILATOR ?= verilator
JOBS ?= 4
SCHED_DIR := hw/scheduler
SCHED_SRCS := $(addprefix $(SCHED_DIR)/,$(shell awk '/\.sv$$/ {print $$2}' $(SCHED_DIR)/Bender.yml))
SCHED_SIM := build/scheduler/Vtb_scheduler

SWIGLU_FP := $(addprefix hw/swiglu/fp/,fpnew_pkg_snax.sv fpnew_classifier.sv \
             fpnew_rounding.sv lzc.sv fp_add.sv fp_mul.sv)
SWIGLU_SIM := build/swiglu/Vtb_swiglu

.PHONY: demo
demo: $(SCHED_SIM) $(SWIGLU_SIM)
	$(PYTHON) -u demo/moe.py

$(SCHED_SIM): $(SCHED_SRCS) $(SCHED_DIR)/Bender.yml demo/tb_scheduler.sv Makefile
	mkdir -p build
	$(VERILATOR) --binary --timing --assert -j $(JOBS) -Wno-fatal \
		--top-module tb_scheduler --Mdir build/scheduler $(SCHED_SRCS) demo/tb_scheduler.sv

$(SWIGLU_SIM): $(SWIGLU_FP) hw/swiglu/postprocess.sv demo/tb_swiglu.sv
	mkdir -p build
	$(VERILATOR) --binary --timing -j $(JOBS) -Wno-fatal \
		--top-module tb_swiglu --Mdir build/swiglu $^

# Full single-chip integration. The SoC generators use absolute file paths.
CFG := $(CURDIR)/target/rtl/cfg/hemaia_moe.hjson
.PHONY: sw single-sw apps bootrom rtl soc-prepare soc-compile soc-run soc-vlt clean clean-soc
sw single-sw:
	$(MAKE) -C target/sw single-sw CFG="$(CFG)"

apps:
	$(MAKE) -C target/sim apps CFG="$(CFG)"

bootrom:
	$(MAKE) -C target/sw platform-headers CFG="$(CFG)"
	$(MAKE) -C target/rtl/bootrom all CFG="$(CFG)"

rtl:
	$(MAKE) -C target/rtl rtl CFG="$(CFG)"

soc-prepare:
	$(MAKE) apps
	$(MAKE) bootrom
	$(MAKE) rtl
	$(MAKE) -C target/sim testharness/testharness.sv CFG="$(CFG)"
	$(MAKE) -C target/sim work-vsim/compile.vsim.tcl CFG="$(CFG)"

soc-compile:
	$(MAKE) -C target/sim bin/occamy_chip.vsim CFG="$(CFG)"

soc-run:
	cd target/sim/bin && ./occamy_chip.vsim

soc-vlt:
	$(MAKE) apps
	$(MAKE) bootrom
	$(MAKE) rtl
	$(MAKE) -C target/sim bin/occamy_chip.vlt CFG="$(CFG)"

clean:
	rm -rf build

clean-soc:
	$(MAKE) -C target/sw clean
	$(MAKE) -C target/rtl/bootrom clean
	$(MAKE) -C target/sim clean
	$(MAKE) -C target/rtl clean
