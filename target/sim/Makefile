# Copyright 2020 ETH Zurich and University of Bologna.
# Solderpad Hardware License, Version 0.51, see LICENSE for details.
# SPDX-License-Identifier: SHL-0.51
#
# Fabian Schuiki <fschuiki@iis.ee.ethz.ch>
# Florian Zaruba <zarubaf@iis.ee.ethz.ch>

SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
.DELETE_ON_ERROR:
.DEFAULT_GOAL := help

ROOT := $(abspath ../..)
CFG ?= $(ROOT)/target/rtl/cfg/hemaia_moe.hjson
OCCAMYGEN := $(ROOT)/util/occamygen/occamygen.py
BENDER_TARGETS_FILE := ../rtl/src/bender_targets.tmp
BENDER_TARGETS := $(shell cat $(BENDER_TARGETS_FILE) 2>/dev/null)
SIM_INPUTS := $(BENDER_TARGETS_FILE) $(ROOT)/Bender.yml $(ROOT)/Bender.lock \
              $(ROOT)/hw/scheduler/Bender.yml Makefile sim.mk
UART_DIR := $(CURDIR)/testharness/uartdpi
HARNESS := testharness/testharness.sv
HARNESS_FILES := $(HARNESS) testharness/dut.sv \
                 testharness/util/load_binary_rtl.sv testharness/util/check_finish_rtl.sv
VSIM_SCRIPT := work-vsim/compile.vsim.tcl
VSIM_LIBRARY := work-vsim/lib

include sim.mk

.PHONY: help apps clean clean-apps clean-testharness clean-vsim clean-vlt
help:
	@echo "apps                      Stage the MoE demo in bin/app_chip_0_0"
	@echo "work-vsim/compile.vsim.tcl Generate the Questa compile script"
	@echo "bin/occamy_chip.vsim       Build the Questa launcher"
	@echo "bin/occamy_chip.vlt        Build the Verilator executable"
	@echo "clean                     Remove simulation outputs"

apps:
	$(MAKE) -C apps apps CFG="$(CFG)"

# The RTL harness is identical for both simulators. Generate all four files
# together so switching the simulator never leaves a stale DUT wrapper.
$(HARNESS_FILES) &: $(wildcard testharness/template/*.sv.tpl) $(CFG) \
                    $(OCCAMYGEN) $(ROOT)/util/occamygen/occamy.py
	mkdir -p testharness/util
	python3 $(OCCAMYGEN) --cfg "$(CFG)" --outdir testharness \
		--testharness-sv testharness/template/testharness.sv.tpl

bin work-vsim work-vlt:
	mkdir -p $@

# Questa preparation needs Bender, but no simulator license. Keep the same
# absolute checkout path when moving between the build and simulation shells.
$(VSIM_SCRIPT): $(SIM_INPUTS) $(HARNESS_FILES) | work-vsim
	$(BENDER) script vsim $(VSIM_BENDER) --vlog-arg="$(VLOG_FLAGS) -work $(VSIM_LIBRARY)" > $@
	echo '$(VLOG) -work $(VSIM_LIBRARY) $(UART_DIR)/uartdpi.c -ccflags "-I$(UART_DIR)"' >> $@
	echo 'return 0' >> $@

.PHONY: bin/occamy_chip.vsim
bin/occamy_chip.vsim: $(VSIM_SCRIPT) | bin
	@test -d $(VSIM_LIBRARY) || $(VLIB) $(VSIM_LIBRARY)
	$(VSIM) -c -do "onerror {quit -code 1}; source $<; quit -code 0" | tee work-vsim/vlog.log
	@! grep -Eq 'Errors: [1-9][0-9]*,' work-vsim/vlog.log
	$(VOPT) $(VOPT_FLAGS) -work $(VSIM_LIBRARY) testharness -o testharness_opt | tee work-vsim/vopt.log
	@! grep -Eq 'Errors: [1-9][0-9]*,' work-vsim/vopt.log
	@printf '%s\n' '#!/bin/bash' 'cd "$$(dirname "$$0")" || exit 1' \
		'exec $(VSIM) -c -onfinish exit $(VSIM_FLAGS) -work ../$(VSIM_LIBRARY) -ldflags "-lutil" testharness_opt "$$@"' > $@
	@printf '%s\n' '#!/bin/bash' 'cd "$$(dirname "$$0")" || exit 1' \
		'exec $(VSIM) $(VSIM_FLAGS) -work ../$(VSIM_LIBRARY) -ldflags "-lutil" testharness_opt "$$@"' > $@.gui
	chmod +x $@ $@.gui

# Let Verilator select its own runtime sources and C++ flags. Its generated
# makefile tracks incremental rebuilds, including changes under hw/scheduler.
.PHONY: bin/occamy_chip.vlt
bin/occamy_chip.vlt: $(SIM_INPUTS) $(HARNESS_FILES) | work-vlt bin
	$(BENDER) script verilator $(VLT_BENDER) > work-vlt/files
	$(VLT) --cc --exe --top-module testharness --Mdir work-vlt \
		-f work-vlt/files $(VLT_FLAGS) \
		$(CURDIR)/testharness/testharness.cc $(UART_DIR)/uartdpi.c \
		-LDFLAGS "-lutil" -o "$(abspath $@)"
	# Release Verilator's elaboration memory before starting parallel C++ jobs.
	$(MAKE) -C work-vlt -f Vtestharness.mk -j $(VLT_JOBS)

clean: clean-apps clean-testharness clean-vsim clean-vlt
	rm -rf bin

clean-apps:
	$(MAKE) -C apps clean-apps

clean-testharness:
	rm -f $(HARNESS_FILES)

clean-vsim:
	rm -rf work-vsim work transcript bin/occamy_chip.vsim bin/occamy_chip.vsim.gui

clean-vlt:
	rm -rf work-vlt bin/occamy_chip.vlt
