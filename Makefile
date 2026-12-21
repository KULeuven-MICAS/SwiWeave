# SPDX-License-Identifier: Apache-2.0
.DEFAULT_GOAL := simulate
.DELETE_ON_ERROR:
SHELL := /bin/bash
.SHELLFLAGS := -eo pipefail -c

.PHONY: deps simulate check-vlt
deps:
	bender checkout
	git -C deps/snitch_cluster submodule update --init hw/chisel_acc/subprojects/chisel-float

simulate: soc-vlt
	$(MAKE) check-vlt

check-vlt:
	$(MAKE) run-soc SIMULATOR=occamy_chip.vlt

# Check both the host's numerical comparison and the independent L3 exit status.
.PHONY: run-soc
run-soc:
	cd target/sim/bin && rm -f uart_chip_0_0.log && ./$(SIMULATOR) $(SIM_ARGS) | tee simulation.log
	cat target/sim/bin/uart_chip_0_0.log
	grep -Fq 'SwiWeave MoE PASS (8 tasks, 32 assignments, 256 outputs)' target/sim/bin/uart_chip_0_0.log
	grep -Fq 'All chips finished successfully' target/sim/bin/simulation.log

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
	$(MAKE) run-soc SIMULATOR=occamy_chip.vsim

soc-vlt:
	$(MAKE) apps
	$(MAKE) bootrom
	$(MAKE) rtl
	$(MAKE) -C target/sim bin/occamy_chip.vlt CFG="$(CFG)"

clean: clean-soc

clean-soc:
	$(MAKE) -C target/sw clean
	$(MAKE) -C target/rtl/bootrom clean
	$(MAKE) -C target/sim clean
	$(MAKE) -C target/rtl clean
