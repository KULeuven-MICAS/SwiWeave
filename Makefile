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
	grep -Fq 'SwiWeave MoE PASS (4 tasks, 8 assignments, 64 outputs)' target/sim/bin/uart_chip_0_0.log
	grep -Fq 'All chips finished successfully' target/sim/bin/simulation.log
	! grep -Eq '(%Fatal:|\*\* (Error|Fatal):)' target/sim/bin/simulation.log

# Full single-chip integration. The SoC generators use absolute file paths.
CFG ?= $(CURDIR)/target/rtl/cfg/hemaia_moe.hjson
FULL_CFG ?= $(CURDIR)/target/rtl/cfg/hemaia_4cluster_singlechip.hjson
MOE_TOTAL_TOKENS ?=
MOE_SPLIT_L3_BANKS ?= 0
DEBUG_LEVEL ?= 0
FULL_FLAGS = MOE_TOTAL_TOKENS=$(MOE_TOTAL_TOKENS) MOE_SPLIT_L3_BANKS=$(MOE_SPLIT_L3_BANKS) DEBUG_LEVEL=$(DEBUG_LEVEL)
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
	$(MAKE) -C target/sw clean-full

clean-soc:
	$(MAKE) -C target/sw clean
	$(MAKE) -C target/rtl/bootrom clean
	$(MAKE) -C target/sim clean
	$(MAKE) -C target/rtl clean

# Full Bingo dataflow example. The small self-checking example remains the default.
.PHONY: full-sw full-apps full-prepare full-compile full-run simulate-full
full-run simulate-full: SIM_ARGS ?= +max_cycles=200000000
full-sw:
	$(MAKE) -C target/sw full-sw CFG="$(FULL_CFG)" $(FULL_FLAGS)

full-apps: full-sw
	python3 target/sim/apps/bin2preload.py target/sw/moe_full/build/offload_bingo_hw_single_chip_multi_cluster_MoE_snax-bingo-offload.bin target/sim/bin/app_chip_0_0

full-prepare: full-apps
	$(MAKE) bootrom rtl CFG="$(FULL_CFG)"
	$(MAKE) -C target/sim testharness/testharness.sv CFG="$(FULL_CFG)"
	$(MAKE) -C target/sim work-vsim/compile.vsim.tcl CFG="$(FULL_CFG)"

full-compile:
	$(MAKE) -C target/sim bin/occamy_chip.vsim CFG="$(FULL_CFG)"

full-run:
	$(MAKE) run-full SIMULATOR=occamy_chip.vsim SIM_ARGS="$(SIM_ARGS)"

simulate-full: full-apps
	$(MAKE) bootrom rtl CFG="$(FULL_CFG)"
	$(MAKE) -C target/sim bin/occamy_chip.vlt CFG="$(FULL_CFG)"
	$(MAKE) run-full SIMULATOR=occamy_chip.vlt SIM_ARGS="$(SIM_ARGS)"

.PHONY: run-full
run-full:
	cd target/sim/bin && rm -f uart_chip_0_0.log && ./$(SIMULATOR) $(SIM_ARGS) | tee simulation.log
	cat target/sim/bin/uart_chip_0_0.log
	grep -Fq '[MOE_WORKLOAD] mode=full ' target/sim/bin/uart_chip_0_0.log
	grep -Eq '^\[ROUTING_RUNTIME_VERIFY\] .* result=PASS mismatches=0[[:space:]]*$$' target/sim/bin/uart_chip_0_0.log
	grep -Fq 'Offload Finish with ret = 0' target/sim/bin/uart_chip_0_0.log
	grep -Fq 'All chips finished successfully' target/sim/bin/simulation.log
	! grep -Eq '(%Fatal:|\*\* (Error|Fatal):)' target/sim/bin/simulation.log
