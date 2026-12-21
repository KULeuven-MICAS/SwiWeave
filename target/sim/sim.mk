# Shared Bender targets and simulator-specific options for the MoE SoC.
BENDER ?= bender
VSIM ?= vsim
VOPT ?= vopt
VLOG ?= vlog
VLIB ?= vlib
VLT ?= verilator
VLT_JOBS ?= 4

# The SoC generates its own CLINT and uses the HeMAiA CVA6 configuration
# with the Ara decoder. Including the upstream defaults shadows these modules.
RTL_BENDER := $(BENDER_TARGETS) -t rtl -t hemaia -t simulation_hemaia -e clint
VSIM_BENDER := $(RTL_BENDER) -t test -t vsim
VLT_BENDER := $(RTL_BENDER)

VOPT_FLAGS := -O5 +notimingchecks -error 2241
VLOG_FLAGS := -svinputport=compat -override_timescale 1ns/1ps -timescale 1ns/1ps \
              -suppress 2583 -suppress 13314 +incdir+testharness $(QUESTA_64BIT)
SIM_WITH_WAVEFORM ?= 0
VSIM_DO_CMD := run -a
ifeq ($(SIM_WITH_WAVEFORM),1)
VOPT_FLAGS += +acc
VSIM_DO_CMD := log -r /*; run -a
endif
# Questa reports spurious illegal enum assignments in the riscv_dbg CDCs.
VSIM_FLAGS := -t 1ps -do "$(VSIM_DO_CMD)" -warning 8386

VLT_FLAGS := --timing -Itestharness --x-assign fast --x-initial fast \
             --unroll-count 256 +define+SYNTHESIS \
             -Wno-BLKANDNBLK -Wno-LITENDIAN -Wno-CASEINCOMPLETE \
             -Wno-CMPCONST -Wno-WIDTH -Wno-WIDTHCONCAT -Wno-UNSIGNED \
             -Wno-UNOPTFLAT -Wno-fatal -Wno-SYMRSVDWORD -Wno-BLKLOOPINIT
# Verilator 5.048 hits a DFG pass internal error in Ara's simd_mul.sv.
VLT_FLAGS += $(shell $(VLT) -fno-dfg --version >/dev/null 2>&1 && echo -fno-dfg)
