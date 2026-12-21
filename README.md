# SwiWeave

SwiWeave is a four-cluster SoC for mixture-of-experts (MoE) inference. This
repository contains the load-aware scheduler, the dual-VersaCore SwiGLU
datapath, their HeMAiA integration, and one synthetic top-2 MoE example.

## Run the example

Use Linux or WSL2. From the repository root, with GNU Make, a C++20 compiler,
Python 3 and Verilator 5 installed, run

```sh
make demo
```

On Ubuntu 24.04 the prerequisites are available with
`sudo apt install build-essential python3 verilator`. The demo was tested with
Verilator 5.020, GCC 13 and Python 3.12. It uses only the Python standard
library and builds from the local sources. No model download or RISC-V
toolchain is needed. Use `make demo JOBS=2` to limit compiler parallelism.

The first run builds two Verilator executables. Verilator 5.020 reports
width, latch and combinational-path warnings in the upstream RTL. The build
leaves these visible and treats them as nonfatal. The example prints the
cluster, local slot and expert row range for each task. A successful run
ends with

```text
PASS SwiWeave MoE tokens=16 experts=8 assignments=32 tasks=8 max_abs_error=0
```

All inputs, weights and intermediate files are generated locally. Run
`make clean` to remove `build/`.

## What runs in hardware

The example uses 16 tokens, eight routed experts, two distinct experts per
token, a model width of 16 and a hidden width of 8. The synthetic routing
assigns `[10, 7, 5, 4, 2, 2, 1, 1]` rows to experts 0 through 7.

1. [The scheduler testbench](demo/tb_scheduler.sv) drives the register
   interface of the scheduler RTL with both weight caches empty. It reads
   64-bit task words from the hardware FIFO into `build/tasks.txt`.
2. [The driver](demo/moe.py) checks task coverage and per-cluster slot order.
   It gathers rows in the scheduled order and computes the gate and up
   projections with FP16 inputs and packed signed INT4 weights in Python.
3. [The SwiGLU testbench](demo/tb_swiglu.sv) streams the projections through
   the four-lane FP32 SiLU, multiply and FP16 writeback RTL. It stalls the
   streams and checks each stage bit for bit.
4. Python reads the actual FP16 writeback, performs the down projection and
   combines the two weighted contributions per token. It compares all 256
   output elements with a separate token-by-token calculation.

The demo exercises the scheduler and the SwiGLU postprocessing RTL. The GEMM
arrays, physical scratchpad layout, DMA and host execution are outside this
simulation. It produces a functional check, with no SoC timing estimates.

## RTL sources

| Path | Contents |
| --- | --- |
| [hw/scheduler](hw/scheduler) | Scheduler core, candidate evaluation, task packing and register wrapper |
| [hw/swiglu](hw/swiglu) | Dual-GEMM shell, FP32 postprocessing, FP16 conversion and cluster configuration |
| [hw/occamy/moe](hw/occamy/moe) | AXI-to-register interface at `0x05010000` |
| [target/rtl/cfg/hemaia_moe.hjson](target/rtl/cfg/hemaia_moe.hjson) | Single-chip configuration with four clusters, 8 MiB of L1 per cluster and 32 MiB of shared SRAM |
| [target/sw/host/apps/host_only/single_chip/moe_demo](target/sw/host/apps/host_only/single_chip/moe_demo) | CVA6 software that submits the same eight expert counts and checks the task stream |

The full design uses [SNAX](https://github.com/wenbo-li-ee/snax_cluster/tree/e114fb5540b60f6b8ee04b4c9851df883ec97869)
to elaborate the two VersaCore instances, streamers and cluster wrappers.
The [cluster configuration](hw/swiglu/cluster.hjson) selects FP16 × INT4
and three spatial shapes. [Bender.yml](Bender.yml) selects the local SwiGLU
shell and scheduler alongside the generated modules.

## Optional SoC simulation

The same routing example can exercise the MMIO interface from CVA6.
The host checks that the scheduled ranges cover all 32 assignments exactly
once. This program stops after scheduling and does not launch expert GEMMs.

Use a Linux checkout at an absolute path without spaces. The HeMAiA build
environment provides Bender, the RISC-V cross compiler, Python generator
dependencies, Java and sbt. For example, from a Linux checkout, start the
upstream build image with the same path inside and outside the container.

```sh
docker run --rm -it -v "$PWD:$PWD" -w "$PWD" ghcr.io/kuleuven-micas/hemaia:main
```

Prepare the dependencies and RTL in the build environment. Access to the
repositories listed in [Bender.yml](Bender.yml) and [Bender.local](Bender.local)
is required. The Chisel floating-point submodule must be present in SNAX.

```sh
bender checkout
git -C deps/snitch_cluster submodule update --init hw/chisel_acc/subprojects/chisel-float
make soc-prepare
```

This stages the host image in 16 SRAM banks, builds the simulation ROM,
generates RTL and writes the Questa compile script. In a shell with Questa
available at the same checkout path, run

```sh
make soc-compile
make soc-run
```

Look for `SwiWeave MoE scheduler PASS` in
`target/sim/bin/uart_chip_0_0.log` and `All chips finished successfully`
in the simulator output. Use `make clean-soc` to remove local SoC build
outputs. The standalone Verilator demo is the verified simulation path.
The SoC templates and RISC-V binaries have been built separately. Full SoC
elaboration and simulation remain unverified.

## Attribution and licenses

The SoC integration derives from
[HeMAiA](https://github.com/KULeuven-MICAS/HeMAiA/tree/5e809cf2b35dcb324bf7bf84e5e00bca599da77b).
The scheduler derives from
[HW_Scheduler](https://github.com/roundeodo/HW_Scheduler/tree/d5ad95ce1a62e3cecc557d292793ab7e4109b29d).
The shell and cluster configuration derive from the SNAX revision above.
The floating-point primitives come from
[chisel-float](https://github.com/KULeuven-MICAS/chisel-float/tree/8b0b24b29c9ddb2594b331eb551af923fa6f05fd).

See [hw/LICENSE](hw/LICENSE) for the Solderpad Hardware License 0.51 and
[LICENSE](LICENSE) for Apache 2.0. Individual source headers and vendored
licenses apply to their respective files.
