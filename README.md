# SwiWeave

SwiWeave is a four-cluster SoC for mixture-of-experts (MoE) inference. This
repository includes the load-aware hardware scheduler, the dual-VersaCore
SwiGLU datapath and two runnable examples. The [full multi-cluster MoE](target/sw/moe_full/README.md)
runs a 32-token Bingo graph on INT16 × INT4 hardware. The original four-token
FP16 × INT4 example checks its combined outputs against a reference.

## RTL architecture

The [single-chip configuration](target/rtl/cfg/hemaia_moe.hjson) places
one CVA6 host with an Ara vector unit, a hardware MoE scheduler and four
identical SNAX clusters on an Occamy-based SoC. The host computes the
top-2 routes. The scheduler decides how to distribute the routed rows
between two clusters. Each cluster executes the matrix products and
activation locally.

```mermaid
flowchart TB
    H["CVA6 host + Ara"]
    N["64-bit AXI fabric"]
    S["MoE scheduler<br/>descriptor window and task FIFO"]
    P["Boot ROM, CLINT and UART"]
    W["512-bit AXI fabric"]
    M["32 MiB shared SRAM<br/>16 banks"]
    I["System iDMA"]
    Q["Cluster quadrant"]
    H <--> N
    N <-->|"loads and task words"| S
    N <--> P
    N <-->|"width conversion"| W
    N -->|"configuration"| I
    I <--> W
    W <--> M
    N <-->|"control and host access"| Q
    W <-->|"bulk transfers"| Q
    Q --- C0["C0 · shared"]
    Q --- C1["C1 · shared"]
    Q --- C2["C2 · routed"]
    Q --- C3["C3 · routed"]
```

### Scheduling and dispatch

The [AXI register bridge](hw/occamy/moe/scheduler.sv.tpl) maps the
[scheduler](hw/scheduler/moe_scheduler_reg_wrapper.sv) at `0x05010000`.
The host writes the expert counts and their aggregate statistics. The
[round engine](hw/scheduler/sched_distilled_round_engine.sv) evaluates
candidate assignments and compares their predicted completion times.
The [scheduler core](hw/scheduler/moe_scheduler_core.sv) commits the
selected work to a FIFO. The host reads events at offset `0x28` and
[64-bit task words](hw/scheduler/sched_task_word_pack.sv) at `0x30`.

Each task identifies an expert, a contiguous range of its rows, a routed
cluster and a local execution slot. The [host](target/sw/moe/src/main.c)
uses these fields to dispatch work through a mailbox in each cluster's
local memory. It wakes the compute hart through the cluster interrupt
controller. The [RV32 worker](target/sw/moe/device/worker.c) programs
the accelerator through local CSRs.

### Inside one cluster

Each [cluster](hw/swiglu/cluster.hjson) has two RV32 Snitch cores, one
attached to the accelerator and one to xDMA. A sparse interconnect joins
the cores, streamer and DMA ports to 8 MiB of tightly coupled data memory
(TCDM) split across 64 banks. The TCDM windows start at `0x10000000`,
`0x11000000`, `0x12000000` and `0x13000000` for C0 through C3.

```mermaid
flowchart LR
    T["Local TCDM"] --> A["Activation reader"]
    T --> B0["Weight reader 0"]
    T --> B1["Weight reader 1"]
    A --> V0["VersaCore 0"]
    A --> V1["VersaCore 1"]
    B0 --> V0
    B1 --> V1
    V0 --> F["Four-lane FP32 postprocessing"]
    V1 --> F
    F -->|"FP16"| D["Output writers"]
    D --> T
```

The [dual-VersaCore shell](hw/swiglu/dual_versacore.sv) broadcasts FP16
activations to two 256-MAC arrays with independent signed INT4 weights.
Each array supports spatial shapes `8×8×4`, `4×8×8` and `2×8×16`.
The [postprocessor](hw/swiglu/postprocess.sv) connects the two passes
through an FP16 intermediate stored in TCDM.

| Mode | VersaCore 0 | VersaCore 1 | Writeback |
| --- | --- | --- | --- |
| 0 · Gate and up | Gate projection | Up projection | Writer 0 stores `SiLU(gate) × up` |
| 1 · Down | First output columns | Remaining output columns | Writers 0 and 1 store the two projections independently |

### MoE example

The [example](target/sw/moe) runs one layer with four tokens, a model width of 16
and a hidden width of eight. Each token visits two shared experts
on C0 and C1 and two of four routed experts on C2 and C3. Routed loads
are `[3, 2, 2, 1]`. The six experts each process one tile. The host
stages tiles in TCDM with loads and stores. The [kernel](target/sw/moe/device/swiglu.c)
uses the `4×8×8` shape for both modes and waits for each tile to finish.
The host combines the shared and weighted routed outputs and checks
all 64 values against a [generated reference](target/sw/moe/src/generate.py)
with an absolute tolerance of `1e-4`. The eight assignments in the UART
message count routed rows only.

## Run the four-token self-check

Start a shell in the HeMAiA build image from the
repository root. The image provides Bender, the RISC-V toolchain, Python
dependencies, Java, sbt, Verilator and a C++ compiler.

```sh
docker run --rm -it -v "$PWD:/work/src" -w /work/src \
  --entrypoint /bin/bash ghcr.io/kuleuven-micas/hemaia:main
```

Podman works with the same arguments. Inside the container, run

```sh
make deps
make simulate VLT_JOBS=4
```

The first build needs network access to the repositories in
[Bender.lock](Bender.lock), the Chisel floating-point submodule and Maven
dependencies. Keep the checkout at the same path between builds. Decrease
`VLT_JOBS` to limit the number of concurrent C++ compiler processes.

`make simulate` builds the CVA6 host program and its embedded RV32 worker,
generates the boot ROM, SNAX clusters, memory system and SoC RTL, then
compiles and runs the SystemVerilog test harness with Verilator. The
testbench preloads the program into 16 SRAM banks and boots the chip.

A passing run requires both of these messages in the current run's logs.

| Log under `target/sim/bin/` | Required message |
| --- | --- |
| `uart_chip_0_0.log` | `SwiWeave MoE PASS (4 tasks, 8 assignments, 64 outputs)` |
| `simulation.log` | `All chips finished successfully` |

The first message comes from the CVA6 after the output comparison. The
second requires a successful exit status in the final 32 bits of L3 at
`0x81fffffc`. A timeout, missing message or nonzero program exit fails the
run. The default timeout is 20 million reference clock cycles. Override it
with `SIM_ARGS=+max_cycles=40000000` if needed.

To rebuild just the workload and run it on an existing Verilator model,
use `make apps && make check-vlt`. Use `make clean` to remove generated
application, SoC and simulator files. For Questa, run `make soc-prepare`,
then `make soc-compile` and `make soc-run` with a licensed installation
at the same checkout path.

## Full Bingo MoE workload

The original optimized multi-cluster graph is available in [target/sw/moe_full](target/sw/moe_full/README.md). It uses 32 tokens, 64 routed experts, two shared experts and the roundeodo Bingo compiler and kernel library. Its default configuration is INT16 × INT4 (`hemaia_4cluster_singlechip.hjson`). The small FP16 self-check remains the `make simulate` entry point.

```sh
make full-sw
make full-apps
make simulate-full VLT_JOBS=2
```

For Questa use `make full-prepare`, `make full-compile`, and `make full-run`. Choose `MOE_TOTAL_TOKENS=8` for a smaller full-graph example.

## IP acknowledgments

We gratefully acknowledge **ETH Zürich** and the **University of Bologna**
for the open-source hardware IP developed through the
[PULP Platform](https://github.com/pulp-platform). SwiWeave builds on the
[Occamy](hw/occamy) SoC architecture,
[CVA6](https://github.com/openhwgroup/cva6) host core,
[Ara](https://github.com/pulp-platform/ara) vector unit,
[Snitch](https://github.com/pulp-platform/snitch) clusters and PULP
infrastructure, including AXI, common cells, register interfaces and iDMA.
We thank the original authors and maintainers for making these designs
available.

The SoC integration derives from
[HeMAiA](https://github.com/KULeuven-MICAS/HeMAiA/tree/5e809cf2b35dcb324bf7bf84e5e00bca599da77b).
The scheduler derives from
[HW_Scheduler](https://github.com/roundeodo/HW_Scheduler/tree/d5ad95ce1a62e3cecc557d292793ab7e4109b29d).
[SNAX](https://github.com/wenbo-li-ee/snax_cluster/tree/e114fb5540b60f6b8ee04b4c9851df883ec97869)
generates the VersaCores, streamers and cluster wrappers from the
[cluster configuration](hw/swiglu/cluster.hjson). The floating-point
primitives derive from
[chisel-float](https://github.com/KULeuven-MICAS/chisel-float/tree/8b0b24b29c9ddb2594b331eb551af923fa6f05fd).

See [hw/LICENSE](hw/LICENSE) for the Solderpad Hardware License 0.51 and
[LICENSE](LICENSE) for Apache 2.0. Upstream copyright notices, source
headers and vendored licenses apply to their respective files.
