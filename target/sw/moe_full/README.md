# Multi-cluster MoE example

The default example runs on the four-cluster INT16 × INT4 HeMAiA SoC. The input contains 32 INT16 tokens of width 2048. Packed signed INT4 expert weights have intermediate width 1024. The router selects two of 64 logical routed experts for each token. Two shared experts run on clusters 0 and 1, and the hardware scheduler assigns routed experts to clusters 2 and 3. Each expert performs gate and up projections, SwiGLU and down projection. Its output is written to L3. The example exposes these per-expert output buffers. Token-weighted aggregation is outside the example's output interface.

## Build and execution

From the repository root in the development environment:

```sh
make full-prepare
make full-compile
make full-run
```

For Verilator use `make simulate-full VLT_JOBS=2`. The default `make simulate` runs the small SwiWeave self-check instead.

The host checks each Top-2 pair and all 64 expert counts after the graph completes. A mismatch returns a nonzero status. The simulation checks the routing verdict and host return code in `target/sim/bin/uart_chip_0_0.log` and the exit word in L3. The expert output values have no numerical golden check. `DEBUG_LEVEL=1` prints individual assignments and counts. `MOE_TOTAL_TOKENS=8`, `32`, `64` or `128` selects a supported token count. For example, `make full-prepare MOE_TOTAL_TOKENS=8` builds the same graph with fewer active experts. To rebuild just the software and preload image for an existing INT16 model, use `make full-apps MOE_TOTAL_TOKENS=8`.

## Source guide

- `params.hjson` defines model dimensions, token count, weight storage and block sizes.
- `moe_layout.py` derives memory placement and accelerator tiling from the model and hardware configuration.
- `multi_cluster_MoE_datagen.py` generates deterministic INT16 or FP16 inputs, packed weights and shared-expert configuration.
- `main_bingo.py` generates the complete Bingo dataflow graph and host offload code.
- `moe_router_host.h`, `moe_router_score.h` and `moe_scheduler_hw_mmio.h` implement host routing and the hardware-scheduler interface.
- `moe_scheduler.c` and `moe_scheduler.h` implement the optional C scheduler (`MOE_HW_SCHEDULER=0`).
- The device kernels are in `target/sw/device/apps/snax/snax-bingo-offload/libsnaxkernel/offload_hw_kernels/`.

The selected cluster configuration determines the activation and Router score formats. The original SwiWeave FP16 × INT4 configuration remains available for the small self-check.

The generated `multi_cluster_MoE_data.h`, `multi_cluster_MoE_config.h` and `offload_bingo_hw.h` are build outputs.

## Memory and execution

The 64 logical routed experts share four physical weight sets to fit the example's memory capacity. Expert identity is preserved in scheduling, CAM tags, token references and output offsets. Only the DMA weight source uses the backing index.

Routed-expert input rows are dense in L3. Each token is gathered into a bank-partitioned TCDM arena using a 2D descriptor with a 16-byte transfer width and 512-byte destination stride. The shared experts use their padded row layout with a 32-byte gap. Each routed expert gathers its complete token slice once, executes its weight blocks and writes the results to its L3 output region.

The optional `MOE_SPLIT_L3_BANKS=1` build enables alternating 64-byte L3 weight-row transfers through iDMA and xDMA for eligible short experts. Pass this option to `full-sw` and `full-apps`. The default uses the regular DMA path.

## Source and configuration

The graph, host runtime and device kernels were ported from
[HeMAiA](https://github.com/roundeodo/HeMAiA). The original workload directory
was `target/sw/host/apps/offload_bingo_hw/single_chip/workloads/multi_cluster_MoE`.
The INT16 configuration uses the Snitch cluster template
`snax_dual_versacore_int16x4_multidim_spatial_k8_8x4_4lane_bgran2_highgran_search_2`
at the revision pinned in `Bender.yml`. Its xDMA address range covers the
32 MiB shared SRAM. The full graph and the small FP16 example use the same
SwiWeave hardware scheduler.
