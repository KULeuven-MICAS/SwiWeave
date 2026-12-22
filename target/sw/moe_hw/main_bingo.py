# Copyright 2025 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# C0 and C1 run the shared experts. C3 runs the router before C2 and C3
# consume the hardware scheduler's routed expert slots.

import os
import sys
import argparse
import pathlib
import hjson
import networkx as nx

from moe_layout import derive_mixed_workload_params

current_dir = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.normpath(
    os.path.abspath(os.path.join(current_dir, "../../../"))
)

sys.path.append(f"{ROOT_DIR}/target/sw/host/runtime/libbingo/mini_compiler")
sys.path.append(current_dir)

from bingo_dfg import BingoDFG
from bingo_node import BingoNode
from bingo_mem_handle import BingoMemAlloc, BingoMemSymbol
from moe_dynamic_slot_dfg import (
    build_dynamic_expert_slot_chain,
    dynamic_expert_gather_kernel,
)

from bingo_kernel_args import (
    SnaxBingoKernelIdma1dCopyArgs,
    SnaxBingoKernelXdma1dCopyArgs,
    SnaxBingoKernelMoeRouterGemmS0Args,
    SnaxBingoKernelDualVcL15MoeFullArgs,
    SnaxBingoKernelMoeInitOutputGapsArgs,
    SnaxBingoKernelMoeStageWeightPair2dArgs,
    HostBingoKernelIdmaArgs,
    HostBingoKernelMoERouterScheduleArgs,
    HostBingoKernelMoEPrepareRequestArgs as LibHostBingoKernelMoEPrepareRequestArgs,
    HostBingoKernelMoEExecuteArgs as LibHostBingoKernelMoEExecuteArgs,
    SnaxBingoKernelMoeDynamicExpertBlockArgs,
)

# Per-slot runtime record contains CVA6-lowered S1/S2/S3/S4 calls for up to
# eight blocks. Static model addresses and strides live in one L1 context per
# individual cluster. The generated layout fixes the slot at 384 bytes.
MOE_RUNTIME_STATE_BYTES = 64
MOE_RUNTIME_HEADER_BYTES = MOE_RUNTIME_STATE_BYTES
MOE_PIPELINE_CTRL_SLOT_BYTES = 1024
MOE_PIPELINE_CTRL_BANK_OFFSET = 448

class HostBingoKernelMoEPrepareRequestArgs(LibHostBingoKernelMoEPrepareRequestArgs):
    def __init__(self, *args, initial_cache_eid_c2, initial_cache_eid_c3, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_cache_eid_c2 = initial_cache_eid_c2
        self.initial_cache_eid_c3 = initial_cache_eid_c3

    def get_post_init_code(self, args_var, handle_name_map):
        del handle_name_map
        cam = f"((int32_t *)(uintptr_t){args_var}->cam_state_addr)"
        return [
            f"{cam}[0] = {self.initial_cache_eid_c2};",
            f"{cam}[1] = {self.initial_cache_eid_c3};",
        ]

HostBingoKernelMoEExecuteArgs = LibHostBingoKernelMoEExecuteArgs

# =========================================================================
# Cluster / Core ID constants
# =========================================================================
CLUSTER_INDIV_A = 2  # C2: individual expert DFG copy A
CLUSTER_INDIV_B = 3  # C3: router GEMM + individual expert DFG copy B
CLUSTER_SHARED_0 = 0  # C0: Shared Expert 0 (alongside host)
CLUSTER_SHARED_1 = 1  # C1: Shared Expert 1
HOST_CLUSTER_ID = 0  # CVA6 host task queue (cluster 0, core 2)

GEMM_CORE_ID = 0  # VersaCore GEMM engine
DMA_CORE_ID = 1  # Cluster iDMA
HOST_CORE_ID = 2  # CVA6 Host (always cluster 0)

INDIV_CLUSTERS = [CLUSTER_INDIV_A, CLUSTER_INDIV_B]
SHARED_CLUSTERS = [CLUSTER_SHARED_0, CLUSTER_SHARED_1]

# =========================================================================
# Helpers
# =========================================================================

def addr_offset(handle, offset: int):
    """Return handle with added offset (zero-offset returns handle unchanged)."""
    if offset == 0:
        return handle
    if isinstance(handle, BingoMemSymbol):
        return BingoMemSymbol(handle.symbol_name, offset=handle.offset + offset)
    if isinstance(handle, str):
        return f"({handle}) + {offset}"
    return f"{handle.get_c_var_name()} + {offset}"

def weight_backing_eid(params, logical_eid: int) -> int:
    """Map a logical expert ID to its FPGA-resident weight backing."""
    return int(logical_eid) & int(params["indiv_weight_backing_mask"])

def enforce_in_order_completion_per_core(bingo_dfg: BingoDFG) -> None:
    topo = list(nx.topological_sort(bingo_dfg))
    normal = [
        n
        for n in topo
        if n.node_type == "normal" and n.assigned_core_id == 0
    ]
    prev = {}
    for node in normal:
        lane = (
            node.assigned_chiplet_id,
            node.assigned_cluster_id,
            node.assigned_core_id,
        )
        p = prev.get(lane)
        if p is not None and not nx.has_path(bingo_dfg, p, node):
            bingo_dfg.bingo_add_edge(p, node)
        prev[lane] = node

def validate_shared_individual_independence(
    bingo_dfg: BingoDFG,
    node_execute: BingoNode,
    shared_compute_nodes: list[BingoNode],
    individual_nodes: list[BingoNode],
) -> None:
    """Reject runtime DFG edges that serialize shared and individual work."""
    execute_descendants = nx.descendants(bingo_dfg, node_execute)
    missing_execute_path = [
        node for node in individual_nodes if node not in execute_descendants
    ]
    if missing_execute_path:
        names = ", ".join(node.node_name for node in missing_execute_path[:4])
        raise ValueError(
            "individual runtime nodes must descend from node_execute: " + names
        )

    for shared_node in shared_compute_nodes:
        shared_descendants = nx.descendants(bingo_dfg, shared_node)
        coupled = [node for node in individual_nodes if node in shared_descendants]
        if coupled:
            names = ", ".join(node.node_name for node in coupled[:4])
            raise ValueError(
                f"shared compute {shared_node.node_name} serializes individual "
                f"runtime work: {names}"
            )

        shared_ancestors = nx.ancestors(bingo_dfg, shared_node)
        individual_predecessors = [
            node for node in individual_nodes if node in shared_ancestors
        ]
        if individual_predecessors:
            names = ", ".join(node.node_name for node in individual_predecessors[:4])
            raise ValueError(
                f"individual runtime work serializes shared compute "
                f"{shared_node.node_name}: {names}"
            )

def write_moe_config_header(
    header_path: str,
    params,
) -> None:
    router_mesh_row = params["meshRow"]
    if router_mesh_row == 0 or (router_mesh_row & (router_mesh_row - 1)) != 0:
        raise ValueError("pure-HW Router path requires a power-of-two meshRow")
    if params["top_k"] != 2:
        raise ValueError("pure-HW Router path is specialized for top_k=2")

    s1_row_bytes = params["indiv_N1"] * params["meshCol"] * 2
    down_row_bytes = params["indiv_down_N1"] * params["meshCol"] * 2
    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "#define MOE_ENABLE_MULTI_CLUSTER_MOE",
        f"#define MOE_HW_ROUTER_MESH_ROW {router_mesh_row}u",
        f"#define MOE_HW_ROUTER_MESH_COL {params['meshCol']}u",
        f"#define MOE_HW_ROUTER_M1 {params['router_M1']}u",
        f"#define MOE_HW_ROUTER_N1 {params['router_N1']}u",
        f"#define MOE_HW_ROUTER_MR_SHIFT {router_mesh_row.bit_length() - 1}u",
        "#define MOE_HW_TOP_K 2u",
        f"#define MOE_HW_S1_BLOCKS {params['indiv_N2']}u",
        f"#define MOE_HW_S3_BLOCKS {params['indiv_down_N2']}u",
        f"#define MOE_HW_S1_ROW_BYTES {s1_row_bytes}u",
        f"#define MOE_HW_S1_BLOCK_SPAN {params['bank_mode0_output_block_span']}u",
        f"#define MOE_SLOT_ROW_STRIDE {params['bank_slot_stride']}u",
        f"#define MOE_HW_DOWN_ROW_BYTES {down_row_bytes}u",
        f"#define MOE_HW_A_ROW_STRIDE {params['A_token_row_stride_bytes']}u",
        f"#define MOE_HW_DOWN_ROW_STRIDE {params['A_token_row_stride_bytes']}u",
        f"#define MOE_HW_DOWN_HALF_ROW_BYTES {params['A_token_bytes'] // 2}u",
        f"#define MOE_HW_S1_N_BASE {params['indiv_N1'] * params['meshCol']}u",
        f"#define MOE_HW_S3_N_BASE {params['indiv_down_N1'] * params['meshCol']}u",
        f"#define MOE_HW_WEIGHT_BACKING_COUNT {params['num_indiv_weight_backings']}u",
        f"#define MOE_HW_WEIGHT_BACKING_MASK {params['indiv_weight_backing_mask']}u",
        "",
    ]
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def get_args():
    parser = argparse.ArgumentParser(description="Multi-Cluster MoE DFG Generator")
    parser.add_argument(
        "--cfg", type=pathlib.Path, default=pathlib.Path(current_dir) / "params.hjson"
    )
    parser.add_argument(
        "--hwcfg",
        type=pathlib.Path,
        default=pathlib.Path(ROOT_DIR)
        / "hw" / "swiglu" / "cluster.hjson",
    )
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument(
        "--output_offload_file_name", type=str, default="offload_bingo_hw.h"
    )
    parser.add_argument(
        "--total-tokens",
        type=int,
        choices=(8, 32, 64, 128),
        help="override params.hjson total_tokens for a deterministic routing case",
    )
    return parser.parse_args()

def load_workload_config(args):
    with args.cfg.open() as f:
        p = hjson.loads(f.read())
    with args.hwcfg.open() as f:
        h = hjson.loads(f.read())
    merged = {**p, **h}
    if args.total_tokens is not None:
        merged["total_tokens"] = args.total_tokens
    return merged

# =========================================================================
# Memory handles
# =========================================================================

def define_memory_handles(params):
    mh = {}
    E = params["num_indiv_experts"]
    K = params["top_k"]
    M = params["M_total"]
    N2 = params["indiv_N2"]
    chip = 0

    # ------------------------------------------------------------------
    # L3 static data symbols (loaded from DRAM by build system)
    # ------------------------------------------------------------------
    # Router alone retains a padded compatibility copy because its legacy
    # GEMM helper still encodes the historical +32-byte row stride.
    for m in range(params["router_M2"]):
        mh[f"L3_Sym_Router_A_tile_{m}"] = BingoMemSymbol(
            "router_input_A",
            offset=m * params["router_legacy_A_span_bytes"],
        )
    for n in range(params["router_N2"]):
        mh[f"L3_Sym_Router_B_tile_{n}"] = BingoMemSymbol(
            "router_B", offset=n * params["router_B_tilesize"]
        )

    # Individual expert weights (gate + up for SwiGLU, down for projection)
    # Address = base + E * expert_stride + n2 * n2_stride
    mh["L3_Sym_Indiv_Gate_B"] = BingoMemSymbol("indiv_gate_B")
    mh["L3_Sym_Indiv_Up_B"] = BingoMemSymbol("indiv_up_B")
    mh["L3_Sym_Indiv_Down_B"] = BingoMemSymbol("indiv_down_B")

    # Individual experts use dense rows; shared experts retain the old padded
    # L1.5 input object and config.
    mh["L3_Sym_Input_A"] = BingoMemSymbol("input_A")
    mh["L3_Sym_Shared_Input_A"] = BingoMemSymbol("shared_input_A")

    # Shared expert weight symbols (2 shared experts: C0=expert0, C1=expert1)
    mh["L3_Sym_Shared_Gate_B"] = BingoMemSymbol("shared_gate_B")
    mh["L3_Sym_Shared_Up_B"] = BingoMemSymbol("shared_up_B")
    mh["L3_Sym_Shared_Down_B"] = BingoMemSymbol("shared_down_B")
    mh["L3_Sym_L15_Shared_Dev_Cfg"] = BingoMemSymbol("&l15_dev_shared_s0_cfg")

    # ------------------------------------------------------------------
    # L3 dynamic allocations
    # ------------------------------------------------------------------
    mh["L3_Alloc_Router_Output"] = BingoMemAlloc(
        "l3_router_out",
        size=params["router_M2"] * params["router_D_total_bytes"],
        mem_level="L3",
    )
    mh["L3_Alloc_TopK_Indices"] = BingoMemAlloc(
        "l3_topk_idx",
        size=M * K * 2,  # uint16_t[M][K]
        mem_level="L3",
    )
    mh["L3_Alloc_TopK_Scores"] = BingoMemAlloc(
        "l3_topk_scores",
        size=M * K * 4,  # FP32 scores
        mem_level="L3",
    )
    mh["L3_Alloc_Expert_Counts"] = BingoMemAlloc(
        "l3_expert_counts",
        size=E * 4,  # uint32_t[E]
        mem_level="L3",
    )
    # CAM state: 每个 indiv slot 当前驻留的 expert_id (int32_t, -1 = 无驻留)
    mh["L3_Alloc_CAM_State"] = BingoMemAlloc(
        "l3_cam_state",
        size=2 * 4,  # int32_t[num_indiv_slots=2]
        mem_level="L3",
    )
    mh["L3_Alloc_MoE_Runtime_State"] = BingoMemAlloc(
        "l3_moe_runtime_state",
        size=MOE_RUNTIME_STATE_BYTES,
        mem_level="L3",
    )
    # L3 staging buffers contain only the runtime header and dynamic slot args.
    # Final static device contexts are generated once during host initialization
    # and copied separately to C2/C3 L1. Prepare writes these dynamic records;
    # Execute flushes only the header plus the active records to cluster L1.
    mh["L3_Alloc_C2_Stage"] = BingoMemAlloc(
        "l3_c2_stage",
        size=(
            MOE_RUNTIME_HEADER_BYTES
            + params["dynamic_slot_count"] * params["dynamic_arg_slot_bytes"]
        ),
        mem_level="L3",
    )
    mh["L3_Alloc_C3_Stage"] = BingoMemAlloc(
        "l3_c3_stage",
        size=(
            MOE_RUNTIME_HEADER_BYTES
            + params["dynamic_slot_count"] * params["dynamic_arg_slot_bytes"]
        ),
        mem_level="L3",
    )
    # Per-expert fixed-stride token-reference table. Entry index:
    #   expert_id * max_tokens_per_expert + token_ref_start + local_t
    # Each uint16 packs token_id[14:0] and TopK rank[15]. Gather masks the rank;
    # final weighted accumulation uses it to select probability[token][rank].
    mh["L3_Alloc_Expert_Token_Refs"] = BingoMemAlloc(
        "l3_expert_token_refs",
        size=E * params["max_tokens_per_expert"] * 2,
        mem_level="L3",
    )
    num_se = params["num_shared_experts"]
    # Down projection outputs
    N2d = params["indiv_down_N2"]
    mh["L3_Alloc_Indiv_Down_Output"] = BingoMemAlloc(
        "l3_indiv_down_out",
        size=E * params["max_tokens_per_expert"] * params["A_token_row_stride_bytes"],
        mem_level="L3",
    )
    # Shared down output preserves the old padded L1.5 row span per expert.
    mh["L3_Alloc_Shared_Down_Output"] = BingoMemAlloc(
        "l3_shared_down_out",
        size=num_se * params["l15_mode1_output_span_bytes"],
        mem_level="L3",
    )

    # ------------------------------------------------------------------
    # L1 buffers
    # Shared/router weights and C2/C3 resident individual weights are initialized
    # before Router compute.
    # SwiGLU uses L1_B_gate + L1_B_up simultaneously; down proj uses L1_B_down.
    # L1_D is reused as scratch for both SwiGLU and down GEMM outputs.
    # L1_down_D is a dedicated output buffer for down projection.
    #
    # Each individual slot uses the same shape-independent token/K-tile layout.
    # ------------------------------------------------------------------

    max_tok = params["max_tokens_per_expert"]
    token_refs_bytes = params["num_indiv_experts"] * params["max_tokens_per_expert"] * 2

    # C2/C3 individual expert weight + scratch buffers
    for prefix, cid in [("C2_indiv", CLUSTER_INDIV_A), ("C3_indiv", CLUSTER_INDIV_B)]:
        # One contiguous runtime block: [64B active-state header][slot args].
        # MoEExecute can therefore flush both with one DMA per cluster.
        mh[f"{prefix}_Dyn_Args"] = BingoMemAlloc(
            f"{prefix.lower()}_dyn_args",
            size=(
                MOE_RUNTIME_HEADER_BYTES
                + params["dynamic_slot_count"] * params["dynamic_arg_slot_bytes"]
            ),
            mem_level="L1",
            chip_id=chip,
            cluster_id=cid,
        )
        mh[f"{prefix}_Static_Args"] = BingoMemAlloc(
            f"{prefix.lower()}_static_args",
            size=params["static_arg_slot_bytes"],
            mem_level="L1",
            chip_id=chip,
            cluster_id=cid,
        )
        # Each slot owns two 512-byte TCDM rows. The S1 and S2 control records
        # start at byte 448, mapping their hot fields to banks 56..63.
        mh[f"{prefix}_Pipeline_Ctrl"] = BingoMemAlloc(
            f"{prefix.lower()}_pipeline_ctrl",
            size=params["dynamic_slot_count"] * MOE_PIPELINE_CTRL_SLOT_BYTES,
            mem_level="L1",
            chip_id=chip,
            cluster_id=cid,
            alignment=params["bank_tcdm_row_bytes"],
        )
        mh[f"{prefix}_Token_Refs"] = BingoMemAlloc(
            f"{prefix.lower()}_token_refs",
            size=token_refs_bytes,
            mem_level="L1",
            chip_id=chip,
            cluster_id=cid,
        )
        mh[f"{prefix}_L1_Layout"] = BingoMemAlloc(
            f"{prefix.lower()}_l1_layout",
            size=params["bank_tcdm_size"],
            mem_level="L1",
            chip_id=chip,
            cluster_id=cid,
            alignment=params["bank_tcdm_row_bytes"],
        )
        layout = mh[f"{prefix}_L1_Layout"]
        mh[f"{prefix}_L1_A"] = addr_offset(layout, params["bank_delta_local_a"])
        mh[f"{prefix}_L1_B_gate"] = addr_offset(layout, params["bank_delta_local_b0"])
        mh[f"{prefix}_L1_B_up"] = addr_offset(layout, params["bank_delta_local_b1"])
        mh[f"{prefix}_L1_B_down"] = addr_offset(
            layout,
            params["bank_mode1_region_offset"] + params["bank_delta_local_b0"],
        )
        mh[f"{prefix}_L1_D"] = addr_offset(layout, params["bank_delta_local_d0"])
        mh[f"{prefix}_L1_D1_scratch"] = mh[f"{prefix}_L1_D"]
        mh[f"{prefix}_L1_down_D"] = addr_offset(
            layout, params["bank_delta_local_mode1_d0"]
        )

    # C3 router buffers (router_B is a single tile; separate from indiv buffers)
    mh["C3_router_L1_A"] = BingoMemAlloc(
        "c3_router_l1_a",
        size=params["router_legacy_A_span_bytes"],
        mem_level="L1",
        chip_id=chip,
        cluster_id=CLUSTER_INDIV_B,
    )
    mh["C3_router_L1_B"] = BingoMemAlloc(
        "c3_router_l1_b",
        size=params["router_B_total_bytes"],
        mem_level="L1",
        chip_id=chip,
        cluster_id=CLUSTER_INDIV_B,
    )
    mh["C3_router_L1_D"] = BingoMemAlloc(
        "c3_router_l1_d",
        size=params["router_D_total_bytes"],
        mem_level="L1",
        chip_id=chip,
        cluster_id=CLUSTER_INDIV_B,
    )

    # C0/C1 shared experts retain one contiguous legacy L1.5 region per cluster.
    for prefix, cid in [
        ("C0", CLUSTER_SHARED_0),
        ("C1", CLUSTER_SHARED_1),
    ]:
        mh[f"{prefix}_L1_Layout"] = BingoMemAlloc(
            f"{prefix.lower()}_l1_layout",
            size=params["l15_tcdm_size"],
            mem_level="L1",
            chip_id=chip,
            cluster_id=cid,
        )

    return mh

# =========================================================================
# DFG construction
# =========================================================================

def create_dfg(params, mh):
    bingo_dfg = BingoDFG(
        num_chiplets=1,
        num_clusters_per_chiplet=4,
        num_cores_per_cluster=2,
        is_host_as_acc=True,
        chiplet_ids=[0x00],
    )

    E = params["num_indiv_experts"]
    # Initial resident weights in the routed-expert clusters.
    initial_c2_eid = 0
    initial_c3_eid = E - 1
    initial_c2_weight_eid = weight_backing_eid(params, initial_c2_eid)
    initial_c3_weight_eid = weight_backing_eid(params, initial_c3_eid)
    N2 = params["indiv_N2"]
    N2d = params["indiv_down_N2"]

    def add_shared_output_stores(
        node_c0_shared_full,
        node_c1_shared_full,
        completion_dependencies,
    ):
        node_c0_store_out = BingoNode(
            assigned_chiplet_id=0,
            assigned_cluster_id=HOST_CLUSTER_ID,
            assigned_core_id=HOST_CORE_ID,
            kernel_name="__host_bingo_kernel_idma",
            kernel_args=HostBingoKernelIdmaArgs(
                src_addr=addr_offset(
                    mh["C0_L1_Layout"], params["l15_delta_local_mode1_d0"]
                ),
                dst_addr=mh["L3_Alloc_Shared_Down_Output"],
                size=params["l15_mode1_output_span_bytes"],
            ),
        )
        bingo_dfg.bingo_add_node(node_c0_store_out)
        bingo_dfg.bingo_add_edge(node_c0_shared_full, node_c0_store_out)
        for dep in completion_dependencies:
            bingo_dfg.bingo_add_edge(dep, node_c0_store_out)

        node_c1_store_out = BingoNode(
            assigned_chiplet_id=0,
            assigned_cluster_id=HOST_CLUSTER_ID,
            assigned_core_id=HOST_CORE_ID,
            kernel_name="__host_bingo_kernel_idma",
            kernel_args=HostBingoKernelIdmaArgs(
                src_addr=addr_offset(
                    mh["C1_L1_Layout"], params["l15_delta_local_mode1_d0"]
                ),
                dst_addr=addr_offset(
                    mh["L3_Alloc_Shared_Down_Output"],
                    params["l15_mode1_output_span_bytes"],
                ),
                size=params["l15_mode1_output_span_bytes"],
            ),
        )
        bingo_dfg.bingo_add_node(node_c1_store_out)
        bingo_dfg.bingo_add_edge(node_c1_shared_full, node_c1_store_out)
        for dep in completion_dependencies:
            bingo_dfg.bingo_add_edge(dep, node_c1_store_out)
        return node_c0_store_out, node_c1_store_out

    # The legacy L1.5 writer leaves the 32-byte tail of each output row
    # untouched. Initialize those tails once before shared compute so the full
    # padded span can be written back with the original host-iDMA API.
    shared_output_gap_init = {}
    for name, cluster_id in [
        ("C0", CLUSTER_SHARED_0),
        ("C1", CLUSTER_SHARED_1),
    ]:
        node = BingoNode(
            assigned_chiplet_id=0,
            assigned_cluster_id=cluster_id,
            assigned_core_id=DMA_CORE_ID,
            kernel_name="__snax_bingo_kernel_moe_init_output_gaps",
            kernel_args=SnaxBingoKernelMoeInitOutputGapsArgs(
                output_base=addr_offset(
                    mh[f"{name}_L1_Layout"],
                    params["l15_delta_local_mode1_d0"],
                ),
                row_payload_bytes=params["l15_mode1_payload_bytes_per_row"],
                row_stride_bytes=params["l15_a_row_stride"],
                rows=params["M_total"],
            ),
        )
        bingo_dfg.bingo_add_node(node)
        shared_output_gap_init[name] = node

    # =====================================================================
    # Phase 0: Weight preload — 系统 iDMA (HOST lane) + cluster xDMA 真并行
    #
    # 硬件资源：
    #   系统 iDMA (ONE): 有目标cluster DM core 通过对应api触发。
    #   cluster xDMA: 由目标集群 DM core 通过 CSR 960 触发，目标 L1/TCDM 为本地端点。
    #   两条 lane 分属独立硬件，DFG 中无 cross-edge → 真正并行执行。
    #
    # iDMA path (target DM lane, 串行): Router input + shared gate/config/A，
    # followed by C2/C3 resident individual gate weights.
    #
    # xDMA path (target DM lane, 串行): shared up/down/A，随后初始化 C2/C3
    # resident individual up/down weights.
    # =====================================================================

    # ---- iDMA PATH: Router B/A, shared gate/config/A, individual gate/up ----
    # Shared C0/C1 use the original contiguous L1.5 destinations and 1D APIs.
    node_idma_c0_gate = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_0,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_idma_1d_copy",
        kernel_args=SnaxBingoKernelIdma1dCopyArgs(
            src_addr=mh["L3_Sym_Shared_Gate_B"],
            dst_addr=addr_offset(mh["C0_L1_Layout"], params["l15_delta_local_b0"]),
            size=params["l15_b_data_length"],
        ),
    )
    bingo_dfg.bingo_add_node(node_idma_c0_gate)

    node_idma_c1_gate = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_1,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_idma_1d_copy",
        kernel_args=SnaxBingoKernelIdma1dCopyArgs(
            src_addr=addr_offset(
                mh["L3_Sym_Shared_Gate_B"], params["shared_B_expert_stride"]
            ),
            dst_addr=addr_offset(mh["C1_L1_Layout"], params["l15_delta_local_b0"]),
            size=params["l15_b_data_length"],
        ),
    )
    bingo_dfg.bingo_add_node(node_idma_c1_gate)
    bingo_dfg.bingo_add_edge(node_idma_c0_gate, node_idma_c1_gate)  # 系统 iDMA 串行

    node_c0_load_l15_cfg = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_0,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_idma_1d_copy",
        kernel_args=SnaxBingoKernelIdma1dCopyArgs(
            src_addr=mh["L3_Sym_L15_Shared_Dev_Cfg"],
            dst_addr=addr_offset(mh["C0_L1_Layout"], params["l15_delta_cfg"]),
            size=params["l15_cfg_bytes"],
        ),
    )
    bingo_dfg.bingo_add_node(node_c0_load_l15_cfg)
    bingo_dfg.bingo_add_edge(node_idma_c1_gate, node_c0_load_l15_cfg)

    node_c1_load_l15_cfg = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_1,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_idma_1d_copy",
        kernel_args=SnaxBingoKernelIdma1dCopyArgs(
            src_addr=mh["L3_Sym_L15_Shared_Dev_Cfg"],
            dst_addr=addr_offset(mh["C1_L1_Layout"], params["l15_delta_cfg"]),
            size=params["l15_cfg_bytes"],
        ),
    )
    bingo_dfg.bingo_add_node(node_c1_load_l15_cfg)
    bingo_dfg.bingo_add_edge(node_c0_load_l15_cfg, node_c1_load_l15_cfg)

    node_c0_load_A = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_0,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_idma_1d_copy",
        kernel_args=SnaxBingoKernelIdma1dCopyArgs(
            src_addr=mh["L3_Sym_Shared_Input_A"],
            dst_addr=addr_offset(mh["C0_L1_Layout"], params["l15_delta_local_a"]),
            size=params["l15_a_span_bytes"],
        ),
    )
    bingo_dfg.bingo_add_node(node_c0_load_A)
    bingo_dfg.bingo_add_edge(node_c1_load_l15_cfg, node_c0_load_A)

    node_idma_c3_router = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_INDIV_B,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_idma_1d_copy",
        kernel_args=SnaxBingoKernelIdma1dCopyArgs(
            src_addr=mh["L3_Sym_Router_B_tile_0"],
            dst_addr=mh["C3_router_L1_B"],
            size=params["router_B_total_bytes"],
        ),
    )
    bingo_dfg.bingo_add_node(node_idma_c3_router)

    # Load Router B/A first on the system-iDMA chain, then finish both shared
    # gate matrices before the Router/shared preload barrier is released.
    node_c3_load_A = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_INDIV_B,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_idma_1d_copy",
        kernel_args=SnaxBingoKernelIdma1dCopyArgs(
            src_addr=mh["L3_Sym_Router_A_tile_0"],
            dst_addr=mh["C3_router_L1_A"],
            size=params["router_legacy_A_span_bytes"],
        ),
    )
    bingo_dfg.bingo_add_node(node_c3_load_A)
    bingo_dfg.bingo_add_edge(node_idma_c3_router, node_c3_load_A)
    bingo_dfg.bingo_add_edge(node_c3_load_A, node_idma_c0_gate)

    # Preload the resident weights for the routed-expert slot chains.
    node_idma_c3_gate = None
    node_idma_c2_gate = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_INDIV_A,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_moe_stage_weight_pair_2d",
        kernel_args=SnaxBingoKernelMoeStageWeightPair2dArgs(
            src0_addr=addr_offset(
                mh["L3_Sym_Indiv_Gate_B"],
                initial_c2_weight_eid * params["indiv_B_expert_stride"],
            ),
            src1_addr=addr_offset(
                mh["L3_Sym_Indiv_Up_B"],
                initial_c2_weight_eid * params["indiv_B_expert_stride"],
            ),
            dst0_addr=mh["C2_indiv_L1_B_gate"],
            dst1_addr=mh["C2_indiv_L1_B_up"],
            bytes_per_block=params["indiv_B_block_stride"],
            block_count=params["s1_block_count"],
            binding=1,
        ),
    )
    bingo_dfg.bingo_add_node(node_idma_c2_gate)

    node_idma_c3_gate = BingoNode(  # individual iDMA chain tail
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_INDIV_B,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_moe_stage_weight_pair_2d",
        kernel_args=SnaxBingoKernelMoeStageWeightPair2dArgs(
            src0_addr=addr_offset(
                mh["L3_Sym_Indiv_Gate_B"],
                initial_c3_weight_eid * params["indiv_B_expert_stride"],
            ),
            src1_addr=addr_offset(
                mh["L3_Sym_Indiv_Up_B"],
                initial_c3_weight_eid * params["indiv_B_expert_stride"],
            ),
            dst0_addr=mh["C3_indiv_L1_B_gate"],
            dst1_addr=mh["C3_indiv_L1_B_up"],
            bytes_per_block=params["indiv_B_block_stride"],
            block_count=params["s1_block_count"],
            binding=1,
        ),
    )
    bingo_dfg.bingo_add_node(node_idma_c3_gate)
    bingo_dfg.bingo_add_edge(node_idma_c2_gate, node_idma_c3_gate)

    # Finish the shared iDMA preload before initializing resident
    # individual weights on the same system engine.
    bingo_dfg.bingo_add_edge(node_c0_load_A, node_idma_c2_gate)

    # ---- xDMA PATH: shared up/W2/A via legacy 1D, then individual down 2D ----
    node_xdma_c0_up = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_0,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_xdma_1d_copy",
        kernel_args=SnaxBingoKernelXdma1dCopyArgs(
            src_addr=mh["L3_Sym_Shared_Up_B"],
            dst_addr=addr_offset(mh["C0_L1_Layout"], params["l15_delta_local_b1"]),
            size=params["l15_b_data_length"],
        ),
    )
    bingo_dfg.bingo_add_node(node_xdma_c0_up)

    node_xdma_c0_w2l = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_0,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_xdma_1d_copy",
        kernel_args=SnaxBingoKernelXdma1dCopyArgs(
            src_addr=mh["L3_Sym_Shared_Down_B"],
            dst_addr=addr_offset(mh["C0_L1_Layout"], params["l15_delta_local_w2l"]),
            size=params["l15_w2_data_length"],
        ),
    )
    bingo_dfg.bingo_add_node(node_xdma_c0_w2l)
    bingo_dfg.bingo_add_edge(node_xdma_c0_up, node_xdma_c0_w2l)

    node_xdma_c0_w2r = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_0,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_xdma_1d_copy",
        kernel_args=SnaxBingoKernelXdma1dCopyArgs(
            src_addr=addr_offset(
                mh["L3_Sym_Shared_Down_B"], params["l15_w2_data_length"]
            ),
            dst_addr=addr_offset(mh["C0_L1_Layout"], params["l15_delta_local_w2r"]),
            size=params["l15_w2_data_length"],
        ),
    )
    bingo_dfg.bingo_add_node(node_xdma_c0_w2r)
    bingo_dfg.bingo_add_edge(node_xdma_c0_w2l, node_xdma_c0_w2r)

    # C1 B1 is serial after C0 B1 on the xDMA chain.
    node_xdma_c1_up = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_1,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_xdma_1d_copy",
        kernel_args=SnaxBingoKernelXdma1dCopyArgs(
            src_addr=addr_offset(
                mh["L3_Sym_Shared_Up_B"], params["shared_B_expert_stride"]
            ),
            dst_addr=addr_offset(mh["C1_L1_Layout"], params["l15_delta_local_b1"]),
            size=params["l15_b_data_length"],
        ),
    )
    bingo_dfg.bingo_add_node(node_xdma_c1_up)
    bingo_dfg.bingo_add_edge(node_xdma_c0_w2r, node_xdma_c1_up)

    node_xdma_c1_w2l = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_1,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_xdma_1d_copy",
        kernel_args=SnaxBingoKernelXdma1dCopyArgs(
            src_addr=addr_offset(
                mh["L3_Sym_Shared_Down_B"],
                params["shared_down_B_expert_stride"],
            ),
            dst_addr=addr_offset(mh["C1_L1_Layout"], params["l15_delta_local_w2l"]),
            size=params["l15_w2_data_length"],
        ),
    )
    bingo_dfg.bingo_add_node(node_xdma_c1_w2l)
    bingo_dfg.bingo_add_edge(node_xdma_c1_up, node_xdma_c1_w2l)

    node_xdma_c1_w2r = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_1,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_xdma_1d_copy",
        kernel_args=SnaxBingoKernelXdma1dCopyArgs(
            src_addr=addr_offset(
                mh["L3_Sym_Shared_Down_B"],
                params["shared_down_B_expert_stride"] + params["l15_w2_data_length"],
            ),
            dst_addr=addr_offset(mh["C1_L1_Layout"], params["l15_delta_local_w2r"]),
            size=params["l15_w2_data_length"],
        ),
    )
    bingo_dfg.bingo_add_node(node_xdma_c1_w2r)
    bingo_dfg.bingo_add_edge(node_xdma_c1_w2l, node_xdma_c1_w2r)

    node_c1_load_A = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_1,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_xdma_1d_copy",
        kernel_args=SnaxBingoKernelXdma1dCopyArgs(
            src_addr=mh["L3_Sym_Shared_Input_A"],
            dst_addr=addr_offset(mh["C1_L1_Layout"], params["l15_delta_local_a"]),
            size=params["l15_a_span_bytes"],
        ),
    )
    bingo_dfg.bingo_add_node(node_c1_load_A)
    bingo_dfg.bingo_add_edge(node_xdma_c1_w2r, node_c1_load_A)

    node_xdma_c3_up = None
    node_xdma_c2_up = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_INDIV_A,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_moe_stage_weight_pair_2d",
        kernel_args=SnaxBingoKernelMoeStageWeightPair2dArgs(
            src0_addr=addr_offset(
                mh["L3_Sym_Indiv_Down_B"],
                initial_c2_weight_eid * params["indiv_down_B_expert_stride"],
            ),
            src1_addr=addr_offset(
                mh["L3_Sym_Indiv_Down_B"],
                initial_c2_weight_eid * params["indiv_down_B_expert_stride"]
                + params["s3_block_count"] * params["indiv_down_B_block_stride"],
            ),
            dst0_addr=mh["C2_indiv_L1_B_down"],
            dst1_addr=addr_offset(mh["C2_indiv_L1_B_down"], 64),
            bytes_per_block=params["indiv_down_B_block_stride"],
            block_count=params["s3_block_count"],
            binding=2,
            phase_xor=1,
        ),
    )
    bingo_dfg.bingo_add_node(node_xdma_c2_up)
    bingo_dfg.bingo_add_edge(node_c1_load_A, node_xdma_c2_up)

    node_xdma_c3_up = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_INDIV_B,
        assigned_core_id=DMA_CORE_ID,
        kernel_name="__snax_bingo_kernel_moe_stage_weight_pair_2d",
        kernel_args=SnaxBingoKernelMoeStageWeightPair2dArgs(
            src0_addr=addr_offset(
                mh["L3_Sym_Indiv_Down_B"],
                initial_c3_weight_eid * params["indiv_down_B_expert_stride"],
            ),
            src1_addr=addr_offset(
                mh["L3_Sym_Indiv_Down_B"],
                initial_c3_weight_eid * params["indiv_down_B_expert_stride"]
                + params["s3_block_count"] * params["indiv_down_B_block_stride"],
            ),
            dst0_addr=mh["C3_indiv_L1_B_down"],
            dst1_addr=addr_offset(mh["C3_indiv_L1_B_down"], 64),
            bytes_per_block=params["indiv_down_B_block_stride"],
            block_count=params["s3_block_count"],
            binding=2,
            phase_xor=1,
        ),
    )
    bingo_dfg.bingo_add_node(node_xdma_c3_up)
    bingo_dfg.bingo_add_edge(node_xdma_c2_up, node_xdma_c3_up)

    # --- C0/C1: original fused L1.5 SwiGLU + down projection ---
    node_c0_shared_full = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_0,
        assigned_core_id=GEMM_CORE_ID,
        kernel_name="__snax_bingo_kernel_dual_vc_l15_moe_full",
        kernel_args=SnaxBingoKernelDualVcL15MoeFullArgs(
            shape_cfg_addr=addr_offset(mh["C0_L1_Layout"], params["l15_delta_cfg"]),
            tcdm_base=mh["C0_L1_Layout"],
            rescale_mult=1,
            rescale_shift=0,
        ),
    )
    bingo_dfg.bingo_add_node(node_c0_shared_full)
    bingo_dfg.bingo_add_edge(node_c0_load_A, node_c0_shared_full)
    bingo_dfg.bingo_add_edge(node_c0_load_l15_cfg, node_c0_shared_full)
    bingo_dfg.bingo_add_edge(node_xdma_c0_w2r, node_c0_shared_full)
    bingo_dfg.bingo_add_edge(shared_output_gap_init["C0"], node_c0_shared_full)

    node_c1_shared_full = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_SHARED_1,
        assigned_core_id=GEMM_CORE_ID,
        kernel_name="__snax_bingo_kernel_dual_vc_l15_moe_full",
        kernel_args=SnaxBingoKernelDualVcL15MoeFullArgs(
            shape_cfg_addr=addr_offset(mh["C1_L1_Layout"], params["l15_delta_cfg"]),
            tcdm_base=mh["C1_L1_Layout"],
            rescale_mult=1,
            rescale_shift=0,
        ),
    )
    bingo_dfg.bingo_add_node(node_c1_shared_full)
    bingo_dfg.bingo_add_edge(node_c1_load_A, node_c1_shared_full)
    bingo_dfg.bingo_add_edge(node_c1_load_l15_cfg, node_c1_shared_full)
    bingo_dfg.bingo_add_edge(shared_output_gap_init["C1"], node_c1_shared_full)

    # --- C3: router GEMM (Mode 1: split total N groups across two VCs) ---
    router_B_half_stride = params["router_B_vc_stride"]
    router_D_half = params["router_D_vc_stride"]
    node_c3_router_gemm = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=CLUSTER_INDIV_B,
        assigned_core_id=GEMM_CORE_ID,
        kernel_name="__snax_bingo_kernel_moe_router_gemm_s0",
        kernel_args=SnaxBingoKernelMoeRouterGemmS0Args(
            input_A_addr=mh["C3_router_L1_A"],
            input_B0_addr=mh["C3_router_L1_B"],  # N1-tile[0]
            input_B1_addr=addr_offset(
                mh["C3_router_L1_B"], router_B_half_stride
            ),  # N1-tile[1]
            output_D0_addr=mh["C3_router_L1_D"],  # left cols
            output_D1_addr=addr_offset(
                mh["C3_router_L1_D"], router_D_half
            ),  # right cols
            M=params["router_M1"],
            K=params["router_K1"],
            N=params["router_vc_N"],
            rescale_mult=1,
            rescale_shift=0,
        ),
    )
    bingo_dfg.bingo_add_node(node_c3_router_gemm)
    router_prerequisites = [node_c3_load_A, node_c0_load_A, node_c1_load_A]
    router_prerequisites.extend([node_idma_c3_gate, node_xdma_c3_up])
    for dep in router_prerequisites:
        bingo_dfg.bingo_add_edge(dep, node_c3_router_gemm)

    node_c3_store_D = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=HOST_CLUSTER_ID,
        assigned_core_id=HOST_CORE_ID,
        kernel_name="__host_bingo_kernel_idma",
        kernel_args=HostBingoKernelIdmaArgs(
            src_addr=mh["C3_router_L1_D"],
            dst_addr=mh["L3_Alloc_Router_Output"],
            size=params["router_D_total_bytes"],
        ),
    )
    bingo_dfg.bingo_add_node(node_c3_store_D)
    bingo_dfg.bingo_add_edge(node_c3_router_gemm, node_c3_store_D)

    # Preserve the original workload order: shared experts start only after
    # the Router output has reached L3.

    bingo_dfg.bingo_add_edge(node_c3_store_D, node_c0_shared_full)
    bingo_dfg.bingo_add_edge(node_c3_store_D, node_c1_shared_full)

    # =====================================================================
    # Phase 2: Host TopK (depends only on router output; shared expert
    # computation is independent and finishes in parallel)
    # =====================================================================
    node_topk = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=HOST_CLUSTER_ID,
        assigned_core_id=HOST_CORE_ID,
        kernel_name="__host_bingo_kernel_moe_router_schedule",
        kernel_args=HostBingoKernelMoERouterScheduleArgs(
            total_tokens=params["M_total"],
            hardware_output_buffer_addr=mh["L3_Alloc_Router_Output"],
            global_indices_out_addr=mh["L3_Alloc_TopK_Indices"],
            global_scores_out_addr=mh["L3_Alloc_TopK_Scores"],
            expert_token_counts_out_addr=mh["L3_Alloc_Expert_Counts"],
            expert_token_refs_addr=mh["L3_Alloc_Expert_Token_Refs"],
            max_tokens_per_expert=params["max_tokens_per_expert"],
            expert_number_each_layer=params["num_indiv_experts"],
            individual_expert_number_k=params["top_k"],
            mesh_row=params["meshRow"],
            mesh_col=params["meshCol"],
            router_m1=params["router_M1"],
            router_n1=params["router_N1"],
        ),
    )
    bingo_dfg.bingo_add_node(node_topk)
    bingo_dfg.bingo_add_edge(node_c3_store_D, node_topk)

    # =====================================================================
    # Phase 3: MoEPrepare
    #
    # Pure HW path: consume expert_token_counts + CAM state, drive RTL
    # scheduler, then direct-lower compact plan entries into C2/C3 L3 stage
    # dynamic args.
    # =====================================================================
    node_prepare = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=HOST_CLUSTER_ID,
        assigned_core_id=HOST_CORE_ID,
        kernel_name="__host_bingo_kernel_moe_prepare_request",
        kernel_args=HostBingoKernelMoEPrepareRequestArgs(
            expert_token_counts_addr=mh["L3_Alloc_Expert_Counts"],
            cam_state_addr=mh["L3_Alloc_CAM_State"],
            expert_token_refs_addr=mh["L3_Alloc_Expert_Token_Refs"],
            n_experts=params["num_indiv_experts"],
            topk_indices_l3=mh["L3_Alloc_TopK_Indices"],
            M_total=params["M_total"],
            top_k=params["top_k"],
            runtime_state_addr=mh["L3_Alloc_MoE_Runtime_State"],
            c2_stage_base=addr_offset(
                mh["L3_Alloc_C2_Stage"], MOE_RUNTIME_HEADER_BYTES
            ),
            c3_stage_base=addr_offset(
                mh["L3_Alloc_C3_Stage"], MOE_RUNTIME_HEADER_BYTES
            ),
            dynamic_arg_slot_bytes=params["dynamic_arg_slot_bytes"],
            c2_l1_a=mh["C2_indiv_L1_A"],
            c2_l1_d=mh["C2_indiv_L1_D"],
            c2_l1_down_d=mh["C2_indiv_L1_down_D"],
            c3_l1_a=mh["C3_indiv_L1_A"],
            c3_l1_d=mh["C3_indiv_L1_D"],
            c3_l1_down_d=mh["C3_indiv_L1_down_D"],
            max_tokens_per_expert=params["max_tokens_per_expert"],
            initial_cache_eid_c2=initial_c2_eid,
            initial_cache_eid_c3=initial_c3_eid,
        ),
    )
    bingo_dfg.bingo_add_node(node_prepare)
    bingo_dfg.bingo_add_edge(node_topk, node_prepare)

    # =====================================================================
    # Phase 4: MoEExecute + optional static slot execution
    #
    # HW scheduler direct path 下，node_prepare 已经生成 L3 stage dynamic
    # args；node_execute 只同步 runtime_state 并把有效 slot args flush 到
    # cluster L1。
    # Static slots execute S1/S2/S3/S4 and store. Cross-cluster
    # slot wavefront 由 Bingo DFG cross-edge 表达；slot 内 skip 仍由 device
    # kernel 根据本 slot ctrl 字段处理。
    # =====================================================================
    node_execute = BingoNode(
        assigned_chiplet_id=0,
        assigned_cluster_id=HOST_CLUSTER_ID,
        assigned_core_id=HOST_CORE_ID,
        kernel_name="__host_bingo_kernel_moe_execute",
        kernel_args=HostBingoKernelMoEExecuteArgs(
            runtime_state_addr=mh["L3_Alloc_MoE_Runtime_State"],
            expert_token_refs_addr=mh["L3_Alloc_Expert_Token_Refs"],
            c2_token_refs_l1_addr=mh["C2_indiv_Token_Refs"],
            c3_token_refs_l1_addr=mh["C3_indiv_Token_Refs"],
            token_refs_bytes=(
                params["num_indiv_experts"] * params["max_tokens_per_expert"] * 2
            ),
            cam_state_addr=mh["L3_Alloc_CAM_State"],
            input_A_l3_base=mh["L3_Sym_Input_A"],
            indiv_gate_B_l3=mh["L3_Sym_Indiv_Gate_B"],
            indiv_up_B_l3=mh["L3_Sym_Indiv_Up_B"],
            indiv_down_B_l3=mh["L3_Sym_Indiv_Down_B"],
            c2_l1_b_gate=mh["C2_indiv_L1_B_gate"],
            c2_l1_b_up=mh["C2_indiv_L1_B_up"],
            c2_l1_b_down=mh["C2_indiv_L1_B_down"],
            c2_l1_a=mh["C2_indiv_L1_A"],
            c2_l1_d=mh["C2_indiv_L1_D"],
            c2_l1_down_d=mh["C2_indiv_L1_down_D"],
            c2_l1_d1_scratch=mh["C2_indiv_L1_D1_scratch"],
            c3_l1_b_gate=mh["C3_indiv_L1_B_gate"],
            c3_l1_b_up=mh["C3_indiv_L1_B_up"],
            c3_l1_b_down=mh["C3_indiv_L1_B_down"],
            c3_l1_a=mh["C3_indiv_L1_A"],
            c3_l1_d=mh["C3_indiv_L1_D"],
            c3_l1_down_d=mh["C3_indiv_L1_down_D"],
            c3_l1_d1_scratch=mh["C3_indiv_L1_D1_scratch"],
            output_l3_addr=mh["L3_Alloc_Indiv_Down_Output"],
            c2_active_state_l1_addr=mh["C2_indiv_Dyn_Args"],
            c3_active_state_l1_addr=mh["C3_indiv_Dyn_Args"],
            A_token_bytes=params["A_token_bytes"],
            indiv_B_expert_stride=params["indiv_B_expert_stride"],
            indiv_down_B_expert_stride=params["indiv_down_B_expert_stride"],
            indiv_B_block_stride=params["indiv_B_block_stride"],
            indiv_down_B_block_stride=params["indiv_down_B_block_stride"],
            s1_block_count=N2,
            s3_block_count=N2d,
            indiv_K1=params["indiv_K1"],
            indiv_N_per_block=params["indiv_N1"] * params["meshCol"],
            indiv_down_K1=params["indiv_down_K1"],
            indiv_down_N_per_block=params["indiv_down_N1"] * params["meshCol"],
            mesh_row=params["meshRow"],
            mesh_col=params["meshCol"],
            tile_size=params["tileSize"],
            rescale_mult=1,
            rescale_shift=0,
            output_expert_stride_bytes=params["max_tokens_per_expert"]
            * params["A_token_row_stride_bytes"],
            max_tokens_per_expert=params["max_tokens_per_expert"],
            c2_static_args_base=mh["C2_indiv_Static_Args"],
            c3_static_args_base=mh["C3_indiv_Static_Args"],
            c2_dynamic_args_base=addr_offset(
                mh["C2_indiv_Dyn_Args"], MOE_RUNTIME_HEADER_BYTES
            ),
            c3_dynamic_args_base=addr_offset(
                mh["C3_indiv_Dyn_Args"], MOE_RUNTIME_HEADER_BYTES
            ),
            dynamic_arg_slot_bytes=params["dynamic_arg_slot_bytes"],
            dynamic_num_slots=params["dynamic_slot_count"],
            c2_stage_base=mh["L3_Alloc_C2_Stage"],
            c3_stage_base=mh["L3_Alloc_C3_Stage"],
        ),
    )
    # The individual layout and pipeline_ctrl buffers are consumed through
    # offset C expressions. Keep direct references here so the mini compiler
    # collects and emits their underlying L1 allocations.
    node_execute.kernel_args._abi_memref_c2_l1_layout = mh["C2_indiv_L1_Layout"]
    node_execute.kernel_args._abi_memref_c3_l1_layout = mh["C3_indiv_L1_Layout"]
    node_execute.kernel_args._abi_memref_c2_pipeline_ctrl = mh["C2_indiv_Pipeline_Ctrl"]
    node_execute.kernel_args._abi_memref_c3_pipeline_ctrl = mh["C3_indiv_Pipeline_Ctrl"]
    bingo_dfg.bingo_add_node(node_execute)
    bingo_dfg.bingo_add_edge(node_prepare, node_execute)

    individual_runtime_nodes = []

    def add_dynamic_slot_chain(prefix: str, cluster_id: int, slot: int, deps):
        dyn_arg_addr = addr_offset(
            mh[f"{prefix}_Dyn_Args"],
            MOE_RUNTIME_HEADER_BYTES + slot * params["dynamic_arg_slot_bytes"],
        )
        static_arg_addr = mh[f"{prefix}_Static_Args"]
        pipeline_ctrl_addr = addr_offset(
            mh[f"{prefix}_Pipeline_Ctrl"],
            slot * MOE_PIPELINE_CTRL_SLOT_BYTES + MOE_PIPELINE_CTRL_BANK_OFFSET,
        )
        slot_args = SnaxBingoKernelMoeDynamicExpertBlockArgs(
            dyn_arg_addr, static_arg_addr, pipeline_ctrl_addr, 0
        )

        def add_node(core_id, kernel_name, kernel_args):
            node = BingoNode(
                assigned_chiplet_id=0,
                assigned_cluster_id=cluster_id,
                assigned_core_id=core_id,
                kernel_name=kernel_name,
                kernel_args=kernel_args,
            )
            bingo_dfg.bingo_add_node(node)
            individual_runtime_nodes.append(node)
            return node

        # Only slot 0 gathers independently. Every later slot is gathered by
        # the previous slot's store kernel while its xDMA writeback is running.
        if slot == 0:
            input_ready = add_node(
                DMA_CORE_ID,
                dynamic_expert_gather_kernel(),
                slot_args,
            )
            for dep in deps:
                bingo_dfg.bingo_add_edge(dep, input_ready)
        else:
            input_ready = deps[0]

        def make_block_args(block):
            return SnaxBingoKernelMoeDynamicExpertBlockArgs(
                dyn_arg_addr, static_arg_addr, pipeline_ctrl_addr, block
            )

        chain = build_dynamic_expert_slot_chain(
            add_node=lambda core, kernel, args, _label: add_node(core, kernel, args),
            add_edge=bingo_dfg.bingo_add_edge,
            add_descriptor_sequence=lambda producer, consumer: bingo_dfg.add_edge(
                producer, consumer, descriptor_sequence=True
            ),
            make_block_args=make_block_args,
            input_ready=input_ready,
            s1_block_count=N2,
            s3_block_count=N2d,
            dma_core_id=DMA_CORE_ID,
            gemm_core_id=GEMM_CORE_ID,
            emit_s2_prefetch_task=True,
            s2pf_starts_after_s1_dma=True,
        )
        return chain["store"]

    prev_c2_stores = [node_execute]
    prev_c3_stores = [node_execute]
    for slot in range(params["dynamic_slot_count"]):
        c2_store = add_dynamic_slot_chain(
            "C2_indiv", CLUSTER_INDIV_A, slot, prev_c2_stores
        )
        c3_store = add_dynamic_slot_chain(
            "C3_indiv", CLUSTER_INDIV_B, slot, prev_c3_stores
        )
        prev_c2_stores = [c2_store]
        prev_c3_stores = [c3_store]
    individual_tail_nodes = prev_c2_stores + prev_c3_stores

    # Shared outputs remain resident in C0/C1 L1 until all individual slot
    # chains have completed.
    add_shared_output_stores(
        node_c0_shared_full,
        node_c1_shared_full,
        completion_dependencies=individual_tail_nodes,
    )

    enforce_in_order_completion_per_core(bingo_dfg)
    validate_shared_individual_independence(
        bingo_dfg,
        node_execute,
        [node_c0_shared_full, node_c1_shared_full],
        individual_runtime_nodes,
    )
    return bingo_dfg

# =========================================================================
# Main
# =========================================================================

def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    cfg = load_workload_config(args)
    params = derive_mixed_workload_params(cfg)
    config_header_name = f"{params['app_name']}_config.h"
    write_moe_config_header(os.path.join(args.output_dir, config_header_name), params)
    mh = define_memory_handles(params)
    dfg = create_dfg(params, mh)
    data_header_name = f"{params['app_name']}_data.h"
    dfg.bingo_compile_dfg(
        params["app_name"],
        args.output_dir,
        args.output_offload_file_name,
        extra_include_header_list=["runtime.h", data_header_name],
        pre_host_include_header_list=[config_header_name],
        compact_routed_dependencies=True,
    )

if __name__ == "__main__":
    main()
