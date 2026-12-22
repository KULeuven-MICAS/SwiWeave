// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>
// Xiaoling Yi <xiaoling.yi@kuleuven.be>
//
// Top-level aggregator for the snax-bingo-offload kernel library. Every
// kernel lives in a partial header under this directory; this file just
// includes them in the right order and defines the exported symbol table
// the host looks up at offload time.
//
// Layout (mirrors the host-side offload_bingo_sw / offload_bingo_hw split):
//   macros.h                             — SNAX_LIB_DEFINE, SNAX_EXPORT_FUNC,
//                                          BINGO_SW_GUARD_CHECK, debug prints.
//   offload_sw_kernels/basic.h           — cluster-level dummy/csr/check_results.
//   offload_sw_kernels/idma.h            — cluster-level iDMA copies + iDMA-backed
//                                          compute-pattern demos.
//   offload_sw_kernels/xdma.h            — cluster-level xDMA kernels.
//   offload_sw_kernels/gemm.h            — cluster-level GEMM kernels (hand-maintained).
//   offload_hw_kernels/basic.h           — core-level dummy/entry_point/exit.
//   offload_hw_kernels/idma.h            — core-level iDMA copies.
//   offload_hw_kernels/xdma.h            — core-level xDMA kernels.
//   offload_hw_kernels/gemm.h            — core-level GEMM kernels (hand-maintained).
//   validate_shapes.py                   — lives at runtime/snax/versacore/;
//                                          cross-checks gemm_shapes.h vs hwcfg.

#pragma once

#include "macros.h"
#include "offload_sw_kernels/basic.h"
#include "offload_sw_kernels/idma.h"
#include "offload_sw_kernels/xdma.h"
#include "offload_sw_kernels/gemm.h"
#include "offload_hw_kernels/basic.h"
#include "offload_hw_kernels/idma.h"
#include "offload_hw_kernels/xdma.h"
#include "offload_hw_kernels/dual_dma.h"
#include "offload_hw_kernels/gemm.h"
#ifdef SNAX_HAS_DUAL_VERSACORE
#include "offload_hw_kernels/moe_dynamic.h"
#include "offload_hw_kernels/moe_static.h"
#endif

//////////////////////// SYMBOL TABLE ////////////////////////
// The host offload runtime looks up kernels by name through this table.
// Exports must be listed in both branches so the .snax_symtab section
// contains every kernel the device may be asked to run.
SNAX_SYMTAB_SECTION const snax_symbol_t __snax_symtab[] = {
     /// Cluster-level Kernels ///
     /// Used for bingo sw     ///
    SNAX_EXPORT_FUNC(__snax_kernel_dummy),
    SNAX_EXPORT_FUNC(__snax_kernel_check_results),
    SNAX_EXPORT_FUNC(__snax_kernel_check_results_full),
    SNAX_EXPORT_FUNC(__snax_kernel_csr),
    SNAX_EXPORT_FUNC(__snax_kernel_load_compute_store),
    SNAX_EXPORT_FUNC(__snax_kernel_double_buffer),
    SNAX_EXPORT_FUNC(__snax_kernel_xdma_1d_copy),
    SNAX_EXPORT_FUNC(__snax_kernel_idma_1d_copy),
    SNAX_EXPORT_FUNC(__snax_kernel_versacore_load_compute_store),
    SNAX_EXPORT_FUNC(__snax_kernel_minimal_cfg_start_gemm_and_wait),
    /// Core-level Kernels ///
    /// Used for bingo hw  ///
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_dummy),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_completion_relay),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_exit),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_idma_1d_copy),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_idma_broadcast),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_dual_dma),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_gemm_full),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_gemm_minimal),
#ifdef SNAX_HAS_DUAL_VERSACORE
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_gemm_minimal_silu),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_dual_vc_gemm_full),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_router_gemm_s0),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_dual_vc_l15_moe_full),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_stage_tokens_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_stage_weight_pair_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_store_tokens_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_init_output_gaps),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_load_gate_up_block),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_compute_gate_up_block),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_compute_gate_up_block_pc),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_load_down_block),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_configure_down_block0),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_compute_down_block),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_compute_down_block_pc),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_prefetch_s4_next_s1),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_compute_gate_up_full),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_compute_down_full),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dynamic_expert_prepare_store_xdma_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_gather_s1),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_load_s1_stage),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_config_s1_block0),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_compute_s1_stage),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_prefetch_s2),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_compute_s2),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_load_s3_stage),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_config_s3_block0),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_compute_s3_stage),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_prefetch_s4),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_compute_s4),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_store_gather),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_cluster_begin),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_cluster_end),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_timing_marker),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_swiglu),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_active_cfg_prefetch_down_xdma_pair_test),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_active_cfg_s1_preload_s2_test),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_active_cfg_s2_preload_s3_test),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_active_cfg_cache_hit_s2_preload_s4_test),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_active_cfg_run_s3_test),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_down),
#endif
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_1d_copy),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_6d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_transpose_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_submatrix_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_expand_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_concat_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_pad_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_gather_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_elementwise_add),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_elementwise_add_ab),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_d_to_row_major),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_row_major_to_a),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_row_major_to_b),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_a_to_row_major),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_b_to_row_major),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_row_major_to_d),
    SNAX_SYMTAB_END
};

// __snax_symtab_start / __snax_symtab_end are provided by the device linker
// script (base.template.ld) as the boundaries of the .snax_symtab section;
// runtime/src/bingo.h declares them extern. No C-side definitions here.
