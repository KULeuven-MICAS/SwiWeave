// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>
// Xiaoling Yi <xiaoling.yi@kuleuven.be>
//
#pragma once

#include "macros.h"
#include "offload_hw_kernels/basic.h"
#include "offload_hw_kernels/idma.h"
#include "offload_hw_kernels/xdma.h"
#include "offload_hw_kernels/moe_dynamic.h"

SNAX_SYMTAB_SECTION const snax_symbol_t __snax_symtab[] = {
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_dual_vc_l15_moe_full),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_exit),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_idma_1d_copy),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_compute_s1_stage),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_compute_s2),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_compute_s3_stage),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_compute_s4),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_config_s1_block0),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_config_s3_block0),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_gather_s1),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_load_s1_stage),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_load_s3_stage),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_prefetch_s2),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_prefetch_s4),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_dyn_opt_store_gather),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_init_output_gaps),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_router_gemm_s0),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_moe_stage_weight_pair_2d),
    SNAX_EXPORT_FUNC(__snax_bingo_kernel_xdma_1d_copy),
    SNAX_SYMTAB_END
};
