#pragma once

#include <stdint.h>
#include <string.h>
#include "uart.h"
#include "heterogeneous_runtime.h"
#include "libbingo/bingo_utils.h"
#include "libbingo/host_kernel_args.h"
#include "libbingo/device_kernel_args.h"
#include "libbingo/bingo_api.h"
#ifdef MOE_ENABLE_MULTI_CLUSTER_MOE
#include "moe_router_score.h"
#include "moe_scheduler_hw_mmio.h"
#endif

#ifdef MOE_ENABLE_MULTI_CLUSTER_MOE
#define MOE_PACK_U32_PAIR(lo, hi) \
    ((uint64_t)(uint32_t)(lo) | ((uint64_t)(uint32_t)(hi) << 32u))

#endif

#define EXIT_CODE_SUCC 1
#define EXIT_CODE_FAIL 2
// Host Bingo Kernel Implementations
// Normally the functions ret with 0
// Only the exit kernel returns the exit code defined by EXIT_CODE_SUCC, for now it is 1
static inline uint64_t __host_bingo_kernel_exit(void *arg){
    // Arg[0]: exit_code, Arg[1]: scratchpad_ptr
    bingo_kernel_scratchpad_t* sp = (bingo_kernel_scratchpad_t*)(uintptr_t)((uint64_t *)arg)[1];
    sp->return_value = EXIT_CODE_SUCC;
    sp->num_return_values = 0;
    return EXIT_CODE_SUCC;
}

static inline uint64_t __host_bingo_kernel_entry(void *arg){
    // Arg[0]: reserved, Arg[1]: scratchpad_ptr
    bingo_kernel_scratchpad_t* sp = (bingo_kernel_scratchpad_t*)(uintptr_t)((uint64_t *)arg)[1];
    sp->return_value = 0;
    sp->num_return_values = 0;
    return 0;
}
static inline uint64_t __host_bingo_kernel_idma(void *arg){
    // Arg0-2: src, dst, size; Arg3: scratchpad_ptr
    uint64_t src_addr = ((uint64_t *)arg)[0];
    uint64_t dst_addr = ((uint64_t *)arg)[1];
    uint64_t size = ((uint64_t *)arg)[2];
    bingo_kernel_scratchpad_t* sp = (bingo_kernel_scratchpad_t*)(uintptr_t)((uint64_t *)arg)[3];

    uint64_t tf_id = sys_dma_memcpy(get_current_chip_id(), dst_addr, src_addr, size);

    while (*(sys_dma_done_ptr(get_current_chip_id())) != tf_id) {
        asm volatile("nop");
    }
    return 0;
}

#ifdef MOE_ENABLE_MULTI_CLUSTER_MOE
static inline uint64_t __host_bingo_kernel_moe_router_schedule(void *arg)
{
    __host_bingo_kernel_moe_router_schedule_args_t *args =
        (__host_bingo_kernel_moe_router_schedule_args_t *)arg;
    uint32_t total_tokens = (uint32_t)args->total_tokens;
    moe_router_raw_score_t *hardware_output_buffer =
        (moe_router_raw_score_t *)(uintptr_t)args->hardware_output_buffer_addr;
    uint16_t *global_indices_out =
        (uint16_t *)(uintptr_t)args->global_indices_out_addr;
    moe_router_score_t *global_scores_out =
        (moe_router_score_t *)(uintptr_t)args->global_scores_out_addr;
    uint32_t *expert_token_counts_out =
        (uint32_t *)(uintptr_t)args->expert_token_counts_out_addr;
    uint16_t *expert_token_refs =
        (uint16_t *)(uintptr_t)args->expert_token_refs_addr;
    uint32_t token_stride = (uint32_t)args->max_tokens_per_expert;
    uint32_t n_experts = (uint32_t)args->expert_number_each_layer;
#if !defined(MOE_HW_ROUTER_MESH_ROW) || !defined(MOE_HW_ROUTER_MESH_COL) || \
    !defined(MOE_HW_ROUTER_M1) || !defined(MOE_HW_ROUTER_N1) || \
    !defined(MOE_HW_ROUTER_MR_SHIFT) || !defined(MOE_HW_TOP_K)
#error "pure-HW Router path requires compile-time MOE_HW_ROUTER_* constants"
#endif
#if MOE_HW_TOP_K != 2
#error "pure-HW Router path is specialized for top_k=2"
#endif
    const uint32_t top_k = 2u;
    const uint32_t mesh_row = MOE_HW_ROUTER_MESH_ROW;
    const uint32_t mesh_col = MOE_HW_ROUTER_MESH_COL;
    const uint32_t router_m1 = MOE_HW_ROUTER_M1;
    const uint32_t router_n1 = MOE_HW_ROUTER_N1;

    const moe_router_raw_score_t *raw_router_scores = (const moe_router_raw_score_t *)hardware_output_buffer;
    const uint32_t tokens_per_hw_tile =
        MOE_HW_ROUTER_M1 * MOE_HW_ROUTER_MESH_ROW;
    const uint32_t row_stride = MOE_HW_ROUTER_N1 *
        MOE_HW_ROUTER_MESH_ROW * MOE_HW_ROUTER_MESH_COL;
    const uint32_t col_stride =
        MOE_HW_ROUTER_MESH_ROW * MOE_HW_ROUTER_MESH_COL;
    const uint32_t tile_stride = MOE_HW_ROUTER_M1 * row_stride;
    const uint32_t experts_per_n2_tile =
        MOE_HW_ROUTER_N1 * MOE_HW_ROUTER_MESH_COL;
    uint32_t n2_count = (n_experts + experts_per_n2_tile - 1u) /
                        experts_per_n2_tile;
    uint32_t hw_tile_score_elems = n2_count * tile_stride;
    const uint32_t mr_mask = MOE_HW_ROUTER_MESH_ROW - 1u;
    uint32_t local_counts[MOE_MAX_EXPERTS];

    // Both routed clusters DMA the entire table, including unused token slots.
    memset(expert_token_refs, 0, (size_t)n_experts * token_stride * sizeof(*expert_token_refs));

    for (uint32_t e = 0u; e < n_experts; e++) {
        local_counts[e] = 0u;
    }
    for (uint32_t tile = 0u, tokens_done = 0u;
         tokens_done < total_tokens;
         tile++, tokens_done += tokens_per_hw_tile) {
        uint32_t remaining = total_tokens - tokens_done;
        uint32_t valid_tokens =
            (remaining > tokens_per_hw_tile) ? tokens_per_hw_tile : remaining;
        const moe_router_raw_score_t *tile_scores =
            raw_router_scores + tile * hw_tile_score_elems;

        for (uint32_t local_t = 0u; local_t < valid_tokens; local_t++) {
            uint32_t row_base = (local_t >> MOE_HW_ROUTER_MR_SHIFT) * row_stride +
                                (local_t & mr_mask) * MOE_HW_ROUTER_MESH_COL;
            moe_router_score_t best0_score = MOE_ROUTER_MIN_SCORE;
            moe_router_score_t best1_score = MOE_ROUTER_MIN_SCORE;
            uint32_t best0_eid = UINT32_MAX;
            uint32_t best1_eid = UINT32_MAX;
            uint32_t eid = 0u;

            for (uint32_t n2 = 0u; n2 < n2_count; n2++) {
                const moe_router_raw_score_t *n2_scores =
                    tile_scores + n2 * tile_stride + row_base;
                for (uint32_t n1 = 0u;
                     n1 < MOE_HW_ROUTER_N1 && eid < n_experts;
                     n1++) {
                    const moe_router_raw_score_t *row_scores = n2_scores + n1 * col_stride;
                    for (uint32_t col = 0u;
                         col < MOE_HW_ROUTER_MESH_COL && eid < n_experts;
                         col++, eid++) {
                        moe_router_score_t score = moe_router_score(row_scores[col]);
                        if (score > best0_score ||
                            (score == best0_score && eid < best0_eid)) {
                            best1_score = best0_score;
                            best1_eid = best0_eid;
                            best0_score = score;
                            best0_eid = eid;
                        } else if (score > best1_score ||
                                   (score == best1_score && eid < best1_eid)) {
                            best1_score = score;
                            best1_eid = eid;
                        }
                    }
                }
            }

            uint32_t out_base = (tokens_done + local_t) << 1u;
            global_scores_out[out_base + 0u] = best0_score;
            global_indices_out[out_base + 0u] = (uint16_t)best0_eid;
            uint32_t pos0 = best0_eid * token_stride + local_counts[best0_eid]++;
            expert_token_refs[pos0] =
                BINGO_MOE_TOKEN_REF_PACK(tokens_done + local_t, 0u);
            global_scores_out[out_base + 1u] = best1_score;
            global_indices_out[out_base + 1u] = (uint16_t)best1_eid;
            uint32_t pos1 = best1_eid * token_stride + local_counts[best1_eid]++;
            expert_token_refs[pos1] =
                BINGO_MOE_TOKEN_REF_PACK(tokens_done + local_t, 1u);
        }
    }
    for (uint32_t e = 0u; e < n_experts; e++) {
        expert_token_counts_out[e] = local_counts[e];
    }
    return 0;
}
#endif

#ifdef MOE_ENABLE_MULTI_CLUSTER_MOE
static inline void __host_moe_initialize_device_args(
    uintptr_t c2_stage_base,
    uintptr_t c3_stage_base,
    uint64_t c2_static_args_base,
    uint64_t c3_static_args_base,
    uint64_t c2_dynamic_args_base,
    uint64_t c3_dynamic_args_base,
    uint32_t slot_bytes,
    uint32_t num_slots,
    const __snax_bingo_moe_dynamic_expert_static_args_t *c2_static_values,
    const __snax_bingo_moe_dynamic_expert_static_args_t *c3_static_values)
{
    uint64_t static_bytes =
        (sizeof(__snax_bingo_moe_dynamic_expert_static_args_t) + 63u) & ~63u;
    uintptr_t c2_stage_slots = c2_stage_base + 64u;
    uintptr_t c3_stage_slots = c3_stage_base + 64u;
    __snax_bingo_moe_dynamic_expert_static_args_t *c2_static =
        (__snax_bingo_moe_dynamic_expert_static_args_t *)c2_stage_slots;
    __snax_bingo_moe_dynamic_expert_static_args_t *c3_static =
        (__snax_bingo_moe_dynamic_expert_static_args_t *)c3_stage_slots;
    memset((void *)c2_stage_base, 0, 64u);
    memset((void *)c3_stage_base, 0, 64u);
    memset((void *)c2_stage_slots, 0, (size_t)static_bytes);
    memset((void *)c3_stage_slots, 0, (size_t)static_bytes);
    *c2_static = *c2_static_values;
    *c3_static = *c3_static_values;
    asm volatile("fence rw, rw" ::: "memory");
    sys_dma_blk_memcpy(get_current_chip_id(),
                       c2_static_args_base,
                       (uint64_t)chiplet_addr_transform_full(get_current_chip_id(),
                                                             c2_stage_slots),
                       static_bytes);
    sys_dma_blk_memcpy(get_current_chip_id(),
                       c3_static_args_base,
                       (uint64_t)chiplet_addr_transform_full(get_current_chip_id(),
                                                             c3_stage_slots),
                       static_bytes);

    uint64_t bytes = (uint64_t)num_slots * (uint64_t)slot_bytes;
    memset((void *)c2_stage_slots, 0, (size_t)bytes);
    memset((void *)c3_stage_slots, 0, (size_t)bytes);
    asm volatile("fence rw, rw" ::: "memory");
    sys_dma_blk_memcpy(get_current_chip_id(),
                       c2_dynamic_args_base,
                       (uint64_t)chiplet_addr_transform_full(get_current_chip_id(),
                                                             c2_stage_slots),
                       bytes);
    sys_dma_blk_memcpy(get_current_chip_id(),
                       c3_dynamic_args_base,
                       (uint64_t)chiplet_addr_transform_full(get_current_chip_id(),
                                                             c3_stage_slots),
                       bytes);
    asm volatile("fence rw, rw" ::: "memory");
}

#include "host_moe_hw_path.h"

#endif
