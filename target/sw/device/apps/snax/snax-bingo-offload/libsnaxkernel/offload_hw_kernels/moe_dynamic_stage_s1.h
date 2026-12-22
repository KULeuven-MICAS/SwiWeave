// Internal dynamic-MoE module; include through moe_dynamic.h.
#pragma once

#include "moe_dynamic_short_pair.h"

// Optimized S1 gather/load/compute API.
//
// Production DFGs use exactly one optimized entry per worker and stage:
//   DM core: opt_gather, opt_load_s1, opt_prefetch_s2, opt_load_s3,
//            opt_prefetch_s4, opt_store_gather
//   VC core: opt_config_s1, opt_compute_s1, opt_compute_s2, opt_config_s3,
//            opt_compute_s3, opt_compute_s4
// Per-block comparison entry points live in moe_dynamic_discrete.h. Production
// kernels never dispatch to the comparison implementation.
//
// main_bingo.py fixes each kernel to either GEMM core 0 or DM core 1. These
// workload-private entry points therefore do not repeat core-id checks at run time.
SNAX_LIB_DEFINE uint32_t __snax_bingo_kernel_moe_init_output_gaps(void *arg)
{
    const __snax_bingo_kernel_moe_init_output_gaps_args_t *cfg =
        (const __snax_bingo_kernel_moe_init_output_gaps_args_t *)arg;
    uint32_t gap_bytes = cfg->row_stride_bytes - cfg->row_payload_bytes;
    for (uint32_t row = 0u; row < cfg->rows; row++) {
        __moe_zero_tcdm(
            cfg->output_base + row * cfg->row_stride_bytes +
                cfg->row_payload_bytes,
            gap_bytes);
    }
    return BINGO_RET_SUCC;
}

static inline void __moe_initialize_slot_state(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st)
{
    __moe_s1_dma_ctrl_t *s1 = __moe_s1_dma_ctrl(blk);
    __moe_s2_prefetch_ctrl_t *s2 = __moe_s2_prefetch_ctrl(blk);

    s1->valid = 0u;
    s1->csr_prepared_stage = MOE_CSR_PREPARED_NONE;
    s1->xdma_prepared_stage = MOE_XDMA_PREPARED_NONE;
    s1->csr_prepared_reserved = 0u;
    s1->load_done = 0u;
    s1->compute_done = 0u;
    s2->valid = 0u;
    s2->sync_enabled = 0u;
    s2->compute_done = 0u;
    s2->prefetch_done = 0u;
    s2->store_prepared = 0u;
    s2->reserved = 0u;

    if (!__moe_dyn_slot_active_this_round(cfg, st)) {
        asm volatile("fence rw, rw" ::: "memory");
        return;
    }

    uint32_t ctrl = cfg->ctrl;
    s1->block_count = st->s1_block_count;
    if (MOE_DYN_CTRL_SKIP_S1(ctrl) == 0u) {
        uint32_t weight_eid = MOE_DYN_DMA_EID(
            cfg->dma_slot_eids, MOE_DYN_DMA_SLOT_S1);
        s1->gate_src_base = st->indiv_gate_B_l3 +
            (uint64_t)weight_eid * st->indiv_B_expert_stride;
        s1->up_src_base = st->indiv_up_B_l3 +
            (uint64_t)weight_eid * st->indiv_B_expert_stride;
        s1->gate_dst_base = st->l1_b_gate_addr;
        s1->up_dst_base = st->l1_b_up_addr;
        s1->block_bytes = st->indiv_B_block_stride;
        s1->binding = MOE_DYN_CTRL_DMA_S1(ctrl);
        s1->valid = 1u;
    }

    uint32_t pf_slot = MOE_DYN_DMA_SLOT_S2_PREFETCH;
    if (MOE_DYN_VD_VALID(cfg->dma_slot_vd, pf_slot) != 0u) {
        uint32_t pf_weight_eid = MOE_DYN_DMA_EID(cfg->dma_slot_eids, pf_slot);
        s2->down_src_base = st->indiv_down_B_l3 +
            (uint64_t)pf_weight_eid * st->indiv_down_B_expert_stride;
        s2->down_dst_base = st->l1_b_down_addr;
        s2->half_bytes = st->down_half_weight_bytes;
        s2->block_bytes = st->indiv_down_B_block_stride;
        s2->block_count = st->s3_block_count;
        s2->binding = MOE_DYN_VD_DMA(cfg->dma_slot_vd, pf_slot);
        s2->reserved = pf_weight_eid;
        s2->valid = 1u;
    }
    __moe_pipeline_publish(
        &s1->csr_prepared_reserved, MOE_PIPELINE_INIT_COOKIE);
}

static inline void __moe_initialize_slot_if_needed(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st)
{
    asm volatile("fence rw, rw" ::: "memory");
    if (__moe_s1_dma_ctrl(blk)->csr_prepared_reserved !=
        MOE_PIPELINE_INIT_COOKIE) {
        __moe_initialize_slot_state(blk, cfg, st);
    }
}

static inline uint32_t __moe_next_slot_view(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    __snax_bingo_kernel_moe_dynamic_expert_block_args_t *next_blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t **next_cfg)
{
    volatile uint32_t *state =
        (volatile uint32_t *)(uintptr_t)st->active_state_l1_addr;
    uint32_t active_idx = (MOE_DYN_CTRL_CLUSTER(cfg->ctrl) == 0u) ?
        MOE_DYN_RT_C2_ACTIVE_SLOTS : MOE_DYN_RT_C3_ACTIVE_SLOTS;
    if (MOE_DYN_CTRL_SLOT_ID(cfg->ctrl) + 1u >= state[active_idx]) return 0u;

    *next_blk = *blk;
    next_blk->task_arg_addr += BINGO_MOE_DYNAMIC_ARG_SLOT_BYTES;
    next_blk->pipeline_ctrl_addr += MOE_PIPELINE_CTRL_SLOT_BYTES;
    next_blk->block_idx = 0u;
    *next_cfg =
        (const __snax_bingo_kernel_moe_dynamic_expert_args_t *)(uintptr_t)
        next_blk->task_arg_addr;
    return 1u;
}

static inline void __moe_initialize_next_slot(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st)
{
    __snax_bingo_kernel_moe_dynamic_expert_block_args_t next_blk;
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *next_cfg;
    if (__moe_next_slot_view(blk, cfg, st, &next_blk, &next_cfg) == 0u) {
        return;
    }
    __moe_initialize_slot_if_needed(&next_blk, next_cfg, st);
}

static inline uint32_t __moe_prepare_next_slot_s2_csr(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st)
{
    __snax_bingo_kernel_moe_dynamic_expert_block_args_t next_blk;
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *next_cfg;
    if (__moe_next_slot_view(blk, cfg, st, &next_blk, &next_cfg) == 0u ||
        MOE_DYN_CTRL_ACTIVE(next_cfg->ctrl) == 0u ||
        MOE_DYN_CTRL_SKIP_S1(next_cfg->ctrl) == 0u) {
        return 0u;
    }

    __moe_pipeline_wait_cookie(
        &__moe_s1_dma_ctrl(&next_blk)->csr_prepared_reserved,
        MOE_PIPELINE_INIT_COOKIE, 0u);
    return __moe_prepare_s2_csr(&next_blk, next_cfg, st);
}

static inline void __moe_submit_token_gather(
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st)
{
    const uint16_t *token_refs =
        (const uint16_t *)(uintptr_t)st->token_refs_addr;
    uint32_t token_ref_start =
        cfg->expert_id * st->max_tokens_per_expert + cfg->token_ref_start;
    uint32_t repeats = st->A_token_bytes / MOE_BANK_A_TOKEN_TILE_BYTES;

    for (uint32_t local_t = 0u; local_t < cfg->ntokens; local_t++) {
        uint16_t token_ref = token_refs[token_ref_start + local_t];
        uint32_t token_id = BINGO_MOE_TOKEN_REF_TOKEN(token_ref);
        uint64_t src = st->input_A_l3_base +
            (uint64_t)token_id * (uint64_t)st->A_row_stride;
        uint64_t dst = __moe_dyn_l1_wide(__moe_bank_a_addr(
            __moe_dyn_input_base(cfg, st), local_t, st->A_token_bytes));
        snrt_dma_start_2d_wideptr(
            dst, src, MOE_BANK_A_TOKEN_TILE_BYTES,
            MOE_BANK_TCDM_ROW_BYTES, MOE_BANK_A_TOKEN_TILE_BYTES, repeats);
    }
}

static inline void __moe_wait_token_gather(void)
{
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_DMA_IDMA_WAIT_START);
    snrt_dma_wait_all();
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_DMA_IDMA_WAIT_END);
}

__attribute__((always_inline)) static inline void
__moe_prepare_slot_entry_xdma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st)
{
    if (MOE_DYN_CTRL_SKIP_S1(cfg->ctrl) == 0u) {
        __moe_dyn_prepare_s1_xdma(blk, cfg, st);
        return;
    }

    __moe_s2_prefetch_ctrl_t *s2 = __moe_s2_prefetch_ctrl(blk);
    if (s2->valid != 0u &&
        __moe_dyn_binding_uses_xdma(s2->binding) != 0u) {
        __moe_dyn_prepare_s2pf_xdma(blk);
        return;
    }
    __moe_dyn_prepare_after_s2pf_xdma(blk, cfg, st);
}

SNAX_LIB_DEFINE uint32_t __snax_bingo_kernel_moe_dyn_opt_gather_s1(void *arg)
{
    __snax_bingo_kernel_moe_dynamic_expert_block_args_t *node =
        (__snax_bingo_kernel_moe_dynamic_expert_block_args_t *)arg;
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg =
        (__snax_bingo_kernel_moe_dynamic_expert_args_t *)(uintptr_t)
        node->task_arg_addr;
    const __snax_bingo_moe_dynamic_expert_static_args_t *st =
        (const __snax_bingo_moe_dynamic_expert_static_args_t *)(uintptr_t)
        node->static_arg_addr;

    if (!__moe_dyn_slot_active_this_round(cfg, st)) {
        __moe_initialize_slot_state(node, cfg, st);
        return BINGO_RET_SUCC;
    }
    MOE_PROFILE_BEGIN(profile);
    MOE_INDIV_PRINT(
        "[INDIV_BEGIN] C%u slot=%u eid=%u start=%u ntok=%u "
        "shape_s1=%u shape_s3=%u skip=%u%u%u%u\r\n",
        snrt_cluster_idx(), MOE_DYN_CTRL_SLOT_ID(cfg->ctrl), cfg->expert_id,
        cfg->token_ref_start, cfg->ntokens,
        MOE_DYN_CTRL_SHAPE_S1(cfg->ctrl), MOE_DYN_CTRL_SHAPE_S3(cfg->ctrl),
        MOE_DYN_CTRL_SKIP_S1(cfg->ctrl), MOE_DYN_CTRL_SKIP_S2(cfg->ctrl),
        MOE_DYN_CTRL_SKIP_S3(cfg->ctrl), MOE_DYN_CTRL_SKIP_S4(cfg->ctrl));

    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_GATHER_S1_START);
    MOE_PROFILE_RESOURCE_BEGIN(profile);
    __moe_submit_token_gather(cfg, st);
    /* Look-ahead tests the next slot's cookie before initializing its
     * counters. Local heap storage has no defined power-on cookie. */
    if (MOE_DYN_CTRL_SLOT_ID(cfg->ctrl) == 0u) {
        const volatile uint32_t *state =
            (const volatile uint32_t *)(uintptr_t)st->active_state_l1_addr;
        uint32_t active = state[MOE_DYN_CTRL_CLUSTER(cfg->ctrl) == 0u ?
            MOE_DYN_RT_C2_ACTIVE_SLOTS : MOE_DYN_RT_C3_ACTIVE_SLOTS];
        for (uint32_t slot = 1u; slot < active; ++slot) {
            __moe_s1_dma_ctrl_t *next = (__moe_s1_dma_ctrl_t *)(uintptr_t)(
                node->pipeline_ctrl_addr + slot * MOE_PIPELINE_CTRL_SLOT_BYTES);
            next->csr_prepared_reserved = 0u;
        }
    }
    __moe_initialize_slot_state(node, cfg, st);
    __moe_prepare_slot_entry_xdma(node, cfg, st);
    __moe_wait_token_gather();
    MOE_PROFILE_RESOURCE_END(profile);
    MOE_INDIV_PRINT(
        "[INDIV_GATHER_DONE] C%u slot=%u eid=%u ntok=%u rc=%u\r\n",
        snrt_cluster_idx(), MOE_DYN_CTRL_SLOT_ID(cfg->ctrl), cfg->expert_id,
        cfg->ntokens, BINGO_RET_SUCC);
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_GATHER_S1_END);
    MOE_PROFILE_COMMIT(
        arg, cfg, profile, MOE_PROFILE_STAGE_GATHER_S1,
        MOE_PROFILE_RESOURCE_IDMA, 0u,
        cfg->ntokens * st->A_token_bytes, 0u, BINGO_RET_SUCC);
    return BINGO_RET_SUCC;
}

__attribute__((always_inline)) static inline void
__moe_prepare_after_s1_dma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st)
{
    __moe_s2_prefetch_ctrl_t *s2 = __moe_s2_prefetch_ctrl(blk);
    if (s2->valid != 0u &&
        __moe_dyn_binding_uses_xdma(s2->binding) != 0u) {
        __moe_dyn_prepare_s2pf_xdma(blk);
        return;
    }
    __moe_dyn_prepare_after_s2pf_xdma(blk, cfg, st);
}

__attribute__((always_inline)) static inline void
__moe_transfer_s1_block_idma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    const __moe_s1_dma_ctrl_t *s1,
    uint32_t n)
{
    MOE_PROFILE_BEGIN(profile);
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_LOAD_GATE_UP_START);
    uint64_t dst0 = 0u;
    uint64_t src0 = 0u;
    uint64_t dst1 = 0u;
    uint64_t src1 = 0u;
    __moe_dyn_s1_pair_addresses(
        s1, n, &dst0, &src0, &dst1, &src1);
    MOE_PROFILE_RESOURCE_BEGIN(profile);
    __moe_dyn_start_pair_2d_idma(
        dst0, src0, dst1, src1, s1->block_bytes);
    if (n + 1u == s1->block_count) {
        __moe_prepare_after_s1_dma(blk, cfg, st);
    }
    __moe_dyn_wait_pair_2d_idma();
    MOE_PROFILE_RESOURCE_END(profile);
    MOE_INDIV_PRINT(
        "[INDIV_LOAD_S1_DONE] C%u slot=%u eid=%u block=%u dma=%u "
        "bytes=%u rc=%u\r\n",
        snrt_cluster_idx(), MOE_DYN_CTRL_SLOT_ID(cfg->ctrl), cfg->expert_id,
        n, MOE_DYN_DMA_IDMA, s1->block_bytes, BINGO_RET_SUCC);
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_LOAD_GATE_UP_END);
    MOE_PROFILE_COMMIT(
        (void *)blk, cfg, profile, MOE_PROFILE_STAGE_LOAD_S1,
        MOE_PROFILE_RESOURCE_IDMA, n,
        2u * s1->block_bytes, 0u, BINGO_RET_SUCC);
}

__attribute__((always_inline)) static inline void
__moe_transfer_s1_block_xdma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    const __moe_s1_dma_ctrl_t *s1,
    uint32_t n)
{
    MOE_PROFILE_BEGIN(profile);
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_LOAD_GATE_UP_START);
    uint64_t dst0 = 0u;
    uint64_t src0 = 0u;
    uint64_t dst1 = 0u;
    uint64_t src1 = 0u;
    __moe_dyn_s1_pair_addresses(
        s1, n, &dst0, &src0, &dst1, &src1);
    MOE_PROFILE_RESOURCE_BEGIN(profile);
    int32_t last_task = __moe_dyn_start_pair_2d_preloaded_xdma(
        dst1, src1);
    if (n + 1u < s1->block_count) {
        __moe_dyn_prepare_s1_xdma_address(s1, n + 1u);
    } else {
        __moe_prepare_after_s1_dma(blk, cfg, st);
    }
    __moe_dyn_wait_pair_2d_xdma(last_task);
    MOE_PROFILE_RESOURCE_END(profile);
    MOE_INDIV_PRINT(
        "[INDIV_LOAD_S1_DONE] C%u slot=%u eid=%u block=%u dma=%u "
        "bytes=%u rc=%u\r\n",
        snrt_cluster_idx(), MOE_DYN_CTRL_SLOT_ID(cfg->ctrl), cfg->expert_id,
        n, MOE_DYN_DMA_XDMA, s1->block_bytes, BINGO_RET_SUCC);
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_LOAD_GATE_UP_END);
    MOE_PROFILE_COMMIT(
        (void *)blk, cfg, profile, MOE_PROFILE_STAGE_LOAD_S1,
        MOE_PROFILE_RESOURCE_XDMA, n,
        2u * s1->block_bytes, 0u, BINGO_RET_SUCC);
}

__attribute__((always_inline)) static inline void
__moe_transfer_s1_block_both(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    const __moe_s1_dma_ctrl_t *s1,
    uint32_t n)
{
    MOE_PROFILE_BEGIN(profile);
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_LOAD_GATE_UP_START);
    uint64_t dst0 = 0u;
    uint64_t src0 = 0u;
    uint64_t dst1 = 0u;
    uint64_t src1 = 0u;
    __moe_dyn_s1_pair_addresses(
        s1, n, &dst0, &src0, &dst1, &src1);
    MOE_PROFILE_RESOURCE_BEGIN(profile);
    int32_t xdma_task = __moe_start_short_weight_pair(
        dst0, src0, dst1, src1, s1->block_bytes, n,
        cfg->ntokens <= 2u && MOE_DYN_CTRL_SHAPE_S1(cfg->ctrl) == 2u &&
        MOE_DYN_CTRL_SHAPE_S3(cfg->ctrl) == 2u &&
        MOE_DYN_VD_VALID(cfg->dma_slot_vd, MOE_DYN_DMA_SLOT_S2_PREFETCH) == 0u);
    if (n + 1u < s1->block_count) {
        __moe_dyn_prepare_s1_xdma_address(s1, n + 1u);
    } else {
        __moe_prepare_after_s1_dma(blk, cfg, st);
    }
    __moe_dyn_wait_both_2d(xdma_task);
    MOE_PROFILE_RESOURCE_END(profile);
    MOE_INDIV_PRINT(
        "[INDIV_LOAD_S1_DONE] C%u slot=%u eid=%u block=%u dma=%u "
        "bytes=%u rc=%u\r\n",
        snrt_cluster_idx(), MOE_DYN_CTRL_SLOT_ID(cfg->ctrl), cfg->expert_id,
        n, MOE_DYN_DMA_BOTH, s1->block_bytes, BINGO_RET_SUCC);
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_LOAD_GATE_UP_END);
    MOE_PROFILE_COMMIT(
        (void *)blk, cfg, profile, MOE_PROFILE_STAGE_LOAD_S1,
        MOE_PROFILE_RESOURCE_DMA_BOTH, n,
        2u * s1->block_bytes, 0u, BINGO_RET_SUCC);
}

__attribute__((always_inline)) static inline void
__moe_prepare_early_s2pf_group_xdma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __moe_s1_dma_ctrl_t *s1,
    const __moe_s2_prefetch_ctrl_t *s2,
    uint32_t group)
{
    if (__moe_dyn_binding_uses_xdma(s2->binding) == 0u) return;

    uint32_t s1_uses_xdma = __moe_dyn_binding_uses_xdma(s1->binding);
    if ((group == 0u && s1_uses_xdma == 0u) ||
        s1->block_bytes != s2->block_bytes) {
        __moe_prepare_pair_xdma_shape(
            blk, s2->binding, s2->block_bytes, MOE_XDMA_PREPARED_S2PF);
    }
    if (s2->binding == MOE_DYN_DMA_BOTH) {
        __moe_dyn_prepare_s2pf_both_xdma_address(s2, group);
    } else {
        __moe_dyn_prepare_s2pf_single_xdma_address(s2, group, 0u);
    }
}

__attribute__((always_inline)) static inline void
__moe_restore_early_s1_xdma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    const __moe_s1_dma_ctrl_t *s1,
    uint32_t next_block)
{
    if (__moe_dyn_binding_uses_xdma(s1->binding) == 0u) return;
    if (s1->block_bytes != __moe_s2_prefetch_ctrl(blk)->block_bytes) {
        __moe_prepare_s1_xdma_shape(blk, cfg, st);
    }
    __moe_dyn_prepare_s1_xdma_address(s1, next_block);
}

__attribute__((noinline)) static void
__moe_run_early_s2pf_group(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    const __moe_s1_dma_ctrl_t *s1,
    const __moe_s2_prefetch_ctrl_t *s2,
    uint32_t group,
    uint32_t next_s1_block)
{
    uint64_t dst0 = 0u;
    uint64_t src0 = 0u;
    uint64_t dst1 = 0u;
    uint64_t src1 = 0u;

    __moe_prepare_early_s2pf_group_xdma(blk, s1, s2, group);
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_PREFETCH_S2_START);
    if (s2->binding == MOE_DYN_DMA_BOTH) {
        __moe_dyn_s2pf_both_addresses(
            s2, group, &dst0, &src0, &dst1, &src1);
        int32_t xdma_task = __moe_dyn_start_both_2d_preloaded_xdma(
            dst0, src0, s2->block_bytes);
        __moe_restore_early_s1_xdma(
            blk, cfg, st, s1, next_s1_block);
        __moe_dyn_wait_both_2d(xdma_task);
    } else if (s2->binding == MOE_DYN_DMA_XDMA) {
        __moe_dyn_s2pf_single_address(
            s2, group, 1u, &dst1, &src1);
        int32_t last_task = __moe_dyn_start_pair_2d_preloaded_xdma(
            dst1, src1);
        __moe_restore_early_s1_xdma(
            blk, cfg, st, s1, next_s1_block);
        __moe_dyn_wait_pair_2d_xdma(last_task);
    } else {
        __moe_dyn_s2pf_single_address(
            s2, group, 0u, &dst0, &src0);
        __moe_dyn_s2pf_single_address(
            s2, group, 1u, &dst1, &src1);
        __moe_dyn_start_pair_2d_idma(
            dst0, src0, dst1, src1, s2->block_bytes);
        __moe_restore_early_s1_xdma(
            blk, cfg, st, s1, next_s1_block);
        __moe_dyn_wait_pair_2d_idma();
    }
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_PREFETCH_S2_END);
}

__attribute__((always_inline)) static inline void
__moe_finish_early_s2pf(__moe_s2_prefetch_ctrl_t *s2)
{
    asm volatile("fence rw, rw" ::: "memory");
    s2->valid = 0u;
    asm volatile("fence rw, rw" ::: "memory");
}

SNAX_LIB_DEFINE uint32_t __snax_bingo_kernel_moe_dyn_opt_config_s1_block0(void *arg)
{
    MOE_PROFILE_BEGIN(profile);
    BINGO_TRACE_MARKER(BINGO_TRACE_KERNEL_ARG_PARSE_START);
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk =
        (const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *)arg;
    const __snax_bingo_moe_dynamic_expert_static_args_t *st =
        (const __snax_bingo_moe_dynamic_expert_static_args_t *)(uintptr_t)
        blk->static_arg_addr;
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg =
        (__snax_bingo_kernel_moe_dynamic_expert_args_t *)(uintptr_t)
        blk->task_arg_addr;
    if (!__moe_dyn_slot_active_this_round(cfg, st) ||
        cfg->s1_call[0].valid == 0u) {
        BINGO_TRACE_MARKER(BINGO_TRACE_KERNEL_ARG_PARSE_END);
        MOE_PROFILE_COMMIT(
            arg, cfg, profile, MOE_PROFILE_STAGE_CONFIG_S1,
            MOE_PROFILE_RESOURCE_NONE, 0u, 0u,
            MOE_PROFILE_FLAG_SKIPPED | MOE_PROFILE_FLAG_CTRL_SKIP,
            BINGO_RET_SUCC);
        return BINGO_RET_SUCC;
    }
    const __snax_bingo_moe_dyn_s1_call_args_t *call = &cfg->s1_call[0];
    BINGO_TRACE_MARKER(BINGO_TRACE_KERNEL_ARG_PARSE_END);
    MOE_PROFILE_RESOURCE_BEGIN(profile);
    __moe_bank_configure_mode0(
        __moe_dyn_input_base(cfg, st),
        __moe_bank_weight_block_addr(
            st->l1_b_gate_addr, 0u, st->indiv_B_block_stride),
        __moe_bank_weight_block_addr(
            st->l1_b_up_addr, 0u, st->indiv_B_block_stride),
        __moe_bank_mode0_output_addr(
            __moe_dyn_intermediate_base(cfg, st), 0u, 0u,
            st->indiv_N_per_block,
            st->s1_block_count),
        st->indiv_K1, call->N, call->array_shape,
        st->rescale_mult, st->rescale_shift);
    MOE_PROFILE_RESOURCE_END(profile);
    MOE_PROFILE_COMMIT(
        arg, cfg, profile, MOE_PROFILE_STAGE_CONFIG_S1,
        MOE_PROFILE_RESOURCE_CONFIG, 0u, 0u, 0u, BINGO_RET_SUCC);
    return BINGO_RET_SUCC;
}

__attribute__((always_inline)) static inline void
__moe_run_s1_block(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    uint32_t n,
    uint32_t configure_block0,
    uint32_t s4_csr_layout)
{
    MOE_PROFILE_BEGIN(profile);
    const __snax_bingo_moe_dyn_s1_call_args_t *call = &cfg->s1_call[n];
    if (call->valid == 0u) {
        MOE_PROFILE_COMMIT(
            (void *)blk, cfg, profile, MOE_PROFILE_STAGE_COMPUTE_S1,
            MOE_PROFILE_RESOURCE_NONE, n, 0u,
            MOE_PROFILE_FLAG_SKIPPED | MOE_PROFILE_FLAG_CTRL_SKIP,
            BINGO_RET_SUCC);
        return;
    }

    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_COMPUTE_GATE_UP_START);
    MOE_PROFILE_RESOURCE_BEGIN(profile);
    if (n == 0u && configure_block0 != 0u) {
        __moe_bank_configure_mode0(
            __moe_dyn_input_base(cfg, st),
            __moe_bank_weight_block_addr(
                st->l1_b_gate_addr, n, st->indiv_B_block_stride),
            __moe_bank_weight_block_addr(
                st->l1_b_up_addr, n, st->indiv_B_block_stride),
            __moe_bank_mode0_output_addr(
                __moe_dyn_intermediate_base(cfg, st), 0u, n,
                st->indiv_N_per_block, st->s1_block_count),
            st->indiv_K1, call->N, call->array_shape,
            st->rescale_mult, st->rescale_shift);
    }

    BINGO_TRACE_MARKER(BINGO_TRACE_GEMM_FULL_RUN_START);
    moe_start_dual_vc_and_streamer();
    if (n + 1u < st->s1_block_count) {
        uint32_t next_block = n + 1u;
        BINGO_TRACE_MARKER(BINGO_TRACE_GEMM_FULL_CFG_START);
        csrw_ss(BASE_PTR_READER_1_LOW,
            __moe_bank_weight_block_addr(
                st->l1_b_gate_addr, next_block, st->indiv_B_block_stride));
        csrw_ss(BASE_PTR_READER_2_LOW,
            __moe_bank_weight_block_addr(
                st->l1_b_up_addr, next_block, st->indiv_B_block_stride));
        csrw_ss(BASE_PTR_WRITER_0_LOW,
            __moe_bank_mode0_output_addr(
                __moe_dyn_intermediate_base(cfg, st), 0u, next_block,
                st->indiv_N_per_block, st->s1_block_count));
        BINGO_TRACE_MARKER(BINGO_TRACE_GEMM_FULL_CFG_END);
    } else {
        __moe_prepare_after_s1(blk, cfg, st, s4_csr_layout);
    }
    moe_wait_dual_vc_and_streamer();
    MOE_PROFILE_CAPTURE_VC_COUNTER(profile);
    BINGO_TRACE_MARKER(BINGO_TRACE_GEMM_FULL_RUN_END);
    MOE_PROFILE_RESOURCE_END(profile);
    MOE_INDIV_PRINT(
        "[INDIV_S1_DONE] C%u slot=%u eid=%u block=%u shape=%u N=%u rc=%u\r\n",
        snrt_cluster_idx(), MOE_DYN_CTRL_SLOT_ID(cfg->ctrl), cfg->expert_id,
        n, call->array_shape, call->N, BINGO_RET_SUCC);
    BINGO_TRACE_MARKER(BINGO_TRACE_DEV_MOE_COMPUTE_GATE_UP_END);
    MOE_PROFILE_COMMIT(
        (void *)blk, cfg, profile, MOE_PROFILE_STAGE_COMPUTE_S1,
        MOE_PROFILE_RESOURCE_VERSACORE, n,
        MOE_PROFILE_RESOURCE_UNITS(profile), 0u, BINGO_RET_SUCC);
}

__attribute__((always_inline)) static inline void
__moe_wait_s1_load_bank(
    __moe_s1_dma_ctrl_t *s1,
    uint32_t block)
{
    if (block == 1u) {
        __moe_pipeline_wait_cookie(
            &s1->csr_prepared_reserved, MOE_PIPELINE_INIT_COOKIE, 1u);
    } else if (block >= 2u) {
        __moe_pipeline_wait(&s1->compute_done, block - 1u);
    }
}

__attribute__((always_inline)) static inline void
__moe_load_s1_idma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    __moe_s1_dma_ctrl_t *s1)
{
    for (uint32_t n = 0u; n < s1->block_count; n++) {
        __moe_wait_s1_load_bank(s1, n);
        __moe_transfer_s1_block_idma(blk, cfg, st, s1, n);
        __moe_pipeline_publish(&s1->load_done, n + 1u);
    }
}

__attribute__((always_inline)) static inline void
__moe_load_s1_xdma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    __moe_s1_dma_ctrl_t *s1)
{
    for (uint32_t n = 0u; n < s1->block_count; n++) {
        __moe_wait_s1_load_bank(s1, n);
        __moe_transfer_s1_block_xdma(blk, cfg, st, s1, n);
        __moe_pipeline_publish(&s1->load_done, n + 1u);
    }
}

__attribute__((always_inline)) static inline void
__moe_load_s1_both(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    __moe_s1_dma_ctrl_t *s1)
{
    for (uint32_t n = 0u; n < s1->block_count; n++) {
        __moe_wait_s1_load_bank(s1, n);
        __moe_transfer_s1_block_both(blk, cfg, st, s1, n);
        __moe_pipeline_publish(&s1->load_done, n + 1u);
    }
}

__attribute__((always_inline)) static inline void
__moe_load_s1_idma_with_early_s2pf(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    __moe_s1_dma_ctrl_t *s1,
    __moe_s2_prefetch_ctrl_t *s2)
{
    __moe_transfer_s1_block_idma(blk, cfg, st, s1, 0u);
    __moe_pipeline_publish(&s1->load_done, 1u);
    for (uint32_t n = 1u; n <= s2->block_count; n++) {
        __moe_wait_s1_load_bank(s1, n);
        __moe_transfer_s1_block_idma(blk, cfg, st, s1, n);
        __moe_pipeline_publish(&s1->load_done, n + 1u);
        __moe_run_early_s2pf_group(blk, cfg, st, s1, s2, n - 1u, n + 1u);
    }
    __moe_finish_early_s2pf(s2);
    for (uint32_t n = s2->block_count + 1u; n < s1->block_count; n++) {
        __moe_wait_s1_load_bank(s1, n);
        __moe_transfer_s1_block_idma(blk, cfg, st, s1, n);
        __moe_pipeline_publish(&s1->load_done, n + 1u);
    }
}

__attribute__((always_inline)) static inline void
__moe_load_s1_xdma_with_early_s2pf(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    __moe_s1_dma_ctrl_t *s1,
    __moe_s2_prefetch_ctrl_t *s2)
{
    __moe_transfer_s1_block_xdma(blk, cfg, st, s1, 0u);
    __moe_pipeline_publish(&s1->load_done, 1u);
    for (uint32_t n = 1u; n <= s2->block_count; n++) {
        __moe_wait_s1_load_bank(s1, n);
        __moe_transfer_s1_block_xdma(blk, cfg, st, s1, n);
        __moe_pipeline_publish(&s1->load_done, n + 1u);
        __moe_run_early_s2pf_group(blk, cfg, st, s1, s2, n - 1u, n + 1u);
    }
    __moe_finish_early_s2pf(s2);
    for (uint32_t n = s2->block_count + 1u; n < s1->block_count; n++) {
        __moe_wait_s1_load_bank(s1, n);
        __moe_transfer_s1_block_xdma(blk, cfg, st, s1, n);
        __moe_pipeline_publish(&s1->load_done, n + 1u);
    }
}

__attribute__((always_inline)) static inline void
__moe_load_s1_both_with_early_s2pf(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    __moe_s1_dma_ctrl_t *s1,
    __moe_s2_prefetch_ctrl_t *s2)
{
    __moe_transfer_s1_block_both(blk, cfg, st, s1, 0u);
    __moe_pipeline_publish(&s1->load_done, 1u);
    for (uint32_t n = 1u; n <= s2->block_count; n++) {
        __moe_wait_s1_load_bank(s1, n);
        __moe_transfer_s1_block_both(blk, cfg, st, s1, n);
        __moe_pipeline_publish(&s1->load_done, n + 1u);
        __moe_run_early_s2pf_group(blk, cfg, st, s1, s2, n - 1u, n + 1u);
    }
    __moe_finish_early_s2pf(s2);
    for (uint32_t n = s2->block_count + 1u; n < s1->block_count; n++) {
        __moe_wait_s1_load_bank(s1, n);
        __moe_transfer_s1_block_both(blk, cfg, st, s1, n);
        __moe_pipeline_publish(&s1->load_done, n + 1u);
    }
}

SNAX_LIB_DEFINE uint32_t __snax_bingo_kernel_moe_dyn_opt_load_s1_stage(void *arg)
{
    MOE_PROFILE_BEGIN(stage_profile);
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk =
        (const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *)arg;
    const __snax_bingo_moe_dynamic_expert_static_args_t *st =
        (const __snax_bingo_moe_dynamic_expert_static_args_t *)(uintptr_t)
        blk->static_arg_addr;
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg =
        (__snax_bingo_kernel_moe_dynamic_expert_args_t *)(uintptr_t)
        blk->task_arg_addr;
    __moe_s1_dma_ctrl_t *s1 = __moe_s1_dma_ctrl(blk);
    __moe_s2_prefetch_ctrl_t *s2 = __moe_s2_prefetch_ctrl(blk);
    if (!__moe_dyn_slot_active_this_round(cfg, st) || s1->valid == 0u) {
        MOE_PROFILE_COMMIT(
            arg, cfg, stage_profile, MOE_PROFILE_STAGE_LOAD_S1,
            MOE_PROFILE_RESOURCE_NONE, 0u, 0u,
            MOE_PROFILE_FLAG_SKIPPED | MOE_PROFILE_FLAG_CTRL_SKIP,
            BINGO_RET_SUCC);
        return BINGO_RET_SUCC;
    }
    uint32_t block_count = s1->block_count;
    uint32_t early_s2pf = s2->valid != 0u &&
        MOE_DYN_CTRL_S2PF_EARLY(cfg->ctrl) != 0u;
    uint32_t transfer_bytes = 2u * block_count * s1->block_bytes;
    uint32_t profile_binding = s1->binding;
    if (early_s2pf != 0u) {
        transfer_bytes += 2u * s2->half_bytes;
        if (profile_binding != s2->binding) {
            profile_binding = MOE_DYN_DMA_BOTH;
        }
    }
    MOE_PROFILE_RESOURCE_BEGIN(stage_profile);
    if (early_s2pf != 0u) {
        if (s1->binding == MOE_DYN_DMA_BOTH) {
            __moe_load_s1_both_with_early_s2pf(blk, cfg, st, s1, s2);
        } else if (s1->binding == MOE_DYN_DMA_XDMA) {
            __moe_load_s1_xdma_with_early_s2pf(blk, cfg, st, s1, s2);
        } else {
            __moe_load_s1_idma_with_early_s2pf(blk, cfg, st, s1, s2);
        }
    } else {
        if (s1->binding == MOE_DYN_DMA_BOTH) {
            __moe_load_s1_both(blk, cfg, st, s1);
        } else if (s1->binding == MOE_DYN_DMA_XDMA) {
            __moe_load_s1_xdma(blk, cfg, st, s1);
        } else {
            __moe_load_s1_idma(blk, cfg, st, s1);
        }
    }
    MOE_PROFILE_RESOURCE_END(stage_profile);
    MOE_PROFILE_COMMIT(
        arg, cfg, stage_profile, MOE_PROFILE_STAGE_LOAD_S1,
        __moe_profile_dma_resource(profile_binding), 0u,
        transfer_bytes, 0u, BINGO_RET_SUCC);
    return BINGO_RET_SUCC;
}

SNAX_LIB_DEFINE uint32_t __snax_bingo_kernel_moe_dyn_opt_compute_s1_stage(void *arg)
{
    MOE_PROFILE_BEGIN(stage_profile);
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk =
        (const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *)arg;
    const __snax_bingo_moe_dynamic_expert_static_args_t *st =
        (const __snax_bingo_moe_dynamic_expert_static_args_t *)(uintptr_t)
        blk->static_arg_addr;
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg =
        (__snax_bingo_kernel_moe_dynamic_expert_args_t *)(uintptr_t)
        blk->task_arg_addr;
    __moe_s1_dma_ctrl_t *s1 = __moe_s1_dma_ctrl(blk);
    __moe_s2_prefetch_ctrl_t *s2 = __moe_s2_prefetch_ctrl(blk);
    if (!__moe_dyn_slot_active_this_round(cfg, st) || s1->valid == 0u) {
        MOE_PROFILE_COMMIT(
            arg, cfg, stage_profile, MOE_PROFILE_STAGE_COMPUTE_S1,
            MOE_PROFILE_RESOURCE_NONE, 0u, 0u,
            MOE_PROFILE_FLAG_SKIPPED | MOE_PROFILE_FLAG_CTRL_SKIP,
            BINGO_RET_SUCC);
        return BINGO_RET_SUCC;
    }
    MOE_PROFILE_RESOURCE_BEGIN(stage_profile);
    /* Read every dynamic call record before allowing load1 to enter the B-bank
     * path. This preserves the guarded handoff that avoided the earlier
     * task-argument/TCDM conflict while keeping load1 overlapped with compute0. */
    uint32_t call_checksum = 0u;
    for (uint32_t n = 0u; n < s1->block_count; n++) {
        call_checksum ^= cfg->s1_call[n].valid;
        call_checksum ^= cfg->s1_call[n].N;
        call_checksum ^= cfg->s1_call[n].array_shape;
    }
    asm volatile("" : : "r"(call_checksum) : "memory");
    __moe_pipeline_publish(
        &s1->csr_prepared_reserved,
        MOE_PIPELINE_INIT_COOKIE | MOE_PIPELINE_COMPUTE_READY_BIT);

    uint32_t pipelined_blocks = s1->block_count - 2u;
    for (uint32_t n = 0u; n < pipelined_blocks; n++) {
        __moe_pipeline_wait(&s1->load_done, n + 1u);
        __moe_run_s1_block(
            blk, cfg, st, n, 0u, MOE_S4_CSR_LAYOUT_PHASE_BATCHED);
        __moe_pipeline_publish(&s1->compute_done, n + 1u);
    }

    uint32_t penultimate = pipelined_blocks;
    __moe_pipeline_wait(&s1->load_done, penultimate + 1u);
    __moe_run_s1_block(
        blk, cfg, st, penultimate, 0u, MOE_S4_CSR_LAYOUT_PHASE_BATCHED);
    uint32_t final = penultimate + 1u;
    __moe_pipeline_wait(&s1->load_done, final + 1u);
    __moe_run_s1_block(
        blk, cfg, st, final, 0u, MOE_S4_CSR_LAYOUT_PHASE_BATCHED);
    if (s2->valid != 0u &&
        MOE_DYN_CTRL_S2PF_EARLY(cfg->ctrl) == 0u &&
        MOE_DYN_CTRL_S2PF_RUNTIME_RELEASE(cfg->ctrl) != 0u) {
        __moe_pipeline_publish(&s1->compute_done, final + 1u);
    }
    MOE_PROFILE_RESOURCE_END(stage_profile);
    MOE_PROFILE_COMMIT(
        arg, cfg, stage_profile, MOE_PROFILE_STAGE_COMPUTE_S1,
        MOE_PROFILE_RESOURCE_VERSACORE, 0u, 0u, 0u, BINGO_RET_SUCC);
    return BINGO_RET_SUCC;
}
