// Optimized S3 down-projection pipeline and shared block primitives.
#pragma once


__attribute__((always_inline)) static inline void
__moe_prepare_after_s3_dma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    const __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st)
{
    __moe_dyn_prepare_s4pf_xdma(blk, cfg, st);
    __moe_initialize_next_slot(blk, cfg, st);
}

__attribute__((always_inline)) static inline void
__moe_transfer_s3_block_idma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    uint32_t n,
    uint64_t down_src)
{
    uint64_t dst0 = 0u;
    uint64_t src0 = 0u;
    uint64_t dst1 = 0u;
    uint64_t src1 = 0u;
    __moe_dyn_s3_pair_addresses(
        st, down_src, n, &dst0, &src0, &dst1, &src1);
    __moe_dyn_start_pair_2d_idma(
        dst0, src0, dst1, src1, st->indiv_down_B_block_stride);
    if (n + 1u == st->s3_block_count) {
        __moe_prepare_after_s3_dma(blk, cfg, st);
    }
    __moe_dyn_wait_pair_2d_idma();
}

__attribute__((always_inline)) static inline void
__moe_transfer_s3_block_xdma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    uint32_t n,
    uint64_t down_src)
{
    uint64_t dst0 = 0u;
    uint64_t src0 = 0u;
    uint64_t dst1 = 0u;
    uint64_t src1 = 0u;
    __moe_dyn_s3_pair_addresses(
        st, down_src, n, &dst0, &src0, &dst1, &src1);
    int32_t last_task = __moe_dyn_start_pair_2d_preloaded_xdma(
        dst1, src1);
    if (n + 1u < st->s3_block_count) {
        __moe_dyn_prepare_s3_xdma_address(
            st, down_src, MOE_DYN_DMA_XDMA, n + 1u);
    } else {
        __moe_prepare_after_s3_dma(blk, cfg, st);
    }
    __moe_dyn_wait_pair_2d_xdma(last_task);
}

__attribute__((always_inline)) static inline void
__moe_transfer_s3_block_both(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    uint32_t n,
    uint64_t down_src)
{
    uint64_t dst0 = 0u;
    uint64_t src0 = 0u;
    uint64_t dst1 = 0u;
    uint64_t src1 = 0u;
    __moe_dyn_s3_pair_addresses(
        st, down_src, n, &dst0, &src0, &dst1, &src1);
    int32_t xdma_task = __moe_dyn_start_both_2d_preloaded_xdma(dst0, src0, st->indiv_down_B_block_stride);
    if (n + 1u < st->s3_block_count) {
        __moe_dyn_prepare_s3_xdma_address(
            st, down_src, MOE_DYN_DMA_BOTH, n + 1u);
    } else {
        __moe_prepare_after_s3_dma(blk, cfg, st);
    }
    __moe_dyn_wait_both_2d(xdma_task);
}

__attribute__((always_inline)) static inline void
__moe_initialize_s3_pipeline(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    uint32_t s4_csr_layout)
{
    __moe_s2_prefetch_ctrl_t *sync = __moe_s2_prefetch_ctrl(blk);
    if (s4_csr_layout != MOE_S4_CSR_LAYOUT_SEQUENTIAL) {
        sync->sync_enabled = 0u;
        sync->reserved = 0u;
        asm volatile("fence rw, rw" ::: "memory");
    }
    sync->compute_done = 0u;
    sync->prefetch_done = 0u;
    __moe_pipeline_publish(
        &__moe_s1_dma_ctrl(blk)->csr_prepared_reserved,
        MOE_PIPELINE_S3_SYNC_COOKIE);
}

__attribute__((always_inline)) static inline void
__moe_configure_s3_block0(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    uint32_t s4_csr_layout)
{
    __moe_initialize_s3_pipeline(blk, s4_csr_layout);

    if (__moe_csr_stage_is_prepared(blk, MOE_CSR_PREPARED_S3)) return;

    const __snax_bingo_moe_dyn_s3_call_args_t *call = &cfg->s3_call[0];
    __moe_bank_configure_mode1(
        __moe_dyn_intermediate_base(cfg, st),
        __moe_bank_down_weight_block_addr(
            st->l1_b_down_addr, 0u, st->indiv_down_B_block_stride),
        __moe_bank_down_weight_block_addr(
            st->l1_b_down_addr + 64u, 0u, st->indiv_down_B_block_stride),
        __moe_bank_mode1_output_addr(
            __moe_dyn_output_base(cfg, st), 0u, 0u,
            st->indiv_down_N_per_block, st->s3_block_count),
        __moe_bank_mode1_output_addr(
            __moe_dyn_output_base(cfg, st) + 64u, 0u, 0u,
            st->indiv_down_N_per_block, st->s3_block_count),
        st->indiv_down_K1, call->N, call->array_shape,
        st->rescale_mult, st->rescale_shift);
    __moe_csr_publish_prepared(blk, MOE_CSR_PREPARED_S3);
}

__attribute__((always_inline)) static inline void
__moe_run_s3_block(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    uint32_t n,
    uint32_t configure_block0,
    uint32_t s4_csr_layout)
{
    const __snax_bingo_moe_dyn_s3_call_args_t *call = &cfg->s3_call[n];
    if (call->valid == 0u) {
        return;
    }

    if (n == 0u && configure_block0 != 0u &&
        !__moe_csr_stage_is_prepared(blk, MOE_CSR_PREPARED_S3)) {
        __moe_configure_s3_block0(blk, cfg, st, s4_csr_layout);
    }

    moe_start_dual_vc_and_streamer();

    if (n + 1u < st->s3_block_count) {
        uint32_t next_block = n + 1u;
        csrw_ss(BASE_PTR_READER_1_LOW,
            __moe_bank_down_weight_block_addr(
                st->l1_b_down_addr, next_block,
                st->indiv_down_B_block_stride));
        csrw_ss(BASE_PTR_READER_2_LOW,
            __moe_bank_down_weight_block_addr(
                st->l1_b_down_addr + 64u, next_block,
                st->indiv_down_B_block_stride));
        csrw_ss(BASE_PTR_WRITER_0_LOW,
            __moe_bank_mode1_output_addr(
                __moe_dyn_output_base(cfg, st), 0u, next_block,
                st->indiv_down_N_per_block, st->s3_block_count));
        csrw_ss(BASE_PTR_WRITER_1_LOW,
            __moe_bank_mode1_output_addr(
                __moe_dyn_output_base(cfg, st) + 64u, 0u, next_block,
                st->indiv_down_N_per_block, st->s3_block_count));
    } else {
        (void)__moe_prepare_s4_csr(blk, cfg, st, s4_csr_layout);
    }

    moe_wait_dual_vc_and_streamer();
}

__attribute__((always_inline)) static inline void
__moe_wait_s3_load_bank(
    __moe_s1_dma_ctrl_t *s1,
    __moe_s2_prefetch_ctrl_t *sync,
    uint32_t block)
{
    if (block == 1u) {
        __moe_pipeline_wait_cookie(
            &s1->csr_prepared_reserved,
            MOE_PIPELINE_S3_SYNC_COOKIE, 1u);
    } else if (block >= 2u) {
        __moe_pipeline_wait(&sync->compute_done, block - 1u);
    }
}

__attribute__((always_inline)) static inline void
__moe_load_s3_idma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    uint64_t down_src,
    __moe_s1_dma_ctrl_t *s1,
    __moe_s2_prefetch_ctrl_t *sync)
{
    for (uint32_t n = 0u; n < st->s3_block_count; n++) {
        __moe_wait_s3_load_bank(s1, sync, n);
        __moe_transfer_s3_block_idma(blk, cfg, st, n, down_src);
        __moe_pipeline_publish(&sync->prefetch_done, n + 1u);
    }
}

__attribute__((always_inline)) static inline void
__moe_load_s3_xdma(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    uint64_t down_src,
    __moe_s1_dma_ctrl_t *s1,
    __moe_s2_prefetch_ctrl_t *sync)
{
    for (uint32_t n = 0u; n < st->s3_block_count; n++) {
        __moe_wait_s3_load_bank(s1, sync, n);
        __moe_transfer_s3_block_xdma(blk, cfg, st, n, down_src);
        __moe_pipeline_publish(&sync->prefetch_done, n + 1u);
    }
}

__attribute__((always_inline)) static inline void
__moe_load_s3_both(
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk,
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg,
    const __snax_bingo_moe_dynamic_expert_static_args_t *st,
    uint64_t down_src,
    __moe_s1_dma_ctrl_t *s1,
    __moe_s2_prefetch_ctrl_t *sync)
{
    for (uint32_t n = 0u; n < st->s3_block_count; n++) {
        __moe_wait_s3_load_bank(s1, sync, n);
        __moe_transfer_s3_block_both(blk, cfg, st, n, down_src);
        __moe_pipeline_publish(&sync->prefetch_done, n + 1u);
    }
}

SNAX_LIB_DEFINE uint32_t __snax_bingo_kernel_moe_dyn_opt_load_s3_stage(void *arg)
{
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk =
        (const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *)arg;
    const __snax_bingo_moe_dynamic_expert_static_args_t *st =
        (const __snax_bingo_moe_dynamic_expert_static_args_t *)(uintptr_t)
        blk->static_arg_addr;
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg =
        (__snax_bingo_kernel_moe_dynamic_expert_args_t *)(uintptr_t)
        blk->task_arg_addr;
    uint32_t ctrl = cfg->ctrl;
    if (!__moe_dyn_slot_active_this_round(cfg, st) ||
        MOE_DYN_CTRL_SKIP_S3(ctrl) != 0u ||
        cfg->s3_call[0].valid == 0u) {
        return BINGO_RET_SUCC;
    }

    __moe_s1_dma_ctrl_t *s1 = __moe_s1_dma_ctrl(blk);
    __moe_s2_prefetch_ctrl_t *sync = __moe_s2_prefetch_ctrl(blk);
    __moe_pipeline_wait_cookie(
        &s1->csr_prepared_reserved, MOE_PIPELINE_S3_SYNC_COOKIE, 0u);

    uint32_t block_count = st->s3_block_count;
    uint32_t block_bytes = st->indiv_down_B_block_stride;
    uint32_t dma_binding = MOE_DYN_CTRL_DMA_S3(ctrl);
    uint32_t weight_eid = MOE_DYN_DMA_EID(
        cfg->dma_slot_eids, MOE_DYN_DMA_SLOT_S3);
    uint64_t down_src = st->indiv_down_B_l3 +
        (uint64_t)weight_eid * st->indiv_down_B_expert_stride;
    if (dma_binding == MOE_DYN_DMA_BOTH) {
        __moe_load_s3_both(blk, cfg, st, down_src, s1, sync);
    } else if (dma_binding == MOE_DYN_DMA_XDMA) {
        __moe_load_s3_xdma(blk, cfg, st, down_src, s1, sync);
    } else {
        __moe_load_s3_idma(blk, cfg, st, down_src, s1, sync);
    }
    return BINGO_RET_SUCC;
}

SNAX_LIB_DEFINE uint32_t __snax_bingo_kernel_moe_dyn_opt_config_s3_block0(void *arg)
{
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk =
        (const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *)arg;
    const __snax_bingo_moe_dynamic_expert_static_args_t *st =
        (const __snax_bingo_moe_dynamic_expert_static_args_t *)(uintptr_t)
        blk->static_arg_addr;
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg =
        (__snax_bingo_kernel_moe_dynamic_expert_args_t *)(uintptr_t)
        blk->task_arg_addr;
    if (!__moe_dyn_slot_active_this_round(cfg, st) ||
        MOE_DYN_CTRL_SKIP_S3(cfg->ctrl) != 0u ||
        cfg->s3_call[0].valid == 0u) {
        return BINGO_RET_SUCC;
    }
    __moe_initialize_s3_pipeline(
        blk, MOE_S4_CSR_LAYOUT_PHASE_BATCHED);
    return BINGO_RET_SUCC;
}

SNAX_LIB_DEFINE uint32_t __snax_bingo_kernel_moe_dyn_opt_compute_s3_stage(void *arg)
{
    const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *blk =
        (const __snax_bingo_kernel_moe_dynamic_expert_block_args_t *)arg;
    const __snax_bingo_moe_dynamic_expert_static_args_t *st =
        (const __snax_bingo_moe_dynamic_expert_static_args_t *)(uintptr_t)
        blk->static_arg_addr;
    __snax_bingo_kernel_moe_dynamic_expert_args_t *cfg =
        (__snax_bingo_kernel_moe_dynamic_expert_args_t *)(uintptr_t)
        blk->task_arg_addr;
    uint32_t ctrl = cfg->ctrl;
    if (!__moe_dyn_slot_active_this_round(cfg, st) ||
        MOE_DYN_CTRL_SKIP_S3(ctrl) != 0u ||
        cfg->s3_call[0].valid == 0u) {
        return BINGO_RET_SUCC;
    }

    uint32_t call_checksum = 0u;
    for (uint32_t n = 0u; n < st->s3_block_count; n++) {
        call_checksum ^= cfg->s3_call[n].valid;
        call_checksum ^= cfg->s3_call[n].N;
        call_checksum ^= cfg->s3_call[n].array_shape;
    }
    asm volatile("" : : "r"(call_checksum) : "memory");

    __moe_s1_dma_ctrl_t *s1 = __moe_s1_dma_ctrl(blk);
    __moe_s2_prefetch_ctrl_t *sync = __moe_s2_prefetch_ctrl(blk);
    __moe_pipeline_publish(
        &s1->csr_prepared_reserved,
        MOE_PIPELINE_S3_SYNC_COOKIE | MOE_PIPELINE_COMPUTE_READY_BIT);

    for (uint32_t n = 0u; n < st->s3_block_count; n++) {
        __moe_pipeline_wait(&sync->prefetch_done, n + 1u);
        __moe_run_s3_block(
            blk, cfg, st, n, 0u, MOE_S4_CSR_LAYOUT_PHASE_BATCHED);
        __moe_pipeline_publish(&sync->compute_done, n + 1u);
    }
    return BINGO_RET_SUCC;
}
