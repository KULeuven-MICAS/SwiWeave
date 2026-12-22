// Internal dynamic-MoE module; include through moe_dynamic.h.
#pragma once

SNAX_LIB_DEFINE uint32_t __snax_bingo_kernel_moe_stage_weight_pair_2d(void *arg)
{
    const __snax_bingo_kernel_moe_stage_weight_pair_2d_args_t *cfg =
        (const __snax_bingo_kernel_moe_stage_weight_pair_2d_args_t *)arg;

    /* Bingo task arguments live in TCDM. Parse them before any concurrent VC
     * run can monopolize the A banks; the transfer loop must not reread cfg. */
    const uint64_t src0_base = cfg->src0_addr;
    const uint64_t src1_base = cfg->src1_addr;
    const uint32_t dst0_base = cfg->dst0_addr;
    const uint32_t dst1_base = cfg->dst1_addr;
    const uint32_t bytes_per_block = cfg->bytes_per_block;
    const uint32_t block_count = cfg->block_count;
    const uint32_t binding = cfg->binding;
    const uint32_t phase_xor = cfg->phase_xor;

    uint32_t repeats = bytes_per_block / MOE_BANK_WEIGHT_ROW_BYTES;
    if (binding == MOE_DYN_DMA_IDMA) {
        /* Submit the complete resident tensor before the single wait. With the
         * workload ABI this is at most 2*BINGO_MOE_MAX_BLOCKS descriptors. */
        for (uint32_t block = 0u; block < block_count; block++) {
            uint32_t src_offset = block * bytes_per_block;
            uint32_t dst0 = __moe_bank_weight_block_addr_phase(
                dst0_base, block, bytes_per_block, phase_xor);
            uint32_t dst1 = __moe_bank_weight_block_addr_phase(
                dst1_base, block, bytes_per_block, phase_xor);
            snrt_dma_start_2d_wideptr(
                __moe_dyn_l1_wide(dst0), src0_base + src_offset,
                MOE_BANK_WEIGHT_ROW_BYTES, MOE_BANK_TCDM_ROW_BYTES,
                MOE_BANK_WEIGHT_ROW_BYTES, repeats);
            snrt_dma_start_2d_wideptr(
                __moe_dyn_l1_wide(dst1), src1_base + src_offset,
                MOE_BANK_WEIGHT_ROW_BYTES, MOE_BANK_TCDM_ROW_BYTES,
                MOE_BANK_WEIGHT_ROW_BYTES, repeats);
        }
        snrt_dma_wait_all();
        return BINGO_RET_SUCC;
    }

    /* Shape is invariant across blocks. Configure xDMA once and only commit
     * new source/destination addresses for each following descriptor. */
    xdma_memcpy_2d_fast_configure(
        MOE_BANK_WEIGHT_ROW_BYTES, MOE_BANK_WEIGHT_ROW_BYTES,
        MOE_BANK_TCDM_ROW_BYTES, repeats);
    int32_t last_xdma_task = -1;
    uint64_t last_xdma_src = 0u;
    uint64_t last_xdma_dst = 0u;
    for (uint32_t block = 0u; block < block_count; block++) {
        uint32_t src_offset = block * bytes_per_block;
        uint64_t dst0 = __moe_dyn_l1_wide(__moe_bank_weight_block_addr_phase(
            dst0_base, block, bytes_per_block, phase_xor));
        uint64_t dst1 = __moe_dyn_l1_wide(__moe_bank_weight_block_addr_phase(
            dst1_base, block, bytes_per_block, phase_xor));
        uint64_t src0 = src0_base + src_offset;
        uint64_t src1 = src1_base + src_offset;

        if (binding == MOE_DYN_DMA_XDMA) {
            xdma_memcpy_fast_set_addresses(src0, dst0);
            last_xdma_task = (int32_t)xdma_start_remote();
            xdma_memcpy_fast_set_addresses(src1, dst1);
            last_xdma_task = (int32_t)xdma_start_remote();
        } else {
            xdma_memcpy_fast_set_addresses(src1, dst1);
            last_xdma_task = (int32_t)xdma_start_remote();
            snrt_dma_start_2d_wideptr(
                dst0, src0, MOE_BANK_WEIGHT_ROW_BYTES,
                MOE_BANK_TCDM_ROW_BYTES, MOE_BANK_WEIGHT_ROW_BYTES, repeats);
        }
        last_xdma_src = src1;
        last_xdma_dst = dst1;
    }
    if (binding == MOE_DYN_DMA_BOTH) snrt_dma_wait_all();
    __moe_dyn_wait_xdma(last_xdma_dst, last_xdma_src, last_xdma_task);
    return BINGO_RET_SUCC;
}
