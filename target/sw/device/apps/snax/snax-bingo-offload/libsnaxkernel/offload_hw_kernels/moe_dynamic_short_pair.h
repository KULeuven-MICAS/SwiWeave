// Weight-row assignment for the 16-bank L3 in the single-chip backend.
#pragma once

static inline int32_t __moe_start_short_weight_pair(
    uint64_t dst0, uint64_t src0, uint64_t dst1, uint64_t src1,
    uint32_t block_bytes, uint32_t block, uint32_t short_cc)
{
#ifdef BINGO_MOE_SPLIT_L3_BANKS
    const uint32_t row = MOE_BANK_WEIGHT_ROW_BYTES;
    const uint32_t pitch = MOE_BANK_TCDM_ROW_BYTES;
    if (short_cc && ((src0 | src1) % row) == 0u &&
        block_bytes >= 2u * row && block_bytes % (2u * row) == 0u) {
        uint32_t rows_per_lane = block_bytes / (2u * row);
        // Bit 6 chooses the L3 superbank. Keep iDMA on 0 and xDMA on 1
        // across both operands, including when their base phases differ.
        uint32_t even0 = (uint32_t)(src0 / row) & 1u;
        uint32_t even1 = (uint32_t)(src1 / row) & 1u;
        if (block == 0u) {
            xdma_memcpy_2d_fast_configure(row, 2u * row, 2u * pitch, rows_per_lane);
        }
        xdma_memcpy_fast_set_addresses(src1 + (1u - even1) * row,
                                       dst1 + (1u - even1) * pitch);
        (void)xdma_start_remote();
        snrt_dma_start_2d_wideptr(dst0 + even0 * pitch, src0 + even0 * row,
                                 row, 2u * pitch, 2u * row, rows_per_lane);
        xdma_memcpy_fast_set_addresses(src0 + (1u - even0) * row,
                                       dst0 + (1u - even0) * pitch);
        int32_t last = (int32_t)xdma_start_remote();
        snrt_dma_start_2d_wideptr(dst1 + even1 * pitch, src1 + even1 * row,
                                 row, 2u * pitch, 2u * row, rows_per_lane);
        return last;
    }
#endif
    return __moe_dyn_start_both_2d_preloaded_xdma(dst0, src0, block_bytes);
}
