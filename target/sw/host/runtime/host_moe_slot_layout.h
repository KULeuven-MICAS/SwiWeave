#pragma once

#include <stdint.h>

// Publish the chosen layout via the existing block-zero output address.
// Shape A is encoded as zero. Even slots always use the original base.
static inline uint32_t __host_moe_slot_d_base(
    uint32_t a, uint32_t d, uint32_t slot, uint32_t shape_s1, uint32_t shape_s3)
{
    if (!(slot & 1u)) return d;
#if defined(MOE_SLOT_ROW_STRIDE) && MOE_SLOT_ROW_STRIDE > 0
    if (shape_s1 == 0u || shape_s3 == 0u) return d + MOE_SLOT_ROW_STRIDE;
#else
    (void)shape_s1;
    (void)shape_s3;
#endif
    return a;
}
