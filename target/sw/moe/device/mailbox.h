// Copyright 2026 KU Leuven.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

// Each cluster owns one mailbox at the beginning of its uncached TCDM.
// Place the two writers on separate 64-bit words. At most one tile can be
// outstanding per cluster. Sequence 1 acknowledges boot, then one per tile.
typedef struct {
    volatile uint32_t request;  // Written by CVA6.
    uint32_t reserved;
    volatile uint32_t done;     // Written by the local compute hart after boot.
} tile_mailbox_t;

enum { BOOT_SEQUENCE = 1 };

static inline void tile_fence(void) {
    asm volatile("fence iorw, iorw" ::: "memory");
}
