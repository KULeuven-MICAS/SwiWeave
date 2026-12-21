// Copyright 2026 KU Leuven.
// SPDX-License-Identifier: Apache-2.0
#include "occamy_memory_map.h"
#include "mailbox.h"
#include "swiglu.h"

void worker(uintptr_t l1_base) {
    tile_mailbox_t *box = (tile_mailbox_t *)l1_base;
    const uintptr_t clear = l1_base + (cluster_clint_clr_base -
                                       QUAD_WIDE_CLUSTER_0_TCDM_BASE_ADDR);
    *(volatile uint32_t *)clear = 1;
    tile_fence();
    uint32_t previous = BOOT_SEQUENCE;
    box->done = previous;
    for (;;) {
        uint32_t request;
        do {
            request = box->request;
        } while (request == previous);
        tile_fence();
        swiglu_tile(l1_base);
        tile_fence();
        box->done = previous = request;
    }
}
