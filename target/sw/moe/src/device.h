// Copyright 2026 KU Leuven.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "occamy_memory_map.h"
#include "../device/mailbox.h"

extern const uint8_t snitch_image[];

// Use physical cluster indices 0..3. The single-chip SoC has chip ID 0.
static inline uintptr_t device_l1(unsigned cluster) {
    return cluster_tcdm_start_addr(cluster);
}

static inline tile_mailbox_t *device_mailbox(unsigned cluster) {
    return (tile_mailbox_t *)device_l1(cluster);
}

static inline void device_boot(void) {
    // The RV32 boot ROM reads this 32-bit entry point after its WFI.
    *(volatile uint32_t *)soc_ctrl_scratch_addr(0) = (uint32_t)(uintptr_t)snitch_image;
    for (unsigned c = 0; c < N_CLUSTERS_PER_CHIPLET; ++c) {
        tile_mailbox_t *box = device_mailbox(c);
        box->request = BOOT_SEQUENCE;
        box->done = 0;
    }
    tile_fence();
    for (unsigned c = 0; c < N_CLUSTERS_PER_CHIPLET; ++c) {
        // Bit 0 wakes the hart attached to VersaCore. The xDMA hart stays parked.
        *(volatile uint32_t *)cluster_clint_set_addr(c) = 1;
    }
    tile_fence();
}

// The caller must wait for boot or the previous tile before reusing a cluster.
static inline void device_start(unsigned cluster) {
    tile_mailbox_t *box = device_mailbox(cluster);
    tile_fence();
    box->request++;
    tile_fence();
}

static inline int device_wait(unsigned cluster) {
    tile_mailbox_t *box = device_mailbox(cluster);
    uint32_t expected = box->request;
    for (unsigned poll = 0; poll < 8192; ++poll) {
        if (box->done == expected) {
            tile_fence();
            return 0;
        }
    }
    return -1;
}
