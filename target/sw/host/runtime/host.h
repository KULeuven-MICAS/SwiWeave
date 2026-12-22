// Copyright 2022 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "sys_dma.h"
#include "uart.h"

// Startup hooks called from start.S before the MoE example.
void initialize_bss(void) {
    extern volatile uint64_t __bss_start, __bss_end;
    size_t bss_size = (size_t)(&__bss_end) - (size_t)(&__bss_start);
    if (bss_size) {
        sys_dma_blk_memcpy(get_current_chip_id(),
                           chiplet_addr_transform((uint64_t)&__bss_start),
                           chiplet_addr_transform(WIDE_ZERO_MEM_BASE_ADDR),
                           bss_size);
    }
}

void enable_fpu(void) {
    const uint64_t fs_initial = 1ULL << 13;
    asm volatile("csrs mstatus, %0" : : "r"(fs_initial));
}
