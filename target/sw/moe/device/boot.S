// Copyright 2026 KU Leuven.
// SPDX-License-Identifier: Apache-2.0

#include "occamy_base_addr.h"

.section .text.boot,"ax",@progbits
.globl _start
_start:
    // The ROM enters on a cluster interrupt. Only the compute hart is awake.
    csrw mie, zero
    csrr a0, 0xbc1  // CsrBaseAddrL, the local TCDM base
    // The peripheral window starts immediately above TCDM. Grow the stack
    // down from this boundary, away from the mailbox and tile buffers.
    li sp, (QUAD_NARROW_CLUSTER_0_PERIPH_BASE_ADDR - QUAD_WIDE_CLUSTER_0_TCDM_BASE_ADDR)
    add sp, sp, a0
    tail worker
