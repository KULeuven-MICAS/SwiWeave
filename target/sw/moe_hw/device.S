// Copyright 2022 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include "start.S"

.section .text
.globl host_abort
host_abort:
    slli        a0, a0, 1
    ori         a0, a0, 1   # (exit code << 1) | 1

    # Return exit code to host to terminate fesvr simulation
    la          t0, tohost
    sw          a0, 0(t0)

    # Return exit code to host to terminate hemaia simulation
    csrr        t0, 0xf16
    slli        t0, t0, 40
    la          t1, __return_pointer$
    or          t0, t1, t0
    sw          a0, 0(t0)
    fence.i

1:  wfi
    j           1b

.section .devicebin,"a",@progbits
.globl snitch_main
.align 4
snitch_main:
#ifdef DEVICEBIN
    .incbin DEVICEBIN
#endif
