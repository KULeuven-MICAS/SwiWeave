// Copyright 2022 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

.section .text.startup

.globl _start
_start:
    # The boot ROM enters with a valid stack.
    addi        sp, sp, -16
    sd          ra, 8(sp)
    sd          s0, 0(sp)
    call        initialize_bss
    call        enable_fpu
    call        enable_vec
    call        main

_exit:
    # Process return value
    slli        a0, a0, 1
    ori         a0, a0, 1   # (exit code << 1) | 1

    # Return exit code to host to terminate fesvr simulation
    la          t0, tohost
    sw          a0, 0(t0)

    # The simulation boot ROM and chip_id.h use the chip ID CSR at 0xf16.
    # Load the chip prefix and form the address of the status word.
    csrr        t0, 0xf16
    slli        t0, t0, 40
    la          t1, __return_pointer$
    or          t0, t1, t0
    sw          a0, 0(t0)
    fence.i

    # Resume the data from the stack
    ld          ra, 8(sp)
    ld          s0, 0(sp)
    addi        sp, sp, 16
    ret

# Enable the vector unit and initialize every architectural vector register.
# Using LMUL=8 lets four writes cover v0-v31 without depending on VLEN.
.globl enable_vec
.type enable_vec, @function
enable_vec:
    li          t0, 0x200
    csrs        mstatus, t0
    vsetvli     t0, zero, e8, m8, ta, ma
    vmv.v.i     v0, 0
    vmv.v.i     v8, 0
    vmv.v.i     v16, 0
    vmv.v.i     v24, 0
    ret
.size enable_vec, .-enable_vec

# HTIF sections
.pushsection .htif,"aw",@progbits;
.align 6; .global tohost; tohost: .dword 0;
.align 6; .global fromhost; fromhost: .dword 0;
.popsection
