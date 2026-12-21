// Copyright 2026 KU Leuven.
// SPDX-License-Identifier: Apache-2.0

.section .rodata.snitch_image,"a",@progbits
.balign 32
.globl snitch_image
snitch_image:
    .incbin "build/snitch.bin"
