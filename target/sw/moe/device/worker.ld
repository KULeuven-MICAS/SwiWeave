/* Copyright 2026 KU Leuven. */
/* SPDX-License-Identifier: Apache-2.0 */

/* The boot ROM jumps to byte zero of the embedded, PC-relative image.
   The four harts share code and constants. Mutable state lives in TCDM. */
ENTRY(_start)
SECTIONS
{
    . = 0;
    .text : { KEEP(*(.text.boot)) *(.text .text.*) }
    .rodata : { *(.rodata .rodata.* .srodata .srodata.*) }
    .data : { *(.data .data.* .sdata .sdata.*) }
    .bss : { *(.bss .bss.* .sbss .sbss.* COMMON) }
    ASSERT(_start == 0, "RV32 entry must start the embedded image")
    ASSERT(SIZEOF(.data) + SIZEOF(.bss) == 0, "Keep writable worker data in TCDM")
}
