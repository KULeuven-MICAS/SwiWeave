/* Copyright 2020 ETH Zurich and University of Bologna. */
/* Solderpad Hardware License, Version 0.51, see LICENSE for details. */
/* SPDX-License-Identifier: SHL-0.51 */

ENTRY(_start)

MEMORY
{
    NARROW_SPM (rwxa) : ORIGIN = ${spm_narrow["address"]}, LENGTH = ${spm_narrow["length"]}
    WIDE_SPM (rwxa) : ORIGIN = ${spm_wide["address"]}, LENGTH = ${spm_wide["length"]}
}

SECTIONS
{
  /* The program code and data goes into WIDE_SPM */
  .appl :
  {
    __return_pointer$ = ORIGIN(WIDE_SPM) + LENGTH(WIDE_SPM) - 4;
    *(.text.startup)
    *(.text .text.*)
    __SDATA_BEGIN__ = .;
    *(.sdata)
    *(.srodata.cst16) *(.srodata.cst8) *(.srodata.cst4) *(.srodata.cst2) *(.srodata .srodata.*)
    *(.sdata .sdata.* .gnu.linkonce.s.*)
    *(.data .data.*)
    *(.rodata .rodata.*)
  } > WIDE_SPM

  /* HTIF section for FESVR */
  .htif : { *(.htif) } > WIDE_SPM

  .bss (NOLOAD) :
  {
    . = ALIGN(8);
    __bss_start = . ;
    *(.sbss .sbss.*)
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(8);
    __bss_end = . ;
  } > WIDE_SPM

  ASSERT(__bss_end <= __return_pointer$, "Host program overlaps the simulation status word")

  __wide_spm_end = ORIGIN(WIDE_SPM) + LENGTH(WIDE_SPM);
  .devicebin : { *(.devicebin) } > WIDE_SPM
  __l3_heap_start = .;

  /* Discard sections */
  /DISCARD/ : { *(.riscv.attributes) *(.comment) }
}
