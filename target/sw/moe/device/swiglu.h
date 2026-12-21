// Copyright 2026 KU Leuven.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

// Byte offsets from this cluster's TCDM base. The streams use disjoint
// bank groups within each mode. Pack the even K index in the low nibble.
enum {
    SWIGLU_A      = 0x1000,  // FP16 [2 K tiles][4 rows][8 K]
    SWIGLU_GATE   = 0x1480,  // INT4 [2 K tiles][8 hidden][8 K]
    SWIGLU_UP     = 0x18c0,  // INT4 [2 K tiles][8 hidden][8 K]
    SWIGLU_HIDDEN = 0x1d00,  // FP16 [4 rows][8 hidden], written by mode 0
    SWIGLU_DOWN0  = 0x2080,  // INT4 [8 columns][8 hidden], columns 0..7
    SWIGLU_DOWN1  = 0x24c0,  // INT4 [8 columns][8 hidden], columns 8..15
    SWIGLU_D0     = 0x2940,  // FP16 [4 rows][8 columns], columns 0..7
    SWIGLU_D1     = 0x2bb0,  // FP16 [4 rows][8 columns], columns 8..15
};

// Run on the compute Snitch. The caller zero-pads partial tiles to four rows.
void swiglu_tile(uintptr_t l1_base);
