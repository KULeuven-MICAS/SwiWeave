// Copyright 2025-2026 KU Leuven.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from SNAX e114fb55, target/snitch_cluster/sw:
//   snax/dual-versacore-swiglu and apps/snax-dual-versacore-fp16x4-swiglu-test.
// This fixed-size kernel uses the CSR map for hw/swiglu/cluster.hjson.
// The host supplies the tile in TCDM, so no Snitch runtime or DMA is needed.
#include "swiglu.h"

enum {
    READER_A = 960, READER_B0 = 978, READER_B1 = 992,
    WRITER_D0 = 1006, WRITER_D1 = 1019,
    STREAM_START = 1032, STREAM_BUSY = 1033,
    VC = 1037, VC_START = VC + 22, VC_BUSY = VC + 23,
};

// The CSR number is an immediate in the Snitch instruction.
#define WRITE_CSR(addr, value) \
    __asm__ volatile ("csrw %0, %1" :: "i"(addr), "r"((uint32_t)(value)) : "memory")

#define WAIT_IDLE(addr) do { \
    uint32_t busy; \
    do { \
        __asm__ volatile ("csrr %0, %1" : "=r"(busy) : "i"(addr) : "memory"); \
    } while (busy); \
} while (0)

// Reader A has six temporal dimensions. Both weight readers have four.
// Only the innermost dimension varies, stepping by one packed K tile.
#define WEIGHT_READER(base, ptr, tiles) do { \
    WRITE_CSR(base + 0, ptr);   WRITE_CSR(base + 1, 0); \
    WRITE_CSR(base + 2, 8);     WRITE_CSR(base + 3, 16); \
    WRITE_CSR(base + 4, tiles); WRITE_CSR(base + 5, 1); \
    WRITE_CSR(base + 6, 1);     WRITE_CSR(base + 7, 1); \
    WRITE_CSR(base + 8, 32);    WRITE_CSR(base + 9, 0); \
    WRITE_CSR(base + 10, 0);    WRITE_CSR(base + 11, 0); \
    WRITE_CSR(base + 12, 0);    WRITE_CSR(base + 13, 0x0f); \
} while (0)

// Eight 64-bit beats per output. Clear every bound and the channel mask
// on writer 1 in mode 0, including when a previous tile left it active.
#define WRITER(base, ptr, enable) do { \
    WRITE_CSR(base + 0, ptr);    WRITE_CSR(base + 1, 0); \
    WRITE_CSR(base + 2, 8);      WRITE_CSR(base + 3, 8 * (enable)); \
    WRITE_CSR(base + 4, enable); WRITE_CSR(base + 5, enable); \
    WRITE_CSR(base + 6, enable); WRITE_CSR(base + 7, 8); \
    WRITE_CSR(base + 8, 0);      WRITE_CSR(base + 9, 0); \
    WRITE_CSR(base + 10, 0);     WRITE_CSR(base + 11, 0); \
    WRITE_CSR(base + 12, enable); \
} while (0)

static void run_mode(uintptr_t l1, unsigned mode) {
    const unsigned tiles = mode ? 1 : 2;
    WRITE_CSR(READER_A + 0, l1 + (mode ? SWIGLU_HIDDEN : SWIGLU_A));
    WRITE_CSR(READER_A + 1, 0);
    WRITE_CSR(READER_A + 2, 8);      // Spatial strides in bytes
    WRITE_CSR(READER_A + 3, 16);
    WRITE_CSR(READER_A + 4, tiles);  // Temporal bounds
    WRITE_CSR(READER_A + 5, 1);
    WRITE_CSR(READER_A + 6, 1);
    WRITE_CSR(READER_A + 7, 1);
    WRITE_CSR(READER_A + 8, 1);
    WRITE_CSR(READER_A + 9, 1);
    WRITE_CSR(READER_A + 10, 64);    // Temporal strides in bytes
    WRITE_CSR(READER_A + 11, 0);
    WRITE_CSR(READER_A + 12, 0);
    WRITE_CSR(READER_A + 13, 0);
    WRITE_CSR(READER_A + 14, 0);
    WRITE_CSR(READER_A + 15, 0);
    WRITE_CSR(READER_A + 16, 0);     // Address remap index
    WRITE_CSR(READER_A + 17, 0xff);  // Eight 64-bit channels

    WEIGHT_READER(READER_B0, l1 + (mode ? SWIGLU_DOWN0 : SWIGLU_GATE), tiles);
    WEIGHT_READER(READER_B1, l1 + (mode ? SWIGLU_DOWN1 : SWIGLU_UP), tiles);
    WRITER(WRITER_D0, l1 + (mode ? SWIGLU_D0 : SWIGLU_HIDDEN), 1);
    WRITER(WRITER_D1, l1 + SWIGLU_D1, mode);

    WRITE_CSR(VC + 0, 1);      // Reset accumulation for each output
    WRITE_CSR(VC + 1, tiles);
    WRITE_CSR(VC + 2, 1);      // One output tile per core
    WRITE_CSR(VC + 3, 0);      // No zero-point subtraction
    WRITE_CSR(VC + 4, 1);      // Shape B, 4 x 8 x 8
    WRITE_CSR(VC + 5, 0);      // FP16 x signed INT4
    WRITE_CSR(VC + 6, mode);

    WRITE_CSR(STREAM_START, 1);
    WRITE_CSR(VC_START, 1);
    // Match the SNAX wait sequence on the nonblocking CSR interface.
    WRITE_CSR(VC_START, 0);
    WRITE_CSR(VC_START, 0);
    WAIT_IDLE(VC_BUSY);
    WRITE_CSR(STREAM_START, 0);
    WRITE_CSR(STREAM_START, 0);
    WAIT_IDLE(STREAM_BUSY);
}

void swiglu_tile(uintptr_t l1_base) {
    __asm__ volatile ("fence rw, rw" ::: "memory");
    run_mode(l1_base, 0);  // FP16(SiLU(gate) * up) to shared intermediate
    run_mode(l1_base, 1);  // Read that FP16 tile for both down projections
    __asm__ volatile ("fence rw, rw" ::: "memory");
}
