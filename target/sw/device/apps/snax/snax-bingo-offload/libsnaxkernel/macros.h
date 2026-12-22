// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>
// Xiaoling Yi <xiaoling.yi@kuleuven.be>
//
#pragma once

#include "snrt.h"
#include "heterogeneous_runtime.h"        // bingo_kernel_scratchpad_t, BINGO_GET_SCRATCHPAD
#include <libbingo/device_kernel_args.h>  // BINGO_KERNEL_ARGS_TRAILER + every args struct typedef

// -------------------------------------------------------------------------
// SNAX symbol table
// -------------------------------------------------------------------------
#define SNAX_LIB_NAME_MAX_LEN 64
typedef struct __attribute__((packed)) {
    char name[SNAX_LIB_NAME_MAX_LEN]; // function name
    uint32_t addr;                    // function addr
} snax_symbol_t;

#define SNAX_SYMTAB_END_FN_NAME "SYMTAB_END"
#define SNAX_SYMTAB_END_FN_ADDR (uint32_t)(0xBAADF00D)

#define SNAX_LIB_DEFINE      __attribute__((used))
#define SNAX_SYMTAB_SECTION  __attribute__((used, section(".snax_symtab")))
#define SNAX_EXPORT_FUNC(name) {#name, (uint32_t)name}
#define SNAX_SYMTAB_END {SNAX_SYMTAB_END_FN_NAME, SNAX_SYMTAB_END_FN_ADDR}

// -------------------------------------------------------------------------
// Misc helpers
// -------------------------------------------------------------------------
inline uint64_t make_u64(uint32_t hi, uint32_t lo) {
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

#define BINGO_SW_GUARD_CHECK(arg, args_t) \
    do { \
        uint32_t _gsp = *(uint32_t*)((char*)(arg) + offsetof(args_t, gating_sp_addr)); \
        if (_gsp) { \
            bingo_kernel_scratchpad_t* _gating_sp = (bingo_kernel_scratchpad_t*)(uintptr_t)_gsp; \
            uint8_t* _activation = (uint8_t*)(uintptr_t)_gating_sp->return_value; \
            uint32_t _idx = *(uint32_t*)((char*)(arg) + offsetof(args_t, cond_node_index)); \
            if (_activation && !_activation[_idx]) { \
                bingo_kernel_scratchpad_t* _sp = BINGO_GET_SCRATCHPAD(arg, args_t); \
                _sp->return_value = 0; \
                _sp->num_return_values = 0; \
                return BINGO_RET_SUCC; \
            } \
        } \
    } while(0)

// Thin alias over the shared accessor in heterogeneous_runtime.h so device
// kernels can keep their familiar BINGO_GET_SP(arg, args_t) name while the
// actual offset comes from offsetof(args_t, scratchpad_ptr).
#define BINGO_GET_SP(arg, args_t) BINGO_GET_SCRATCHPAD((arg), args_t)
