// Copyright 2022 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "host.h"
#include "host_kernel_lib.h"

#define ARRAY_ELEM_COUNT(a) (sizeof(a)/sizeof((a)[0]))
#define ARRAY_SIZE_BYTES(a) (sizeof(a))
//===============================================================
// SNAX LIB Symbol Tab
//===============================================================

// symtab data structure
#define SNAX_LIB_NAME_MAX_LEN 64
typedef struct __attribute__((packed)){
    char name[SNAX_LIB_NAME_MAX_LEN];      // function name
    uint32_t addr;                         // function addr
} snax_symbol_t;
#define SNAX_SYMTAB_END_FN_NAME "SYMTAB_END"
#define SNAX_SYMTAB_END_FN_ADDR (uint32_t)(0xBAADF00D)

// Busy wait the ready signal
void check_kernel_tab_ready(){
    uint64_t symtab_ready_addr = (uint64_t)soc_ctrl_kernel_tab_scratch_addr(0);
    uint64_t local_symtab_ready_addr = chiplet_addr_transform(symtab_ready_addr);

    while(readw(local_symtab_ready_addr)!=1){

    }
}
// Get the device function
uint32_t get_device_function(const char *name) {
    uint64_t symtab_start_addr_ptr = (uint64_t)soc_ctrl_kernel_tab_scratch_addr(1);
    uint64_t symtab_end_addr_ptr   = (uint64_t)soc_ctrl_kernel_tab_scratch_addr(2);
    uint64_t local_symtab_start_addr_ptr = chiplet_addr_transform(symtab_start_addr_ptr);
    uint64_t local_symtab_end_addr_ptr   = chiplet_addr_transform(symtab_end_addr_ptr);
    uint64_t snax_symtab_start = (uint64_t)readw(local_symtab_start_addr_ptr);
    uint64_t snax_symtab_end   = (uint64_t)readw(local_symtab_end_addr_ptr);
    uint64_t snax_symtab_start_local = chiplet_addr_transform(snax_symtab_start);
    uint64_t snax_symtab_end_local   = chiplet_addr_transform(snax_symtab_end);

    snax_symbol_t *symtab_start = (snax_symbol_t *)(uintptr_t)snax_symtab_start_local;
    snax_symbol_t *symtab_end   = (snax_symbol_t *)(uintptr_t)snax_symtab_end_local;

    for (volatile snax_symbol_t *sym = symtab_start; sym < symtab_end; sym++) {


        if (strcmp((const char *)sym->name, SNAX_SYMTAB_END_FN_NAME) == 0 &&
            sym->addr == SNAX_SYMTAB_END_FN_ADDR) {
            break;
        }


        if (strcmp((const char *)sym->name, name) == 0) {
            return sym->addr;
        }
    }

    return (uint32_t)(0xBAADF00D);
}

extern void snitch_main(void);

static inline void program_snitches(uint8_t chip_id,
                                    volatile comm_buffer_t* comm_buffer_ptr) {
    writew((uint32_t)(uintptr_t)snitch_main,
           (uintptr_t)chiplet_addr_transform_full(chip_id, (uintptr_t)soc_ctrl_scratch_addr(0)));
    writew((uint32_t)(uintptr_t)comm_buffer_ptr,
           (uintptr_t)chiplet_addr_transform_full(chip_id, (uintptr_t)soc_ctrl_scratch_addr(1)));
}

static inline void wakeup_cluster(uint8_t chip_id, uint32_t cluster_id) {
    writew(511,
           (uintptr_t)chiplet_addr_transform_full(chip_id, (uintptr_t)cluster_clint_set_addr(cluster_id)));
}

static inline void wakeup_snitches_cl(uint8_t chip_id) {
    for (int i = 0; i < N_CLUSTERS_PER_CHIPLET; i++) wakeup_cluster(chip_id, i);
}

static inline void enable_sw_interrupts() {
    uint64_t mie;

    asm volatile("csrr %[mie], mie" : [mie] "=r"(mie));
    mie |= (1 << 3);
    asm volatile("csrw mie, %[mie]" : : [mie] "r"(mie));
}
