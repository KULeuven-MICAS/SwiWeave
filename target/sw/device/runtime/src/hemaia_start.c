// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>

static inline uint32_t snrt_cls_base_addr() {
    extern volatile uint32_t __cdata_start, __cdata_end;
    extern volatile uint32_t __cbss_start, __cbss_end;
    uint32_t cdata_size = ((uint32_t)&__cdata_end) - ((uint32_t)&__cdata_start);
    uint32_t cbss_size = ((uint32_t)&__cbss_end) - ((uint32_t)&__cbss_start);
    uint32_t l1_end_addr = snrt_cluster_base_addrl() + SNRT_TCDM_SIZE;
    return l1_end_addr - cdata_size - cbss_size;
}

static inline uint32_t* snrt_exit_code_destination() {
    return soc_ctrl_scratch_ptr(2);
}
static inline void snrt_exit_default(int exit_code) {
    exit_code = snrt_global_all_to_all_reduction(exit_code);
    if (snrt_global_core_idx() == 0)
        *(snrt_exit_code_destination()) = (exit_code << 1) | 1;
}

static inline void snrt_exit(int exit_code) {
    snrt_exit_default(exit_code);
    // Interrupt the local host to signal the exit code (snitch by default only has the access to local domain)
    if (snrt_global_core_idx() == 0) {
        comm_buffer_t* comm_buffer = get_communication_buffer();
        set_host_sw_interrupt(comm_buffer->chip_id);
    }
}

void snrt_main(void) {
    extern int main(void);
    _cls_ptr = (cls_t*)snrt_cls_base_addr();
    _snrt_cluster_hw_barrier = cluster_hw_barrier_addr(snrt_cluster_idx());
    snrt_l1_malloc_init();
    snrt_cluster_hw_barrier();
    int exit_code = main();
    snrt_cluster_hw_barrier();
    snrt_exit(exit_code);
}
