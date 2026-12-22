// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>
#include "offload_bingo_hw.h"


int main(void) {
    uintptr_t base = (uintptr_t)get_current_chip_baseaddress();
    uint8_t chip = get_current_chip_id();
    init_uart(base, 32, 1);
    if (bingo_hemaia_system_mmap_init() < 0) return 1;

    comm_buffer_t *comm = (comm_buffer_t *)bingo_get_l2_comm_buffer(chip);
    comm->lock = 0;
    comm->chip_id = chip;
    enable_sw_interrupts();
    program_snitches(chip, comm);
    wakeup_snitches_cl(chip);
    asm volatile("fence" ::: "memory");

    int ret = kernel_execution();
    clear_host_sw_interrupt(chip);
    if (!ret) printf_safe("SwiWeave MoE HW done\r\n");
    while (!is_transmit_done(base)) {}
    return ret;
}
