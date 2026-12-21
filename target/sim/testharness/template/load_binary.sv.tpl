// Copyright 2025 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
// Yunhao Deng <yunhao.deng@kuleuven.be>
// Fanchen Kong <fanchen.kong@kuleuven.be>

// The preloader stripes consecutive 64-bit words across the L3 SRAM banks.
task automatic load_binary();
    integer fd;
    #10ns;
% for k in range(mem_bank):
    fd = $fopen("app_chip_0_0/bank_${k}.hex", "r");
    if (fd == 0) $fatal(1, "Missing app_chip_0_0/bank_${k}.hex. Run make apps first.");
    $fclose(fd);
    // The memory model hides its load_data task behind translate_off.
    $readmemh("app_chip_0_0/bank_${k}.hex",
              i_dut.i_hemaia_0_0.i_occamy_chip.i_hemaia_mem_system.i_hemaia_mem.gen_banks[${k}].i_data_mem.i_tc_sram.sram);
% endfor
    #10ns;
endtask
