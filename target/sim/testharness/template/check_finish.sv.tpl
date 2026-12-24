// Copyright 2025 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
// Yunhao Deng <yunhao.deng@kuleuven.be>
// Fanchen Kong <fanchen.kong@kuleuven.be>

// The host CRT writes its exit status in the final 32 bits of shared SRAM.
// A value of one reports success. Zero means the program has not yet returned.
task automatic check_finish();
    logic [31:0] status;
    int unsigned max_cycles;
    if (!$value$plusargs("max_cycles=%d", max_cycles)) max_cycles = 20000000;
    for (int unsigned cycle = 1; ; cycle++) begin
        @(posedge mst_clk_i);
        status = i_dut.i_hemaia_0_0.i_occamy_chip.i_hemaia_mem_system.i_hemaia_mem.gen_banks[${mem_bank - 1}].i_data_mem.i_tc_sram.sram[${mem_size // (8 * mem_bank) - 1}][63:32];
        if (!$isunknown(status) && status != 0) begin
            if (status == 1) begin
                $display("All chips finished successfully after %0d reference cycles", cycle);
                $finish;
            end else begin
                $fatal(1, "Simulation of chip_0_0 finished with status %0d at %0t", status, $time);
            end
        end else if (cycle >= max_cycles) begin
            $fatal(1, "Timeout after %0d reference cycles waiting for the host exit status", max_cycles);
        end
    end
endtask
