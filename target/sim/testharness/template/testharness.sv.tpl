// Copyright 2025 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
// Yunhao Deng <yunhao.deng@kuleuven.be>
// Fanchen Kong <fanchen.kong@kuleuven.be>

`timescale 1ns / 1ps
module testharness;
    // The MoE configuration uses the same 500 MHz reference for both domains.
    logic clk_drv = 0;
    logic rst_drv;
    wire mst_clk_i = clk_drv;
    wire periph_clk_i = clk_drv;
    wire rst_ni = rst_drv;
    wire rst_periph_ni = rst_drv;
    wire uart_tx, uart_rx;
    always #1ns clk_drv = ~clk_drv;

    uartdpi #(
        .BAUD(1),
        .FREQ(32),
        .NAME("uart_chip_0_0")
    ) i_uart_chip00 (
        .clk_i (periph_clk_i),
        .rst_ni(rst_ni),
        .tx_o  (uart_rx),
        .rx_i  (uart_tx)
    );

    dut i_dut (
        .mst_clk_i,
        .rst_ni,
        .periph_clk_i,
        .rst_periph_ni,
        .uart_tx_o(uart_tx),
        .uart_rx_i(uart_rx)
    );

    `include "util/load_binary_rtl.sv"
    `include "util/check_finish_rtl.sv"

    initial begin
        // Preserve the reset pulse and SRAM preload timing of the HeMAiA RTL harness.
        rst_drv = 0;
        #10ps;
        rst_drv = 1;
        #10ps;
        rst_drv = 0;
        #18ns;
        load_binary();
        rst_drv = 1;
        check_finish();
    end
endmodule
