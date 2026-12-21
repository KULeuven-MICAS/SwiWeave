// Copyright 2025 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
// Yunhao Deng <yunhao.deng@kuleuven.be>
// Fanchen Kong <fanchen.kong@kuleuven.be>

// One compute die at (0, 0). The boot mode selects the simulation ROM.
module dut (
    inout wire mst_clk_i,
    inout wire rst_ni,
    inout wire periph_clk_i,
    inout wire rst_periph_ni,
    inout wire uart_tx_o,
    inout wire uart_rx_i
);
    wire const_zero = 1'b0;
    wire [7:0] chip_id = 8'h00;
    wire [1:0] pll_post_div_sel = '0;
    wire clk_obs, pll_lock, uart_rts_n;
    wire [3:0] gpio, spim_sd;
    wire spim_sck, spim_csb, i2c_sda, i2c_scl, jtag_tdo;

    hemaia i_hemaia_0_0 (
        .io_clk_i             (mst_clk_i),
        .io_rst_ni            (rst_ni),
        .io_clk_periph_i      (periph_clk_i),
        .io_rst_periph_ni     (rst_periph_ni),
        .io_test_mode_i       (const_zero),
        .io_boot_mode_i       (const_zero),
        .io_chip_id_i         (chip_id),
        .io_clk_obs_o         (clk_obs),
        .io_pll_bypass_i      (const_zero),
        .io_pll_en_i          (const_zero),
        .io_pll_post_div_sel_i(pll_post_div_sel),
        .io_pll_lock_o        (pll_lock),
        .io_uart_tx_o         (uart_tx_o),
        .io_uart_rx_i         (uart_rx_i),
        .io_uart_rts_no       (uart_rts_n),
        .io_uart_cts_ni       (const_zero),
        .io_gpio              (gpio),
        .io_spim_sck_o        (spim_sck),
        .io_spim_csb_o        (spim_csb),
        .io_spim_sd           (spim_sd),
        .io_i2c_sda           (i2c_sda),
        .io_i2c_scl           (i2c_scl),
        .io_jtag_trst_ni      (const_zero),
        .io_jtag_tck_i        (const_zero),
        .io_jtag_tms_i        (const_zero),
        .io_jtag_tdi_i        (const_zero),
        .io_jtag_tdo_o        (jtag_tdo)
    );
endmodule
