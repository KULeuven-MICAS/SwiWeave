// Copyright 2025 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
//
// FP16 x INT4 Dual VersaCore SwiGLU shell.
//
// Mode 0:
//   VC0 FP32 -> FP32 SiLU -> FP32 elementwise multiply <- VC1 FP32
//            -> FP32-to-FP16 -> Writer 0
// Mode 1:
//   VC0 FP32 -> FP32-to-FP16 -> Writer 0
//   VC1 FP32 -> FP32-to-FP16 -> Writer 1
//
// Floating-point addition, multiplication, and narrowing are implemented with
// the repository's fp_add and fp_mul primitives.  The narrowing extension uses
// FP32 * 1.0 with an FP16 output format, so rounding is performed by fp_mul.

module snax_dual_versacore_swiglu_fp16x4_shell_wrapper #(
    parameter int unsigned RegRWCount    = 23,
    parameter int unsigned RegROCount    = 2,
    parameter int unsigned DataWidthA    = 1024,
    parameter int unsigned DataWidthB    = 512,
    parameter int unsigned DataWidthD    = 1024,
    parameter int unsigned DataWidthOut  = 64,
    parameter int unsigned PostprocLanes = 4,
    parameter int unsigned RegDataWidth  = 32,
    parameter int unsigned RegAddrWidth  = 32
) (
    input  logic                      clk_i,
    input  logic                      rst_ni,

    output logic [DataWidthOut-1:0]   acc2stream_0_data_o,
    output logic                      acc2stream_0_valid_o,
    input  logic                      acc2stream_0_ready_i,
    output logic [DataWidthOut-1:0]   acc2stream_1_data_o,
    output logic                      acc2stream_1_valid_o,
    input  logic                      acc2stream_1_ready_i,

    input  logic [DataWidthA-1:0]     stream2acc_0_data_i,
    input  logic                      stream2acc_0_valid_i,
    output logic                      stream2acc_0_ready_o,
    input  logic [DataWidthB-1:0]     stream2acc_1_data_i,
    input  logic                      stream2acc_1_valid_i,
    output logic                      stream2acc_1_ready_o,
    input  logic [DataWidthB-1:0]     stream2acc_2_data_i,
    input  logic                      stream2acc_2_valid_i,
    output logic                      stream2acc_2_ready_o,

    input  logic [RegRWCount-1:0][RegDataWidth-1:0] csr_reg_set_i,
    input  logic                                    csr_reg_set_valid_i,
    output logic                                    csr_reg_set_ready_o,
    output logic [RegROCount-1:0][RegDataWidth-1:0] csr_reg_ro_set_o
);

    localparam int unsigned ActiveCfgCount = 19;
    localparam int unsigned ElemsPerBeat = DataWidthD / 32;
    localparam int unsigned NumChunks =
        (ElemsPerBeat + PostprocLanes - 1) / PostprocLanes;

    logic [ActiveCfgCount-1:0][RegDataWidth-1:0] active_cfg;
    logic mode_sel;
    logic cores_ready;
    logic postproc_busy;
    logic launch_fire;
    logic ctrl_valid_to_vc;

    logic vc0_in_a_ready;
    logic vc0_in_a_valid;
    logic vc0_in_b_ready;
    logic vc0_in_b_valid;
    logic vc0_in_c_ready;
    logic [DataWidthD-1:0] vc0_out_d_data;
    logic vc0_out_d_valid;
    logic vc0_out_d_ready;
    logic vc0_ctrl_ready;
    logic vc0_busy;
    logic [31:0] vc0_perf_counter;

    logic vc1_in_a_ready;
    logic vc1_in_a_valid;
    logic vc1_in_b_ready;
    logic vc1_in_b_valid;
    logic vc1_in_c_ready;
    logic [DataWidthD-1:0] vc1_out_d_data;
    logic vc1_out_d_valid;
    logic vc1_out_d_ready;
    logic vc1_ctrl_ready;
    logic vc1_busy;
    logic [31:0] vc1_perf_counter;

    logic [DataWidthD-1:0] tied_c_data;
    assign tied_c_data = '0;
    assign mode_sel = active_cfg[6][0];

    // Shared A skid buffer.  Each token is retained until both cores consume it.
    logic [DataWidthA-1:0] a_buf_data;
    logic a_buf_valid;
    logic a_buf_sent_0;
    logic a_buf_sent_1;
    logic a_fire_0;
    logic a_fire_1;
    logic a_buf_done;

    assign vc0_in_a_valid = a_buf_valid && !a_buf_sent_0;
    assign vc1_in_a_valid = a_buf_valid && !a_buf_sent_1;
    assign a_fire_0 = vc0_in_a_valid && vc0_in_a_ready;
    assign a_fire_1 = vc1_in_a_valid && vc1_in_a_ready;
    assign a_buf_done = a_buf_valid &&
                        (a_buf_sent_0 || a_fire_0) &&
                        (a_buf_sent_1 || a_fire_1);
    assign stream2acc_0_ready_o = !a_buf_valid || a_buf_done;

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            a_buf_valid  <= 1'b0;
            a_buf_sent_0 <= 1'b0;
            a_buf_sent_1 <= 1'b0;
        end else if (!a_buf_valid || a_buf_done) begin
            a_buf_valid <= stream2acc_0_valid_i;
            if (stream2acc_0_valid_i)
                a_buf_data <= stream2acc_0_data_i;
            a_buf_sent_0 <= 1'b0;
            a_buf_sent_1 <= 1'b0;
        end else begin
            if (a_fire_0) a_buf_sent_0 <= 1'b1;
            if (a_fire_1) a_buf_sent_1 <= 1'b1;
        end
    end

    assign stream2acc_1_ready_o = vc0_in_b_ready;
    assign vc0_in_b_valid = stream2acc_1_valid_i;
    assign stream2acc_2_ready_o = vc1_in_b_ready;
    assign vc1_in_b_valid = stream2acc_2_valid_i;

    assign cores_ready = vc0_ctrl_ready && vc1_ctrl_ready;
    assign csr_reg_set_ready_o = cores_ready && !postproc_busy;
    assign launch_fire = csr_reg_set_valid_i && csr_reg_set_ready_o;
    assign ctrl_valid_to_vc = launch_fire;

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni)
            active_cfg <= '0;
        else if (launch_fire)
            active_cfg <= csr_reg_set_i[ActiveCfgCount-1:0];
    end

    VersaCore inst_VersaCore_0 (
        .clock(clk_i),
        .reset(~rst_ni),
        .io_versacore_data_in_a_ready(vc0_in_a_ready),
        .io_versacore_data_in_a_valid(vc0_in_a_valid),
        .io_versacore_data_in_a_bits(a_buf_data),
        .io_versacore_data_in_b_ready(vc0_in_b_ready),
        .io_versacore_data_in_b_valid(vc0_in_b_valid),
        .io_versacore_data_in_b_bits(stream2acc_1_data_i),
        .io_versacore_data_in_c_ready(vc0_in_c_ready),
        .io_versacore_data_in_c_valid(1'b1),
        .io_versacore_data_in_c_bits(tied_c_data),
        .io_versacore_data_out_d_ready(vc0_out_d_ready),
        .io_versacore_data_out_d_valid(vc0_out_d_valid),
        .io_versacore_data_out_d_bits(vc0_out_d_data),
        .io_ctrl_ready(vc0_ctrl_ready),
        .io_ctrl_valid(ctrl_valid_to_vc),
        .io_ctrl_bits_fsmCfg_take_in_new_c(csr_reg_set_i[0]),
        .io_ctrl_bits_fsmCfg_temporal_accumulation_times(csr_reg_set_i[1]),
        .io_ctrl_bits_fsmCfg_output_times(csr_reg_set_i[2]),
        .io_ctrl_bits_fsmCfg_subtraction_constant_i(csr_reg_set_i[3]),
        .io_ctrl_bits_arrayCfg_arrayShapeCfg(csr_reg_set_i[4]),
        .io_ctrl_bits_arrayCfg_dataTypeCfg(csr_reg_set_i[5]),
        .io_busy_o(vc0_busy),
        .io_performance_counter(vc0_perf_counter)
    );

    VersaCore inst_VersaCore_1 (
        .clock(clk_i),
        .reset(~rst_ni),
        .io_versacore_data_in_a_ready(vc1_in_a_ready),
        .io_versacore_data_in_a_valid(vc1_in_a_valid),
        .io_versacore_data_in_a_bits(a_buf_data),
        .io_versacore_data_in_b_ready(vc1_in_b_ready),
        .io_versacore_data_in_b_valid(vc1_in_b_valid),
        .io_versacore_data_in_b_bits(stream2acc_2_data_i),
        .io_versacore_data_in_c_ready(vc1_in_c_ready),
        .io_versacore_data_in_c_valid(1'b1),
        .io_versacore_data_in_c_bits(tied_c_data),
        .io_versacore_data_out_d_ready(vc1_out_d_ready),
        .io_versacore_data_out_d_valid(vc1_out_d_valid),
        .io_versacore_data_out_d_bits(vc1_out_d_data),
        .io_ctrl_ready(vc1_ctrl_ready),
        .io_ctrl_valid(ctrl_valid_to_vc),
        .io_ctrl_bits_fsmCfg_take_in_new_c(csr_reg_set_i[0]),
        .io_ctrl_bits_fsmCfg_temporal_accumulation_times(csr_reg_set_i[1]),
        .io_ctrl_bits_fsmCfg_output_times(csr_reg_set_i[2]),
        .io_ctrl_bits_fsmCfg_subtraction_constant_i(csr_reg_set_i[3]),
        .io_ctrl_bits_arrayCfg_arrayShapeCfg(csr_reg_set_i[4]),
        .io_ctrl_bits_arrayCfg_dataTypeCfg(csr_reg_set_i[5]),
        .io_busy_o(vc1_busy),
        .io_performance_counter(vc1_perf_counter)
    );

    // Joint output capture keeps both branches element-aligned.
    logic [DataWidthD-1:0] buf0_data;
    logic [DataWidthD-1:0] buf1_data;
    logic buf0_valid;
    logic buf1_valid;
    logic buf0_out_ready;
    logic buf1_out_ready;
    logic buf_can_accept;
    logic buf_fire;

    assign buf_can_accept =
        (!buf0_valid || buf0_out_ready) && (!buf1_valid || buf1_out_ready);
    assign vc0_out_d_ready = vc1_out_d_valid && buf_can_accept;
    assign vc1_out_d_ready = vc0_out_d_valid && buf_can_accept;
    assign buf_fire = vc0_out_d_valid && vc1_out_d_valid && buf_can_accept;

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            buf0_valid <= 1'b0;
            buf1_valid <= 1'b0;
        end else begin
            if (!buf0_valid || buf0_out_ready) begin
                buf0_valid <= buf_fire;
                if (buf_fire) buf0_data <= vc0_out_d_data;
            end
            if (!buf1_valid || buf1_out_ready) begin
                buf1_valid <= buf_fire;
                if (buf_fire) buf1_data <= vc1_out_d_data;
            end
        end
    end

    logic [$clog2(NumChunks > 1 ? NumChunks : 2)-1:0] chunk_cnt_0;
    logic [$clog2(NumChunks > 1 ? NumChunks : 2)-1:0] chunk_cnt_1;
    logic chunk_last_0;
    logic chunk_last_1;
    logic [PostprocLanes-1:0][31:0] chunk_ser0_data;
    logic [PostprocLanes-1:0][31:0] chunk_ser1_data;
    logic chunk_ser0_valid;
    logic chunk_ser1_valid;
    logic chunk_ser0_ready;
    logic chunk_ser1_ready;

    assign chunk_last_0 = (NumChunks <= 1) || (chunk_cnt_0 == NumChunks - 1);
    assign chunk_last_1 = (NumChunks <= 1) || (chunk_cnt_1 == NumChunks - 1);
    assign chunk_ser0_valid = buf0_valid;
    assign chunk_ser1_valid = buf1_valid;
    assign buf0_out_ready = chunk_ser0_ready && chunk_last_0;
    assign buf1_out_ready = chunk_ser1_ready && chunk_last_1;

    always_comb begin
        for (int lane = 0; lane < PostprocLanes; lane++) begin
            int idx0;
            int idx1;
            idx0 = chunk_cnt_0 * PostprocLanes + lane;
            idx1 = chunk_cnt_1 * PostprocLanes + lane;
            chunk_ser0_data[lane] =
                (idx0 < ElemsPerBeat) ? buf0_data[idx0*32 +: 32] : '0;
            chunk_ser1_data[lane] =
                (idx1 < ElemsPerBeat) ? buf1_data[idx1*32 +: 32] : '0;
        end
    end

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            chunk_cnt_0 <= '0;
            chunk_cnt_1 <= '0;
        end else begin
            if (chunk_ser0_valid && chunk_ser0_ready)
                chunk_cnt_0 <= chunk_last_0 ? '0 : chunk_cnt_0 + 1'b1;
            if (chunk_ser1_valid && chunk_ser1_ready)
                chunk_cnt_1 <= chunk_last_1 ? '0 : chunk_cnt_1 + 1'b1;
        end
    end

    logic [PostprocLanes-1:0][31:0] silu_out_data;
    logic silu_in_valid;
    logic silu_in_ready;
    logic silu_out_valid;
    logic silu_out_ready;
    logic silu_busy;

    assign silu_in_valid = chunk_ser0_valid && !mode_sel;

    silu_fp32_multilane #(
        .NUM_LANES(PostprocLanes)
    ) i_silu_fp32 (
        .clk_i(clk_i),
        .rst_ni(rst_ni),
        .data_i(chunk_ser0_data),
        .valid_i(silu_in_valid),
        .ready_o(silu_in_ready),
        .data_o(silu_out_data),
        .valid_o(silu_out_valid),
        .busy_o(silu_busy),
        .ready_i(silu_out_ready)
    );

    logic [PostprocLanes-1:0][31:0] elem_mul_out_data;
    logic elem_mul_in1_valid;
    logic elem_mul_in1_ready;
    logic elem_mul_out_valid;
    logic elem_mul_out_ready;
    logic elem_mul_busy;

    assign elem_mul_in1_valid = chunk_ser1_valid && !mode_sel;

    elem_mul_fp32_multilane #(
        .NUM_LANES(PostprocLanes)
    ) i_elem_mul_fp32 (
        .clk_i(clk_i),
        .rst_ni(rst_ni),
        .data_i_0(silu_out_data),
        .valid_i_0(silu_out_valid),
        .ready_o_0(silu_out_ready),
        .data_i_1(chunk_ser1_data),
        .valid_i_1(elem_mul_in1_valid),
        .ready_o_1(elem_mul_in1_ready),
        .data_o(elem_mul_out_data),
        .valid_o(elem_mul_out_valid),
        .busy_o(elem_mul_busy),
        .ready_i(elem_mul_out_ready)
    );

    logic [PostprocLanes-1:0][31:0] fp16ext0_in_data;
    logic [PostprocLanes-1:0][31:0] fp16ext1_in_data;
    logic fp16ext0_in_valid;
    logic fp16ext1_in_valid;
    logic fp16ext0_in_ready;
    logic fp16ext1_in_ready;
    logic fp16ext0_busy;
    logic fp16ext1_busy;

    always_comb begin
        fp16ext0_in_data  = mode_sel ? chunk_ser0_data : elem_mul_out_data;
        fp16ext0_in_valid = mode_sel ? chunk_ser0_valid : elem_mul_out_valid;
        fp16ext1_in_data  = chunk_ser1_data;
        fp16ext1_in_valid = mode_sel && chunk_ser1_valid;

        if (mode_sel) begin
            chunk_ser0_ready = fp16ext0_in_ready;
            chunk_ser1_ready = fp16ext1_in_ready;
            elem_mul_out_ready = 1'b1;
        end else begin
            chunk_ser0_ready = silu_in_ready;
            chunk_ser1_ready = elem_mul_in1_ready;
            elem_mul_out_ready = fp16ext0_in_ready;
        end
    end

    fp32_to_fp16_multilane #(
        .NUM_LANES(PostprocLanes)
    ) i_writer0_fp32_to_fp16 (
        .clk_i(clk_i),
        .rst_ni(rst_ni),
        .data_i(fp16ext0_in_data),
        .valid_i(fp16ext0_in_valid),
        .ready_o(fp16ext0_in_ready),
        .data_o(acc2stream_0_data_o),
        .valid_o(acc2stream_0_valid_o),
        .busy_o(fp16ext0_busy),
        .ready_i(acc2stream_0_ready_i)
    );

    fp32_to_fp16_multilane #(
        .NUM_LANES(PostprocLanes)
    ) i_writer1_fp32_to_fp16 (
        .clk_i(clk_i),
        .rst_ni(rst_ni),
        .data_i(fp16ext1_in_data),
        .valid_i(fp16ext1_in_valid),
        .ready_o(fp16ext1_in_ready),
        .data_o(acc2stream_1_data_o),
        .valid_o(acc2stream_1_valid_o),
        .busy_o(fp16ext1_busy),
        .ready_i(acc2stream_1_ready_i)
    );

    assign postproc_busy = buf0_valid || buf1_valid || silu_busy ||
                           elem_mul_busy || fp16ext0_busy || fp16ext1_busy;

    assign csr_reg_ro_set_o[0] =
        {31'b0, vc0_busy || vc1_busy || postproc_busy};
    assign csr_reg_ro_set_o[1] =
        (vc0_perf_counter > vc1_perf_counter) ?
        vc0_perf_counter : vc1_perf_counter;

endmodule
