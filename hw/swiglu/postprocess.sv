// Copyright 2025 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
//
// Four-lane SwiGLU postprocessing and FP16 writeback.

module silu_fp32_multilane #(
    parameter int unsigned NUM_LANES = 4
) (
    input  logic                              clk_i,
    input  logic                              rst_ni,
    input  logic [NUM_LANES-1:0][31:0]        data_i,
    input  logic                              valid_i,
    output logic                              ready_o,
    output logic [NUM_LANES-1:0][31:0]        data_o,
    output logic                              valid_o,
    output logic                              busy_o,
    input  logic                              ready_i
);

    // The values below are the original Q-format breakpoints and coefficients
    // converted exactly to IEEE-754 FP32.
    localparam logic [31:0] BP1 = 32'hc0af7800; // -5.4833984375
    localparam logic [31:0] BP2 = 32'hc000f000; // -2.0146484375
    localparam logic [31:0] BP3 = 32'hbf732000; // -0.94970703125
    localparam logic [31:0] BP4 = 32'h3f718000; //  0.943359375
    localparam logic [31:0] BP5 = 32'h3ffdd000; //  1.98291015625

    function automatic logic fp32_lt(
        input logic [31:0] lhs,
        input logic [31:0] rhs
    );
        logic lhs_zero;
        logic rhs_zero;
        begin
            lhs_zero = (lhs[30:0] == 31'b0);
            rhs_zero = (rhs[30:0] == 31'b0);
            if (lhs_zero && rhs_zero)
                fp32_lt = 1'b0;
            else if (lhs[31] != rhs[31])
                fp32_lt = lhs[31];
            else if (!lhs[31])
                fp32_lt = lhs[30:0] < rhs[30:0];
            else
                fp32_lt = lhs[30:0] > rhs[30:0];
        end
    endfunction

    function automatic logic [2:0] segment_index(input logic [31:0] x);
        begin
            if (fp32_lt(x, BP3)) begin
                if (fp32_lt(x, BP2))
                    segment_index = fp32_lt(x, BP1) ? 3'd0 : 3'd1;
                else
                    segment_index = 3'd2;
            end else begin
                if (fp32_lt(x, BP5))
                    segment_index = fp32_lt(x, BP4) ? 3'd3 : 3'd4;
                else
                    segment_index = 3'd5;
            end
        end
    endfunction

    function automatic logic [31:0] coeff_a0(input logic [2:0] seg);
        begin
            case (seg)
                3'd0: coeff_a0 = 32'hbe5627b0;
                3'd1: coeff_a0 = 32'hbf0441e4;
                3'd2: coeff_a0 = 32'hbdfd1920;
                3'd3: coeff_a0 = 32'h3b51a400;
                3'd4: coeff_a0 = 32'hbdf4ac80;
                default: coeff_a0 = 32'hbf030884;
            endcase
        end
    endfunction

    function automatic logic [31:0] coeff_a1(input logic [2:0] seg);
        begin
            case (seg)
                3'd0: coeff_a1 = 32'hbd557000;
                3'd1: coeff_a1 = 32'hbe2ae400;
                3'd2: coeff_a1 = 32'h3e679c00;
                3'd3: coeff_a1 = 32'h3f000300;
                3'd4: coeff_a1 = 32'h3f447200;
                default: coeff_a1 = 32'h3f950080;
            endcase
        end
    endfunction

    function automatic logic [31:0] coeff_a2(input logic [2:0] seg);
        begin
            case (seg)
                3'd0: coeff_a2 = 32'hbb580000;
                3'd1: coeff_a2 = 32'hbc650000;
                3'd2: coeff_a2 = 32'h3dabc000;
                3'd3: coeff_a2 = 32'h3e686000;
                3'd4: coeff_a2 = 32'h3db08000;
                default: coeff_a2 = 32'hbc5f0000;
            endcase
        end
    endfunction

    logic stage0_valid;
    logic stage1_valid;
    logic stage2_valid;
    logic stage0_ready;
    logic stage1_ready;
    logic stage2_ready;

    logic [NUM_LANES-1:0][31:0] x_q0;
    logic [NUM_LANES-1:0][31:0] a0_q0;
    logic [NUM_LANES-1:0][31:0] a1_q0;
    logic [NUM_LANES-1:0][31:0] a2_q0;
    logic [NUM_LANES-1:0][31:0] x_q1;
    logic [NUM_LANES-1:0][31:0] a0_q1;
    logic [NUM_LANES-1:0][31:0] t0_q1;
    logic [NUM_LANES-1:0][31:0] y_q2;

    logic [NUM_LANES-1:0][31:0] stage0_mul;
    logic [NUM_LANES-1:0][31:0] stage0_add;
    logic [NUM_LANES-1:0][31:0] stage1_mul;
    logic [NUM_LANES-1:0][31:0] stage1_add;

    assign stage2_ready = !stage2_valid || ready_i;
    assign stage1_ready = !stage1_valid || stage2_ready;
    assign stage0_ready = !stage0_valid || stage1_ready;
    assign ready_o      = stage0_ready;
    assign valid_o      = stage2_valid;
    assign busy_o       = stage0_valid || stage1_valid || stage2_valid;
    assign data_o       = y_q2;

    for (genvar lane = 0; lane < NUM_LANES; lane++) begin : gen_silu_fp32_lane
        fp_mul #(
            .FpFormat_a  (fpnew_pkg_snax::FP32),
            .FpFormat_b  (fpnew_pkg_snax::FP32),
            .FpFormat_out(fpnew_pkg_snax::FP32)
        ) i_stage0_mul (
            .operand_a_i(a2_q0[lane]),
            .operand_b_i(x_q0[lane]),
            .result_o   (stage0_mul[lane])
        );

        fp_add #(
            .FpFormat_a  (fpnew_pkg_snax::FP32),
            .FpFormat_b  (fpnew_pkg_snax::FP32),
            .FpFormat_out(fpnew_pkg_snax::FP32)
        ) i_stage0_add (
            .operand_a_i(stage0_mul[lane]),
            .operand_b_i(a1_q0[lane]),
            .result_o   (stage0_add[lane])
        );

        fp_mul #(
            .FpFormat_a  (fpnew_pkg_snax::FP32),
            .FpFormat_b  (fpnew_pkg_snax::FP32),
            .FpFormat_out(fpnew_pkg_snax::FP32)
        ) i_stage1_mul (
            .operand_a_i(t0_q1[lane]),
            .operand_b_i(x_q1[lane]),
            .result_o   (stage1_mul[lane])
        );

        fp_add #(
            .FpFormat_a  (fpnew_pkg_snax::FP32),
            .FpFormat_b  (fpnew_pkg_snax::FP32),
            .FpFormat_out(fpnew_pkg_snax::FP32)
        ) i_stage1_add (
            .operand_a_i(stage1_mul[lane]),
            .operand_b_i(a0_q1[lane]),
            .result_o   (stage1_add[lane])
        );
    end

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            stage0_valid <= 1'b0;
            stage1_valid <= 1'b0;
            stage2_valid <= 1'b0;
        end else begin
            if (stage0_ready) begin
                stage0_valid <= valid_i;
                if (valid_i) begin
                    for (int lane = 0; lane < NUM_LANES; lane++) begin
                        x_q0[lane]  <= data_i[lane];
                        a0_q0[lane] <= coeff_a0(segment_index(data_i[lane]));
                        a1_q0[lane] <= coeff_a1(segment_index(data_i[lane]));
                        a2_q0[lane] <= coeff_a2(segment_index(data_i[lane]));
                    end
                end
            end
            if (stage1_ready) begin
                stage1_valid <= stage0_valid;
                if (stage0_valid) begin
                    t0_q1 <= stage0_add;
                    x_q1  <= x_q0;
                    a0_q1 <= a0_q0;
                end
            end
            if (stage2_ready) begin
                stage2_valid <= stage1_valid;
                if (stage1_valid)
                    y_q2 <= stage1_add;
            end
        end
    end

endmodule

module elem_mul_fp32_multilane #(
    parameter int unsigned NUM_LANES = 4
) (
    input  logic                              clk_i,
    input  logic                              rst_ni,
    input  logic [NUM_LANES-1:0][31:0]        data_i_0,
    input  logic                              valid_i_0,
    output logic                              ready_o_0,
    input  logic [NUM_LANES-1:0][31:0]        data_i_1,
    input  logic                              valid_i_1,
    output logic                              ready_o_1,
    output logic [NUM_LANES-1:0][31:0]        data_o,
    output logic                              valid_o,
    output logic                              busy_o,
    input  logic                              ready_i
);

    logic stage_ready;
    logic [NUM_LANES-1:0][31:0] product;

    assign stage_ready = !valid_o || ready_i;
    assign ready_o_0   = stage_ready && valid_i_1;
    assign ready_o_1   = stage_ready && valid_i_0;
    assign busy_o      = valid_o;

    for (genvar lane = 0; lane < NUM_LANES; lane++) begin : gen_elem_mul_fp32_lane
        fp_mul #(
            .FpFormat_a  (fpnew_pkg_snax::FP32),
            .FpFormat_b  (fpnew_pkg_snax::FP32),
            .FpFormat_out(fpnew_pkg_snax::FP32)
        ) i_fp32_mul (
            .operand_a_i(data_i_0[lane]),
            .operand_b_i(data_i_1[lane]),
            .result_o   (product[lane])
        );
    end

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            valid_o <= 1'b0;
        end else if (stage_ready) begin
            valid_o <= valid_i_0 && valid_i_1;
            if (valid_i_0 && valid_i_1)
                data_o <= product;
        end
    end

endmodule

module fp32_to_fp16_multilane #(
    parameter int unsigned NUM_LANES = 4
) (
    input  logic                              clk_i,
    input  logic                              rst_ni,
    input  logic [NUM_LANES-1:0][31:0]        data_i,
    input  logic                              valid_i,
    output logic                              ready_o,
    output logic [NUM_LANES-1:0][15:0]        data_o,
    output logic                              valid_o,
    output logic                              busy_o,
    input  logic                              ready_i
);

    logic [NUM_LANES-1:0][15:0] narrowed;

    assign ready_o = !valid_o || ready_i;
    assign busy_o  = valid_o;

    for (genvar lane = 0; lane < NUM_LANES; lane++) begin : gen_fp32_to_fp16_lane
        fp_mul #(
            .FpFormat_a  (fpnew_pkg_snax::FP32),
            .FpFormat_b  (fpnew_pkg_snax::FP32),
            .FpFormat_out(fpnew_pkg_snax::FP16)
        ) i_fp32_to_fp16 (
            .operand_a_i(data_i[lane]),
            .operand_b_i(32'h3f800000),
            .result_o   (narrowed[lane])
        );
    end

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            valid_o <= 1'b0;
        end else if (ready_o) begin
            valid_o <= valid_i;
            if (valid_i)
                data_o <= narrowed;
        end
    end

endmodule
