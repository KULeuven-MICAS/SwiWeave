// SPDX-License-Identifier: SHL-0.51
// Four-lane mode-0 pipeline with independently stalled gate and up streams.
module tb_swiglu;
  logic clk_i = 0, rst_ni = 0;
  always #5 clk_i = !clk_i;

  typedef logic [3:0][31:0] vec32_t;
  typedef logic [3:0][15:0] vec16_t;
  vec32_t gate, up, activated, product;
  vec16_t result;
  logic gate_valid, gate_ready, up_valid, up_ready, silu_valid, silu_ready;
  logic mul_valid, mul_ready, out_valid, out_ready;
  logic silu_busy, mul_busy, out_busy;

  silu_fp32_multilane silu (
    .clk_i, .rst_ni, .data_i(gate), .valid_i(gate_valid), .ready_o(gate_ready),
    .data_o(activated), .valid_o(silu_valid), .ready_i(silu_ready), .busy_o(silu_busy)
  );
  elem_mul_fp32_multilane mul (
    .clk_i, .rst_ni, .data_i_0(activated), .valid_i_0(silu_valid), .ready_o_0(silu_ready),
    .data_i_1(up), .valid_i_1(up_valid), .ready_o_1(up_ready),
    .data_o(product), .valid_o(mul_valid), .ready_i(mul_ready), .busy_o(mul_busy)
  );
  fp32_to_fp16_multilane narrow (
    .clk_i, .rst_ni, .data_i(product), .valid_i(mul_valid), .ready_o(mul_ready),
    .data_o(result), .valid_o(out_valid), .ready_i(out_ready), .busy_o(out_busy)
  );

  localparam int MaxBeats = 128;
  vec32_t gates[MaxBeats], ups[MaxBeats], silu_ref[MaxBeats], mul_ref[MaxBeats];
  vec16_t out_ref[MaxBeats];

  initial begin
    int fd, out, beats, sent, joined, narrowed, received, stalls, cycle;
    bit stalled, gate_fire, up_fire;
    fd = $fopen("build/swiglu/vectors.txt", "r");
    if (fd == 0) $fatal(1, "cannot open SwiGLU vectors");
    if ($fscanf(fd, "%d", beats) != 1 || beats < 1 || beats > MaxBeats)
      $fatal(1, "invalid SwiGLU vector count");
    for (int i = 0; i < beats; i++)
      if ($fscanf(fd, "%h %h %h %h %h", gates[i], ups[i], silu_ref[i],
                  mul_ref[i], out_ref[i]) != 5) $fatal(1, "invalid beat %0d", i);
    $fclose(fd);

    out = $fopen("build/swiglu/hidden.txt", "w");
    if (out == 0) $fatal(1, "cannot write hidden activations");
    gate_valid = 0;
    up_valid = 0;
    out_ready = 0;
    repeat (3) @(negedge clk_i);
    rst_ni = 1;
    sent = 0;
    joined = 0;
    narrowed = 0;
    received = 0;
    stalls = 0;
    cycle = 0;
    stalled = 0;
    while (received < beats) begin
      // Hold valid and data until accepted. Deassert ready for consecutive
      // cycles to fill the elastic stages and push back on the input.
      if (!gate_valid && sent < beats && cycle % 7 != 6) begin
        gate = gates[sent];
        gate_valid = 1;
      end
      if (!up_valid && joined < beats && cycle % 5 != 3) begin
        up = ups[joined];
        up_valid = 1;
      end
      out_ready = cycle % 9 < 5;
      @(posedge clk_i);
      if (stalled && !out_valid) $fatal(1, "dropped output during backpressure");
      if (silu_valid && (joined >= sent || activated !== silu_ref[joined]))
        $fatal(1, "SiLU beat %0d got %h expected %h", joined, activated, silu_ref[joined]);
      if (mul_valid && (narrowed >= joined || product !== mul_ref[narrowed]))
        $fatal(1, "mul beat %0d got %h expected %h", narrowed, product, mul_ref[narrowed]);
      if (out_valid && (received >= narrowed || result !== out_ref[received]))
        $fatal(1, "FP16 beat %0d got %h expected %h", received, result, out_ref[received]);
      stalled = out_valid && !out_ready;
      if (stalled) stalls++;
      gate_fire = gate_valid && gate_ready;
      up_fire = up_valid && up_ready;
      if (up_fire != (silu_valid && silu_ready))
        $fatal(1, "gate and up handshakes differ");
      if (out_valid && out_ready) begin
        $fdisplay(out, "%016h", result);
        received++;
      end
      if (mul_valid && mul_ready) narrowed++;
      if (up_fire) joined++;
      if (gate_fire) sent++;
      if (++cycle > 1000) $fatal(1, "SwiGLU pipeline timed out");
      @(negedge clk_i);
      if (gate_fire) gate_valid = 0;
      if (up_fire) up_valid = 0;
    end
    $fclose(out);
    if (silu_busy || mul_busy || out_busy || stalls == 0)
      $fatal(1, "pipeline failed to drain or saw no backpressure");
    $display("PASS SwiGLU lanes=4 beats=%0d values=%0d stalled_cycles=%0d",
             beats, 4 * beats, stalls);
    $finish;
  end
endmodule
