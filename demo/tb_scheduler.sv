// SPDX-License-Identifier: SHL-0.51
// Exercise the actual MMIO register port.
module tb_scheduler;
  logic clk_i = 0, rst_ni = 0;
  moe_scheduler_default_reg_req_t reg_req_i;
  moe_scheduler_default_reg_rsp_t reg_rsp_o;
  moe_scheduler_reg_wrapper dut (.*);
  always #5 clk_i = ~clk_i;

  task automatic transfer(input bit wr, input logic [6:0] addr,
                          input logic [63:0] wdata, output logic [63:0] rdata);
    reg_req_i = '{addr:48'(addr), write:wr, wdata:wdata, wstrb:8'hff, valid:1'b1};
    // Sample before the accepting rising edge. EVENT_WAIT and TASK_STREAM
    // are blocking reads and a successful TASK_STREAM read pops the FIFO.
    #1;
    while (!reg_rsp_o.ready) begin
      @(negedge clk_i);
      #1;
    end
    if (reg_rsp_o.error) $fatal(1, "MMIO error at offset %h", addr);
    rdata = reg_rsp_o.rdata;
    @(negedge clk_i);
    reg_req_i = '0;
    @(negedge clk_i);
  endtask

  task automatic put(input logic [6:0] addr, input logic [63:0] data);
    logic [63:0] unused;
    transfer(1, addr, data, unused);
  endtask

  initial begin
    repeat (100000) @(posedge clk_i);
    $fatal(1, "scheduler simulation timed out");
  end

  initial begin
    int fd, out;
    logic [63:0] agg, window0, window1, status, data;
    reg_req_i = '0;
    repeat (5) @(negedge clk_i);
    rst_ni = 1;
    fd = $fopen("build/window.txt", "r");
    out = $fopen("build/tasks.txt", "w");
    if (fd == 0 || out == 0) $fatal(1, "cannot open scheduler files");
    if ($fscanf(fd, "%h %h %h", agg, window0, window1) != 3)
      $fatal(1, "invalid initial window");
    $fclose(fd);
    put(7'h00, 64'h88080);  // eight active experts, both weight caches empty
    put(7'h38, agg);
    put(7'h08, window0);
    put(7'h10, window1);     // last write starts the scheduler
    do begin
      transfer(0, 7'h28, 0, status);
      if (status[1] || status[11:8] > 8)
        $fatal(1, "unexpected refill or invalid FIFO count");
      repeat (int'(status[11:8])) begin
        transfer(0, 7'h30, 0, data);
        $fdisplay(out, "%016h", data);
      end
    end while (!status[0]);
    $fclose(out);
    $finish;
  end
endmodule
