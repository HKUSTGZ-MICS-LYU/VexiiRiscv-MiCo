`timescale 1ns/1ps
module native_result_tb;
  parameter bit ASYNC_RESET=0;
  logic clk_i=0, rst_n=1;
  wire async_rst_ni=ASYNC_RESET ? rst_n : 1'b1;
  wire sync_rst_ni=ASYNC_RESET ? 1'b1 : rst_n;
  vproc_xif xif();
  logic commit_valid=0, lsu_valid=0, lsu_ready, lsu_exc=0;
  logic [2:0] lsu_id=0;
  logic [5:0] lsu_code=0;
  vproc_result #(.XIF_ID_W(3),.DONT_CARE_ZERO(1)) dut(
    .clk_i,.async_rst_ni,.sync_rst_ni,.result_commit_valid_i(commit_valid),
    .result_empty_valid_i(1'b0),.result_empty_id_i(3'b0),
    .result_lsu_valid_i(lsu_valid),.result_lsu_ready_o(lsu_ready),
    .result_lsu_id_i(lsu_id),.result_lsu_exc_i(lsu_exc),.result_lsu_exccode_i(lsu_code),
    .result_xreg_valid_i(1'b0),.result_xreg_id_i(3'b0),.result_xreg_addr_i(5'b0),.result_xreg_data_i(32'b0),
    .result_csr_valid_i(1'b0),.result_csr_id_i(3'b0),.result_csr_addr_i(5'b0),
    .result_csr_delayed_i(1'b0),.result_csr_data_i(32'b0),.result_csr_data_delayed_i(32'b0),
    .xif_result_if(xif),.xif_commit_if(xif)
  );
  task automatic tick; #5; clk_i=1; #5; clk_i=0; #1; endtask
  task automatic reset_result;
    rst_n=0; tick(); tick(); rst_n=1; tick();
    if(xif.result_valid) $fatal(1,"result survived reset");
  endtask
  initial begin
    xif.result_ready=1; xif.commit_valid=0; xif.commit='0;
    reset_result();
    // A source may finish before commit. Ready must not pop it without a commit head.
    lsu_valid=1; lsu_id=4; lsu_exc=1; lsu_code=6'h07;
    if(!lsu_ready) $fatal(1,"LSU source unexpectedly blocked");
    tick(); lsu_valid=0;
    repeat(5) begin tick(); if(xif.result_valid) $fatal(1,"result without commit"); end
    xif.result_ready=0; xif.commit.id=4; commit_valid=1; tick(); commit_valid=0;
    repeat(8) begin
      tick();
      if(!xif.result_valid || xif.result.id!=4 || !xif.result.exc || xif.result.exccode!=6'h07 || xif.result.we)
        $fatal(1,"LSU error payload missing or unstable while not ready");
    end
    xif.result_ready=1; tick(); tick();
    if(xif.result_valid) $fatal(1,"LSU result not popped exactly once");
    // Exercise reset with occupied commit and source FIFOs.
    xif.result_ready=0; lsu_id=2; lsu_valid=1; xif.commit.id=2; commit_valid=1;
    tick(); lsu_valid=0; commit_valid=0; tick(); reset_result();
    xif.result_ready=1; repeat(5) tick();
    if(xif.result_valid) $fatal(1,"ghost result after reset");
    $display("PASS native result reset=%0d early-source/LSU-payload/backpressure/reset",ASYNC_RESET);
    $finish;
  end
endmodule
