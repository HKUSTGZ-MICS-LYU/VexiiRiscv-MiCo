`timescale 1ns/1ps
module native_core_tb;
  parameter bit ASYNC_RESET = 0;
  parameter bit BUFFERED_RF = 0;
  logic clk_i=0, rst_ni=1;
  logic issue_valid_i=0, issue_ready_o, issue_accept_o;
  logic [31:0] issue_instr_i=0, issue_rs1_i=0, issue_rs2_i=0;
  logic [2:0] issue_id_i=0, commit_id_i=0;
  logic commit_valid_i=0, commit_kill_i=0;
  logic result_valid_o, result_ready_i=0;
  logic [2:0] result_id_o;
  logic [31:0] result_data_o;
  logic [4:0] result_rd_o;
  logic result_we_o, result_exc_o;
  logic [5:0] result_exccode_o;
  logic obi_req_o, obi_we_o, busy_o, rf_pending_o;
  logic [7:0] active_ids_o;
  logic [31:0] csr_vtype_o, csr_vl_o, csr_vstart_o;
  logic [31:0] csr_vstart_i=0;
  logic csr_vstart_set_i=0, csr_vxrm_set_i=0, csr_vxsat_set_i=0;
  logic [1:0] csr_vxrm_i=0, csr_vxrm_o;
  logic csr_vxsat_i=0, csr_vxsat_o;
  Vicuna2CoreWrapper #(.ASYNC_RESET(ASYNC_RESET)) dut (
    .clk_i, .rst_ni, .issue_valid_i, .issue_ready_o, .issue_accept_o,
    .issue_instr_i, .issue_mode_i(2'b11), .issue_id_i,
    .issue_rs1_i, .issue_rs2_i, .issue_rs_valid_i(2'b11),
    .commit_valid_i, .commit_id_i, .commit_kill_i,
    .result_valid_o, .result_ready_i, .result_id_o, .result_data_o,
    .result_rd_o, .result_we_o, .result_exc_o, .result_exccode_o,
    .obi_req_o, .obi_gnt_i(1'b0), .obi_we_o,
    .obi_rvalid_i(1'b0), .obi_rdata_i(32'b0), .obi_err_i(1'b0),
    .csr_vtype_o, .csr_vl_o, .csr_vstart_o, .csr_vstart_i, .csr_vstart_set_i,
    .csr_vxrm_o, .csr_vxrm_i, .csr_vxrm_set_i,
    .csr_vxsat_o, .csr_vxsat_i, .csr_vxsat_set_i,
    .busy_o, .active_ids_o, .rf_pending_o
  );
  bit observed_rf_tail=0;
  task automatic tick;
    #5; clk_i=1; #5; clk_i=0; #1;
    if (BUFFERED_RF && (|dut.core.vregfile_wr_en_q) && !active_ids_o &&
        !(|dut.core.pend_vreg_wr_map)) begin
      observed_rf_tail=1;
      if (!busy_o || !rf_pending_o) $fatal(1,"RF tail was hidden from host");
    end
    if (rf_pending_o && !busy_o) $fatal(1,"RF pending without busy");
    if (obi_req_o) $fatal(1,"Unexpected memory request");
  endtask
  task automatic reset_core;
    rst_ni=0; repeat(3) tick(); rst_ni=1; repeat(4) tick();
    if (busy_o || active_ids_o || rf_pending_o || result_valid_o ||
        csr_vstart_o || csr_vxrm_o || csr_vxsat_o || !csr_vtype_o[31])
      $fatal(1,"reset did not clear native state");
  endtask
  task automatic issue(input logic[31:0] insn, input logic[2:0] id, input logic[31:0] rs1);
    issue_instr_i=insn; issue_id_i=id; issue_rs1_i=rs1; issue_valid_i=1;
    #1;
    for(int n=0; !issue_ready_o && n<300; n++) tick();
    if (!issue_ready_o || !issue_accept_o) $fatal(1,"instruction not accepted %h",insn);
    tick(); issue_valid_i=0; #1;
    if (!active_ids_o[id] || !busy_o) $fatal(1,"accepted ID missing");
  endtask
  task automatic commit(input logic[2:0] id, input bit kill);
    commit_id_i=id; commit_kill_i=kill; commit_valid_i=1;
    tick(); commit_valid_i=0; commit_kill_i=0; #1;
  endtask
  task automatic result_check(input logic[2:0] id, input bit we,
                              input logic[4:0] rd, input logic[31:0] data);
    logic [47:0] saved;
    for(int n=0; !result_valid_o && n<500; n++) tick();
    if (!result_valid_o || result_id_o!=id || result_we_o!=we || result_exc_o ||
        (we && (result_rd_o!=rd || result_data_o!=data)))
      $fatal(1,"bad result id=%d data=%h rd=%d we=%b exc=%b",result_id_o,result_data_o,result_rd_o,result_we_o,result_exc_o);
    saved={result_id_o,result_data_o,result_rd_o,result_we_o,result_exc_o,result_exccode_o};
    repeat(7) begin
      tick();
      if (!result_valid_o || saved!={result_id_o,result_data_o,result_rd_o,result_we_o,result_exc_o,result_exccode_o})
        $fatal(1,"result changed under backpressure");
    end
    result_ready_i=1; tick(); result_ready_i=0; tick();
    if (result_valid_o) $fatal(1,"duplicate result");
  endtask
  task automatic idle;
    for(int n=0; busy_o && n<600; n++) tick();
    if (busy_o || active_ids_o || rf_pending_o) $fatal(1,"native failed to drain");
  endtask
  initial begin
    reset_core();
    commit(7,0); repeat(6) tick();
    if (result_valid_o || busy_o) $fatal(1,"unowned commit produced work");
    csr_vstart_i=9; csr_vstart_set_i=1;
    csr_vxrm_i=3; csr_vxrm_set_i=1;
    csr_vxsat_i=1; csr_vxsat_set_i=1; tick();
    csr_vstart_set_i=0; csr_vxrm_set_i=0; csr_vxsat_set_i=0;
    if(csr_vstart_o!=9 || csr_vxrm_o!=3 || !csr_vxsat_o) $fatal(1,"CSR sideband set failed");
    // vsetvli x5,x1,e32,m1 ; rs1=4 (host commit follows acceptance).
    issue(32'h0100f2d7,0,4); commit(0,0);
    result_check(0,1,5,4); idle();
    if(csr_vstart_o!=0 || csr_vl_o!=4 || csr_vxrm_o!=3 || !csr_vxsat_o)
      $fatal(1,"vset CSR update failed");
    // vmv.v.i v1,3: kill must not leave an empty-result FIFO entry.
    issue(32'h5e01b0d7,1,0); commit(1,1); idle();
    repeat(6) tick(); if(result_valid_o) $fatal(1,"kill produced a result");
    issue(32'h5e01b0d7,1,0); commit(1,0);
    // Duplicate and foreign commits must not create phantom result IDs.
    commit(1,0); commit(7,0);
    result_check(1,0,0,0); idle();
    // vmv.x.s x6,v1 confirms the previous RF write has landed.
    issue(32'h42102357,2,0); commit(2,0);
    result_check(2,1,6,3); idle();
    // Reset while a committed scalar result is being backpressured.
    issue(32'h0100f2d7,3,2); commit(3,0);
    for(int n=0; !result_valid_o && n<100; n++) tick();
    if(!result_valid_o) $fatal(1,"no result before reset");
    reset_core(); commit(3,0); repeat(5) tick();
    if(result_valid_o || busy_o) $fatal(1,"stale result after reset");
    // Check the real divider, then reset it while a later operation is in flight.
    issue(32'h0100f2d7,0,4); commit(0,0); result_check(0,1,5,4); idle();
    issue(32'h5e01b0d7,1,0); commit(1,0); result_check(1,0,0,0); idle();
    issue(32'h8210a157,1,0); commit(1,0); result_check(1,0,0,0); idle();
    issue(32'h42202357,2,0); commit(2,0); result_check(2,1,6,1); idle();
    issue(32'h8210a157,1,0); commit(1,0); repeat(5) tick(); reset_core();
    if (BUFFERED_RF && !observed_rf_tail) $fatal(1,"test did not exercise final RF tail");
    $display("PASS native core reset=%0d buffered_rf=%0d CSR/kill/owned/result/RF/div-reset",ASYNC_RESET,BUFFERED_RF);
    $finish;
  end
  initial begin #1000000; $fatal(1,"timeout"); end
endmodule
