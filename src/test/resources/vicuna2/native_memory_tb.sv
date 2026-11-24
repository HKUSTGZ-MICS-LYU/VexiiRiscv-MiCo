`timescale 1ns/1ps
module native_memory_tb;
  parameter bit ASYNC_RESET=0;
  logic clk_i=0,rst_ni=1,issue_valid_i=0,issue_ready_o,issue_accept_o;
  logic [31:0] issue_instr_i=0,issue_rs1_i=0;
  logic [2:0] issue_id_i=0,commit_id_i=0;
  logic commit_valid_i=0,result_ready_i=0,result_valid_o;
  logic [2:0] result_id_o;
  logic [31:0] result_data_o;
  logic [4:0] result_rd_o;
  logic result_we_o,result_exc_o;
  logic [5:0] result_exccode_o;
  logic obi_req_o,obi_we_o,obi_rvalid_i=0,obi_err_i=0;
  logic [31:0] obi_addr_o,obi_wdata_o,obi_rdata_i=0;
  logic [3:0] obi_be_o;
  logic busy_o,rf_pending_o;
  logic [7:0] active_ids_o;
  Vicuna2CoreWrapper #(.ASYNC_RESET(ASYNC_RESET)) dut(
    .clk_i,.rst_ni,.issue_valid_i,.issue_ready_o,.issue_accept_o,.issue_instr_i,
    .issue_mode_i(2'b11),.issue_id_i,.issue_rs1_i,.issue_rs2_i(32'b0),.issue_rs_valid_i(2'b11),
    .commit_valid_i,.commit_id_i,.commit_kill_i(1'b0),
    .result_valid_o,.result_ready_i,.result_id_o,.result_data_o,.result_rd_o,.result_we_o,.result_exc_o,.result_exccode_o,
    .obi_req_o,.obi_gnt_i(1'b1),.obi_addr_o,.obi_we_o,.obi_be_o,.obi_wdata_o,
    .obi_rvalid_i,.obi_rdata_i,.obi_err_i,
    .csr_vstart_i(32'b0),.csr_vstart_set_i(1'b0),
    .csr_vxrm_i(2'b0),.csr_vxrm_set_i(1'b0),.csr_vxsat_i(1'b0),.csr_vxsat_set_i(1'b0),
    .busy_o,.rf_pending_o,.active_ids_o
  );
  logic [31:0] memory[0:255];
  logic [31:0] response_data[0:31];
  bit response_error[0:31];
  int response_due[0:31];
  int head=0,tail=0,pending=0,cycle=0,grants=0,responses=0;
  // Every grant (stores too) receives a delayed, ordered response. Errors at
  // 0x300/0x304 are injected on the only beat of their instruction.
  task automatic tick;
    #1; cycle++;
    obi_rvalid_i=0; obi_err_i=0;
    if(pending && response_due[head]<=cycle) begin
      obi_rvalid_i=1; obi_rdata_i=response_data[head]; obi_err_i=response_error[head];
      head=(head+1)%32; pending--; responses++;
    end
    #1;
    if(obi_req_o && rst_ni) begin
      if(pending>=31) $fatal(1,"test response queue overflow");
      if(obi_addr_o[31:10]!=0) $fatal(1,"unexpected OBI address %h",obi_addr_o);
      response_data[tail]=memory[obi_addr_o[9:2]];
      response_error[tail]=(obi_addr_o==32'h300 || obi_addr_o==32'h304);
      response_due[tail]=cycle+7;
      if(obi_we_o) begin
        for(int lane=0;lane<4;lane++)
          if(obi_be_o[lane]) memory[obi_addr_o[9:2]][lane*8+:8]=obi_wdata_o[lane*8+:8];
      end
      tail=(tail+1)%32; pending++; grants++;
    end
    #3; clk_i=1; #5; clk_i=0; #1;
  endtask
  task automatic issue(input logic[31:0] insn,input logic[2:0] id,input logic[31:0] rs1);
    issue_instr_i=insn; issue_id_i=id; issue_rs1_i=rs1; issue_valid_i=1; #1;
    for(int n=0; !issue_ready_o && n<500;n++) tick();
    if(!issue_ready_o || !issue_accept_o) $fatal(1,"native memory instruction rejected %h",insn);
    tick(); issue_valid_i=0;
    commit_id_i=id; commit_valid_i=1; tick(); commit_valid_i=0;
  endtask
  task automatic result_check(input logic[2:0] id,input bit exc,input logic[5:0] code,
                              input bit we,input logic[31:0] data);
    for(int n=0;!result_valid_o && n<1000;n++) tick();
    if(!result_valid_o || result_id_o!=id || result_exc_o!=exc || result_we_o!=we ||
       (exc && result_exccode_o!=code) || (we && result_data_o!=data))
      $fatal(1,"bad native memory result id=%d exc=%b code=%h data=%h",result_id_o,result_exc_o,result_exccode_o,result_data_o);
    if(pending) $fatal(1,"memory completion before all OBI responses");
    repeat(4) begin tick(); if(!result_valid_o || result_id_o!=id || result_exc_o!=exc) $fatal(1,"unstable result"); end
    result_ready_i=1; tick(); result_ready_i=0;
    for(int n=0;busy_o && n<1000;n++) tick();
    if(busy_o || pending || rf_pending_o || active_ids_o) $fatal(1,"native memory did not drain");
  endtask
  initial begin
    for(int i=0;i<256;i++) memory[i]=32'h12345000+32'(i-64);
    rst_ni=0;repeat(3)tick();rst_ni=1;repeat(5)tick();
    issue(32'h0100f2d7,0,4);result_check(0,0,0,1,4);
    // vle32.v v1,(x1); extract first element; vse32.v v1,(x1).
    issue(32'h0200e087,1,32'h100);result_check(1,0,0,0,0);
    issue(32'h42102357,2,0);result_check(2,0,0,1,32'h12345000);
    issue(32'h0200e0a7,3,32'h200);result_check(3,0,0,0,0);
    for(int i=0;i<4;i++) if(memory[128+i]!=memory[64+i]) $fatal(1,"store data mismatch %d",i);
    issue(32'h0100f2d7,0,1);result_check(0,0,0,1,1);
    issue(32'h0200e087,1,32'h300);result_check(1,1,6'h05,0,0);
    issue(32'h0200e087,2,32'h100);result_check(2,0,0,0,0);
    issue(32'h0200e0a7,3,32'h304);result_check(3,1,6'h07,0,0);
    if(grants!=responses || grants<11) $fatal(1,"OBI accounting incomplete grants=%d responses=%d",grants,responses);
    $display("PASS native memory reset=%0d vector-load/store/last-error/OBI-drain",ASYNC_RESET);
    $finish;
  end
  initial begin #2000000;$fatal(1,"timeout");end
endmodule
