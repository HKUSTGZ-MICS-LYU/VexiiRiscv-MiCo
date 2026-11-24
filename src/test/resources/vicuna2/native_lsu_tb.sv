`timescale 1ns/1ps
module native_lsu_tb;
  import vproc_pkg::*;
  parameter bit ASYNC_RESET = 0;
  logic clk_i=0, rst_n=1;
  wire async_rst_ni=ASYNC_RESET ? rst_n : 1'b1;
  wire sync_rst_ni=ASYNC_RESET ? 1'b1 : rst_n;
  typedef struct packed {
    logic state_req_valid_q, state_req_valid_d, first_cycle, last_cycle;
    logic [2:0] id;
    op_mode_lsu mode;
    logic [1:0] vl_part;
    logic vl_part_0, last_vl_part;
    logic [4:0] res_vaddr;
    logic res_store, res_shift;
    logic [0:0] suppressed;
    logic exc;
    logic [5:0] exccode, vreg_idx;
    logic [0:0][31:0] req_addr_q, wdata_buf_q;
    logic [0:0][3:0] wmask_buf_q, vmsk_tmp_q;
    logic [2:0] field_init_count;
    logic [0:0][2:0] field_counter;
    logic [0:0][1:0] mem_req_vl_part;
    logic [0:0] mem_req_vl_part_0, mem_req_valid;
    logic field_done;
  } req_t;
  req_t req='0, rstate;
  instr_state [7:0] states;
  logic req_ready, data_valid, done_valid, done_ready=0, done_exc;
  logic [2:0] done_id;
  logic [5:0] done_code;
  logic load_busy, store_busy;
  localparam obi_pkg::obi_cfg_t CFG=obi_pkg::obi_default_cfg(32,32,1,obi_pkg::ObiMinimalOptionalConfig);
  OBI_BUS #(.OBI_CFG(CFG)) bus[0:0]();
  logic grant_enable=1, response=0, response_error=0;
  // OBI permits grant to remain asserted even without a request.
  assign bus[0].gnt=grant_enable;
  assign bus[0].rvalid=response;
  assign bus[0].rdata=32'h12345678;
  assign bus[0].err=response_error;
  vproc_lsu_extension #(.LSU_STATE_RED_T(req_t), .VLSU_QUEUE_SZ(4),
    .PORT_QUEUE_DEPTH(2), .MEM_PORTS(1), .BUF_RDATA(1), .DONT_CARE_ZERO(1)) dut (
    .clk_i, .async_rst_ni, .sync_rst_ni, .vreg_pend_rd_i(32'b0),
    .state_req_red_i(req), .state_req_ready_o(req_ready),
    .state_rdata_valid_o(data_valid), .state_rdata_o(rstate),
    .instr_state_i(states), .trans_complete_valid_o(done_valid),
    .trans_complete_ready_i(done_ready), .trans_complete_id_o(done_id),
    .trans_complete_exc_o(done_exc), .trans_complete_exccode_o(done_code),
    .obi_bus(bus), .fsm_load_o(load_busy), .fsm_store_o(store_busy)
  );
  int grants=0;
  bit load_error_seen=0;
  task automatic tick;
    #4;
    if(bus[0].req && bus[0].gnt) grants++;
    clk_i=1; #5; clk_i=0; #1;
    if(data_valid && !rstate.mode.store && rstate.exc) load_error_seen=1;
  endtask
  task automatic reset_lsu;
    req='0; response=0; done_ready=0;
    rst_n=0; repeat(3) tick(); rst_n=1; repeat(3) tick();
    if(done_valid || load_busy || store_busy || bus[0].req) $fatal(1,"LSU reset failed");
    grants=0; load_error_seen=0;
  endtask
  task automatic request(input bit store, input logic[2:0] id, input bit first, input bit last);
    req='0;
    req.state_req_valid_q=1; req.state_req_valid_d=1;
    req.first_cycle=first; req.last_cycle=last; req.id=id;
    req.mode.store=store; req.mode.eew=VSEW_32; req.mode.stride=LSU_UNITSTRIDE;
    req.req_addr_q[0]=32'h1000 + 32'(grants*4);
    req.wdata_buf_q[0]=32'hcafebabe;
    req.wmask_buf_q[0]=4'hf; req.vmsk_tmp_q[0]=4'hf;
    req.mem_req_valid[0]=1; req.res_store=!store; req.res_vaddr=1;
    req.suppressed[0]=(states[id]==INSTR_KILLED);
    #1;
    for(int n=0; !req_ready && n<100; n++) tick();
    if(!req_ready) $fatal(1,"LSU input stalled");
    tick(); req='0; #1;
  endtask
  task automatic wait_grants(input int expected);
    for(int n=0; grants<expected && n<100; n++) tick();
    if(grants!=expected) $fatal(1,"wrong grant count got=%d expected=%d",grants,expected);
  endtask
  task automatic respond(input bit error);
    response=1; response_error=error; tick(); response=0; response_error=0; #1;
  endtask
  task automatic completion(input logic[2:0] id, input bit exc, input logic[5:0] code);
    for(int n=0; !done_valid && n<100; n++) tick();
    if(!done_valid || done_id!=id || done_exc!=exc || (exc && done_code!=code))
      $fatal(1,"bad LSU completion id=%d exc=%b code=%h",done_id,done_exc,done_code);
    repeat(5) begin
      tick();
      if(!done_valid || done_id!=id || done_exc!=exc || (exc && done_code!=code))
        $fatal(1,"unstable LSU completion");
    end
    done_ready=1; tick(); done_ready=0; repeat(3) tick();
    if(done_valid || load_busy || store_busy) $fatal(1,"duplicate or undrained completion");
  endtask
  initial begin
    states='{default:INSTR_COMMITTED};
    reset_lsu();
    // A single/last response error must reach load data and completion.
    request(0,1,1,1); wait_grants(1);
    repeat(4) begin tick(); if(done_valid) $fatal(1,"load completed before response"); end
    respond(1); completion(1,1,6'h05);
    if(!load_error_seen) $fatal(1,"only-beat error missing from load data");
    // Per-instruction error state must clear without a global reset.
    request(0,2,1,1); wait_grants(2); respond(0); completion(2,0,0);
    // Two-beat store: first response is insufficient, final error is retained.
    request(1,3,1,0); request(1,3,0,1); wait_grants(4);
    repeat(4) begin tick(); if(done_valid) $fatal(1,"store completed before writes responded"); end
    respond(0);
    repeat(4) begin tick(); if(done_valid) $fatal(1,"store ignored last outstanding write"); end
    respond(1); completion(3,1,6'h07);
    request(1,4,1,1); wait_grants(5); respond(0); completion(4,0,0);
    // Reset a buffered erroneous completion and then run cleanly again.
    request(0,5,1,1); wait_grants(6); respond(1);
    for(int n=0; !done_valid && n<100; n++) tick();
    if(!done_valid) $fatal(1,"missing pre-reset completion");
    reset_lsu();
    request(0,6,1,1); wait_grants(1); respond(0); completion(6,0,0);
    // Fill the completion queue, then hold a third completion in the FSM.
    reset_lsu();
    request(1,1,1,1); wait_grants(1); respond(0); repeat(5) tick();
    request(1,2,1,1); wait_grants(2); respond(1); repeat(5) tick();
    request(1,3,1,1); wait_grants(3); respond(0); repeat(6) tick();
    if(!store_busy || !done_valid || done_id!=1) $fatal(1,"completion queue did not backpressure FSM");
    for(int id=1; id<=3; id++) begin
      for(int n=0; !done_valid && n<100; n++) tick();
      if(!done_valid || done_id!=3'(id) || done_exc!=(id==2)) $fatal(1,"lost queued completion");
      if(id==2 && done_code!=6'h07) $fatal(1,"lost queued store error");
      done_ready=1; tick(); done_ready=0; tick();
    end
    repeat(4) tick();
    if(done_valid || store_busy) $fatal(1,"completion queue failed to drain");
    // Mirror the upstream killed-request suppress flag: no bus request and no
    // completion source entry may survive a killed load or store.
    reset_lsu(); states[7]=INSTR_KILLED;
    request(0,7,1,1); repeat(10) tick();
    if(grants || done_valid || load_busy) $fatal(1,"killed load polluted completion");
    request(1,7,1,1); repeat(10) tick();
    if(grants || done_valid || store_busy) $fatal(1,"killed store polluted completion");
    states[7]=INSTR_COMMITTED;
    request(0,7,1,1); wait_grants(1); respond(0); completion(7,0,0);
    $display("PASS native LSU reset=%0d only/last-error/store-response/per-instr-clear/full-queue/kill",ASYNC_RESET);
    $finish;
  end
  initial begin #1000000; $fatal(1,"timeout"); end
endmodule
