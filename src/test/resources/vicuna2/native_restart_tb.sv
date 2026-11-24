`timescale 1ns/1ps
// Directed restart RED probe, not architecture compliance. No internal RF access.
// A test-helper vstart=0 write is permitted ONLY after sampling native clear.
module native_restart_tb;
  parameter bit ASYNC_RESET=0;
  logic clk_i=0,rst_ni=1,issue_valid_i=0,issue_ready_o,issue_accept_o;
  logic [31:0] issue_instr_i=0,issue_rs1_i=0;
  logic [2:0] issue_id_i=0,commit_id_i=0;
  logic commit_valid_i=0,result_ready_i=0,result_valid_o;
  logic [2:0] result_id_o;
  logic [31:0] result_data_o;
  logic [4:0] result_rd_o;
  logic result_we_o,result_exc_o,result_err_o,result_dbg_o;
  logic [5:0] result_exccode_o;
  logic obi_req_o,obi_we_o,obi_rvalid_i=0;
  logic [31:0] obi_addr_o,obi_wdata_o,obi_rdata_i=0;
  logic [3:0] obi_be_o;
  logic busy_o,rf_pending_o,pending_load_o,pending_store_o;
  logic [7:0] active_ids_o;
  logic [31:0] csr_vl_o,csr_vtype_o,csr_vstart_o,csr_vstart_i=0;
  logic csr_vstart_set_i=0;
  Vicuna2CoreWrapper #(.ASYNC_RESET(ASYNC_RESET)) dut(
    .clk_i,.rst_ni,.issue_valid_i,.issue_ready_o,.issue_accept_o,.issue_instr_i,
    .issue_mode_i(2'b11),.issue_id_i,.issue_rs1_i,.issue_rs2_i(32'b0),.issue_rs_valid_i(2'b11),
    .commit_valid_i,.commit_id_i,.commit_kill_i(1'b0),
    .result_valid_o,.result_ready_i,.result_id_o,.result_data_o,.result_rd_o,
    .result_we_o,.result_exc_o,.result_exccode_o,.result_err_o,.result_dbg_o,
    .obi_req_o,.obi_gnt_i(1'b1),.obi_addr_o,.obi_we_o,.obi_be_o,.obi_wdata_o,
    .obi_rvalid_i,.obi_rdata_i,.obi_err_i(1'b0),
    .csr_vstart_i,.csr_vstart_set_i,.csr_vstart_o,
    .csr_vxrm_i(2'b0),.csr_vxrm_set_i(1'b0),.csr_vxsat_i(1'b0),.csr_vxsat_set_i(1'b0),
    .csr_vl_o,.csr_vtype_o,.busy_o,.rf_pending_o,.active_ids_o,.pending_load_o,.pending_store_o
  );
  logic [31:0] memory[0:511],response_data[0:31];
  logic [31:0] canary[4]='{32'h11223344,32'h55667788,32'h99aabbcc,32'hddeeff00};
  logic [31:0] replacement[4]='{32'ha1a2a3a4,32'hb1b2b3b4,32'hc1c2c3c4,32'hd1d2d3d4};
  int response_due[0:31];
  int head=0,tail=0,pending=0,cycle=0,grants=0,responses=0;
  int positive_checks=0,feature_checks=0,feature_failures=0;
  int helper_vstart_writes=0,before_load_grants,restart_load_grants;
  logic [31:0] observed_native_vstart,last_result_data;
  string phase="reset";

  // One timing service, as in native_saturation_tb: tasks only wait for edges.
  // Every OBI grant, including stores, receives a delayed ordered response.
  always begin
    #1;cycle++;obi_rvalid_i=0;
    if(pending && response_due[head]<=cycle) begin
      obi_rvalid_i=1;obi_rdata_i=response_data[head];
      head=(head+1)%32;pending--;responses++;
    end
    #1;
    if(obi_req_o && rst_ni) begin
      if(pending>=31 || obi_addr_o>=2048 || obi_addr_o[1:0]!=0)
        $fatal(1,"RESTART_HARNESS_ERROR bad OBI address/queue phase=%s",phase);
      response_data[tail]=memory[obi_addr_o[10:2]];
      response_due[tail]=cycle+5;
      if(obi_we_o) for(int lane=0;lane<4;lane++)
        if(obi_be_o[lane]) memory[obi_addr_o[10:2]][lane*8+:8]=obi_wdata_o[lane*8+:8];
      if($test$plusargs("trace"))
        $display("RESTART_OBI phase=%s addr=%08h store=%0d be=%h data=%08h",phase,obi_addr_o,obi_we_o,obi_be_o,obi_wdata_o);
      tail=(tail+1)%32;pending++;grants++;
    end
    #3;clk_i=1;#5;clk_i=0;#1;
  end
  task automatic tick;
    @(negedge clk_i);#1;
  endtask
  task automatic drain;
    for(int n=0;(busy_o || pending || rf_pending_o || active_ids_o || pending_load_o || pending_store_o) && n<2000;n++) tick();
    if(busy_o || pending || rf_pending_o || active_ids_o || pending_load_o || pending_store_o || grants!=responses)
      $fatal(1,"RESTART_HARNESS_ERROR not drained phase=%s grants=%0d responses=%0d",phase,grants,responses);
  endtask
  task automatic execute(input logic [31:0] insn,input logic [31:0] rs1,
                         input bit we=0,input logic [31:0] expected=0);
    logic [49:0] saved;
    issue_instr_i=insn;issue_rs1_i=rs1;issue_valid_i=1;#1;
    for(int n=0;!issue_ready_o && n<1000;n++) tick();
    if(!issue_ready_o || !issue_accept_o)
      $fatal(1,"RESTART_HARNESS_ERROR rejected phase=%s insn=%08h",phase,insn);
    tick();issue_valid_i=0;commit_id_i=issue_id_i;commit_valid_i=1;tick();commit_valid_i=0;
    for(int n=0;!result_valid_o && n<2000;n++) tick();
    if(!result_valid_o || result_id_o!=issue_id_i || result_exc_o || result_err_o || result_dbg_o ||
       result_we_o!=we || (we && result_data_o!=expected))
      $fatal(1,"RESTART_HARNESS_ERROR bad result phase=%s id=%0d exc=%0d we=%0d data=%08h expected=%08h",
             phase,result_id_o,result_exc_o,result_we_o,result_data_o,expected);
    last_result_data=result_data_o;
    saved={result_id_o,result_data_o,result_rd_o,result_we_o,result_exc_o,result_exccode_o,result_err_o,result_dbg_o};
    repeat(3) begin
      tick();
      if(!result_valid_o || saved!={result_id_o,result_data_o,result_rd_o,result_we_o,result_exc_o,result_exccode_o,result_err_o,result_dbg_o})
        $fatal(1,"RESTART_HARNESS_ERROR unstable result phase=%s",phase);
    end
    result_ready_i=1;tick();result_ready_i=0;drain();
    repeat(2) begin tick();if(result_valid_o) $fatal(1,"RESTART_HARNESS_ERROR duplicate result");end
    issue_id_i++;
  endtask
  task automatic write_vstart(input logic [31:0] value);
    drain();csr_vstart_i=value;csr_vstart_set_i=1;tick();csr_vstart_set_i=0;
    if(csr_vstart_o!=value)
      $fatal(1,"RESTART_HARNESS_ERROR CSR sideband wrote=%0d read=%0d",value,csr_vstart_o);
  endtask
  task automatic positive_check(input string name,input logic [31:0] observed,input logic [31:0] expected);
    positive_checks++;
    $display("RESTART_CHECK phase=positive name=%s observed=%08h expected=%08h ok=%0d",name,observed,expected,observed===expected);
    assert(observed===expected) else
      $fatal(1,"RESTART_HARNESS_ERROR positive check=%s",name);
  endtask
  task automatic feature_check(input string name,input logic [31:0] observed,input logic [31:0] expected);
    feature_checks++;
    $display("RESTART_CHECK phase=restart name=%s observed=%08h expected=%08h ok=%0d",name,observed,expected,observed===expected);
    assert(observed===expected) else begin
      feature_failures=feature_failures+1;
      $display("RESTART_FEATURE_MISSING check=%s observed=%08h expected=%08h",name,observed,expected);
    end
  endtask
  initial begin
    for(int i=0;i<512;i++) memory[i]=32'h5a5a5a5a;
    for(int i=0;i<4;i++) begin memory['h100/4+i]=canary[i];memory['h300/4+i]=replacement[i];end
    rst_ni=0;repeat(3)tick();rst_ni=1;repeat(5)tick();
    phase="positive-vset-e32-vl4";
    execute(32'h0100f2d7,4,1,4);
    positive_check("vl",csr_vl_o,4);
    positive_check("vstart",csr_vstart_o,0);
    if(csr_vtype_o!=32'h10) $fatal(1,"RESTART_HARNESS_ERROR expected e32,m1,tu,mu");
    phase="positive-load";execute(32'h0200e087,32'h100);
    phase="positive-scalar-rf-readback";execute(32'h42102357,0,1,canary[0]);
    positive_check("scalar_rf",last_result_data,canary[0]);
    phase="positive-rf-export";execute(32'h0200e0a7,32'h200);
    for(int i=0;i<4;i++) positive_check($sformatf("rf_word_%0d",i),memory['h200/4+i],canary[i]);
    $display("RESTART_POSITIVE_CONTROL PASS checks=%0d eew=32 vl=4 vstart=0",positive_checks);

    // The second vset clears vstart but must leave v1 canaries undisturbed.
    phase="restart-vset-e32-vl4";execute(32'h0100f2d7,4,1,4);
    phase="restart-write-vstart2";write_vstart(2);
    $display("RESTART_SETUP eew=32 vl=%0d vstart=%0d",csr_vl_o,csr_vstart_o);
    before_load_grants=grants;
    phase="restart-load";execute(32'h0200e087,32'h300);
    restart_load_grants=grants-before_load_grants;
    observed_native_vstart=csr_vstart_o;
    feature_check("csr_clear",observed_native_vstart,0);

    // This is TEST ASSISTANCE, never evidence that native execution cleared it.
    phase="test-helper-clear-for-rf-export";helper_vstart_writes++;
    $display("RESTART_TEST_HELPER write_vstart=0 purpose=rf_export native_vstart_before_helper=%0d",observed_native_vstart);
    write_vstart(0);
    phase="restart-rf-export";execute(32'h0200e0a7,32'h280);
    for(int i=0;i<4;i++)
      feature_check($sformatf("%s_%0d",i<2 ? "prefix" : "suffix",i),
                    memory['h280/4+i],i<2 ? canary[i] : replacement[i]);
    drain();
    $display("RESTART_SUMMARY positive_checks=%0d positive_failures=0 feature_checks=%0d feature_failures=%0d helper_vstart_writes=%0d post_load_vstart=%0d load_grants=%0d grants=%0d responses=%0d drained=1",
             positive_checks,feature_checks,feature_failures,helper_vstart_writes,observed_native_vstart,restart_load_grants,grants,responses);
    if(feature_failures)
      $fatal(1,"RESTART_EXPECTED_FEATURE_FAILURE failures=%0d native restart is not implemented; NOT an architecture PASS",feature_failures);
    $display("RESTART_FEATURE_CHECKS_PASSED unexpected for the frozen red baseline; NOT architecture conformance");
    $finish;
  end
  initial begin #2000000;$fatal(1,"RESTART_HARNESS_ERROR timeout");end
endmodule
