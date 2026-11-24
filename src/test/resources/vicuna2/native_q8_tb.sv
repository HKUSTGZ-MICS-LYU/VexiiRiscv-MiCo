`timescale 1ns/1ps
module native_q8_tb;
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
  logic [31:0] csr_vl_o,csr_vtype_o;
  logic [31:0] issue_rs2_i=0;
  Vicuna2CoreWrapper #(.ASYNC_RESET(ASYNC_RESET)) dut(
    .clk_i,.rst_ni,.issue_valid_i,.issue_ready_o,.issue_accept_o,.issue_instr_i,
    .issue_mode_i(2'b11),.issue_id_i,.issue_rs1_i,.issue_rs2_i,.issue_rs_valid_i(2'b11),
    .commit_valid_i,.commit_id_i,.commit_kill_i(1'b0),
    .result_valid_o,.result_ready_i,.result_id_o,.result_data_o,.result_rd_o,.result_we_o,.result_exc_o,.result_exccode_o,
    .obi_req_o,.obi_gnt_i(1'b1),.obi_addr_o,.obi_we_o,.obi_be_o,.obi_wdata_o,
    .obi_rvalid_i,.obi_rdata_i,.obi_err_i,
    .csr_vstart_i(32'b0),.csr_vstart_set_i(1'b0),
    .csr_vxrm_i(2'b0),.csr_vxrm_set_i(1'b0),.csr_vxsat_i(1'b0),.csr_vxsat_set_i(1'b0),
    .csr_vl_o,.csr_vtype_o,.busy_o,.rf_pending_o,.active_ids_o
  );
  logic [31:0] memory[0:511];
  logic [31:0] response_data[0:31];
  int response_due[0:31];
  int head=0,tail=0,pending=0,cycle=0,grants=0,responses=0;
  int errors=0,current_vl=0;
  int signed a[16],b[16];
  int lengths[5]='{1,3,4,15,16};
  string phase="reset";
  function automatic logic[31:0] vector_op(input int funct6,input int vd,input int vs1,input int vs2,input int funct3);
    return (32'(funct6)<<26) | (32'(1)<<25) | (32'(vs2)<<20) | (32'(vs1)<<15) |
           (32'(funct3)<<12) | (32'(vd)<<7) | 32'h57;
  endfunction
  function automatic logic[31:0] mem_op(input bit store,input int regno,input int width);
    return 32'h02008000 | (32'(width)<<12) | (32'(regno)<<7) | (store ? 32'h27 : 32'h07);
  endfunction
  task automatic tick;
    #1;cycle++;obi_rvalid_i=0;
    if(pending && response_due[head]<=cycle) begin
      obi_rvalid_i=1;obi_rdata_i=response_data[head];head=(head+1)%32;pending--;responses++;
    end
    #1;
    if(obi_req_o && rst_ni) begin
      if(pending>=31 || obi_addr_o>=2048) $fatal(1,"bad Q8 OBI transaction");
      response_data[tail]=memory[obi_addr_o[10:2]];
      response_due[tail]=cycle+7;
      if(obi_we_o) for(int lane=0;lane<4;lane++)
        if(obi_be_o[lane]) memory[obi_addr_o[10:2]][lane*8+:8]=obi_wdata_o[lane*8+:8];
      if($test$plusargs("trace"))
        $display("OBI VL=%0d phase=%s addr=%h wr=%b be=%h wd=%h rd=%h",current_vl,phase,obi_addr_o,obi_we_o,obi_be_o,obi_wdata_o,response_data[tail]);
      tail=(tail+1)%32;pending++;grants++;
    end
    #3;clk_i=1;#5;clk_i=0;#1;
  endtask
  task automatic execute(input logic[31:0] insn,input logic[31:0] rs1,input bit we,input logic[31:0] expected);
    issue_instr_i=insn;issue_rs1_i=rs1;issue_valid_i=1;#1;
    for(int n=0;!issue_ready_o && n<1000;n++) tick();
    if(!issue_ready_o || !issue_accept_o) $fatal(1,"Q8 rejected phase=%s insn=%h",phase,insn);
    tick();issue_valid_i=0;commit_id_i=issue_id_i;commit_valid_i=1;tick();commit_valid_i=0;
    for(int n=0;!result_valid_o && n<2000;n++) tick();
    if(!result_valid_o || result_id_o!=issue_id_i || result_exc_o || result_we_o!=we)
      $fatal(1,"bad Q8 result phase=%s id=%d exc=%b data=%h",phase,result_id_o,result_exc_o,result_data_o);
    if(we && result_data_o!=expected) begin
      $display("MISMATCH VL=%0d phase=%s scalar got=%0d expected=%0d",current_vl,phase,$signed(result_data_o),$signed(expected));errors++;
    end
    result_ready_i=1;tick();result_ready_i=0;
    for(int n=0;busy_o && n<2000;n++) tick();
    if(busy_o || pending || active_ids_o || rf_pending_o) $fatal(1,"Q8 not drained phase=%s",phase);
    issue_id_i=issue_id_i+1;
  endtask
  task automatic set_config(input int vtype,input int vl);
    execute((32'(vtype)<<20)|32'h0000f2d7,32'(vl),1,32'(vl));
    if(csr_vl_o!=32'(vl) || csr_vtype_o[31]) $fatal(1,"Q8 bad CSR VL/type %h %h",csr_vl_o,csr_vtype_o);
  endtask
  task automatic check_vector(input int regno,input int sew,input int kind,input int count);
    int width,bytes;
    int signed observed,expected;
    bytes=sew/8;width=sew==8 ? 0 : sew==16 ? 5 : 6;
    for(int i=0;i<16;i++) memory[256+i]=32'ha5a5a5a5;
    execute(mem_op(1,regno,width),32'h400,0,0);
    for(int i=0;i<count;i++) begin
      case(sew)
        8: observed=int'($signed(memory[256+(i*bytes)/4][(i*bytes)%4*8+:8]));
        16: observed=int'($signed(memory[256+(i*bytes)/4][(i*bytes)%4*8+:16]));
        default: observed=int'($signed(memory[256+i]));
      endcase
      case(kind)
        0: expected=a[i];
        1: expected=b[i];
        default: expected=i<current_vl ? a[i]*b[i] : 0;
      endcase
      if($test$plusargs("trace")) $display("RF VL=%0d phase=%s elem=%0d got=%0d expected=%0d",current_vl,phase,i,observed,expected);
      if(observed!=expected) begin
        $display("MISMATCH VL=%0d phase=%s elem=%0d got=%0d expected=%0d",current_vl,phase,i,observed,expected);errors++;
      end
    end
  endtask
  // Reproduce the explicit-cache helper's temporary e8 setup and vsetvl restore.
  task automatic load8_helper(input int regno,input int address);
    logic[31:0] saved_vl,saved_type;
    saved_vl=csr_vl_o;saved_type=csr_vtype_o;
    execute(32'h0c00f057,32'(current_vl),1,32'(current_vl));
    execute(mem_op(0,regno,0),32'(address),0,0);
    issue_rs2_i=saved_type;
    execute(32'h81a9f057,saved_vl,1,saved_vl);
    issue_rs2_i=0;
    if(csr_vl_o!=saved_vl || csr_vtype_o!=saved_type) $fatal(1,"Q8 helper restore failed");
  endtask
  initial begin
    for(int i=0;i<512;i++) memory[i]=0;
    for(int i=0;i<16;i++) begin
      a[i]=(i*13)%255-127;b[i]=(i*17)%255-126;
    end
    a[0]=-128;a[1]=1;a[2]=127;b[0]=-127;b[1]=1;b[2]=-64;
    for(int i=0;i<16;i++) begin
      memory[64+i/4][i%4*8+:8]=8'(a[i]);
      memory[80+i/4][i%4*8+:8]=8'(b[i]);
    end
    rst_ni=0;repeat(3)tick();rst_ni=1;repeat(5)tick();
    for(int mode=0;mode<2;mode++) foreach(lengths[c]) begin
      int signed dot;
      int acc,raw_a,raw_b,wide_a,wide_b,seed,red;
      current_vl=lengths[c];dot=0;
      for(int i=0;i<current_vl;i++) dot+=a[i]*b[i];
      acc=mode ? 4 : 8;raw_a=mode ? 2 : 1;raw_b=mode ? 10 : 2;
      wide_a=mode ? 8 : 4;wide_b=mode ? 2 : 6;seed=mode ? 1 : 0;red=mode ? 4 : 3;
      $display("Q8 mode=%s VL=%0d",mode ? "keepVL/original-regs" : "explicit-AVL",current_vl);
      phase="acc-clear";set_config('h12,16);
      if(mode) begin
        execute(vector_op('h17,16,0,0,3),0,0,0);
        execute(32'h9f01b257,0,0,0); // vmv4r.v v4,v16, as in compiler small path
      end else execute(vector_op('h17,acc,0,0,3),0,0,0);
      phase="load-a8";set_config('hc0,current_vl);
      if(mode) load8_helper(raw_a,'h100);else execute(mem_op(0,raw_a,0),'h100,0,0);
      check_vector(raw_a,8,0,current_vl);
      phase="widen-a16";execute(vector_op('h31,wide_a,0,raw_a,6),0,0,0);
      set_config('h09,current_vl);check_vector(wide_a,16,0,current_vl);
      phase="load-b8";set_config('hc0,current_vl);
      if(mode) load8_helper(raw_b,'h140);else execute(mem_op(0,raw_b,0),'h140,0,0);
      check_vector(raw_b,8,1,current_vl);
      phase="widen-b16";execute(vector_op('h31,wide_b,0,raw_b,6),0,0,0);
      set_config('h09,current_vl);check_vector(wide_b,16,1,current_vl);
      phase="mac32";
      if(mode) begin
        // Restore the compiler's pre-keep state after the diagnostic store.
        set_config('hc0,current_vl);
        execute(32'h08907057,0,1,32'(current_vl));
        if(csr_vl_o!=32'(current_vl) || dut.core.vl_q!=current_vl*2-1)
          $fatal(1,"Q8 keepVL internal/public length mismatch");
      end
      execute(vector_op('h3d,acc,wide_a,wide_b,2),0,0,0);
      set_config('h12,16);check_vector(acc,32,2,16);
      phase="seed-zero";set_config('h10,1);execute(vector_op('h17,seed,0,0,3),0,0,0);
      phase="reduce32";
      if(mode) execute(32'h0d207fd7,0,1,16);else set_config('h12,16);
      execute(vector_op(0,red,seed,acc,2),0,0,0);
      phase="extract32";execute(vector_op('h10,5,0,red,2),0,1,32'(dot));
    end
    if(grants!=responses) $fatal(1,"Q8 OBI accounting mismatch");
    if(errors) $fatal(1,"Q8 stage mismatches=%0d",errors);
    $display("PASS native Q8 reset=%0d VL1/3/4/15/16 load/widen/mac/reduce",ASYNC_RESET);$finish;
  end
  initial begin #5000000;$fatal(1,"Q8 timeout");end
endmodule

module q8_alu_probe #(parameter int W=32)(
  input logic clk_i,iv,ir,ov,orr,ilast,olast,store,zero,
  input logic[2:0] iid,oid,
  input logic[4:0] iidx,oidx,
  input logic[1:0] sew,vlp,
  input logic[W-1:0] a,b,data,
  input logic[W/8-1:0] mask
);
  always @(posedge clk_i) if($test$plusargs("trace") && $root.native_q8_tb.current_vl<=3 &&
    ($root.native_q8_tb.phase=="widen-a16" || $root.native_q8_tb.phase=="widen-b16")) begin
    if(iv&&ir) $display("ALU IN id=%0d last=%b idx=%0d sew=%0d vlpart=%0d zero=%b a=%h b=%h",iid,ilast,iidx,sew,vlp,zero,a,b);
    if(ov&&orr) $display("ALU OUT id=%0d last=%b idx=%0d store=%b data=%h mask=%h",oid,olast,oidx,store,data,mask);
  end
endmodule
bind vproc_alu q8_alu_probe #(.W(ALU_OP_W)) q8_alu_probe_i(
  .clk_i(clk_i),.iv(pipe_in_valid_i),.ir(pipe_in_ready_o),.ov(pipe_out_valid_o),.orr(pipe_out_ready_i),
  .ilast(pipe_in_ctrl_i.last_cycle),.olast(pipe_out_ctrl_o.last_cycle),.store(pipe_out_ctrl_o.res_store),
  .zero(pipe_in_ctrl_i.vl_part_0),.iid(pipe_in_ctrl_i.id),.oid(pipe_out_ctrl_o.id),
  .iidx(pipe_in_ctrl_i.vreg_idx),.oidx(pipe_out_ctrl_o.vreg_idx),.sew(pipe_in_ctrl_i.eew),.vlp(pipe_in_ctrl_i.vl_part),
  .a(pipe_in_op1_i),.b(pipe_in_op2_i),.data(pipe_out_res_alu_o),.mask(pipe_out_mask_o));

module q8_unpack_probe(input logic clk_i,valid,narrow,packet_valid,
  input logic[1:0] actual_eew,expected_eew,header_eew,input_eew,input logic[31:0] data);
  always @(posedge clk_i) if(packet_valid && header_eew!=input_eew)
    $fatal(1,"Q8 unpack packet EEW mismatch: header=%0d input=%0d",header_eew,input_eew);
  always @(posedge clk_i) if($test$plusargs("trace") && valid && narrow && $root.native_q8_tb.current_vl<=3 &&
    ($root.native_q8_tb.phase=="widen-a16" || $root.native_q8_tb.phase=="widen-b16"))
    $display("UNPACK actual_eew=%0d buffer_eew=%0d data=%h",actual_eew,expected_eew,data);
endmodule
bind vproc_vregunpack q8_unpack_probe q8_unpack_probe_i(
  .clk_i(clk_i),.valid(stage_valid[OP_STAGE[0]+1]),.narrow(op_extract_flags[0].narrow),
  .packet_valid(pipe_in_valid_i & pipe_in_ready_o),.header_eew(stage_0.eew),.input_eew(pipe_in_eew_i),
  .actual_eew(op_extract_eew[0]),.expected_eew(stage_state[OP_STAGE[0]+1].eew),.data(op_data[0]));

module q8_pack_probe #(parameter int N=1,W=32,IDW=3,VPW=128)(
  input logic clk_i,iv,ir,done,wv,wr,
  input logic[IDW-1:0] id,
  input logic[N-1:0] valid,store,
  input logic[N-1:0][W-1:0] data,mask,
  input logic[VPW-1:0] wd,
  input logic[VPW/8-1:0] be
);
  always @(posedge clk_i) if($test$plusargs("trace") && $root.native_q8_tb.current_vl<=3 &&
    ($root.native_q8_tb.phase=="widen-a16" || $root.native_q8_tb.phase=="widen-b16")) begin
    if(iv&&ir) $display("PACK IN id=%0d done=%b valid=%h store=%h data0=%h mask0=%h",id,done,valid,store,data[0],mask[0]);
    if(wv&&wr) $display("PACK WRITE data=%h be=%h",wd,be);
  end
endmodule
bind vproc_vregpack q8_pack_probe #(.N(RES_CNT),.W(MAX_RES_W),.IDW(INSTR_ID_W),.VPW(VPORT_W)) q8_pack_probe_i(
  .clk_i(clk_i),.iv(pipe_in_valid_i),.ir(pipe_in_ready_o),.done(pipe_in_instr_done_i),.wv(vreg_wr_valid_o),.wr(vreg_wr_ready_i),
  .id(pipe_in_instr_id_i),.valid(pipe_in_res_valid_i),.store(pipe_in_res_store_i),.data(pipe_in_res_data_i),.mask(pipe_in_res_mask_i),
  .wd(vreg_wr_data_o),.be(vreg_wr_be_o));
