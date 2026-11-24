`timescale 1ns/1ps
module native_saturation_units_tb;
  parameter bit ASYNC_RESET=0;
  logic[24:0] done;
  saturation_mul_exhaustive exhaustive(.done_o(done[24]));
  for(genvar i=0;i<8;i++) saturation_fu_case #(.ASYNC_RESET(ASYNC_RESET),.BUFFERS(i),.IS_MUL(0)) alu(.done_o(done[i]));
  for(genvar i=0;i<16;i++) saturation_fu_case #(.ASYNC_RESET(ASYNC_RESET),.BUFFERS(i),.IS_MUL(1)) mul(.done_o(done[8+i]));
  initial begin
    wait(&done);
    $display("PASS native saturation units reset=%0d ALU8/MUL16 buffer combinations RF-data/mask/ctrl/event stalls",ASYNC_RESET);
    $finish;
  end
  initial begin #1000000;$fatal(1,"unit timeout done=%h",done);end
endmodule

module saturation_fu_case #(parameter bit ASYNC_RESET=0,IS_MUL=0,parameter int BUFFERS=0)(output bit done_o=0);
  import vproc_pkg::*;
  typedef struct packed {
    op_mode mode;
    cfg_vsew eew;
    cfg_vxrm vxrm;
    logic[1:0] vl_part;
    logic vl_part_0;
    logic[7:0] seq;
  } ctrl_t;
  logic clk=0,rst=1,iv=0,ir,ov,orr=0;
  always #5 clk=~clk;
  ctrl_t ci='0,co;
  logic[31:0] a=0,b=0,acc=0,res;
  logic[3:0] mask=0,om,sat;
  if(IS_MUL) vproc_mul #(.MUL_OP_W(32),.CTRL_T(ctrl_t),.DONT_CARE_ZERO(1),
    .BUF_OPERANDS(BUFFERS[0]),.BUF_MUL_IN(BUFFERS[1]),.BUF_MUL_OUT(BUFFERS[2]),.BUF_RESULTS(BUFFERS[3])) dut(
    .clk_i(clk),.async_rst_ni(ASYNC_RESET ? rst : 1'b1),.sync_rst_ni(ASYNC_RESET ? 1'b1 : rst),
    .pipe_in_valid_i(iv),.pipe_in_ready_o(ir),.pipe_in_ctrl_i(ci),.pipe_in_op1_i(a),.pipe_in_op2_i(b),
    .pipe_in_op3_i(acc),.pipe_in_mask_i(mask),.pipe_out_valid_o(ov),.pipe_out_ready_i(orr),
    .pipe_out_ctrl_o(co),.pipe_out_res_o(res),.pipe_out_mask_o(om),.pipe_out_saturated_o(sat));
  else vproc_alu #(.ALU_OP_W(32),.CTRL_T(ctrl_t),.DONT_CARE_ZERO(1),
    .BUF_OPERANDS(BUFFERS[0]),.BUF_INTERMEDIATE(BUFFERS[1]),.BUF_RESULTS(BUFFERS[2])) dut(
    .clk_i(clk),.async_rst_ni(ASYNC_RESET ? rst : 1'b1),.sync_rst_ni(ASYNC_RESET ? 1'b1 : rst),
    .pipe_in_valid_i(iv),.pipe_in_ready_o(ir),.pipe_in_ctrl_i(ci),.pipe_in_op1_i(a),.pipe_in_op2_i(b),
    .pipe_in_mask_i(mask),.pipe_out_valid_o(ov),.pipe_out_ready_i(orr),
    .pipe_out_ctrl_o(co),.pipe_out_res_alu_o(res),.pipe_out_mask_o(om),.pipe_out_saturated_o(sat));
  task automatic cycle;
    bit take;
    @(posedge clk);take=iv&&ir;#1;if(take) iv=0;@(negedge clk);
  endtask
  task automatic test(input int seq,input cfg_vsew sew,input cfg_vxrm rm,
                      input logic[31:0] x,input logic[31:0] y,input logic[31:0] expected,
                      input logic[3:0] expected_sat,input logic[3:0] active=15,input bit ordinary=0);
    logic[$bits(ctrl_t)+40-1:0] snapshot;
    ci='0;ci.eew=sew;ci.vxrm=rm;ci.vl_part=3;ci.seq=8'(seq);mask=active;a=x;b=y;acc=0;
    if(IS_MUL) begin
      ci.mode.mul.op=ordinary ? MUL_VMUL : MUL_VSMUL;
      ci.mode.mul.op1_signed=1;ci.mode.mul.op2_signed=1;ci.mode.mul.masked=1;
    end else begin
      ci.mode.alu.opx1.sel=ALU_SEL_OVFLW;
      ci.mode.alu.opx2.res=ordinary ? ALU_VADD : ALU_VSADD;ci.mode.alu.op_mask=ALU_MASK_WRITE;
    end
    iv=1;orr=1;#1;
    for(int n=0;!ov && n<100;n++) cycle();
    if(!ov) $fatal(1,"no unit output mul=%b buffers=%h",IS_MUL,BUFFERS);
    orr=0;
    if(res!=expected || sat!=expected_sat || om!=active || co!=ci)
      $fatal(1,"unit result mul=%b buffers=%h seq=%0d res=%h expected=%h sat=%h expected_sat=%h mask=%h ctrl=%h/%h",IS_MUL,BUFFERS,seq,res,expected,sat,expected_sat,om,co,ci);
    snapshot={co,res,om,sat};
    repeat(7) begin
      cycle();
      if(!ov || snapshot!={co,res,om,sat}) $fatal(1,"unit stall corruption mul=%b buffers=%h",IS_MUL,BUFFERS);
    end
    orr=1;cycle();orr=0;
    repeat(3) begin cycle();if(ov) $fatal(1,"duplicate unit packet");end
  endtask
  task automatic stream;
    int tx,rx,n;
    logic[31:0] expected;
    logic[3:0] esat,emask;
    tx=0;rx=0;n=0;
    while(rx<32 && n<1000) begin
      ci='0;ci.eew=VSEW_8;ci.vxrm=cfg_vxrm'(tx%4);ci.vl_part=3;ci.seq=8'(tx);
      mask=tx%2 ? 5 : 15;
      if(IS_MUL) begin
        ci.mode.mul.op=tx%5>=3 ? MUL_VMACC : tx%5==2 ? MUL_VMUL : MUL_VSMUL;
        ci.mode.mul.accsub=tx%5==4;
        ci.mode.mul.op1_signed=1;ci.mode.mul.op2_signed=1;ci.mode.mul.masked=1;
        acc=32'h14141414;
        case(tx%5)
          0: begin a=32'h80808080;b=32'h80808080;end
          1: begin a=32'h01010101;b=32'h40404040;end
          2: begin a=32'h7f7f7f7f;b=32'h03030303;end
          3,4: begin a=32'h02020202;b=32'h03030303;end
        endcase
      end else begin
        ci.mode.alu.opx1.sel=ALU_SEL_OVFLW;ci.mode.alu.op_mask=ALU_MASK_WRITE;
        ci.mode.alu.opx2.res=tx%3==2 ? ALU_VADD : ALU_VSADD;
        a=tx%3==1 ? 32'h7e7e7e7e : 32'h7f7f7f7f;b=32'h01010101;
      end
      iv=tx<32;orr=n%9>=4;#1;
      @(posedge clk);
      if(ov && orr) begin
        emask=rx%2 ? 5 : 15;esat=rx%3==0 ? 15 : 0;
        if(IS_MUL) begin
          esat=rx%5==0 ? 15 : 0;
          case(rx%5)
            0: expected=32'h7f7f7f7f;
            1: expected=(rx%4==0 || rx%4==3) ? 32'h01010101 : 0;
            2: expected=32'h7d7d7d7d;
            3: expected=32'h1a1a1a1a;
            4: expected=32'h0e0e0e0e;
          endcase
        end else expected=rx%3==2 ? 32'h80808080 : 32'h7f7f7f7f;
        if(co.seq!=rx || res!=expected || sat!=esat || om!=emask)
          $fatal(1,"stream alignment mul=%b buffers=%h rx=%0d seq=%0d data=%h/%h sat=%h/%h mask=%h/%h",IS_MUL,BUFFERS,rx,co.seq,res,expected,sat,esat,om,emask);
        rx++;
      end
      if(iv && ir) tx++;
      #1;@(negedge clk);n++;
    end
    iv=0;orr=1;
    if(rx!=32 || tx!=32) $fatal(1,"stream failed to drain");
    repeat(4) begin cycle();if(ov) $fatal(1,"duplicate stream output");end
  endtask
  initial begin
    rst=0;repeat(3)cycle();rst=1;cycle();
    if(IS_MUL) begin
      for(int rm=0;rm<4;rm++) begin
        test(rm*10,VSEW_8,cfg_vxrm'(rm),32'h80808080,32'h80808080,32'h7f7f7f7f,15);
        test(rm*10+1,VSEW_8,cfg_vxrm'(rm),32'h80808080,32'h81818181,32'h7f7f7f7f,0,5);
        test(rm*10+2,VSEW_16,cfg_vxrm'(rm),32'h80008000,32'h80008000,32'h7fff7fff,15);
        test(rm*10+3,VSEW_32,cfg_vxrm'(rm),32'h80000000,32'h80000000,32'h7fffffff,15);
        // Ties distinguish RNU/RNE/RDN/ROD, positive and negative halves.
        test(rm*10+4,VSEW_8,cfg_vxrm'(rm),32'h0101ffff,32'h40404040,
             rm==0 ? 32'h01010000 : rm==1 ? 32'h00000000 : rm==2 ? 32'h0000ffff : 32'h0101ffff,0);
      end
      test(80,VSEW_8,VXRM_RDN,32'h7f7f7f7f,32'h03030303,32'h7d7d7d7d,0,15,1);
    end else begin
      test(0,VSEW_8,VXRM_RDN,32'h017fff80,32'h010101ff,32'h027f0080,5);
      test(1,VSEW_16,VXRM_RDN,32'h7fff8000,32'h0001ffff,32'h7fff8000,15,10);
      test(2,VSEW_32,VXRM_RDN,32'h7fffffff,32'h00000001,32'h7fffffff,15);
      test(3,VSEW_32,VXRM_RDN,32'h7ffffffe,32'h00000001,32'h7fffffff,0);
      test(4,VSEW_8,VXRM_RDN,32'h7f7f7f7f,32'h01010101,32'h80808080,0,15,1);
    end
    stream();done_o=1;
  end
endmodule

// Actual combinational MUL, not merely a mathematical helper test. Exhaustive
// signed byte operand pairs in all modes; wider boundaries and PRNG operands.
module saturation_mul_exhaustive(output bit done_o=0);
  import vproc_pkg::*;
  typedef struct packed {
    op_mode mode;
    cfg_vsew eew;
    cfg_vxrm vxrm;
    logic[1:0] vl_part;
    logic vl_part_0;
  } ctrl_t;
  ctrl_t ci='0,co;
  logic[31:0] a=0,b=0,result;
  logic[3:0] sat;
  int checks=0;
  logic[31:0] rng=32'h31415926;
  vproc_mul #(.MUL_OP_W(32),.CTRL_T(ctrl_t),.DONT_CARE_ZERO(1),
    .BUF_OPERANDS(0),.BUF_MUL_IN(0),.BUF_MUL_OUT(0),.BUF_RESULTS(0)) dut(
    .clk_i(1'b0),.async_rst_ni(1'b1),.sync_rst_ni(1'b1),
    .pipe_in_valid_i(1'b1),.pipe_in_ctrl_i(ci),.pipe_in_op1_i(a),.pipe_in_op2_i(b),
    .pipe_in_op3_i(32'b0),.pipe_in_mask_i(4'hf),.pipe_out_ready_i(1'b1),
    .pipe_out_ctrl_o(co),.pipe_out_res_o(result),.pipe_out_saturated_o(sat));
  function automatic longint signed reference(input longint signed x,y,input int sew,rm);
    longint signed prod,denom,q,r,lo,hi;
    prod=x*y;denom=64'sd1<<(sew-1);lo=-denom;hi=denom-1;
    // SV division truncates toward zero: convert to floor division first.
    q=prod/denom;r=prod%denom;
    if(r<0) begin q--;r+=denom;end
    case(rm)
      0: if(2*r>=denom) q++;
      1: if(2*r>denom || (2*r==denom && q%2!=0)) q++;
      2: ;
      3: if(r!=0 && q%2==0) q++;
    endcase
    if(q>hi) q=hi;if(q<lo) q=lo;
    return q;
  endfunction
  task automatic check(input longint signed x,y,input int sew,rm);
    logic[31:0] expected;
    logic[3:0] esat;
    longint signed minval,refval;
    minval=-(64'sd1<<(sew-1));refval=reference(x,y,sew,rm);esat=(x==minval && y==minval) ? 15 : 0;
    ci.eew=sew==8 ? VSEW_8 : sew==16 ? VSEW_16 : VSEW_32;ci.vxrm=cfg_vxrm'(rm);
    case(sew)
      8: begin a={4{8'(x)}};b={4{8'(y)}};expected={4{8'(refval)}};end
      16: begin a={2{16'(x)}};b={2{16'(y)}};expected={2{16'(refval)}};end
      32: begin a=32'(x);b=32'(y);expected=32'(refval);end
    endcase
    #1;
    if(result!=expected || sat!=esat || co!=ci)
      $fatal(1,"vsmul exhaustive sew=%0d rm=%0d x=%0d y=%0d got=%h expected=%h sat=%h/%h",sew,rm,x,y,result,expected,sat,esat);
    checks++;
  endtask
  initial begin
    longint signed bound[11],x,y;
    ci.mode.mul.op=MUL_VSMUL;ci.mode.mul.op1_signed=1;ci.mode.mul.op2_signed=1;ci.vl_part=3;
    for(int rm=0;rm<4;rm++) for(int x=-128;x<128;x++) for(int y=-128;y<128;y++) check(x,y,8,rm);
    for(int sew=16;sew<=32;sew*=2) begin
      bound='{-(64'sd1<<(sew-1)),-(64'sd1<<(sew-1))+1,-(64'sd1<<(sew-2)),-3,-1,0,1,3,
              64'sd1<<(sew-2),(64'sd1<<(sew-1))-2,(64'sd1<<(sew-1))-1};
      for(int rm=0;rm<4;rm++) begin
        foreach(bound[i]) foreach(bound[j]) check(bound[i],bound[j],sew,rm);
        for(int i=0;i<2048;i++) begin
          rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;x=sew==16 ? longint'($signed(rng[15:0])) : longint'($signed(rng));
          rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;y=sew==16 ? longint'($signed(rng[15:0])) : longint'($signed(rng));
          check(x,y,sew,rm);
        end
      end
    end
    $display("PASS native vsmul actual-DUT comparisons=%0d byte-allpairs/allVXRM wider-boundaries/random",checks);
    done_o=1;
  end
endmodule
