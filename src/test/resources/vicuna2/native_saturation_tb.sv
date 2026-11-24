`timescale 1ns/1ps
// Architectural RF + CSR checks through the actual dual-pipeline native core.
module native_saturation_tb;
  parameter bit ASYNC_RESET=0;
  parameter bit BUFFERED_RF=0;
  logic clk_i=0,rst_ni=1,issue_valid_i=0,issue_ready_o,issue_accept_o;
  logic [31:0] issue_instr_i=0,issue_rs1_i=0;
  logic [2:0] issue_id_i=0,commit_id_i=0;
  logic commit_valid_i=0,commit_kill_i=0,result_ready_i=0,result_valid_o;
  logic [2:0] result_id_o;
  logic [31:0] result_data_o;
  logic [4:0] result_rd_o;
  logic result_we_o,result_exc_o;
  logic [5:0] result_exccode_o;
  logic obi_req_o,obi_we_o,obi_rvalid_i=0;
  logic [31:0] obi_addr_o,obi_wdata_o,obi_rdata_i=0;
  logic [3:0] obi_be_o;
  logic busy_o,rf_pending_o;
  logic [7:0] active_ids_o;
  logic [31:0] csr_vl_o,csr_vtype_o;
  logic [1:0] csr_vxrm_i=0,csr_vxrm_o;
  logic csr_vxsat_i=0,csr_vxsat_o,csr_vxsat_set_i=0,csr_vxrm_set_i=0;
  Vicuna2CoreWrapper #(.ASYNC_RESET(ASYNC_RESET)) dut(
    .clk_i,.rst_ni,.issue_valid_i,.issue_ready_o,.issue_accept_o,.issue_instr_i,
    .issue_mode_i(2'b11),.issue_id_i,.issue_rs1_i,.issue_rs2_i(32'b0),.issue_rs_valid_i(2'b11),
    .commit_valid_i,.commit_id_i,.commit_kill_i,
    .result_valid_o,.result_ready_i,.result_id_o,.result_data_o,.result_rd_o,.result_we_o,.result_exc_o,.result_exccode_o,
    .obi_req_o,.obi_gnt_i(1'b1),.obi_addr_o,.obi_we_o,.obi_be_o,.obi_wdata_o,
    .obi_rvalid_i,.obi_rdata_i,.obi_err_i(1'b0),
    .csr_vstart_i(32'b0),.csr_vstart_set_i(1'b0),
    .csr_vxrm_i,.csr_vxrm_set_i,.csr_vxsat_i,.csr_vxsat_set_i,
    .csr_vxrm_o,.csr_vxsat_o,.csr_vl_o,.csr_vtype_o,.busy_o,.rf_pending_o,.active_ids_o
  );
  logic pack_unit_done;
  saturation_pack_test #(.ASYNC_RESET(ASYNC_RESET)) pack_unit(.done_o(pack_unit_done));
  logic [31:0] memory[0:511],response_data[0:31];
  int response_due[0:31];
  int head=0,tail=0,pending=0,cycle=0,grants=0,responses=0;
  int checks=0,cases=0,events=0,unowned_events=0;
  longint signed a[32],b[32],want[32];
  string phase="reset";
  function automatic logic[31:0] op(input int f6,input int vd,input int vs1,input int vs2,
                                  input int f3,input bit masked=0);
    return (32'(f6)<<26)|(32'(!masked)<<25)|(32'(vs2)<<20)|(32'(vs1)<<15)|
           (32'(f3)<<12)|(32'(vd)<<7)|32'h57;
  endfunction
  function automatic logic[31:0] memop(input bit store,input int regno,input int sew);
    return 32'h02008000|(32'(sew==8 ? 0 : sew==16 ? 5 : 6)<<12)|
           (32'(regno)<<7)|(store ? 32'h27 : 32'h07);
  endfunction
  function automatic longint signed rounded(input longint signed x,input int sh,input int rm);
    longint signed base,remn,half;
    if(!sh) return x;
    base=x>>>sh;remn=x&((64'sd1<<sh)-1);half=64'sd1<<(sh-1);
    case(rm)
      0: return base+(remn>=half);
      1: return base+((remn>half)||((remn==half)&&(base&1)));
      2: return base;
      3: return base+((remn!=0)&&!(base&1));
    endcase
    return base;
  endfunction
  always begin
    #1;cycle++;obi_rvalid_i=0;
    if(pending && response_due[head]<=cycle) begin
      obi_rvalid_i=1;obi_rdata_i=response_data[head];head=(head+1)%32;pending--;responses++;
    end
    #1;
    if(obi_req_o && rst_ni) begin
      if(pending>=31 || obi_addr_o>=2048) $fatal(1,"bad saturation OBI transaction");
      response_data[tail]=memory[obi_addr_o[10:2]];response_due[tail]=cycle+5;
      if(obi_we_o) for(int lane=0;lane<4;lane++)
        if(obi_be_o[lane]) memory[obi_addr_o[10:2]][lane*8+:8]=obi_wdata_o[lane*8+:8];
      tail=(tail+1)%32;pending++;grants++;
    end
    #3;
    if(rst_ni) for(int i=0;i<dut.core.PIPE_CNT;i++) if(dut.core.pipe_vxsat_set[i]) begin
      events++;
      if(!dut.core.instr_owned_q[dut.core.instr_complete_id[i]]) unowned_events++;
    end
    clk_i=1;#5;clk_i=0;#1;
  end
  task automatic tick;
    @(negedge clk_i);#1;
  endtask
  task automatic drain;
    for(int n=0;busy_o && n<2000;n++) tick();
    if(busy_o || pending || active_ids_o || rf_pending_o) $fatal(1,"not drained %s",phase);
  endtask
  task automatic issue(input logic[31:0] insn,input logic[31:0] rs1);
    issue_instr_i=insn;issue_rs1_i=rs1;issue_valid_i=1;#1;
    for(int n=0;!issue_ready_o && n<1000;n++) tick();
    if(!issue_ready_o || !issue_accept_o) $fatal(1,"rejected %s insn=%h",phase,insn);
    tick();issue_valid_i=0;
  endtask
  task automatic commit(input bit kill=0);
    commit_id_i=issue_id_i;commit_kill_i=kill;commit_valid_i=1;tick();
    commit_valid_i=0;commit_kill_i=0;
  endtask
  task automatic result_check(input bit we,input logic[31:0] expected);
    logic[47:0] saved;
    for(int n=0;!result_valid_o && n<2000;n++) tick();
    if(!result_valid_o || result_id_o!=issue_id_i || result_exc_o || result_we_o!=we ||
       (we && result_data_o!=expected))
      $fatal(1,"bad result %s id=%d exc=%b data=%h expected=%h",phase,result_id_o,result_exc_o,result_data_o,expected);
    saved={result_id_o,result_data_o,result_rd_o,result_we_o,result_exc_o,result_exccode_o};
    repeat(4) begin
      tick();
      if(!result_valid_o || saved!={result_id_o,result_data_o,result_rd_o,result_we_o,result_exc_o,result_exccode_o})
        $fatal(1,"unstable result %s",phase);
    end
    result_ready_i=1;tick();result_ready_i=0;drain();
    repeat(2) begin tick();if(result_valid_o) $fatal(1,"duplicate result");end
    issue_id_i++;
  endtask
  task automatic execute(input logic[31:0] insn,input logic[31:0] rs1=0,
                         input bit we=0,input logic[31:0] expected=0);
    issue(insn,rs1);commit();result_check(we,expected);
  endtask
  task automatic set_config(input int sew,input int count,input int lmul=0,input bit fractional=0);
    int typ;
    typ=(sew==8 ? 0 : sew==16 ? 8 : 16)+(fractional ? 7 : lmul);
    execute((32'(typ)<<20)|32'h0000f2d7,32'(count),1,32'(count));
    if(csr_vl_o!=count || csr_vtype_o[31]) $fatal(1,"bad config %s",phase);
  endtask
  task automatic csr(input bit sat,input int rm);
    csr_vxsat_i=sat;csr_vxsat_set_i=1;csr_vxrm_i=2'(rm);csr_vxrm_set_i=1;tick();
    csr_vxsat_set_i=0;csr_vxrm_set_i=0;
    if(csr_vxsat_o!=sat || csr_vxrm_o!=rm) $fatal(1,"CSR sideband mismatch");
  endtask
  task automatic put_elem(input int address,input int i,input int sew,input longint signed x);
    case(sew)
      8: memory[address/4+i/4][i%4*8+:8]=8'(x);
      16: memory[address/4+i/2][i%2*16+:16]=16'(x);
      32: memory[address/4+i]=32'(x);
    endcase
  endtask
  // f6 operands are vs2=a and vs1=b. Narrowing uses immediate shift=sh.
  // spec=1 delays commit, spec=2 kills after actual speculative execution.
  task automatic run_case(input int f6,input int sew,input int rm,input int vl,
                          input bit masked=0,input logic[31:0] mask=32'hffffffff,
                          input int sh=1,input int spec=0,input bit fractional=0,input bit double_group=0);
    int count,srcsew,before_events;
    bit narrow,expected_sat,clamped;
    longint signed lo,hi,x,observed,bits;
    narrow=(f6=='h2e || f6=='h2f);count=(128/sew)*(double_group ? 2 : 1);srcsew=narrow ? sew*2 : sew;
    expected_sat=0;bits=(64'sd1<<sew)-1;
    phase=$sformatf("f6=%h sew=%0d rm=%0d vl=%0d mask=%h spec=%0d case=%0d",f6,sew,rm,vl,mask,spec,cases);
    if($test$plusargs("trace")) $display("CASE %s",phase);
    for(int i=0;i<count;i++) begin
      put_elem('h100,i,srcsew,a[i]);put_elem('h180,i,sew,b[i]);
      put_elem('h200,i,sew,17);want[i]=17;
      if(i<vl && (!masked || mask[i]) && spec!=2) begin
        clamped=0;lo=-(64'sd1<<(sew-1));hi=(64'sd1<<(sew-1))-1;
        case(f6)
          'h20: begin x=a[i]+b[i];lo=0;hi=bits;end
          'h21: x=a[i]+b[i];
          'h22: begin x=a[i]-b[i];lo=0;hi=bits;end
          'h23: x=a[i]-b[i];
          'h27: x=rounded(a[i]*b[i],sew-1,rm);
          'h2e: begin x=rounded(a[i],sh,rm);lo=0;hi=bits;end
          'h2f: x=rounded(a[i],sh,rm);
          0: begin x=a[i]+b[i];lo=-64'sh7fffffffffffffff;hi=64'sh7fffffffffffffff;end
          'h25: begin x=a[i]*b[i];lo=-64'sh7fffffffffffffff;hi=64'sh7fffffffffffffff;end
          'h29: begin x=(a[i]&bits)<<(b[i]&(sew-1));lo=-64'sh7fffffffffffffff;hi=64'sh7fffffffffffffff;end
          default: $fatal(1,"missing reference");
        endcase
        if(x<lo) begin x=lo;clamped=1;end
        if(x>hi) begin x=hi;clamped=1;end
        expected_sat|=clamped;want[i]=x&bits;
      end
    end
    // Load all lanes (including tail sentinels and a two-register wide source).
    set_config(srcsew,count,int'(narrow)+int'(double_group));execute(memop(0,4,srcsew),'h100);
    set_config(sew,count,int'(double_group));execute(memop(0,8,sew),'h180);execute(memop(0,12,sew),'h200);
    if(masked) begin
      set_config(8,16);memory[160]=32'(mask);memory[161]=0;memory[162]=0;memory[163]=0;
      execute(memop(0,0,8),'h280);
    end
    set_config(sew,vl,int'(double_group),fractional);csr(0,rm);before_events=events;
    issue(op(f6=='h29 ? 'h25 : f6,12,narrow ? sh : 8,4,narrow ? 3 : (f6=='h25 ? 2 : 0),masked),0);
    if(spec) begin
      repeat(50) tick();
      if(csr_vxsat_o || events!=before_events) $fatal(1,"speculation leaked saturation %s",phase);
    end
    commit(spec==2);
    if(spec==2) begin
      drain();repeat(5)tick();if(result_valid_o) $fatal(1,"killed result");issue_id_i++;
    end else result_check(0,0);
    if(csr_vxsat_o!=expected_sat || events!=before_events+int'(expected_sat))
      $fatal(1,"bad vxsat %s got=%b want=%b events=%0d expected_delta=%0d",phase,csr_vxsat_o,expected_sat,events-before_events,expected_sat);
    // vset and VXRM-only updates preserve sticky vxsat; store full VLMAX to
    // verify tail and mask undisturbed data, not merely active-lane events.
    set_config(sew,count,int'(double_group));csr_vxrm_i=2'((rm+1)%4);csr_vxrm_set_i=1;tick();csr_vxrm_set_i=0;
    if(csr_vxsat_o!=expected_sat) $fatal(1,"vset/vxrm lost sticky flag");
    for(int i=256;i<264;i++) memory[i]=32'ha5a5a5a5;
    execute(memop(1,12,sew),'h400);
    for(int i=0;i<count;i++) begin
      case(sew)
        8: observed=longint'({1'b0,memory[256+i/4][i%4*8+:8]});
        16: observed=longint'({1'b0,memory[256+i/2][i%2*16+:16]});
        default: observed=longint'({1'b0,memory[256+i]});
      endcase
      if(observed!=(want[i]&bits))
        $fatal(1,"RF mismatch %s lane=%0d got=%h expected=%h a=%0d b=%0d",phase,i,observed,want[i]&bits,a[i],b[i]);
      checks++;
    end
    cases++;
  endtask
  task automatic reject(input logic[31:0] insn);
    int oldgrants;
    logic[31:0] typ,len;
    bit sat;
    oldgrants=grants;typ=csr_vtype_o;len=csr_vl_o;sat=csr_vxsat_o;
    issue_instr_i=insn;issue_valid_i=1;#1;
    if(issue_accept_o) $fatal(1,"accepted unsupported 64-bit sizing %h",insn);
    tick();issue_valid_i=0;repeat(10)tick();
    if(busy_o || active_ids_o || rf_pending_o || result_valid_o || grants!=oldgrants ||
       csr_vtype_o!=typ || csr_vl_o!=len || csr_vxsat_o!=sat)
      $fatal(1,"rejected instruction had side effects");
  endtask
  initial begin
    for(int i=0;i<512;i++) memory[i]=0;
    rst_ni=0;repeat(3)tick();rst_ni=1;repeat(5)tick();
    for(int sew=8;sew<=32;sew*=2) begin
      longint signed maxu,maxs,mins;
      int count;
      count=128/sew;maxu=(64'sd1<<sew)-1;maxs=(64'sd1<<(sew-1))-1;mins=-(64'sd1<<(sew-1));
      for(int f6='h20;f6<='h23;f6++) for(int variant=0;variant<9;variant++) begin
        for(int i=0;i<count;i++) begin
          case(f6)
            'h20: begin a[i]=maxu-1;b[i]=1;end
            'h21: begin a[i]=maxs-1;b[i]=1;end
            'h22: begin a[i]=1;b[i]=1;end
            'h23: begin a[i]=mins+1;b[i]=1;end
          endcase
        end
        if(variant) begin
          int lane;
          lane=(variant==2 ? count-1 : variant==4 ? count/2 : 0);
          case(f6)
            'h20: a[lane]=maxu;
            'h21: a[lane]=maxs;
            'h22: a[lane]=0;
            'h23: a[lane]=mins;
          endcase
          if(variant==8 && f6=='h21) begin a[0]=mins;b[0]=-1;end
          if(variant==8 && f6=='h23) begin a[0]=maxs;b[0]=-1;end
        end
        run_case(f6,sew,0,variant==5 ? 0 : variant==4 ? count/2 : count,
                 variant==3,16'hfffe,1,variant==6 ? 1 : variant==7 ? 2 : 0);
      end
      for(int rm=0;rm<4;rm++) for(int variant=0;variant<7;variant++) begin
        for(int i=0;i<count;i++) begin
          a[i]=mins;b[i]=(variant==0 || variant>=3) ? mins : mins+1;
          if(variant==2 || variant==6) begin
            a[i]=(i%3==0 ? -1 : i%3==1 ? 1 : 3);
            b[i]=(64'sd1<<(sew-2))+(variant==6 ? 1 : 0);
          end
          if(variant==4 && i<count-1) b[i]=mins+1;
        end
        run_case('h27,sew,rm,variant==4 ? count-1 : variant==5 ? 0 : count,
                 variant==3,16'h0000);
      end
      // Ordinary overflowing operations must wrap, never report saturation.
      for(int i=0;i<count;i++) begin a[i]=maxu;b[i]=1;end
      run_case(0,sew,0,count);
      for(int i=0;i<count;i++) begin a[i]=maxs;b[i]=3;end
      run_case('h25,sew,0,count);
      run_case('h29,sew,0,count);
    end
    for(int sew=8;sew<=16;sew*=2) for(int sig=0;sig<2;sig++)
      for(int rm=0;rm<4;rm++) for(int variant=0;variant<15;variant++) begin
        longint signed hi,lo;
        int count;
        count=128/sew;hi=(64'sd1<<(sew-sig))-1;lo=-(64'sd1<<(sew-1));
        for(int i=0;i<count;i++) begin
          a[i]=hi*2-1;b[i]=0; // rounding can reach the endpoint without clamping
          case(variant)
            1: a[i]=hi*2+1; // mode-dependent actual clamp at a rounding tie
            2: a[i]=hi*2+2;
            3: a[i]=(sig ? lo*2-1 : hi*2-2);
            4: if(i==0) a[i]=hi*2+2;
            5: if(i==count-1) a[i]=hi*2+2;
            6: if(i==0) a[i]=hi*2+2; // masked-off overflow only
            7: if(i>=count/2) a[i]=hi*2+2; // tail overflow only
            8: a[i]=hi*2+2; // VL0
            9: a[i]=hi; // shift 0 exact endpoint
            10: a[i]=hi*2+2; // VL1
            11: if(i==2) a[i]=hi*2+2; // VL3, final active chunk saturates
            12,13: a[i]=hi*2+2; // delayed commit / kill
            14: if(i==count/2-1) a[i]=hi*2+2; // fractional m1/2 destination
          endcase
        end
        run_case(sig ? 'h2f : 'h2e,sew,rm,variant==8 ? 0 : (variant==7 || variant==14) ? count/2 : variant==10 ? 1 : variant==11 ? 3 : count,
                 variant==6,16'hfffe,variant==9 ? 0 : 1,variant==12 ? 1 : variant==13 ? 2 : 0,variant==14);
      end
    // m2 destination/m4 source crosses destination RF boundaries. Cover the
    // destination boundary -1/exact/+1 and the last chunk of the entire group.
    for(int sew=8;sew<=16;sew*=2) for(int sig=0;sig<2;sig++)
      for(int rm=0;rm<4;rm++) for(int boundary=0;boundary<4;boundary++) begin
        int n,vl;
        longint signed hi;
        n=256/sew;vl=boundary==0 ? n/2-1 : boundary==1 ? n/2 : boundary==2 ? n/2+1 : n;
        hi=(64'sd1<<(sew-sig))-1;
        for(int i=0;i<n;i++) begin a[i]=hi*2-1;b[i]=0;end
        a[boundary%2 ? 0 : vl-1]=hi*2+2;
        run_case(sig ? 'h2f : 'h2e,sew,rm,vl,boundary==2,32'h55555555,1,0,0,1);
      end
    // Comparison enum aliases the saturating-result enum: it must never set sat.
    phase="compare-not-saturation";set_config(32,4);csr(0,0);
    for(int i=0;i<4;i++) begin memory[64+i]=32'hffffffff;memory[96+i]=0;end
    execute(memop(0,4,32),'h100);execute(memop(0,8,32),'h180);
    execute(op('h1c,16,8,4,0));
    if(csr_vxsat_o) $fatal(1,"comparison falsely saturated");
    set_config(8,1);execute(memop(1,16,8),'h400);
    if(memory[256][3:0]!=0) $fatal(1,"comparison RF mask mismatch");
    // SEW32 extension special cases are legal: vf2 (16->32), vf4 (8->32).
    for(int factor=2;factor<=4;factor*=2) for(int sig=0;sig<2;sig++) begin
      int srcsew;
      srcsew=32/factor;phase=$sformatf("legal-ext-vf%0d-sign%0d",factor,sig);
      a[0]=-(64'sd1<<(srcsew-1));a[1]=(64'sd1<<(srcsew-1))-1;a[2]=-1;a[3]=37;
      for(int i=0;i<4;i++) put_elem('h100,i,srcsew,a[i]);
      set_config(srcsew,4);execute(memop(0,4,srcsew),'h100);
      set_config(32,4);execute(op('h12,12,(factor==2 ? 6 : 4)+sig,4,2));
      execute(memop(1,12,32),'h400);
      for(int i=0;i<4;i++) begin
        if(memory[256+i]!=(sig ? 32'(a[i]) : 32'(a[i]&((64'sd1<<srcsew)-1))))
          $fatal(1,"legal extension RF mismatch %s lane%0d",phase,i);
        checks++;
      end
      if(csr_vxsat_o) $fatal(1,"extension falsely saturated");
    end
    // Sticky flag survives nonsaturating work, combined CSR state, clear/reset.
    // Actual VCSR alias CSR instructions belong to the serialized host smoke.
    csr(1,3);set_config(32,4);execute(op('h17,12,0,0,3));
    if(!csr_vxsat_o || {csr_vxrm_o,csr_vxsat_o}!=7) $fatal(1,"sticky/VCSR alias lost");
    csr_vxsat_i=0;csr_vxsat_set_i=1;tick();csr_vxsat_set_i=0;
    if(csr_vxsat_o || csr_vxrm_o!=3) $fatal(1,"vxsat clear modified vxrm");
    csr(1,2);set_config(32,4);
    // Unsupported narrowing/widening to/from 64-bit must reject with no activity.
    reject(op('h2e,12,1,4,3));reject(op('h2f,12,1,4,3));
    reject(op('h2c,12,1,4,3));reject(op('h30,12,8,4,2));reject(op('h38,12,8,4,2));
    execute(memop(1,12,32),'h400);
    for(int i=0;i<4;i++) if(memory[256+i]!=0) $fatal(1,"rejected instruction changed RF");
    // Reset with a speculative saturated operation in flight, then ID reuse.
    for(int i=0;i<4;i++) begin memory[64+i]=32'h7fffffff;memory[96+i]=1;end
    execute(memop(0,4,32),'h100);execute(memop(0,8,32),'h180);csr(0,0);
    issue(op('h21,12,8,4,0),0);repeat(30)tick();
    rst_ni=0;repeat(3)tick();rst_ni=1;repeat(5)tick();
    if(csr_vxsat_o || csr_vxrm_o || busy_o || rf_pending_o || result_valid_o) $fatal(1,"reset leaked saturation");
    set_config(32,4);execute(op('h17,12,1,0,3));
    if(csr_vxsat_o) $fatal(1,"stale event after reset");
    if(grants!=responses || !events || !unowned_events || !pack_unit_done) $fatal(1,"incomplete saturation coverage");
    $display("PASS native saturation reset=%0d buffered_rf=%0d cases=%0d RF_checks=%0d events=%0d unowned_events=%0d pack-unit",ASYNC_RESET,BUFFERED_RF,cases,checks,events,unowned_events);
    $finish;
  end
  initial begin #50000000;$fatal(1,"saturation timeout %s",phase);end
endmodule

// Direct packer transactions cover corners which the host normally serializes:
// final no-store speculative saturation, invalid flag garbage, explicit RF stall.
module saturation_pack_test #(parameter bit ASYNC_RESET=0)(output bit done_o=0);
  import vproc_pkg::*;
  logic clk=0,rst=1;
  always #5 clk=~clk;
  logic iv=0,ir,last=0,wv,wr=1,done,sat;
  logic[2:0] id=0,did;
  cfg_vsew eew=VSEW_16;
  logic[0:0] valid=1,store=0;
  pack_flags[0:0] flags='0;
  logic[0:0][31:0] data='0,mask='0;
  instr_state[7:0] states='{default:INSTR_COMMITTED};
  int events=0,completions=0;
  vproc_vregpack #(.VPORT_W(128),.MAX_RES_W(32),.RES_CNT(1),.RES_W('{32}),
    .RES_NARROW(1),.FLAGS_T(pack_flags),.DONT_CARE_ZERO(1)) pack(
    .clk_i(clk),.async_rst_ni(ASYNC_RESET ? rst : 1'b1),.sync_rst_ni(ASYNC_RESET ? 1'b1 : rst),
    .pipe_in_valid_i(iv),.pipe_in_ready_o(ir),.pipe_in_instr_id_i(id),.pipe_in_eew_i(eew),
    .pipe_in_vaddr_i(5'd12),.pipe_in_res_store_i(store),.pipe_in_res_valid_i(valid),
    .pipe_in_res_flags_i(flags),.pipe_in_res_data_i(data),.pipe_in_res_mask_i(mask),
    .pipe_in_pend_clr_i(1'b0),.pipe_in_pend_clr_cnt_i(2'b0),.pipe_in_instr_done_i(last),
    .vreg_wr_valid_o(wv),.vreg_wr_ready_i(wr),.pending_vreg_reads_i(32'b0),.instr_state_i(states),
    .instr_done_valid_o(done),.instr_done_id_o(did),.vxsat_set_o(sat));
  always @(posedge clk) if(rst) begin
    if(sat) events++;
    if(done) completions++;
  end
  task automatic step; @(posedge clk);#1;@(negedge clk);endtask
  task automatic send(input bit fin,input bit actual,input bit save=0);
    last=fin;flags[0].saturated=actual;store[0]=save;iv=1;
    for(int n=0;!ir && n<100;n++) step();
    if(!ir) $fatal(1,"packer send timed out");
    step();iv=0;
  endtask
  initial begin
    rst=0;repeat(3)step();rst=1;step();
    // Invalid result must ignore actual-event garbage, including vnclip clamp.
    valid=0;flags[0].narrow=1;flags[0].saturate=1;data[0]='1;mask[0]='1;
    send(1,1);repeat(3)step();if(events) $fatal(1,"invalid packer event");
    valid=1;flags='0;mask='0;states[0]=INSTR_SPECULATIVE;
    send(0,1);step();send(1,0);repeat(5)step();
    if(done || sat || ir) $fatal(1,"speculative no-store event retired early");
    states[0]=INSTR_COMMITTED;step();repeat(2)step();if(events!=1) $fatal(1,"lost early-chunk event");
    states[0]=INSTR_SPECULATIVE;send(1,1);repeat(4)step();states[0]=INSTR_KILLED;
    step();repeat(2)step();if(events!=1) $fatal(1,"killed event escaped");
    // Do not delay nonsaturating no-store completion while speculative.
    states[0]=INSTR_SPECULATIVE;send(1,0);repeat(3)step();if(!ir) $fatal(1,"unnecessary speculative stall");
    states[0]=INSTR_COMMITTED;wr=0;send(1,1,1);repeat(7)step();
    if(events!=1 || !wv || ir) $fatal(1,"RF backpressure not exercised");
    wr=1;step();repeat(3)step();if(events!=2) $fatal(1,"duplicate/lost stalled event");
    // Narrow mask is indexed at input EEW (2*j), not destination byte j.
    flags='0;flags[0].narrow=1;flags[0].saturate=1;data[0]=32'h01000001;mask[0]=1;
    send(1,0);repeat(2)step();if(events!=2) $fatal(1,"masked vnclip overflow leaked");
    mask[0]=4;send(1,0);repeat(2)step();if(events!=3) $fatal(1,"active vnclip overflow lost");
    // For EEW32->16, only input mask[4*j] enables the destination element.
    eew=VSEW_32;data[0]=32'h00010000;mask[0]=2;
    send(1,0);repeat(2)step();if(events!=3) $fatal(1,"wrong EEW32 mask index");
    mask[0]=1;send(1,0);repeat(2)step();if(events!=4) $fatal(1,"EEW32 active clamp lost");
    // Reset pending per-instruction accumulation; no stale event on next done.
    flags='0;send(0,1);step();rst=0;repeat(3)step();rst=1;step();
    send(1,0);repeat(3)step();if(events!=4) $fatal(1,"reset retained accumulator");
    done_o=1;
  end
endmodule

module saturation_pack_assert #(parameter int IDW=3,N=1,VPW=128,SW=1)(
  input logic clk,ar,sr,sat,done,sv,ready,
  input logic[IDW-1:0] id,
  input vproc_pkg::instr_state[7:0] states,
  input logic[SW-1:0] payload
);
  assert property(@(posedge clk) disable iff(!ar || !sr)
    sat |-> done && states[id]==vproc_pkg::INSTR_COMMITTED);
  assert property(@(posedge clk) disable iff(!ar || !sr)
    sv && !ready |=> sv && $stable(payload));
endmodule
bind vproc_vregpack saturation_pack_assert #(.IDW(INSTR_ID_W),.N(RES_CNT),.VPW(VPORT_W),.SW($bits(stage_state_q))) sat_assert(
  .clk(clk_i),.ar(async_rst_ni),.sr(sync_rst_ni),.sat(vxsat_set_o),.done(instr_done_valid_o),
  .sv(stage_valid_q),.ready(stage_ready),.id(instr_done_id_o),.states(instr_state_i),.payload(stage_state_q));

module saturation_fu_assert #(parameter int W=32,CW=1)(
  input logic clk,ar,sr,valid,ready,
  input logic[CW-1:0] ctrl,input logic[W-1:0] data,
  input logic[W/8-1:0] mask,event_bytes
);
  assert property(@(posedge clk) disable iff(!ar || !sr)
    valid && !ready |=> valid && $stable({ctrl,data,mask,event_bytes}));
endmodule
bind vproc_alu saturation_fu_assert #(.W(ALU_OP_W),.CW($bits(pipe_out_ctrl_o))) alu_sat_stable(
  .clk(clk_i),.ar(async_rst_ni),.sr(sync_rst_ni),.valid(pipe_out_valid_o),.ready(pipe_out_ready_i),
  .ctrl(pipe_out_ctrl_o),.data(pipe_out_res_alu_o),.mask(pipe_out_mask_o),.event_bytes(pipe_out_saturated_o));
bind vproc_mul saturation_fu_assert #(.W(MUL_OP_W),.CW($bits(pipe_out_ctrl_o))) mul_sat_stable(
  .clk(clk_i),.ar(async_rst_ni),.sr(sync_rst_ni),.valid(pipe_out_valid_o),.ready(pipe_out_ready_i),
  .ctrl(pipe_out_ctrl_o),.data(pipe_out_res_o),.mask(pipe_out_mask_o),.event_bytes(pipe_out_saturated_o));

module saturation_narrow_probe #(parameter int N=1,W=32,VPW=128)(
 input logic clk,iv,ir,last,wv,wr,input logic[N-1:0] valid,store,
 input vproc_pkg::pack_flags[N-1:0] flags,input logic[N-1:0][W-1:0] data,mask,
 input logic[VPW-1:0] wd,input logic[VPW/8-1:0] be
);
 always @(posedge clk) if($test$plusargs("trace") && $root.native_saturation_tb.cases==189) begin
   if(iv&&ir) $display("NARROW IN last=%b valid=%h store=%h shift=%b idx=%0d data0=%h mask0=%h",last,valid,store,flags[0].shift,flags[0].vreg_idx,data[0],mask[0]);
   if(wv&&wr) $display("NARROW WRITE data=%h be=%h",wd,be);
 end
endmodule
bind vproc_vregpack saturation_narrow_probe #(.N(RES_CNT),.W(MAX_RES_W),.VPW(VPORT_W)) narrow_probe(
 .clk(clk_i),.iv(pipe_in_valid_i),.ir(pipe_in_ready_o),.last(pipe_in_instr_done_i),
 .wv(vreg_wr_valid_o),.wr(vreg_wr_ready_i),.valid(pipe_in_res_valid_i),.store(pipe_in_res_store_i),
 .flags(pipe_in_res_flags_i),.data(pipe_in_res_data_i),.mask(pipe_in_res_mask_i),.wd(vreg_wr_data_o),.be(vreg_wr_be_o));
