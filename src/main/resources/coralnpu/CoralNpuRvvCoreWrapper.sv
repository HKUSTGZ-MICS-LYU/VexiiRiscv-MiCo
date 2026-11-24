`include "rvv_backend.svh"

// Flat-port adapter for the current CoralNPU RVV core.  The Coral scalar
// Core/SCore wrapper is intentionally not instantiated here: VexiiRiscv owns
// instruction issue, scalar state, retirement, and the LSU boundary.
module CoralNpuRvvCoreWrapper(
    input logic clk,
    input logic rstn,
    input logic [6:0] vstart,
    input logic [1:0] vxrm,
    input logic vxsat,

    input inst_0_valid,
    input [31:0] inst_0_bits_pc,
    input [1:0] inst_0_bits_opcode,
    input [24:0] inst_0_bits_bits,
    input inst_1_valid,
    input [31:0] inst_1_bits_pc,
    input [1:0] inst_1_bits_opcode,
    input [24:0] inst_1_bits_bits,
    input inst_2_valid,
    input [31:0] inst_2_bits_pc,
    input [1:0] inst_2_bits_opcode,
    input [24:0] inst_2_bits_bits,
    input inst_3_valid,
    input [31:0] inst_3_bits_pc,
    input [1:0] inst_3_bits_opcode,
    input [24:0] inst_3_bits_bits,

    input rs_0_valid,
    input [31:0] rs_0_data,
    input rs_1_valid,
    input [31:0] rs_1_data,
    input rs_2_valid,
    input [31:0] rs_2_data,
    input rs_3_valid,
    input [31:0] rs_3_data,
    input rs_4_valid,
    input [31:0] rs_4_data,
    input rs_5_valid,
    input [31:0] rs_5_data,
    input rs_6_valid,
    input [31:0] rs_6_data,
    input rs_7_valid,
    input [31:0] rs_7_data,

    output inst_0_ready,
    output inst_1_ready,
    output inst_2_ready,
    output inst_3_ready,
    output rd_0_valid,
    output [4:0] rd_0_bits_addr,
    output [31:0] rd_0_bits_data,
    output rd_1_valid,
    output [4:0] rd_1_bits_addr,
    output [31:0] rd_1_bits_data,
    output rd_2_valid,
    output [4:0] rd_2_bits_addr,
    output [31:0] rd_2_bits_data,
    output rd_3_valid,
    output [4:0] rd_3_bits_addr,
    output [31:0] rd_3_bits_data,

    output async_rd_valid,
    output [4:0] async_rd_bits_addr,
    output [31:0] async_rd_bits_data,
    input async_rd_ready,

    output rvv2lsu_0_valid,
    output rvv2lsu_0_bits_idx_valid,
    output [4:0] rvv2lsu_0_bits_idx_bits_addr,
    output [127:0] rvv2lsu_0_bits_idx_bits_data,
    output rvv2lsu_0_bits_vregfile_valid,
    output [4:0] rvv2lsu_0_bits_vregfile_bits_addr,
    output [127:0] rvv2lsu_0_bits_vregfile_bits_data,
    output rvv2lsu_0_bits_mask_valid,
    output [15:0] rvv2lsu_0_bits_mask_bits,
    input rvv2lsu_0_ready,
    output rvv2lsu_1_valid,
    output rvv2lsu_1_bits_idx_valid,
    output [4:0] rvv2lsu_1_bits_idx_bits_addr,
    output [127:0] rvv2lsu_1_bits_idx_bits_data,
    output rvv2lsu_1_bits_vregfile_valid,
    output [4:0] rvv2lsu_1_bits_vregfile_bits_addr,
    output [127:0] rvv2lsu_1_bits_vregfile_bits_data,
    output rvv2lsu_1_bits_mask_valid,
    output [15:0] rvv2lsu_1_bits_mask_bits,
    input rvv2lsu_1_ready,

    input lsu2rvv_0_valid,
    input [4:0] lsu2rvv_0_bits_addr,
    input [127:0] lsu2rvv_0_bits_data,
    input lsu2rvv_0_bits_last,
    output lsu2rvv_0_ready,
    input lsu2rvv_1_valid,
    input [4:0] lsu2rvv_1_bits_addr,
    input [127:0] lsu2rvv_1_bits_data,
    input lsu2rvv_1_bits_last,
    output lsu2rvv_1_ready,

    // Non-stallable, retire-qualified sticky saturation-set event.
    output saturation_valid,
    output saturation_payload,

    output vcsr_valid,
    output [6:0] vcsr_vstart,
    output [1:0] vcsr_xrm,
    output vcsr_vxsat,
    input vcsr_ready,

    output configStateValid,
    output [7:0] configVl,
    output [6:0] configVstart,
    output configMa,
    output configTa,
    output [1:0] configXrm,
    output [2:0] configSew,
    output [2:0] configLmul,
    output [2:0] configLmulOrig,
    output configVill,
    output rvv_idle,
    output [3:0] queue_capacity,

    output rd_rob2rt_o_0_w_valid,
    output [4:0] rd_rob2rt_o_0_w_index,
    output [127:0] rd_rob2rt_o_0_w_data,
    output rd_rob2rt_o_0_w_type,
    output [31:0] rd_rob2rt_o_0_vd_type,
    output rd_rob2rt_o_0_trap_flag,
    output [7:0] rd_rob2rt_o_0_vector_csr_vl,
    output [6:0] rd_rob2rt_o_0_vector_csr_vstart,
    output rd_rob2rt_o_0_vector_csr_ma,
    output rd_rob2rt_o_0_vector_csr_ta,
    output [1:0] rd_rob2rt_o_0_vector_csr_xrm,
    output [2:0] rd_rob2rt_o_0_vector_csr_sew,
    output [2:0] rd_rob2rt_o_0_vector_csr_lmul,
    output [2:0] rd_rob2rt_o_0_vector_csr_lmul_orig,
    output rd_rob2rt_o_0_vector_csr_vill,
    output [15:0] rd_rob2rt_o_0_vxsaturate,
    output rd_rob2rt_o_1_w_valid,
    output [4:0] rd_rob2rt_o_1_w_index,
    output [127:0] rd_rob2rt_o_1_w_data,
    output rd_rob2rt_o_1_w_type,
    output [31:0] rd_rob2rt_o_1_vd_type,
    output rd_rob2rt_o_1_trap_flag,
    output [7:0] rd_rob2rt_o_1_vector_csr_vl,
    output [6:0] rd_rob2rt_o_1_vector_csr_vstart,
    output rd_rob2rt_o_1_vector_csr_ma,
    output rd_rob2rt_o_1_vector_csr_ta,
    output [1:0] rd_rob2rt_o_1_vector_csr_xrm,
    output [2:0] rd_rob2rt_o_1_vector_csr_sew,
    output [2:0] rd_rob2rt_o_1_vector_csr_lmul,
    output [2:0] rd_rob2rt_o_1_vector_csr_lmul_orig,
    output rd_rob2rt_o_1_vector_csr_vill,
    output [15:0] rd_rob2rt_o_1_vxsaturate,
    output rd_rob2rt_o_2_w_valid,
    output [4:0] rd_rob2rt_o_2_w_index,
    output [127:0] rd_rob2rt_o_2_w_data,
    output rd_rob2rt_o_2_w_type,
    output [31:0] rd_rob2rt_o_2_vd_type,
    output rd_rob2rt_o_2_trap_flag,
    output [7:0] rd_rob2rt_o_2_vector_csr_vl,
    output [6:0] rd_rob2rt_o_2_vector_csr_vstart,
    output rd_rob2rt_o_2_vector_csr_ma,
    output rd_rob2rt_o_2_vector_csr_ta,
    output [1:0] rd_rob2rt_o_2_vector_csr_xrm,
    output [2:0] rd_rob2rt_o_2_vector_csr_sew,
    output [2:0] rd_rob2rt_o_2_vector_csr_lmul,
    output [2:0] rd_rob2rt_o_2_vector_csr_lmul_orig,
    output rd_rob2rt_o_2_vector_csr_vill,
    output [15:0] rd_rob2rt_o_2_vxsaturate,
    output rd_rob2rt_o_3_w_valid,
    output [4:0] rd_rob2rt_o_3_w_index,
    output [127:0] rd_rob2rt_o_3_w_data,
    output rd_rob2rt_o_3_w_type,
    output [31:0] rd_rob2rt_o_3_vd_type,
    output rd_rob2rt_o_3_trap_flag,
    output [7:0] rd_rob2rt_o_3_vector_csr_vl,
    output [6:0] rd_rob2rt_o_3_vector_csr_vstart,
    output rd_rob2rt_o_3_vector_csr_ma,
    output rd_rob2rt_o_3_vector_csr_ta,
    output [1:0] rd_rob2rt_o_3_vector_csr_xrm,
    output [2:0] rd_rob2rt_o_3_vector_csr_sew,
    output [2:0] rd_rob2rt_o_3_vector_csr_lmul,
    output [2:0] rd_rob2rt_o_3_vector_csr_lmul_orig,
    output rd_rob2rt_o_3_vector_csr_vill,
    output [15:0] rd_rob2rt_o_3_vxsaturate,

    output trap_valid,
    output [31:0] trap_bits_pc,
    output [1:0] trap_bits_opcode,
    output [24:0] trap_bits_bits
);
  logic [3:0] inst_valid;
  RVVInstruction [3:0] inst_data;
  logic [3:0] inst_ready;
  logic [7:0] reg_read_valid;
  logic [7:0][31:0] reg_read_data;
  logic [3:0] reg_write_valid;
  logic [3:0][4:0] reg_write_addr;
  logic [3:0][31:0] reg_write_data;
  logic [1:0] uop_lsu_valid_rvv2lsu;
  logic [1:0] uop_lsu_valid_lsu2rvv;
  logic [1:0] uop_lsu_idx_valid_rvv2lsu;
  logic [1:0][4:0] uop_lsu_idx_addr_rvv2lsu;
  logic [1:0][127:0] uop_lsu_idx_data_rvv2lsu;
  logic [1:0] uop_lsu_vregfile_valid_rvv2lsu;
  logic [1:0][4:0] uop_lsu_vregfile_addr_rvv2lsu;
  logic [1:0][127:0] uop_lsu_vregfile_data_rvv2lsu;
  logic [1:0] uop_lsu_v0_valid_rvv2lsu;
  logic [1:0][15:0] uop_lsu_v0_data_rvv2lsu;
  logic [1:0] uop_lsu_ready_lsu2rvv;
  logic [1:0][4:0] uop_lsu_addr_lsu2rvv;
  logic [1:0][127:0] uop_lsu_wdata_lsu2rvv;
  logic [1:0] uop_lsu_last_lsu2rvv;
  logic [1:0] uop_lsu_ready_rvv2lsu;
  RVVConfigState vector_csr;
  RVVConfigState config_state;
  ROB2RT_t [5:0] rd_rob2rt_o;
  logic [5:0] rd_valid_rob2rt_o;
  logic [3:0][31:0] freg_read_data;
  logic [7:0] lsu_vl_update_data;
  logic [1:0][4:0] uop_lsu_ff_tail_index_lsu2rvv;
  RVVInstruction trap_data;

  // Integer-only Vexii boundary: floating point and VME/Zvt channels are absent
  // upstream unless ZVE32F_ON / ZVT_ON are defined, so tie the integer build's
  // unused inputs low and leave the unused outputs unconnected.
  assign freg_read_data = '0;
  assign lsu_vl_update_data = '0;
  assign uop_lsu_ff_tail_index_lsu2rvv = '0;

  assign inst_valid = {inst_3_valid, inst_2_valid, inst_1_valid, inst_0_valid};
  assign inst_data[0].pc = inst_0_bits_pc;
  assign inst_data[0].opcode = RVVOpCode'(inst_0_bits_opcode);
  assign inst_data[0].bits = inst_0_bits_bits;
  assign inst_data[1].pc = inst_1_bits_pc;
  assign inst_data[1].opcode = RVVOpCode'(inst_1_bits_opcode);
  assign inst_data[1].bits = inst_1_bits_bits;
  assign inst_data[2].pc = inst_2_bits_pc;
  assign inst_data[2].opcode = RVVOpCode'(inst_2_bits_opcode);
  assign inst_data[2].bits = inst_2_bits_bits;
  assign inst_data[3].pc = inst_3_bits_pc;
  assign inst_data[3].opcode = RVVOpCode'(inst_3_bits_opcode);
  assign inst_data[3].bits = inst_3_bits_bits;
  assign reg_read_valid = {rs_7_valid, rs_6_valid, rs_5_valid, rs_4_valid, rs_3_valid, rs_2_valid, rs_1_valid, rs_0_valid};
  assign reg_read_data[0] = rs_0_data;
  assign reg_read_data[1] = rs_1_data;
  assign reg_read_data[2] = rs_2_data;
  assign reg_read_data[3] = rs_3_data;
  assign reg_read_data[4] = rs_4_data;
  assign reg_read_data[5] = rs_5_data;
  assign reg_read_data[6] = rs_6_data;
  assign reg_read_data[7] = rs_7_data;
  assign inst_0_ready = inst_ready[0];
  assign inst_1_ready = inst_ready[1];
  assign inst_2_ready = inst_ready[2];
  assign inst_3_ready = inst_ready[3];
  assign rd_0_valid = reg_write_valid[0];
  assign rd_0_bits_addr = reg_write_addr[0];
  assign rd_0_bits_data = reg_write_data[0];
  assign rd_1_valid = reg_write_valid[1];
  assign rd_1_bits_addr = reg_write_addr[1];
  assign rd_1_bits_data = reg_write_data[1];
  assign rd_2_valid = reg_write_valid[2];
  assign rd_2_bits_addr = reg_write_addr[2];
  assign rd_2_bits_data = reg_write_data[2];
  assign rd_3_valid = reg_write_valid[3];
  assign rd_3_bits_addr = reg_write_addr[3];
  assign rd_3_bits_data = reg_write_data[3];

  assign rvv2lsu_0_valid = uop_lsu_valid_rvv2lsu[0];
  assign rvv2lsu_0_bits_idx_valid = uop_lsu_idx_valid_rvv2lsu[0];
  assign rvv2lsu_0_bits_idx_bits_addr = uop_lsu_idx_addr_rvv2lsu[0];
  assign rvv2lsu_0_bits_idx_bits_data = uop_lsu_idx_data_rvv2lsu[0];
  assign rvv2lsu_0_bits_vregfile_valid = uop_lsu_vregfile_valid_rvv2lsu[0];
  assign rvv2lsu_0_bits_vregfile_bits_addr = uop_lsu_vregfile_addr_rvv2lsu[0];
  assign rvv2lsu_0_bits_vregfile_bits_data = uop_lsu_vregfile_data_rvv2lsu[0];
  assign rvv2lsu_0_bits_mask_valid = uop_lsu_v0_valid_rvv2lsu[0];
  assign rvv2lsu_0_bits_mask_bits = uop_lsu_v0_data_rvv2lsu[0];
  assign uop_lsu_ready_lsu2rvv[0] = rvv2lsu_0_ready;
  assign rvv2lsu_1_valid = uop_lsu_valid_rvv2lsu[1];
  assign rvv2lsu_1_bits_idx_valid = uop_lsu_idx_valid_rvv2lsu[1];
  assign rvv2lsu_1_bits_idx_bits_addr = uop_lsu_idx_addr_rvv2lsu[1];
  assign rvv2lsu_1_bits_idx_bits_data = uop_lsu_idx_data_rvv2lsu[1];
  assign rvv2lsu_1_bits_vregfile_valid = uop_lsu_vregfile_valid_rvv2lsu[1];
  assign rvv2lsu_1_bits_vregfile_bits_addr = uop_lsu_vregfile_addr_rvv2lsu[1];
  assign rvv2lsu_1_bits_vregfile_bits_data = uop_lsu_vregfile_data_rvv2lsu[1];
  assign rvv2lsu_1_bits_mask_valid = uop_lsu_v0_valid_rvv2lsu[1];
  assign rvv2lsu_1_bits_mask_bits = uop_lsu_v0_data_rvv2lsu[1];
  assign uop_lsu_ready_lsu2rvv[1] = rvv2lsu_1_ready;
  assign uop_lsu_valid_lsu2rvv = {lsu2rvv_1_valid, lsu2rvv_0_valid};
  assign uop_lsu_addr_lsu2rvv[0] = lsu2rvv_0_bits_addr;
  assign uop_lsu_addr_lsu2rvv[1] = lsu2rvv_1_bits_addr;
  assign uop_lsu_wdata_lsu2rvv[0] = lsu2rvv_0_bits_data;
  assign uop_lsu_wdata_lsu2rvv[1] = lsu2rvv_1_bits_data;
  assign uop_lsu_last_lsu2rvv = {lsu2rvv_1_bits_last, lsu2rvv_0_bits_last};
  assign lsu2rvv_0_ready = uop_lsu_ready_rvv2lsu[0];
  assign lsu2rvv_1_ready = uop_lsu_ready_rvv2lsu[1];

  assign vcsr_vstart = vector_csr.vstart;
  assign vcsr_xrm = vector_csr.xrm;
  assign vcsr_vxsat = vector_csr.xsat;
  assign configVl = config_state.vl;
  assign configVstart = config_state.vstart;
  assign configMa = config_state.ma;
  assign configTa = config_state.ta;
  assign configXrm = config_state.xrm;
  assign configSew = config_state.sew;
  assign configLmul = config_state.lmul;
  assign configLmulOrig = config_state.lmul_orig;
  assign configVill = config_state.vill;
  assign trap_bits_pc = trap_data.pc;
  assign trap_bits_opcode = trap_data.opcode;
  assign trap_bits_bits = trap_data.bits;

  // Native saturation is already active-byte/trap/retirement qualified and
  // always accepted. Do not substitute vcsr.xsat or raw ROB vxsaturate bits.
  // The host must capture every valid pulse; there is no backpressure or replay.

  RvvCore #(
      .N(4),
      .RegDataT(logic [31:0]),
      .VRegDataT(logic [127:0]),
      .RegAddrT(logic [4:0]),
      .MaskT(logic [15:0])
  ) core(
      .clk(clk), .rstn(rstn),
      .vstart(vstart), .vstart_valid(1'b1), .vxrm(vxrm), .vxsat(vxsat),
      .frm(3'b0), .flush(1'b0),
      .lsu_vl_update_valid(1'b0), .lsu_vl_update_data(lsu_vl_update_data),
      .inst_valid(inst_valid), .inst_data(inst_data), .inst_ready(inst_ready),
      .reg_read_valid(reg_read_valid), .reg_read_data(reg_read_data),
      .freg_read_data(freg_read_data),
      .reg_write_valid(reg_write_valid), .reg_write_addr(reg_write_addr),
      .reg_write_data(reg_write_data), .async_rd_valid(async_rd_valid),
      .async_rd_addr(async_rd_bits_addr), .async_rd_data(async_rd_bits_data),
      .async_rd_ready(async_rd_ready),
      .async_frd_valid(), .async_frd_addr(), .async_frd_data(),
      .async_frd_ready(1'b1),
      .uop_lsu_valid_rvv2lsu(uop_lsu_valid_rvv2lsu),
      .uop_lsu_idx_valid_rvv2lsu(uop_lsu_idx_valid_rvv2lsu),
      .uop_lsu_idx_addr_rvv2lsu(uop_lsu_idx_addr_rvv2lsu),
      .uop_lsu_idx_data_rvv2lsu(uop_lsu_idx_data_rvv2lsu),
      .uop_lsu_vregfile_valid_rvv2lsu(uop_lsu_vregfile_valid_rvv2lsu),
      .uop_lsu_vregfile_addr_rvv2lsu(uop_lsu_vregfile_addr_rvv2lsu),
      .uop_lsu_vregfile_data_rvv2lsu(uop_lsu_vregfile_data_rvv2lsu),
      .uop_lsu_v0_valid_rvv2lsu(uop_lsu_v0_valid_rvv2lsu),
      .uop_lsu_v0_data_rvv2lsu(uop_lsu_v0_data_rvv2lsu),
      .uop_lsu_ready_lsu2rvv(uop_lsu_ready_lsu2rvv),
      .uop_lsu_valid_lsu2rvv(uop_lsu_valid_lsu2rvv),
      .uop_lsu_addr_lsu2rvv(uop_lsu_addr_lsu2rvv),
      .uop_lsu_wdata_lsu2rvv(uop_lsu_wdata_lsu2rvv),
      .uop_lsu_last_lsu2rvv(uop_lsu_last_lsu2rvv),
      .uop_lsu_ff_tail_index_lsu2rvv(uop_lsu_ff_tail_index_lsu2rvv),
      .uop_lsu_ready_rvv2lsu(uop_lsu_ready_rvv2lsu),
      .vcsr_valid(vcsr_valid), .vector_csr(vector_csr), .vcsr_ready(vcsr_ready),
      .config_state_valid(configStateValid), .config_state(config_state),
      .vme_mtype_valid_o(), .vme_mtype_data_o(), .vme_mtype_tag_o(),
      .rvv_idle(rvv_idle), .queue_capacity(queue_capacity),
      .rd_rob2rt_o(rd_rob2rt_o), .rd_valid_rob2rt_o(rd_valid_rob2rt_o),
      .trap_valid_o(trap_valid), .trap_data_o(trap_data),
      .wr_vxsat_valid_o(saturation_valid), .wr_vxsat_o(saturation_payload),
      .wr_fflags_valid_o(), .wr_fflags_o()
  );

`define CONNECT_RT(I) \
  assign rd_rob2rt_o_``I``_w_valid = rd_rob2rt_o[``I``].w_valid & rd_valid_rob2rt_o[``I``]; \
  assign rd_rob2rt_o_``I``_w_index = rd_rob2rt_o[``I``].w_index; \
  assign rd_rob2rt_o_``I``_w_data = rd_rob2rt_o[``I``].w_data; \
  assign rd_rob2rt_o_``I``_w_type = rd_rob2rt_o[``I``].w_type; \
  assign rd_rob2rt_o_``I``_vd_type = rd_rob2rt_o[``I``].vd_type; \
  assign rd_rob2rt_o_``I``_trap_flag = rd_rob2rt_o[``I``].trap_flag; \
  assign rd_rob2rt_o_``I``_vector_csr_vl = rd_rob2rt_o[``I``].vector_csr.vl; \
  assign rd_rob2rt_o_``I``_vector_csr_vstart = rd_rob2rt_o[``I``].vector_csr.vstart; \
  assign rd_rob2rt_o_``I``_vector_csr_ma = rd_rob2rt_o[``I``].vector_csr.ma; \
  assign rd_rob2rt_o_``I``_vector_csr_ta = rd_rob2rt_o[``I``].vector_csr.ta; \
  assign rd_rob2rt_o_``I``_vector_csr_xrm = rd_rob2rt_o[``I``].vector_csr.xrm; \
  assign rd_rob2rt_o_``I``_vector_csr_sew = rd_rob2rt_o[``I``].vector_csr.sew; \
  assign rd_rob2rt_o_``I``_vector_csr_lmul = rd_rob2rt_o[``I``].vector_csr.lmul; \
  assign rd_rob2rt_o_``I``_vector_csr_lmul_orig = rd_rob2rt_o[``I``].vector_csr.lmul_orig; \
  assign rd_rob2rt_o_``I``_vector_csr_vill = rd_rob2rt_o[``I``].vector_csr.vill; \
  assign rd_rob2rt_o_``I``_vxsaturate = rd_rob2rt_o[``I``].vxsaturate;
  `CONNECT_RT(0)
  `CONNECT_RT(1)
  `CONNECT_RT(2)
  `CONNECT_RT(3)
`undef CONNECT_RT
endmodule
