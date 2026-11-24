package vexiiriscv.execute.coral

import java.io.File
import scala.io.Source
import spinal.core._
import spinal.lib._

/** The checked-in CoralNpuRvvCoreWrapper ABI is RV32, VLEN=128, four issue
  * lanes and two LSU lanes. These are ABI constants, not tunable generics.
  */
object CoralRvvCore {
  val instructionLanes = 4
  val lsuLanes = 2
  val vlen = 128
  val manifest = "src/main/resources/coralnpu/CoralRvvSources.f"

  /** Shared with the lint script; preserve the upstream dependency order. */
  def rtlSources(repositoryRoot: String = "."): Seq[String] = {
    val root = new File(repositoryRoot).getCanonicalFile
    val source = Source.fromFile(new File(root, manifest))
    val paths = try {
      source.getLines().map(_.takeWhile(_ != '#').trim).filter(_.nonEmpty).toVector
    } finally source.close()
    require(paths.distinct.size == paths.size, s"Duplicate RTL source in $manifest")
    paths.map { path =>
      val file = new File(root, path).getCanonicalFile
      require(file.isFile, s"Missing Coral RVV RTL dependency: $file")
      file.getPath
    }
  }

  /** Use for tools that do not copy blackbox headers beside their sources. */
  def rtlIncludeDirectory(repositoryRoot: String = "."): String =
    new File(repositoryRoot, "ext/coralnpu/hdl/verilog/rvv/inc").getCanonicalPath
}

case class CoralRvvInstruction() extends Bundle {
  val pc = UInt(32 bit)
  val opcode = Bits(2 bit)
  val bits = Bits(25 bit)
}

case class CoralRvvRegisterWrite(dataWidth: Int) extends Bundle {
  val addr = UInt(5 bits)
  val data = Bits(dataWidth bits)
}

case class CoralRvvScalarRead() extends Bundle {
  val valid = Bool()
  val data = Bits(32 bits)
}

case class CoralRvvLsuRequest() extends Bundle {
  val idx = Flow(CoralRvvRegisterWrite(CoralRvvCore.vlen))
  val vregfile = Flow(CoralRvvRegisterWrite(CoralRvvCore.vlen))
  val mask = Flow(Bits(16 bits))
}

case class CoralRvvLsuResponse() extends Bundle {
  val addr = UInt(5 bits)
  val data = Bits(CoralRvvCore.vlen bits)
  // Native semantics: last marks store completion, not the final load beat.
  val last = Bool()
}

/** Raw frontend/retire snapshot; lmul may be reduced, lmulOrig is architectural.
  * This flat ABI does not export the native configuration's xsat field here.
  */
case class CoralRvvNativeConfig() extends Bundle {
  val vl = UInt(8 bits)
  val vstart = UInt(7 bits)
  val ma = Bool()
  val ta = Bool()
  val xrm = Bits(2 bits)
  val sew = Bits(3 bits)
  val lmul = Bits(3 bits)
  val lmulOrig = Bits(3 bits)
  val vill = Bool()
}

/** Observation metadata, not a completion Stream: wValid is a native write
  * qualifier and must not be treated as a host instruction-retired pulse.
  */
case class CoralRvvRetire() extends Bundle {
  val wValid = Bool()
  val wIndex = UInt(5 bits)
  val wData = Bits(128 bits)
  val wType = Bool()
  val vdType = Bits(32 bits)
  val trapFlag = Bool()
  val vectorCsr = CoralRvvNativeConfig()
  val vxsaturate = Bits(16 bits)
}

/** Wiring-only boundary to the existing flat SV adapter.
  *
  * Instruction lanes obey Coral's ordered issue contract, not four independent
  * queues. Scalar operands arrive one cycle after instruction acceptance.
  * The host must handle speculation, scalar writeback, LSU and CSR ownership.
  * No input is tied off and no existing trap/configuration/retire output is lost.
  *
  * Saturation is a non-stallable Flow: the native backend keeps ready high
  * for compatibility, and ROB valid is itself ready-qualified. Capture every
  * valid pulse and sticky-OR its payload into architectural vxsat; this event
  * cannot clear vxsat. Neither vcsr nor raw vxsaturate metadata substitutes for
  * this active-byte/trap/retirement-qualified event. No hierarchical taps.
  */
class CoralRvvCore(repositoryRoot: String = ".") extends BlackBox {
  val io = new Bundle {
    val clk = in Bool()
    val rstn = in Bool()
    val vstart = in UInt(7 bits)
    val vxrm = in Bits(2 bits)
    val vxsat = in Bool()
    val inst = Vec(slave(Stream(CoralRvvInstruction())), CoralRvvCore.instructionLanes)
    val rs = in(Vec(CoralRvvScalarRead(), 2 * CoralRvvCore.instructionLanes))
    val rd = Vec(master(Flow(CoralRvvRegisterWrite(32))), CoralRvvCore.instructionLanes)
    val asyncRd = master(Stream(CoralRvvRegisterWrite(32)))
    val rvv2lsu = Vec(master(Stream(CoralRvvLsuRequest())), CoralRvvCore.lsuLanes)
    val lsu2rvv = Vec(slave(Stream(CoralRvvLsuResponse())), CoralRvvCore.lsuLanes)
    val saturation = master(Flow(Bool()))
    val vcsr = new Bundle {
      val valid = out Bool()
      val ready = in Bool()
      val vstart = out UInt(7 bits)
      val xrm = out Bits(2 bits)
      val vxsat = out Bool()
    }
    val configValid = out Bool()
    val config = out(CoralRvvNativeConfig())
    val idle = out Bool()
    val queueCapacity = out UInt(4 bits)
    val retire = out(Vec(CoralRvvRetire(), CoralRvvCore.instructionLanes))
    val trap = master(Flow(CoralRvvInstruction()))
  }

  setBlackBoxName("CoralNpuRvvCoreWrapper")
  noIoPrefix()

  // Assign every leaf explicitly: Spinal's payload names differ from Chisel's
  // bits names, and config/retire naming is part of the existing SV ABI.
  private def pin(data: BaseType, name: String): Unit = data.setName(name)
  private def instruction(data: CoralRvvInstruction, prefix: String): Unit = {
    pin(data.pc, prefix + "pc")
    pin(data.opcode, prefix + "opcode")
    pin(data.bits, prefix + "bits")
  }
  private def register(data: CoralRvvRegisterWrite, prefix: String): Unit = {
    pin(data.addr, prefix + "addr")
    pin(data.data, prefix + "data")
  }
  private def config(data: CoralRvvNativeConfig, prefix: String, camel: Boolean): Unit = {
    val fields = Seq(
      (data.vl, "vl", "Vl"), (data.vstart, "vstart", "Vstart"),
      (data.ma, "ma", "Ma"), (data.ta, "ta", "Ta"),
      (data.xrm, "xrm", "Xrm"), (data.sew, "sew", "Sew"),
      (data.lmul, "lmul", "Lmul"), (data.lmulOrig, "lmul_orig", "LmulOrig"),
      (data.vill, "vill", "Vill"))
    fields.foreach { case (signal, snakeName, camelName) =>
      pin(signal, prefix + (if (camel) camelName else snakeName))
    }
  }

  pin(io.clk, "clk")
  pin(io.rstn, "rstn")
  pin(io.vstart, "vstart")
  pin(io.vxrm, "vxrm")
  pin(io.vxsat, "vxsat")
  for (i <- 0 until CoralRvvCore.instructionLanes) {
    pin(io.inst(i).valid, s"inst_${i}_valid")
    pin(io.inst(i).ready, s"inst_${i}_ready")
    instruction(io.inst(i).payload, s"inst_${i}_bits_")
    pin(io.rd(i).valid, s"rd_${i}_valid")
    register(io.rd(i).payload, s"rd_${i}_bits_")
    val rt = io.retire(i)
    val prefix = s"rd_rob2rt_o_${i}_"
    pin(rt.wValid, prefix + "w_valid")
    pin(rt.wIndex, prefix + "w_index")
    pin(rt.wData, prefix + "w_data")
    pin(rt.wType, prefix + "w_type")
    pin(rt.vdType, prefix + "vd_type")
    pin(rt.trapFlag, prefix + "trap_flag")
    config(rt.vectorCsr, prefix + "vector_csr_", camel = false)
    pin(rt.vxsaturate, prefix + "vxsaturate")
  }
  for (i <- 0 until 2 * CoralRvvCore.instructionLanes) {
    pin(io.rs(i).valid, s"rs_${i}_valid")
    pin(io.rs(i).data, s"rs_${i}_data")
  }
  pin(io.asyncRd.valid, "async_rd_valid")
  pin(io.asyncRd.ready, "async_rd_ready")
  register(io.asyncRd.payload, "async_rd_bits_")
  for (i <- 0 until CoralRvvCore.lsuLanes) {
    val req = io.rvv2lsu(i)
    pin(req.valid, s"rvv2lsu_${i}_valid")
    pin(req.ready, s"rvv2lsu_${i}_ready")
    pin(req.payload.idx.valid, s"rvv2lsu_${i}_bits_idx_valid")
    register(req.payload.idx.payload, s"rvv2lsu_${i}_bits_idx_bits_")
    pin(req.payload.vregfile.valid, s"rvv2lsu_${i}_bits_vregfile_valid")
    register(req.payload.vregfile.payload, s"rvv2lsu_${i}_bits_vregfile_bits_")
    pin(req.payload.mask.valid, s"rvv2lsu_${i}_bits_mask_valid")
    pin(req.payload.mask.payload, s"rvv2lsu_${i}_bits_mask_bits")
    val rsp = io.lsu2rvv(i)
    pin(rsp.valid, s"lsu2rvv_${i}_valid")
    pin(rsp.ready, s"lsu2rvv_${i}_ready")
    pin(rsp.payload.addr, s"lsu2rvv_${i}_bits_addr")
    pin(rsp.payload.data, s"lsu2rvv_${i}_bits_data")
    pin(rsp.payload.last, s"lsu2rvv_${i}_bits_last")
  }
  pin(io.saturation.valid, "saturation_valid")
  pin(io.saturation.payload, "saturation_payload")
  pin(io.vcsr.valid, "vcsr_valid")
  pin(io.vcsr.ready, "vcsr_ready")
  pin(io.vcsr.vstart, "vcsr_vstart")
  pin(io.vcsr.xrm, "vcsr_xrm")
  pin(io.vcsr.vxsat, "vcsr_vxsat")
  pin(io.configValid, "configStateValid")
  config(io.config, "config", camel = true)
  pin(io.idle, "rvv_idle")
  pin(io.queueCapacity, "queue_capacity")
  pin(io.trap.valid, "trap_valid")
  instruction(io.trap.payload, "trap_bits_")

  mapClockDomain(clock = io.clk, reset = io.rstn, resetActiveLevel = LOW)
  CoralRvvCore.rtlSources(repositoryRoot).foreach(addRTLPath)
}
