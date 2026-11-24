package vexiiriscv.execute.cvxif

import java.io.File
import scala.io.Source
import scala.sys.process._
import spinal.core._
import spinal.lib._

object Vicuna2Core {
  /** Generation verifies the reviewed source lock before using native RTL.
    * A per-config directory prevents concurrent width configurations aliasing.
    */
  def prepare(p: Vicuna2Parameter, repositoryRoot: String = "."): File = {
    val root = new File(repositoryRoot).getCanonicalFile
    val out = new File(root, s"build/vicuna2/v${p.vlen}_l${p.laneWidth}_m${p.memWidth}")
    val command = Seq("python3", new File(root, "tools/vicuna2_sources.py").getPath,
      "generate", "--out", out.getPath, "--vreg-w", p.vlen.toString,
      "--vlane-w", p.laneWidth.toString, "--vmem-w", p.memWidth.toString)
    require(Process(command, root).! == 0, "Vicuna2 source/configuration generation failed")
    out
  }
  private def lines(file: File): Seq[String] = {
    val source = Source.fromFile(file)
    try source.getLines().toVector finally source.close()
  }
  private def unquote(value: String): String = value.stripPrefix("\"").stripSuffix("\"")
  def rtlSources(out: File): Seq[String] = lines(new File(out, "sources.f"))
    .filterNot(line => line.isEmpty || line.startsWith("+")) .map(unquote)
  def includeDirectories(repositoryRoot: String = "."): Seq[String] = Seq(
    "ext/vicuna2_core/rtl", "ext/vicuna2_core/rtl/custom_vfu", "ext/vicuna2_core/sva",
    "ext/vicuna2_core/pulp_common_cells/include", "ext/vicuna2_core/pulp_common_cells/src",
    "ext/vicuna2_core/cvfpu/src", "ext/vicuna2_core/obi", "src/main/resources/vicuna2/vendor/cv32e40x")
    .map(path => new File(repositoryRoot, path).getCanonicalPath)
  def simulatorFlags(repositoryRoot: String = "."): Seq[String] =
    Seq("-DRISCV_ZVE32X", "-Wno-fatal", "-Werror-USERFATAL") ++ includeDirectories(repositoryRoot).map("-I" + _)
}

case class Vicuna2ObiBus(dataWidth: Int) extends Bundle with IMasterSlave {
  val req, gnt = Bool()
  val addr = UInt(32 bits)
  val we = Bool()
  val be = Bits(dataWidth / 8 bits)
  val wdata = Bits(dataWidth bits)
  val rvalid = Bool()
  val rdata = Bits(dataWidth bits)
  val err = Bool()
  override def asMaster(): Unit = {
    out(req, addr, we, be, wdata)
    in(gnt, rvalid, rdata, err)
  }
}

class Vicuna2Core(p: Vicuna2Parameter, repositoryRoot: String = ".") extends BlackBox {
  val io = new Bundle {
    val clk = in Bool()
    val rstn = in Bool()
    val xif = slave(CvXIfBus(p.xif))
    val obi = master(Vicuna2ObiBus(p.memWidth))
    val csr = slave(Vicuna2CsrBus())
    val busy = out Bool()
    val activeIds = out Bits((1 << p.xif.idWidth) bits)
    val rfPending = out Bool()
    val pendingLoad, pendingStore = out Bool()
    val pendingRegisters = out Bits(32 bits)
  }
  setDefinitionName("Vicuna2CoreWrapper")
  noIoPrefix()
  addGeneric("VREG_W", p.vlen)
  addGeneric("VLANE_W", p.laneWidth)
  addGeneric("VMEM_W", p.memWidth)
  addGeneric("XIF_ID_W", p.xif.idWidth)
  addGeneric("ASYNC_RESET", 0)
  private def pin(data: BaseType, name: String): Unit = data.setName(name)
  pin(io.clk, "clk_i"); pin(io.rstn, "rst_ni")
  pin(io.xif.issue.valid, "issue_valid_i"); pin(io.xif.issue.ready, "issue_ready_o")
  pin(io.xif.issue.instr, "issue_instr_i"); pin(io.xif.issue.mode, "issue_mode_i")
  pin(io.xif.issue.id, "issue_id_i"); pin(io.xif.issue.rs(0), "issue_rs1_i")
  pin(io.xif.issue.rs(1), "issue_rs2_i"); pin(io.xif.issue.rsValid, "issue_rs_valid_i")
  pin(io.xif.issueResponse.accept, "issue_accept_o")
  pin(io.xif.issueResponse.writeback, "issue_writeback_o")
  pin(io.xif.issueResponse.dualwrite, "issue_dualwrite_o")
  pin(io.xif.issueResponse.dualread, "issue_dualread_o")
  pin(io.xif.issueResponse.loadstore, "issue_loadstore_o")
  pin(io.xif.issueResponse.exc, "issue_exc_o")
  pin(io.xif.commit.valid, "commit_valid_i"); pin(io.xif.commit.id, "commit_id_i")
  pin(io.xif.commit.kill, "commit_kill_i")
  pin(io.xif.result.valid, "result_valid_o"); pin(io.xif.result.ready, "result_ready_i")
  pin(io.xif.result.id, "result_id_o"); pin(io.xif.result.data, "result_data_o")
  pin(io.xif.result.rd, "result_rd_o"); pin(io.xif.result.we, "result_we_o")
  pin(io.xif.result.exc, "result_exc_o"); pin(io.xif.result.exccode, "result_exccode_o")
  pin(io.xif.result.err, "result_err_o"); pin(io.xif.result.dbg, "result_dbg_o")
  pin(io.obi.req, "obi_req_o"); pin(io.obi.gnt, "obi_gnt_i")
  pin(io.obi.addr, "obi_addr_o"); pin(io.obi.we, "obi_we_o")
  pin(io.obi.be, "obi_be_o"); pin(io.obi.wdata, "obi_wdata_o")
  pin(io.obi.rvalid, "obi_rvalid_i"); pin(io.obi.rdata, "obi_rdata_i"); pin(io.obi.err, "obi_err_i")
  for ((data, name) <- Seq(
    io.csr.vtype -> "vtype", io.csr.vl -> "vl", io.csr.vlenb -> "vlenb", io.csr.vstart -> "vstart"))
    pin(data, s"csr_${name}_o")
  pin(io.csr.vxrm, "csr_vxrm_o"); pin(io.csr.vxsat, "csr_vxsat_o")
  pin(io.csr.writeVstart.valid, "csr_vstart_set_i"); pin(io.csr.writeVstart.payload, "csr_vstart_i")
  pin(io.csr.writeVxrm.valid, "csr_vxrm_set_i"); pin(io.csr.writeVxrm.payload, "csr_vxrm_i")
  pin(io.csr.writeVxsat.valid, "csr_vxsat_set_i"); pin(io.csr.writeVxsat.payload, "csr_vxsat_i")
  pin(io.busy, "busy_o"); pin(io.activeIds, "active_ids_o"); pin(io.rfPending, "rf_pending_o")
  pin(io.pendingLoad, "pending_load_o"); pin(io.pendingStore, "pending_store_o")
  pin(io.pendingRegisters, "pend_vreg_wr_map_o")
  mapClockDomain(clock = io.clk, reset = io.rstn, resetActiveLevel = LOW)
  Vicuna2Core.rtlSources(Vicuna2Core.prepare(p, repositoryRoot)).foreach(addRTLPath)
}
