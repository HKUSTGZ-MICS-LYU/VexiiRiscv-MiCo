package vexiiriscv.execute.cvxif

import spinal.core._
import spinal.lib._
import vexiiriscv.execute.{CsrService, LaneLayer, VectorStateService}
import vexiiriscv.misc.PrivilegedPlugin
import vexiiriscv.riscv.CSR

case class Vicuna2Parameter(vlen: Int = 128, laneWidth: Int = 32, memWidth: Int = 32) {
  require(Set(128, 256, 512, 1024)(vlen), "Vicuna2 VLEN must be 128, 256, 512 or 1024")
  require(Set(32, 64, 128, 256, 512)(laneWidth), "Vicuna2 lane width must be 32..512")
  require(Set(32, 64)(memWidth), "Vicuna2 memory width must be 32 or 64")
  require(laneWidth <= vlen && memWidth <= vlen, "Vicuna2 pipeline widths cannot exceed VLEN")
  val xif = CvXIfBusParameter()
}
case class Vicuna2CsrBus() extends Bundle with IMasterSlave {
  val vtype, vl, vlenb, vstart = UInt(32 bits)
  val vxrm = Bits(2 bits)
  val vxsat = Bool()
  val writeVstart = Flow(UInt(32 bits))
  val writeVxrm = Flow(Bits(2 bits))
  val writeVxsat = Flow(Bool())
  override def asMaster(): Unit = {
    in(vtype, vl, vlenb, vstart, vxrm, vxsat)
    master(writeVstart, writeVxrm, writeVxsat)
  }
}

/** RVV-specific architectural state, layered on the reusable host XIF plugin.
  * CSRs are owned once: native CSR instruction offload is intentionally unused.
  */
class Vicuna2Plugin(layer: LaneLayer, val parameter: Vicuna2Parameter, external: Boolean = true)
    extends CvXIfPlugin(layer, Vicuna2Instructions.microOps, parameter.xif, externalBus = external, fastPath = true) with VectorStateService {
  val vectorState = during build new Area { val dirty = False }
  override def vectorGotDirty(): Bool = vectorState.dirty
  val vector = during setup new Area {
    val service = host[CsrService]
    val privileged = host[PrivilegedPlugin]
    val lock = retains(service.csrLock)
    awaitBuild()
    val csr = Vicuna2CsrBus()
    if (externalBus) master(csr)
    logic.enabled := privileged.vectorEnable(0)
    val instruction = logic.bridge.io.cmd.instr
    val config = instruction(6 downto 0) === B(0x57, 7 bits) && instruction(14 downto 12) === B(7, 3 bits)
    val faultOnlyFirst = instruction(6 downto 0) === B(7, 7 bits) &&
      instruction(27 downto 26) === B(0, 2 bits) && instruction(24 downto 20) === B(16, 5 bits)
    // Experimental bring-up gates, removed only after restart/FOF regressions.
    logic.preIssueIllegal := (csr.vstart =/= 0 && !config) || faultOnlyFirst
    // Pessimistic Dirty at irrevocable commit also covers partial vector state
    // changes preceding a native fault. VS-Off/rejected issues never commit.
    when(logic.xif.commit.valid && !logic.xif.commit.kill) { vectorState.dirty := True }
    // Inhibit asynchronous interrupts while any vector operation is in flight.
    when(logic.bridge.io.busy || !logic.nativeIdle) { privileged.inhibateInterrupts(0) }
    val fields = Seq(
      CSR.VSTART -> csr.vstart.asBits, CSR.VXRM -> csr.vxrm,
      CSR.VXSAT -> csr.vxsat.asBits, CSR.VCSR -> (csr.vxrm ## csr.vxsat),
      0xc20 -> csr.vl.asBits, 0xc21 -> csr.vtype.asBits, 0xc22 -> csr.vlenb.asBits)
    for ((address, data) <- fields) {
      service.allowCsr(address, privileged.vectorEnable(0))
      // Wait for in-flight vector arithmetic (e.g. saturation setting vxsat) to
      // drain before reading or writing vector CSRs.
      service.onDecode(address) {
        when(!logic.nativeIdle) { service.bus.decode.fence := True }
      }
      service.read(address, 0 -> data)
      // CSRRS/CSRRC must merge against the native value, not an empty mirror.
      if (Set(CSR.VSTART, CSR.VXRM, CSR.VXSAT, CSR.VCSR)(address)) service.readToWrite(data, address)
    }
    csr.writeVstart.valid := False
    csr.writeVxrm.valid := False
    csr.writeVxsat.valid := False
    csr.writeVstart.payload := service.bus.write.bits.asUInt
    csr.writeVxrm.payload := service.bus.write.bits(1 downto 0)
    csr.writeVxsat.payload := service.bus.write.bits(0)
    service.onWrite(CSR.VSTART, true) { csr.writeVstart.valid := True }
    service.onWrite(CSR.VXRM, true) { csr.writeVxrm.valid := True }
    service.onWrite(CSR.VXSAT, true) { csr.writeVxsat.valid := True }
    service.onWrite(CSR.VCSR, true) {
      csr.writeVxrm.valid := True
      csr.writeVxsat.valid := True
      csr.writeVxrm.payload := service.bus.write.bits(2 downto 1)
    }
    for (address <- Seq(CSR.VSTART, CSR.VXRM, CSR.VXSAT, CSR.VCSR)) {
      service.flushOnWrite(address)
      service.onWrite(address, true) { vectorState.dirty := True }
    }
    lock.release()
  }
}
