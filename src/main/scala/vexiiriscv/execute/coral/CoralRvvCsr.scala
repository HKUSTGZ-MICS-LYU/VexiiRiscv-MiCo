package vexiiriscv.execute.coral

import spinal.core._
import vexiiriscv.execute.CsrService
import vexiiriscv.riscv.CSR

/** CSR ownership for the bridge. Configuration is read directly from the native
  * frontend; software-owned inputs have one register each. Writes and
  * retirement-qualified saturation notify the privileged-state service.
  * Memory-fault CSR restoration remains a separate integration gate.
  */
class CoralRvvCsr(service: CsrService, control: CoralRvvControl, enabled: Bool) extends Area {
  // Unprivileged read-only mirrors, as in the RVV spec's CSR listing.
  val VL = 0xc20
  val VTYPE = 0xc21
  val VLENB = 0xc22
  val dirty = False
  for (address <- List(CSR.VSTART, CSR.VXRM, CSR.VXSAT, CSR.VCSR, VL, VTYPE, VLENB)) {
    service.allowCsr(address, enabled)
  }
  val vstart = Reg(UInt(7 bits)) init(0)
  val vxrm = Reg(Bits(2 bits)) init(0)
  val vxsat = RegInit(False)
  service.readWrite(CSR.VSTART, 0 -> vstart)
  service.readWrite(CSR.VXRM, 0 -> vxrm)
  service.readWrite(CSR.VXSAT, 0 -> vxsat)
  service.readWrite(CSR.VCSR, 0 -> vxsat, 1 -> vxrm)
  service.read(VL, 0 -> control.config.vl)
  service.read(VTYPE, 0 -> control.config.vtype)
  service.read(VLENB, 0 -> U(CoralRvvCore.vlen / 8, 32 bits))
  for (address <- List(CSR.VSTART, CSR.VXRM, CSR.VXSAT, CSR.VCSR)) {
    service.flushOnWrite(address)
    service.onWrite(address, true) { dirty := True }
  }
  control.vstart := vstart
  control.vxrm := vxrm
  control.vxsat := vxsat
  when(control.completed) { vstart := 0 }
  // Software CSR writes are serialized against vector instructions. Retired
  // saturation events are sticky and win over a coincident software clear.
  when(control.saturation.valid && control.saturation.payload) {
    vxsat := True
    dirty := True
  }
}
