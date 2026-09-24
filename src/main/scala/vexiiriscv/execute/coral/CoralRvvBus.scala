package vexiiriscv.execute.coral

import spinal.core._
import spinal.lib._

/** Host instruction, not a backend micro-op. One command owns the vector unit
  * until its response is consumed. Register indices remain in instruction.
  */
case class CoralRvvCommand() extends Bundle {
  val instruction = Bits(32 bits)
  val pc = UInt(32 bits)
  val rs1 = Bits(32 bits)
  val rs2 = Bits(32 bits)
}

/** Architectural completion. A scalar write is optional: vector destinations
  * must never be interpreted as integer-register destinations.
  */
case class CoralRvvResponse() extends Bundle {
  val scalarWrite = Bool()
  val scalarData = Bits(32 bits)
  val illegal = Bool()
}

/** Deliberately separate from CfuBus: RVV uses standard encodings and has
  * architectural state, memory and exception semantics beyond a CFU result.
  * The producer must issue only non-speculative instructions.
  */
case class CoralRvvBus() extends Bundle with IMasterSlave {
  val cmd = Stream(CoralRvvCommand())
  val rsp = Stream(CoralRvvResponse())
  /** Combinational accept-time class of the command on `cmd`: true when it is
    * admitted AND early-completing, so the host may release the uop at cmd.fire
    * instead of waiting for its response.
    */
  val cmdEarly = Bool()
  /** Host-side pulse: drop every queued but unissued command (trap/flush). */
  val flush = Bool()
  override def asMaster(): Unit = {
    master(cmd)
    slave(rsp)
    cmdEarly.asInput()
    flush.asOutput()
  }
}

/** Configuration the coprocessor reports back to the host, independent of the
  * frontend's reduced LMUL. The host already owns vstart/vxrm/vxsat as inputs,
  * so they are not echoed here.
  */
case class CoralRvvConfig() extends Bundle {
  val vl = UInt(8 bits)
  val vtype = Bits(32 bits)
}

/** Host-independent control boundary for the current RV32 subset: one command
  * stream in, one response stream out (the bridge keeps them in accept order).
  * The host is master: it issues instructions and supplies software-owned CSR
  * state, while the coprocessor returns configuration and retirement events.
  */
case class CoralRvvControl() extends Bundle with IMasterSlave {
  val host = CoralRvvBus()
  val vstart = UInt(7 bits)
  val vxrm = Bits(2 bits)
  val vxsat = Bool()
  val config = CoralRvvConfig()
  val completed = Bool()
  val saturation = Flow(Bool())

  override def asMaster(): Unit = {
    master(host)
    out(vstart, vxrm, vxsat)
    in(config, completed)
    slave(saturation)
  }
}
