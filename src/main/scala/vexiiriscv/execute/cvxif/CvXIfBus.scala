package vexiiriscv.execute.cvxif

import spinal.core._
import spinal.lib._

/** The inline-register, single-ID commit profile used by Vicuna2's local XIF
  * draft (v0.2-era). This is NOT the CV-X-IF v1 register/hart/group-commit ABI.
  * Legacy optional memory/compressed channels are deliberately not advertised.
  */
case class CvXIfBusParameter(idWidth: Int = 3, xlen: Int = 32, sourceCount: Int = 2) {
  require(idWidth >= 3 && idWidth <= 8, "CV-X-IF ID width must be 3..8")
  require(xlen == 32 && sourceCount == 2, "Only the RV32 two-source legacy XIF profile is implemented")
}
case class CvXIfIssue(p: CvXIfBusParameter) extends Bundle {
  val instr = Bits(32 bits)
  val mode = Bits(2 bits)
  val id = UInt(p.idWidth bits)
  val rs = Vec(Bits(p.xlen bits), p.sourceCount)
  val rsValid = Bits(p.sourceCount bits)
}
case class CvXIfIssueResponse() extends Bundle {
  val accept, writeback, dualwrite = Bool()
  val dualread = Bits(3 bits)
  val loadstore, exc = Bool()
}
case class CvXIfCommit(p: CvXIfBusParameter) extends Bundle {
  val id = UInt(p.idWidth bits)
  val kill = Bool()
}
case class CvXIfResult(p: CvXIfBusParameter) extends Bundle {
  val id = UInt(p.idWidth bits)
  val data = Bits(p.xlen bits)
  val rd = UInt(5 bits)
  val we, exc = Bool()
  val exccode = Bits(6 bits)
  val err, dbg = Bool()
}
case class CvXIfBus(p: CvXIfBusParameter) extends Bundle with IMasterSlave {
  val issue = Stream(CvXIfIssue(p))
  val issueResponse = CvXIfIssueResponse()
  val commit = Flow(CvXIfCommit(p))
  val result = Stream(CvXIfResult(p))
  override def asMaster(): Unit = {
    master(issue, commit)
    in(issueResponse)
    slave(result)
  }
}

case class CvXIfCommand(p: CvXIfBusParameter) extends Bundle {
  val instr = Bits(32 bits)
  val mode = Bits(2 bits)
  val rs = Vec(Bits(p.xlen bits), p.sourceCount)
  val rsValid = Bits(p.sourceCount bits)
  val writesRd = Bool()
}
case class CvXIfResponse(p: CvXIfBusParameter) extends Bundle {
  val accepted = Bool()
  val result = CvXIfResult(p)
  val tval = UInt(32 bits)
}

/** One non-speculative instruction at a time on the XIF issue/commit channel.
  * A native result is buffered independently of the CPU's freeze/ready path.
  * When `waitForIdle` is true (the conservative default for generic providers),
  * every instruction waits for `nativeIdle` before releasing the CPU pipeline.
  * When `waitForIdle` is false (pipelined coprocessor mode, e.g. Vicuna2),
  * an accepted instruction releases the CPU as soon as its XIF result arrives
  * (and any scalar/memory sideband is ready), allowing the coprocessor's
  * internal instruction queue and dual pipelines (VLSU + VMUL/VALU) to overlap.
  */
class CvXIfBridge(p: CvXIfBusParameter, val fastPath: Boolean = false) extends Component {
  val io = new Bundle {
    val cmd = slave(Stream(CvXIfCommand(p)))
    val rsp = master(Stream(CvXIfResponse(p)))
    val xif = master(CvXIfBus(p))
    val nativeIdle = in Bool()
    val faultTval = in UInt(32 bits)
    val busy = out Bool()
  }
  object State extends SpinalEnum { val IDLE, ISSUE, COMMIT, WAIT, REJECT_COMMIT, RESPONSE = newElement() }
  val state = Reg(State()) init(State.IDLE)
  val command = Reg(CvXIfCommand(p))
  val id = Reg(UInt(p.idWidth bits)) init(0)
  val accepted = RegInit(False)
  val gotResult = RegInit(False)
  val result = Reg(CvXIfResult(p))
  val tval = Reg(UInt(32 bits)) init(0)

  val directIssue = if (fastPath) (state === State.IDLE && io.nativeIdle && io.cmd.valid) else False
  val issueInstr = directIssue.mux(io.cmd.instr, command.instr)
  val issueMode = directIssue.mux(io.cmd.mode, command.mode)
  val issueRs = directIssue.mux(io.cmd.rs, command.rs)
  val issueRsValid = directIssue.mux(io.cmd.rsValid, command.rsValid)
  val issueWritesRd = directIssue.mux(io.cmd.writesRd, command.writesRd)

  io.busy := state =/= State.IDLE || directIssue
  io.cmd.ready := state === State.IDLE && io.nativeIdle
  when(io.cmd.fire) {
    command := io.cmd.payload
    accepted := False
    gotResult := False
    state := State.ISSUE
  }
  io.xif.issue.valid := (state === State.ISSUE) || directIssue
  io.xif.issue.instr := issueInstr
  io.xif.issue.mode := issueMode
  io.xif.issue.id := id
  io.xif.issue.rs := issueRs
  io.xif.issue.rsValid := issueRsValid
  if (!fastPath) io.xif.issue.assertPersistence()
  when(io.xif.issue.fire) {
    if (fastPath) {
      when(directIssue) {
        command := io.cmd.payload
        gotResult := False
      }
    }
    accepted := io.xif.issueResponse.accept
    when(io.xif.issueResponse.accept) {
      assert(!io.xif.issueResponse.dualwrite && !io.xif.issueResponse.dualread.orR,
        "Unsupported dual register XIF transaction")
      assert(io.xif.issueResponse.writeback === issueWritesRd,
        "XIF scalar writeback disagrees with host resources")
      state := State.COMMIT
    } otherwise {
      result.assignFromBits(B(0, result.getBitsWidth bits))
      tval := issueInstr.asUInt
      state := State.REJECT_COMMIT
    }
  }
  // CV-X-IF v0.2 Commit interface: "The CPU shall perform a commit transaction
  // for every issue transaction, independent of the accept value", exactly one
  // cycle each. Accepted instructions commit on the cycle after the issue
  // handshake; rejected ones commit via the registered REJECT_COMMIT state so
  // every issue gets exactly one pulse and no instruction gets two.
  io.xif.commit.valid := (state === State.COMMIT) || (state === State.REJECT_COMMIT)
  io.xif.commit.id := id
  io.xif.commit.kill := False
  when(state === State.COMMIT) { state := State.WAIT }
  when(state === State.REJECT_COMMIT) { state := State.RESPONSE }

  io.xif.result.ready := !gotResult && (state === State.COMMIT || state === State.WAIT)
  when(io.xif.result.valid) {
    assert(state === State.COMMIT || state === State.WAIT, "Unowned XIF result")
    assert(!gotResult, "Duplicate XIF result")
    assert(io.xif.result.id === id, "XIF result ID does not match accepted instruction")
  }
  when(io.xif.result.fire) {
    result := io.xif.result.payload
    tval := io.faultTval
    gotResult := True
  }
  if (!fastPath) {
    when(state === State.WAIT && gotResult && io.nativeIdle) { state := State.RESPONSE }
    io.rsp.valid := state === State.RESPONSE
    io.rsp.accepted := accepted
    io.rsp.result := result
    io.rsp.tval := tval
  } else {
    val waitDone = (state === State.WAIT) && (gotResult || io.xif.result.fire) && io.nativeIdle
    io.rsp.valid := (state === State.RESPONSE) || waitDone || (state === State.REJECT_COMMIT && io.nativeIdle)
    io.rsp.accepted := accepted
    io.rsp.result := gotResult.mux(result, io.xif.result.payload)
    io.rsp.tval := accepted.mux(gotResult.mux(tval, io.faultTval), tval)
    when(waitDone && !io.rsp.ready) { state := State.RESPONSE }
  }
  io.rsp.assertPersistence()
  when(io.rsp.fire) {
    id := id + 1
    state := State.IDLE
  }
}
