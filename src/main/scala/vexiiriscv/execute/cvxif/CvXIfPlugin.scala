package vexiiriscv.execute.cvxif

import spinal.core._
import spinal.lib._
import spinal.lib.misc.plugin.FiberPlugin
import spinal.lib.misc.pipeline._
import vexiiriscv.Global
import vexiiriscv.decode.Decode
import vexiiriscv.execute.{Execute, LaneLayer, WriteBackPlugin}
import vexiiriscv.misc.TrapService
import vexiiriscv.riscv._
import vexiiriscv.schedule.{DispatchPlugin, ReschedulePlugin}

/** Host instruction resources are static; acceptance and ISA/config legality
  * remain the extension's responsibility. No native CSR/custom0 fallback is
  * stolen by this plugin. The first implementation is deliberately serialized.
  */
class CvXIfPlugin(val layer: LaneLayer,
                  val encodings: Seq[SingleDecoding],
                  val busParameter: CvXIfBusParameter = CvXIfBusParameter(),
                  val at: Int = 0,
                  var externalBus: Boolean = true,
                  val fastPath: Boolean = false) extends FiberPlugin {
  val logic = during setup new Area {
    val wbp = host.find[WriteBackPlugin](p => p.rf == IntRegFile && p.lane == layer.lane)
    val dispatch = host[DispatchPlugin]
    val schedule = host[ReschedulePlugin]
    val traps = host[TrapService]
    val early = retains(layer.lane.uopLock, wbp.elaborationLock,
      dispatch.elaborationLock, schedule.elaborationLock, traps.trapLock)
    val late = retains(layer.lane.pipelineLock)
    awaitBuild()

    val enabled = Bool().allowOverride
    enabled := True
    val preIssueIllegal = Bool().allowOverride
    preIssueIllegal := False
    val xif = CvXIfBus(busParameter)
    val nativeIdle = Bool()
    val faultTval = UInt(32 bits)
    if (externalBus) { master(xif); in(nativeIdle, faultTval) }
    val completed = Flow(Bool())
    completed.valid := False
    completed.payload := False
    val bridge = new CvXIfBridge(busParameter, fastPath = fastPath)
    xif <> bridge.io.xif
    bridge.io.nativeIdle := nativeIdle
    bridge.io.faultTval := faultTval

    // Never wait for posted scalar stores from a globally frozen execute stage.
    host.findOption[vexiiriscv.execute.lsu.LsuDrainService](_ => true).foreach { ordering =>
      dispatch.haltDispatchWhen(!ordering.isDrained)
    }
    val SELECTED = Payload(Bool())
    val WRITES_RD = Payload(Bool())
    val READS_RS1 = Payload(Bool())
    val READS_RS2 = Payload(Bool())
    layer.lane.setDecodingDefault(SELECTED, False)
    layer.lane.setDecodingDefault(WRITES_RD, False)
    layer.lane.setDecodingDefault(READS_RS1, False)
    layer.lane.setDecodingDefault(READS_RS2, False)
    val wb = wbp.createPort(at)
    for (instruction <- encodings) {
      val op = layer.add(instruction)
      val reads = List(RS1, RS2).map(r => instruction.resources.contains(IntRegFile -> r))
      for ((r, used) <- List(RS1, RS2).zip(reads) if used) op.addRsSpec(r, executeAt = at)
      val writes = instruction.resources.contains(IntRegFile -> RD)
      op.addDecoding(SELECTED -> True, WRITES_RD -> Bool(writes),
        READS_RS1 -> Bool(reads.head), READS_RS2 -> Bool(reads(1)))
      op.setCompletion(at)
      op.dontFlushFrom(at)
      op.mayFlushUpTo(at)
      dispatch.fenceOlder(instruction)
      if (writes) wbp.addMicroOp(wb, op)
    }
    val age = layer.lane.getExecuteAge(at)
    val trap = traps.newTrap(age, Execute.LANE_AGE_WIDTH)
    val flush = schedule.newFlushPort(age, Execute.LANE_AGE_WIDTH, true)
    early.release()
    val execute = new layer.Execute(at) {
      val active = isValid && SELECTED
      val permitted = enabled && !preIssueIllegal
      val preIssueReady = if (!fastPath) True else (permitted || !enabled || nativeIdle)
      val sent = RegInit(False)
      when(bridge.io.cmd.fire) { sent := True }
      when(!layer.lane.isFreezed()) { sent := False }
      bridge.io.cmd.valid := active && permitted && !sent
      bridge.io.cmd.instr := Decode.UOP.resized
      bridge.io.cmd.mode := B"11" // first profile: single machine-mode hart
      bridge.io.cmd.rs(0) := READS_RS1.mux(up(layer.lane(IntRegFile, RS1)), B(0, 32 bits))
      bridge.io.cmd.rs(1) := READS_RS2.mux(up(layer.lane(IntRegFile, RS2)), B(0, 32 bits))
      // An unused source is available as zero; do not stall on vector indices.
      bridge.io.cmd.rsValid := B"11"
      bridge.io.cmd.writesRd := WRITES_RD
      bridge.io.cmd.assertPersistence()
      bridge.io.rsp.ready := True
      val response = sent && bridge.io.rsp.valid
      val failed = !bridge.io.rsp.accepted || bridge.io.rsp.result.exc ||
        bridge.io.rsp.result.err || bridge.io.rsp.result.dbg
      layer.lane.freezeWhen(active && ((permitted && !response) || !preIssueReady))
      wb.valid := active && permitted && response && !failed && WRITES_RD && bridge.io.rsp.result.we
      wb.payload := bridge.io.rsp.result.data
      when(active && permitted && response && !failed) {
        when(bridge.io.rsp.result.we) {
          assert(WRITES_RD, "XIF result writes an undeclared scalar destination")
          assert(bridge.io.rsp.result.rd === Decode.UOP(11 downto 7).asUInt,
            "XIF result writes the wrong architectural register")
        }
        completed.valid := True
        completed.payload := True
      }
      flush.valid := False
      flush.hartId := Global.HART_ID
      flush.uopId := Decode.UOP_ID
      flush.laneAge := Execute.LANE_AGE
      flush.self := False
      trap.valid := False
      trap.exception := True
      trap.code := CSR.MCAUSE_ENUM.ILLEGAL_INSTRUCTION
      trap.tval := Decode.UOP.resized
      trap.tval2 := 0
      trap.arg := 0
      trap.laneAge := Execute.LANE_AGE
      // A pre-issue VS/legality rejection must not inherit a prior native fault.
      when(response && bridge.io.rsp.accepted && bridge.io.rsp.result.exc) {
        trap.code := bridge.io.rsp.result.exccode.resized
        trap.tval := bridge.io.rsp.tval.asBits.resized
      }
      when(active && ((!permitted && preIssueReady) || (response && failed))) {
        trap.valid := True
        flush.valid := True
        bypass(Global.TRAP) := True
        bypass(Global.COMMIT) := False
      }
    }
    late.release()
  }
}
