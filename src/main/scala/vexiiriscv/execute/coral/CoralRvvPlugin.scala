package vexiiriscv.execute.coral

import spinal.core._
import spinal.lib._
import spinal.lib.misc.plugin.FiberPlugin
import spinal.lib.misc.pipeline._
import vexiiriscv.Global
import vexiiriscv.decode.Decode
import vexiiriscv.execute.{CsrService, Execute, LaneLayer, VectorStateService, WriteBackPlugin}
import vexiiriscv.misc.{PrivilegedPlugin, TrapService}
import vexiiriscv.riscv._
import vexiiriscv.schedule.{DispatchPlugin, ReschedulePlugin}

/** Standard RVV instruction extension using the same resource/issue/writeback
  * machinery as other Vexii execution plugins. The protocol adapter owns native
  * Coral timing; this plugin owns the host instruction's architectural lifetime.
  *
  * The initial instruction allowlist is intentionally not a Zve32x declaration.
  * Memory and the full legality/exception contract must pass their own gates.
  */
class CoralRvvPlugin(val layer: LaneLayer,
                     val forkAt: Int = 0,
                     val joinAt: Int = 0,
                     val withMemory: Boolean = false,
                     val externalCoprocessor: Boolean = false,
                     val vramAt: BigInt = 0,
                     val vramBytes: Int = 0) extends FiberPlugin with VectorStateService {
  val vectorState = during build new Area { val dirty = False }
  override def vectorGotDirty(): Bool = vectorState.dirty
  require(forkAt == joinAt, "Serialized Coral issue and completion must share one execution stage")

  val logic = during setup new Area {
    val wbp = host.find[WriteBackPlugin](p => p.rf == IntRegFile && p.lane == layer.lane)
    val dispatch = host[DispatchPlugin]
    val schedule = host[ReschedulePlugin]
    val traps = host[TrapService]
    val csrs = host[CsrService]
    val early = retains(layer.lane.uopLock, wbp.elaborationLock,
      dispatch.elaborationLock, schedule.elaborationLock, traps.trapLock)
    val late = retains(layer.lane.pipelineLock, csrs.csrLock)
    awaitBuild()

    // Conservative admission barrier for cached posted stores. Unlike execute
    // freeze, dispatch halt lets older instructions and store retries progress.
    // Only a backend with retired posted stores provides this service; the
    // cacheless LSU is already ordered by fenceOlder plus acknowledged stores.
    // Coherence itself is supplied by the SoC memory fabric, not this predicate.
    if (withMemory) {
      host.findOption[vexiiriscv.execute.lsu.LsuDrainService](_ => true).foreach { ordering =>
        dispatch.haltDispatchWhen(!ordering.isDrained)
      }
    }

    // Same boundary as a CFU: the host owns instruction lifetime and CSRs,
    // while the independently instantiable component owns native RVV timing.
    val control = CoralRvvControl()
    val bus = control.host
    val coprocessor = (!externalCoprocessor) generate new CoralRvvCoprocessor(
      withMemory = withMemory, vramAt = vramAt, vramBytes = vramBytes)
    val memory = (!externalCoprocessor && withMemory) generate master(CoralRvvMemoryBus())
    val local = (!externalCoprocessor && withMemory && vramBytes > 0) generate master(CoralRvvLocalBus())
    if (externalCoprocessor) {
      master(control)
    } else {
      coprocessor.io.control <> control
      if (withMemory) memory <> coprocessor.io.memory
      else CoralRvvMemoryBus.tieOff(coprocessor.io.memory)
      if (withMemory && vramBytes > 0) local <> coprocessor.io.local
      else CoralRvvLocalBus.tieOff(coprocessor.io.local)
    }
    val privileged = host[PrivilegedPlugin]
    val csr = new CoralRvvCsr(csrs, control, privileged.vectorEnable(0))
    vectorState.dirty setWhen(csr.dirty)
    val SELECTED = Payload(Bool())
    val WRITES_SCALAR = Payload(Bool())
    layer.lane.setDecodingDefault(SELECTED, False)
    layer.lane.setDecodingDefault(WRITES_SCALAR, False)
    val wb = wbp.createPort(joinAt)

    // Every arithmetic/config description the Coral backend can execute, plus
    // the memory forms when the memory engine is enabled. The bridge re-checks
    // each one's architectural requirements before issue.
    val enabledInstructions = CoralRvvInstructions.supportedDescriptions.map(_.microOp) ++
      (if (withMemory) CoralRvvInstructions.memoryDescriptions.map(_.microOp) else Nil)
    for (instruction <- enabledInstructions) {
      val op = layer.add(instruction)
      for (access <- List(RS1, RS2) if instruction.resources.contains(IntRegFile -> access)) {
        op.addRsSpec(access, executeAt = forkAt)
      }
      val writesScalar = instruction.resources.contains(IntRegFile -> RD)
      op.addDecoding(SELECTED -> True, WRITES_SCALAR -> Bool(writesScalar))
      op.setCompletion(joinAt)
      op.dontFlushFrom(forkAt)
      op.mayFlushUpTo(joinAt)
      dispatch.fenceOlder(instruction)
      if (writesScalar) wbp.addMicroOp(wb, op)
    }

    val age = layer.lane.getExecuteAge(joinAt)
    val trapPort = traps.newTrap(age, Execute.LANE_AGE_WIDTH)
    val flushPort = schedule.newFlushPort(age, Execute.LANE_AGE_WIDTH, true)
    early.release()

    val execute = new layer.Execute(forkAt) {
      // Like CsrAccessPlugin/EnvPlugin, a protected instruction's own flush
      // must not feed back through isCancel into its trap-valid decision.
      val active = isValid && SELECTED
      val sent = RegInit(False)
      val early = RegInit(False)
      val myIdx = Reg(UInt(5 bits)) init (0)
      val cmdCnt = Reg(UInt(5 bits)) init (0)
      val rspCnt = Reg(UInt(5 bits)) init (0)
      // The bridge emits one response per accepted command, in order, so the
      // in-lane uop recognizes its own response by ordinal position. Early
      // class responses for already-released uops are simply consumed.
      // myIdx still names the previous uop until this one has sent its command.
      // A late early-class response must not write back or trap the next uop.
      val myRsp = sent && bus.rsp.valid && (rspCnt === myIdx)
      when(bus.cmd.fire) {
        sent := True
        early := bus.cmdEarly
        myIdx := cmdCnt
        cmdCnt := cmdCnt + 1
      }
      when(!layer.lane.isFreezed()) { sent := False }

      val disabled = !privileged.vectorEnable(0)
      // Cacheless stores complete only after their response; fenceOlder above
      // already orders them. Never wait for a cached store buffer while freezing
      // execute: its retries need this same pipeline to advance.
      bus.cmd.valid := active && !sent && !disabled
      bus.cmd.instruction := Decode.UOP.resized
      bus.cmd.pc := apply(Global.PC).resized
      bus.cmd.rs1 := up(layer.lane(IntRegFile, RS1))
      bus.cmd.rs2 := up(layer.lane(IntRegFile, RS2))
      bus.flush := False

      // Early-class commands (pure arithmetic, non-trivial memory loads) have
      // nothing to report once the bridge has accepted them: the uop releases
      // the lane at cmd.fire and its response is absorbed by position. Every
      // other class holds the lane until its own response (the setRdSpec
      // writeback path and the precise-trap path both need the uop in lane).
      bus.cmd.assertPersistence()
      bus.rsp.ready := True
      when(bus.rsp.fire) { rspCnt := rspCnt + 1 }
      layer.lane.freezeWhen(active && !disabled && !(sent && (early || myRsp)))
      wb.valid := active && !disabled && WRITES_SCALAR && myRsp && !bus.rsp.illegal
      vectorState.dirty setWhen(bus.rsp.fire && !bus.rsp.illegal)
      wb.payload := bus.rsp.scalarData

      flushPort.valid := False
      flushPort.hartId := Global.HART_ID
      flushPort.uopId := Decode.UOP_ID
      flushPort.laneAge := Execute.LANE_AGE
      flushPort.self := False
      trapPort.valid := False
      trapPort.exception := True
      trapPort.code := CSR.MCAUSE_ENUM.ILLEGAL_INSTRUCTION
      trapPort.tval := Decode.UOP.resized
      trapPort.tval2 := 0
      trapPort.arg := 0
      trapPort.laneAge := Execute.LANE_AGE
      when(active && (disabled || (myRsp && bus.rsp.illegal))) {
        trapPort.valid := True
        flushPort.valid := True
        bypass(Global.TRAP) := True
        bypass(Global.COMMIT) := False
        bus.flush := True
      }
      when(active && myRsp && !bus.rsp.illegal) {
        assert(bus.rsp.scalarWrite === WRITES_SCALAR,
          "Coral scalar response disagrees with instruction resources")
      }
    }
    late.release()
  }
}
