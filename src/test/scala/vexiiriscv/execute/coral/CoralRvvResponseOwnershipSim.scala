package vexiiriscv.execute.coral

import spinal.core._
import spinal.core.sim._
import spinal.lib.bus.misc.{AddressMapping, SizeMapping}
import spinal.lib.bus.tilelink.{M2sTransfers, SizeRange}
import spinal.lib.sim.{FlowDriver, StreamMonitor}
import spinal.lib.system.tag.{MemoryTransfers, PmaRegion}
import vexiiriscv.{ParamSimple, VexiiRiscv}
import vexiiriscv.execute.ExecutePipelinePlugin
import vexiiriscv.execute.lsu.LsuCachelessPlugin
import vexiiriscv.fetch.FetchCachelessPlugin
import vexiiriscv.misc.PrivilegedPlugin

import scala.collection.mutable

/** CPU regression for the `sent` qualifier in CoralRvvPlugin.execute.myRsp.
  *
  *   sbt "Test/runMain vexiiriscv.execute.coral.CoralRvvResponseOwnershipSim"
  * Optional --wave; requires Verilator, but no native Coral RTL or ELF/toolchain.
  *
  * Uses the real dual-lane CPU, dispatch fences, CoralRvvPlugin and writeback.
  * Only CoralRvvControl's coprocessor side is a scripted fake. After a normal
  * vsetivli, each of 40 probes accepts an early vadd.vv and withholds its response
  * until the following vmv.x.s is active but its command has NOT handshaken.
  * At that point rspCnt == myIdx still refers to the previous vector command.
  * A legal, non-scalar vector response must be consumed without becoming the
  * new uop's myRsp/writeback/trap. The real scalar response follows only after
  * its own command, and a dependent ADDI plus CPU stores check each result.
  * The 81 commands/responses wrap both 5-bit counters twice; every probe,
  * including those spanning ordinal 31 -> 0, checks the exact unsent window.
  *
  * The fake does not implement vector arithmetic: scalar data are deliberately
  * distinct sentinels. This tests CPU response ownership, not native execution,
  * bridge legality/queue timing, coherence or RVV ISA conformance. Removing just
  * the `sent &&` guard must fail the exact-window myRsp assertion below (or the
  * production scalar-resource assertion), rather than merely timing out.
  */
object CoralRvvResponseOwnershipSim extends App {
  require(args.forall(_ == "--wave"), "Only --wave is supported")
  private val boot = 0x80000000L
  private val reports = boot + 0x2000
  private val doneAddress = reports + 0x7fc
  private val probeCount = 40
  private val vset = 0xcd0272d7L // vsetivli x5,4,e32,m1,ta,ma
  private val vectorAdd = 0x02848457L // vadd.vv v8,v8,v9: early, no scalar RD
  private val scalarMove = 0x428022d7L // vmv.x.s x5,v8: holds for scalar RD
  private val memory = mutable.Map.empty[Long, Int]
  private def writeWord(address: Long, word: Long): Unit =
    for (i <- 0 until 4) memory(address + i) = ((word >>> (8 * i)) & 255).toInt
  private def read(address: Long, bytes: Int): BigInt =
    (0 until bytes).foldLeft(BigInt(0)) { (v, i) =>
      v | (BigInt(memory.getOrElse(address + i, 0)) << (8 * i))
    }
  private var pc = boot
  private def emit(word: Long): Unit = { writeWord(pc, word); pc += 4 }
  private def addi(rd: Int, rs: Int, immediate: Int): Unit =
    emit(((immediate.toLong & 0xfff) << 20) | (rs << 15) | (rd << 7) | 0x13)
  private def lui(rd: Int, value: Long): Unit = emit((value & 0xfffff000L) | (rd << 7) | 0x37)
  private def store(rs: Int, base: Int, offset: Int): Unit = {
    require(offset >= 0 && offset < 2048)
    emit(((offset.toLong >> 5) << 25) | (rs << 20) | (base << 15) |
      (2 << 12) | ((offset & 31) << 7) | 0x23)
  }
  private case class Probe(index: Int, vectorPc: Long, scalarPc: Long, result: Long, poison: Long)

  lui(20, reports)
  addi(7, 0, 0x200)
  emit((0x300L << 20) | (7 << 15) | (2 << 12) | 0x73) // csrs mstatus,x7: VS Initial
  private val vsetPc = pc
  emit(vset)
  private val probes = (0 until probeCount).map { index =>
    addi(5, 0, 0x55) // neither old x5 nor the vector poison is the scalar result
    val vectorPc = pc
    emit(vectorAdd)
    val scalarPc = pc
    emit(scalarMove) // adjacent: no nop/fence/CSR provides the ownership barrier
    addi(6, 5, 1) // also exercises the real scalar dependency/bypass path
    store(5, 20, index * 8)
    store(6, 20, index * 8 + 4)
    Probe(index, vectorPc, scalarPc, 0x13579bdfL + index * 0x100L, 0xbad0cafeL + index)
  }
  addi(7, 0, 1)
  store(7, 20, 0x7fc)
  emit(0x0000006fL) // jal x0,0
  require(pc < reports && probeCount * 8 < 0x7fc, "Program/reports/completion signature overlap")
  private val expectedCommands = Seq((vsetPc, vset)) ++
    probes.flatMap(p => Seq((p.vectorPc, vectorAdd), (p.scalarPc, scalarMove)))
  private val expectedResponses = Seq((true, 4L)) ++
    probes.flatMap(p => Seq((false, p.poison), (true, p.result)))
  private val expectedWritebacks = Seq(4L) ++ probes.map(_.result)

  val param = new ParamSimple
  param.withCoralRvvExternal = true // implies experimental; no native coprocessor
  param.disableMmu = true
  param.decoders = 2
  param.lanes = 2
  param.fetchL1Enable = false
  param.lsuL1Enable = false
  param.resetVector = boot
  val sim = SimConfig.withVerilator.withConfig(SpinalConfig(defaultConfigForClockDomains =
    ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)))
    .workspaceName("CoralRvvResponseOwnershipSim")
    .addSimulatorFlag("-Wno-fatal")
    .addSimulatorFlag("-DVLEN_128")
  if (args.contains("--wave")) sim.withWave
  sim.compile {
    val plugins = param.plugins()
    val regions = mutable.ArrayBuffer[PmaRegion](new PmaRegion {
      override def mapping: AddressMapping = SizeMapping(boot, 0x10000L)
      override def transfers: MemoryTransfers = M2sTransfers(get = SizeRange.all, putFull = SizeRange.all)
      override def isMain: Boolean = true
      override def isExecutable: Boolean = true
    })
    plugins.foreach {
      case p: FetchCachelessPlugin => p.regions.load(regions)
      case p: LsuCachelessPlugin => p.regions.load(regions)
      case _ =>
    }
    val cpu = VexiiRiscv(plugins)
    cpu.rework {
      spinal.core.fiber.Fiber build new Area {
        val coral = cpu.host[CoralRvvPlugin].logic
        require(cpu.host[CoralRvvPlugin].externalCoprocessor && coral.coprocessor == null,
          "Ownership regression must not instantiate the native Coral coprocessor")
        coral.execute.active.simPublic()
        coral.execute.sent.simPublic()
        coral.execute.early.simPublic()
        coral.execute.myIdx.simPublic()
        coral.execute.cmdCnt.simPublic()
        coral.execute.rspCnt.simPublic()
        coral.execute.myRsp.simPublic()
        coral.wb.valid.simPublic()
        coral.wb.payload.simPublic()
        coral.trapPort.valid.simPublic()
        coral.flushPort.valid.simPublic()
        cpu.host[ExecutePipelinePlugin].isFreezed().simPublic()
      }
    }
    cpu
  }.doSim { dut =>
    val cd = dut.clockDomain
    val privileged = dut.host[PrivilegedPlugin].logic
    privileged.rdtime #= 0
    privileged.harts.foreach { hart =>
      hart.int.m.timer #= false
      hart.int.m.software #= false
      hart.int.m.external #= false
    }
    cd.forkStimulus(10)
    SimTimeout(1000000)

    val fetch = dut.host[FetchCachelessPlugin].logic.bus
    val fetchPending = mutable.Queue.empty[(Long, Int)]
    fetch.cmd.ready #= true
    StreamMonitor(fetch.cmd, cd) { p => fetchPending.enqueue((p.address.toLong, p.id.toInt)) }
    FlowDriver(fetch.rsp, cd) { p =>
      val valid = fetchPending.nonEmpty
      if (valid) {
        val (address, id) = fetchPending.dequeue()
        assert(address >= boot && address < boot + 0x10000, f"Unexpected fetch at 0x$address%x (trap?)")
        p.word #= read(address, p.p.dataWidth / 8)
        p.id #= id
        p.error #= false
      }
      valid
    }.setFactor(1.0f)

    val coral = dut.host[CoralRvvPlugin].logic
    val control = coral.control
    val bus = control.host
    val owner = coral.execute
    val frozen = dut.host[ExecutePipelinePlugin].isFreezed()
    bus.cmd.ready #= false
    bus.cmdEarly #= false
    bus.rsp.valid #= false
    bus.rsp.scalarWrite #= false
    bus.rsp.scalarData #= 0
    bus.rsp.illegal #= false
    control.config.vl #= 0
    control.config.vtype #= 0x80000000L // reset vill; normal vset response clears it
    control.completed #= false
    control.saturation.valid #= false
    control.saturation.payload #= false

    val accepted = mutable.ArrayBuffer.empty[(Long, Long)] // (PC, instruction), actual cmd.fire
    val responses = mutable.ArrayBuffer.empty[(Boolean, Long)] // actual rsp.fire
    val writebacks = mutable.ArrayBuffer.empty[Long]
    var completedProbes = 0
    var ownershipWindows = 0
    var cmdWraps = 0
    var rspWraps = 0
    var responderFinished = false
    StreamMonitor(bus.cmd, cd) { p =>
      accepted += ((p.pc.toLong, p.instruction.toLong))
      assert(accepted.size <= expectedCommands.size, "Unexpected/repeated Coral command")
      assert(accepted.last == expectedCommands(accepted.size - 1), "Coral command order/PC mismatch")
      if ((accepted.size & 31) == 0) cmdWraps += 1
    }
    StreamMonitor(bus.rsp, cd) { p =>
      assert(!p.illegal.toBoolean, "The fake returns only legal responses")
      responses += ((p.scalarWrite.toBoolean, p.scalarData.toLong))
      assert(responses.size <= accepted.size, "Response without an accepted command")
      assert(responses.last == expectedResponses(responses.size - 1), "Response order/payload mismatch")
      if (responses.size > 1 && (responses.size & 1) == 1) completedProbes += 1
      if ((responses.size & 31) == 0) rspWraps += 1
    }
    cd.onSamplings {
      assert(!coral.trapPort.valid.toBoolean && !coral.flushPort.valid.toBoolean && !bus.flush.toBoolean,
        "Legal fake responses must not trap/flush any uop")
      if (coral.wb.valid.toBoolean) writebacks += coral.wb.payload.toLong
    }

    val data = dut.host[LsuCachelessPlugin].getLsuCachelessBus()
    case class Access(address: Long, id: Int, value: BigInt, mask: BigInt)
    val dataPending = mutable.Queue.empty[Access]
    val stored = mutable.ArrayBuffer.empty[Long]
    var finished = false
    data.cmd.ready #= true
    StreamMonitor(data.cmd, cd) { p =>
      val address = p.address.toLong
      val isReport = address >= reports && address < reports + probeCount * 8 && (address & 3) == 0
      assert(p.write.toBoolean && (isReport || address == doneAddress),
        f"Unexpected scalar memory command at 0x$address%x")
      if (isReport) {
        val index = ((address - reports) / 8).toInt
        assert(completedProbes > index, s"Probe $index CPU store escaped before its actual scalar response")
      } else {
        assert(completedProbes == probeCount, "Completion signature preceded the final scalar response")
      }
      dataPending.enqueue(Access(address, p.id.toInt, p.data.toBigInt, p.mask.toBigInt))
    }
    FlowDriver(data.rsp, cd) { p =>
      val valid = dataPending.nonEmpty
      if (valid) {
        val access = dataPending.dequeue()
        val bytes = p.p.dataWidth / 8
        val aligned = access.address & ~(bytes.toLong - 1)
        for (i <- 0 until bytes if access.mask.testBit(i))
          memory(aligned + i) = ((access.value >> (8 * i)) & 255).toInt
        stored += access.address
        if (access.address == doneAddress) finished = true
        p.data #= 0
        p.id #= access.id
        p.error #= false
        if (p.scMiss != null) p.scMiss #= false
      }
      valid
    }.setFactor(1.0f)

    // Drivers change control inputs on falling edges. The one-unit settle after
    // each rising edge makes register checks independent of simulator delta order.
    def sampled(): Unit = { cd.waitSampling(); sleep(1) }
    def checkCommand(address: Long, instruction: Long): Unit = {
      assert(bus.cmd.valid.toBoolean && owner.active.toBoolean, "Expected active, offered Coral uop")
      assert(bus.cmd.pc.toLong == address && bus.cmd.instruction.toLong == instruction,
        f"Wrong offered command: pc=0x${bus.cmd.pc.toLong}%x insn=0x${bus.cmd.instruction.toLong}%08x")
    }
    def waitOffered(address: Long, instruction: Long): Unit = {
      cd.waitSamplingWhere(bus.cmd.valid.toBoolean)
      sleep(1)
      checkCommand(address, instruction)
      assert(!bus.cmd.ready.toBoolean && !owner.sent.toBoolean, "Offered command must not have fired")
    }
    def accept(address: Long, instruction: Long, early: Boolean, sequence: Int): Unit = {
      cd.waitFallingEdge()
      bus.cmdEarly #= early
      bus.cmd.ready #= true
      sleep(1)
      checkCommand(address, instruction)
      assert(!owner.sent.toBoolean && owner.cmdCnt.toInt == (sequence & 31))
      assert(!bus.rsp.valid.toBoolean, "Command and response are intentionally separate")
      sampled()
      bus.cmd.ready #= false
      bus.cmdEarly #= false
      assert(owner.sent.toBoolean && owner.myIdx.toInt == (sequence & 31) &&
        owner.cmdCnt.toInt == ((sequence + 1) & 31), "Accepted command must acquire its own ordinal")
      assert(owner.early.toBoolean == early)
      assert(accepted.size == sequence + 1)
    }
    def beginResponse(scalarWrite: Boolean, value: Long): Unit = {
      cd.waitFallingEdge()
      bus.rsp.scalarWrite #= scalarWrite
      bus.rsp.scalarData #= value
      bus.rsp.illegal #= false
      bus.rsp.valid #= true
      control.completed #= true
      sleep(1)
      assert(bus.rsp.ready.toBoolean, "CPU must absorb each in-order response")
    }
    def endResponse(): Unit = {
      sampled()
      bus.rsp.valid #= false
      control.completed #= false
      sleep(1)
    }
    def checkUnsentScalar(probe: Probe, rspSequence: Int): Unit = {
      val vectorSequence = 1 + probe.index * 2
      checkCommand(probe.scalarPc, scalarMove)
      assert(!bus.cmd.ready.toBoolean && !owner.sent.toBoolean && accepted.size == vectorSequence + 1,
        s"Probe ${probe.index}: regression requires a new uop which has NOT sent its command")
      assert(owner.myIdx.toInt == (vectorSequence & 31) && owner.rspCnt.toInt == (rspSequence & 31) &&
        owner.cmdCnt.toInt == ((vectorSequence + 1) & 31), "Unsent scalar still holds the previous early uop's myIdx")
      assert(!owner.myRsp.toBoolean,
        s"Probe ${probe.index}: late vector response was mistaken for unsent scalar response (missing sent guard)")
      assert(!coral.wb.valid.toBoolean && !coral.trapPort.valid.toBoolean && !coral.flushPort.valid.toBoolean,
        "Late early-vector response must not write back or trap the unsent scalar uop")
      assert(frozen.toBoolean, "Unsent scalar uop must remain frozen")
    }

    fork {
      waitOffered(vsetPc, vset)
      accept(vsetPc, vset, early = false, sequence = 0)
      beginResponse(scalarWrite = true, value = 4)
      control.config.vl #= 4
      control.config.vtype #= 0xd0 // e32,m1,ta,ma
      sleep(1)
      assert(owner.myRsp.toBoolean && coral.wb.valid.toBoolean, "Normal vset response must own its uop")
      endResponse()
      assert(owner.rspCnt.toInt == 1 && writebacks.toSeq == Seq(4L))

      for (probe <- probes) {
        val vectorSequence = 1 + probe.index * 2
        val scalarSequence = vectorSequence + 1
        val priorWritebacks = expectedWritebacks.take(probe.index + 1)
        waitOffered(probe.vectorPc, vectorAdd)
        accept(probe.vectorPc, vectorAdd, early = true, sequence = vectorSequence)
        // No vector response yet. Reaching the following offered command proves
        // early release really happened, rather than a merely delayed scalar test.
        waitOffered(probe.scalarPc, scalarMove)
        for (_ <- 0 until 3) { checkUnsentScalar(probe, vectorSequence); sampled() }
        assert(responses.size == vectorSequence, "Early vector response must still be pending")

        beginResponse(scalarWrite = false, value = probe.poison)
        assert(owner.rspCnt.toInt == owner.myIdx.toInt,
          "Exact regression window was missed: old response must match the stale myIdx")
        checkUnsentScalar(probe, vectorSequence) // rsp.valid && ordinal match && active && !sent
        endResponse()
        assert(responses.size == scalarSequence && owner.rspCnt.toInt == (scalarSequence & 31),
          "Old response must be consumed exactly once, including modulo-32 wrap")
        assert(writebacks.toSeq == priorWritebacks, "Old vector response produced a scalar writeback")
        checkUnsentScalar(probe, scalarSequence)
        ownershipWindows += 1
        for (_ <- 0 until 3) { sampled(); checkUnsentScalar(probe, scalarSequence) }

        accept(probe.scalarPc, scalarMove, early = false, sequence = scalarSequence)
        assert(owner.rspCnt.toInt == owner.myIdx.toInt, "Scalar command needs its own response ordinal")
        for (_ <- 0 until 4) {
          sampled()
          assert(owner.active.toBoolean && owner.sent.toBoolean && frozen.toBoolean)
          assert(!bus.cmd.valid.toBoolean && !owner.myRsp.toBoolean && !coral.wb.valid.toBoolean,
            "Sent scalar must wait for its actual response, without duplicate commands/writebacks")
        }
        beginResponse(scalarWrite = true, value = probe.result)
        assert(owner.sent.toBoolean && owner.myRsp.toBoolean && coral.wb.valid.toBoolean,
          "Actual scalar response must complete the sent scalar uop")
        assert(coral.wb.payload.toLong == probe.result)
        endResponse()
        assert(owner.rspCnt.toInt == ((scalarSequence + 1) & 31) &&
          writebacks.toSeq == expectedWritebacks.take(probe.index + 2))
      }
      responderFinished = true
    }

    var cycles = 0
    while (!finished && cycles < 50000) { cd.waitSampling(); cycles += 1 }
    assert(finished && responderFinished, s"CPU ownership regression timed out after $cycles cycles")
    assert(ownershipWindows == probeCount && completedProbes == probeCount,
      "Every probe must exercise the exact late-response/unsent-uop window and genuine scalar completion")
    assert(cmdWraps == 2 && rspWraps == 2, "Command and response ordinal modulo-32 wraps were not covered")
    assert(owner.cmdCnt.toInt == (expectedCommands.size & 31) && owner.rspCnt.toInt == (expectedResponses.size & 31))
    assert(accepted.toSeq == expectedCommands)
    assert(responses.toSeq == expectedResponses)
    assert(writebacks.toSeq == expectedWritebacks, "Unexpected/repeated Coral scalar writeback")
    val expectedStores = probes.flatMap(p => Seq(reports + p.index * 8, reports + p.index * 8 + 4)) :+ doneAddress
    assert(stored.toSeq == expectedStores, "Missing/repeated/reordered result stores")
    for (probe <- probes) {
      assert(read(reports + probe.index * 8, 4) == BigInt(probe.result),
        s"Probe ${probe.index}: actual scalar result did not reach architectural x5")
      assert(read(reports + probe.index * 8 + 4, 4) == BigInt(probe.result + 1),
        s"Probe ${probe.index}: dependent ADDI used a stale/poison scalar result")
    }
    assert(read(doneAddress, 4) == 1, "Bad completion signature")
    println(s"CORAL_RVV_RESPONSE_OWNERSHIP_SIM PASS ($ownershipWindows exact unsent-uop windows, " +
      s"$cmdWraps/$rspWraps ordinal wraps, scalar writeback, $cycles cycles)")
  }
}
