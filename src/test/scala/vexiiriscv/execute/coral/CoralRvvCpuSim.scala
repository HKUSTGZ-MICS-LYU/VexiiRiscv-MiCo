package vexiiriscv.execute.coral

import spinal.core._
import spinal.core.sim._
import spinal.lib.bus.misc.{AddressMapping, SizeMapping}
import spinal.lib.bus.tilelink.{M2sTransfers, SizeRange}
import spinal.lib.sim.{FlowDriver, StreamMonitor}
import spinal.lib.system.tag.{MemoryTransfers, PmaRegion}
import vexiiriscv.{ParamSimple, VexiiRiscv}
import vexiiriscv.execute.lsu.LsuCachelessPlugin
import vexiiriscv.fetch.FetchCachelessPlugin
import vexiiriscv.misc.PrivilegedPlugin

import scala.collection.mutable

/** Native CPU regressions: architectural M-mode VS/CSR/saturation, followed
  * by independent dual-lane cacheless scalar-store/vector-load ordering.
  *
  * From the repository root, in the mico environment:
  *   sbt "Test/runMain vexiiriscv.execute.coral.CoralRvvCpuSim"
  * Requires Verilator and the checked-in Coral RTL; no RISC-V toolchain or ELF.
  * Optional argument --wave enables waves. All assembly and memory are in-process.
  * This tests the experimental instruction allowlist, not complete RVV compliance.
  */
object CoralRvvCpuSim extends App {
  require(args.forall(_ == "--wave"), "Only --wave is supported")
  private val boot = 0x80000000L
  private val handler = boot + 0x1000
  private val reports = boot + 0x2000
  private val trapLog = boot + 0x3000
  private val doneAddress = reports + 0x7fc
  private val statusMask = 0x80000600L // RV32 SD and mstatus.VS[10:9]
  private val dirtyStatus = 0x80000600L
  // Shared only where the two scenarios have the same contract. Each program
  // owns its byte memory; scalar data responders deliberately remain separate.
  private class Program {
    val memory = mutable.Map.empty[Long, Int]
    var pc = boot
    def writeWord(address: Long, word: Long): Unit =
      for (i <- 0 until 4) memory(address + i) = ((word >>> (i * 8)) & 0xff).toInt
    def read(address: Long, bytes: Int): BigInt =
      (0 until bytes).foldLeft(BigInt(0)) { (v, i) =>
        v | (BigInt(memory.getOrElse(address + i, 0)) << (8 * i))
      }
    def emit(word: Long): Unit = { writeWord(pc, word); pc += 4 }
    def addi(rd: Int, rs: Int, immediate: Int): Unit =
      emit(((immediate.toLong & 0xfff) << 20) | (rs << 15) | (rd << 7) | 0x13)
    def lui(rd: Int, value: Long): Unit = emit((value & 0xfffff000L) | (rd << 7) | 0x37)
    def csr(address: Int, funct3: Int, rd: Int, rs: Int): Unit =
      emit((address.toLong << 20) | (rs << 15) | (funct3 << 12) | (rd << 7) | 0x73)
    def store(rs: Int, base: Int, offset: Int): Unit = {
      require(offset >= 0 && offset < 2048)
      emit(((offset.toLong >> 5) << 25) | (rs << 20) | (base << 15) |
        (2 << 12) | ((offset & 31) << 7) | 0x23)
    }
  }

  private def runCpu(name: String, program: Program, withMemory: Boolean, lanes: Int)
                    (scenario: VexiiRiscv => Unit): Unit = {
    val param = new ParamSimple
    param.withCoralRvvExperimental = true
    param.withCoralRvvMemory = withMemory
    param.disableMmu = true
    param.decoders = lanes
    param.lanes = lanes
    param.fetchL1Enable = false
    param.lsuL1Enable = false
    param.resetVector = boot
    val sim = SimConfig.withVerilator.withConfig(SpinalConfig(defaultConfigForClockDomains =
      ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)))
      .workspaceName(name)
      .addSimulatorFlag("-Wno-fatal")
      .addSimulatorFlag("-DVLEN_128")
      .addSimulatorFlag("-I" + CoralRvvCore.rtlIncludeDirectory())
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
      if (withMemory) cpu.rework {
        spinal.core.fiber.Fiber build new Area {
          cpu.host[CoralRvvPlugin].logic.bus.cmd.valid.simPublic()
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
      val fetch = dut.host[FetchCachelessPlugin].logic.bus
      val pending = mutable.Queue.empty[(Long, Int)]
      fetch.cmd.ready #= true
      StreamMonitor(fetch.cmd, cd) { p => pending.enqueue((p.address.toLong, p.id.toInt)) }
      FlowDriver(fetch.rsp, cd) { p =>
        val valid = pending.nonEmpty
        if (valid) {
          val (address, id) = pending.dequeue()
          p.word #= program.read(address, p.p.dataWidth / 8)
          p.id #= id
          p.error #= (address < boot || address >= boot + 0x10000)
        }
        valid
      }.setFactor(1.0f)
      scenario(dut)
    }
  }

  private val program = new Program
  import program._
  private val checks = mutable.ArrayBuffer[(String, Long, Long)]()
  private val expectedTraps = mutable.ArrayBuffer[(Long, Long)]()
  private def expectRegister(name: String, rd: Int, value: Long, mask: Long = 0xffffffffL): Unit = {
    store(rd, 20, checks.size * 4)
    checks += ((name, value, mask))
  }
  private def expectCsr(name: String, address: Int, value: Long, mask: Long = 0xffffffffL): Unit = {
    csr(address, 2, 6, 0) // CSRRS with rs1=x0 is read-only
    expectRegister(name, 6, value, mask)
  }
  private def status(name: String, expected: Long): Unit = expectCsr(name, 0x300, expected, statusMask)
  private def illegal(word: Long): Unit = { expectedTraps += ((pc, word)); emit(word) }
  private def initial(): Unit = {
    addi(6, 0, 0x600)
    csr(0x300, 3, 0, 6) // CSRRC: clear VS, also clears SD's derived contribution
    addi(6, 0, 0x200)
    csr(0x300, 2, 0, 6) // CSRRS mstatus,0x200: VS=Initial
  }

  lui(20, reports)
  lui(21, trapLog)
  lui(6, handler)
  csr(0x305, 1, 0, 6) // mtvec, direct mode
  status("reset VS Off and SD clear", 0)
  // Even a legal vset must trap while VS is Off; this is not just reset vill.
  illegal(0xcd0272d7L) // vsetivli x5,4,e32,m1,ta,ma
  illegal(0x02000457L) // vadd.vv v8,v0,v0
  illegal(0xc22022f3L) // csrr x5,vlenb
  status("disabled traps leave VS Off", 0)

  initial()
  status("CSRRS sets VS Initial without SD", 0x200)
  expectCsr("vlenb enabled", 0xc22, 16)
  status("read-only vector CSR does not dirty", 0x200)
  emit(0xcd0272d7L)
  expectRegister("vsetivli scalar VL", 5, 4)
  status("vsetivli marks VS Dirty and SD", dirtyStatus)
  expectCsr("vl", 0xc20, 4)
  expectCsr("vtype", 0xc21, 0xd0)
  initial()
  addi(5, 0, 7)
  emit(0x5e02c457L) // vmv.v.x v8,x5
  status("broadcast marks VS Dirty and SD", dirtyStatus)
  addi(5, 0, 3)
  emit(0x5e02c4d7L) // vmv.v.x v9,x5
  initial()
  emit(0x02848457L) // vadd.vv v8,v8,v9
  status("add marks VS Dirty and SD", dirtyStatus)
  emit(0x428022d7L) // vmv.x.s x5,v8
  expectRegister("broadcast/add/extract result", 5, 10)

  for ((name, address, value) <- Seq(("vstart", 0x008, 1), ("vxrm", 0x00a, 2),
                                    ("vxsat", 0x009, 1), ("vcsr", 0x00f, 3))) {
    initial()
    status(s"$name pre-write Initial", 0x200)
    addi(6, 0, value)
    csr(address, 1, 0, 6)
    status(s"$name software write marks Dirty and SD", dirtyStatus)
    expectCsr(s"$name software readback", address, value)
  }
  // Exercise backend saturation retirement through the architectural CSRs.
  csr(0x008, 1, 0, 0) // clear vstart left by the software-write test
  csr(0x009, 1, 0, 0) // clear vxsat
  emit(0xcc0272d7L) // vsetivli x5,4,e8,m1,ta,ma
  addi(5, 0, 120)
  emit(0x5e02c457L)
  addi(5, 0, 20)
  emit(0x5e02c4d7L)
  initial()
  emit(0x86848457L) // vsadd.vv v8,v8,v9 -> signed e8 saturation
  status("saturating add marks Dirty and SD", dirtyStatus)
  expectCsr("saturating add sets vxsat", 0x009, 1)
  expectCsr("saturation visible through vcsr alias", 0x00f, 3)
  emit(0x428022d7L)
  expectRegister("signed e8 saturation result", 5, 127)
  csr(0x009, 1, 0, 0)
  expectCsr("software clears sticky vxsat", 0x009, 0)
  addi(5, 0, 7)
  emit(0x5e02c457L)
  addi(5, 0, 3)
  emit(0x5e02c4d7L)
  emit(0x86848457L)
  expectCsr("nonsaturating add leaves vxsat clear", 0x009, 0)
  expectCsr("clearing vxsat preserves vxrm alias", 0x00f, 2)
  emit(0x428022d7L)
  expectRegister("nonsaturating signed add result", 5, 10)
  // Restore the alias value for the following read-only state checks.
  addi(6, 0, 1)
  csr(0x009, 1, 0, 6)
  // vxrm and vxsat alias vcsr; reads remain side-effect-free after clearing Dirty.
  initial()
  expectCsr("vcsr aliases vxrm", 0x00a, 1)
  expectCsr("vcsr aliases vxsat", 0x009, 1)
  status("vector CSR reads preserve Initial", 0x200)
  addi(6, 0, 0x600)
  csr(0x300, 3, 0, 6)
  status("software clearing VS also clears SD", 0)
  illegal(0x02848457L)
  illegal(0xc22022f3L)
  illegal(0x00801073L) // csrw vstart,x0 must also trap while disabled
  status("disabled operations do not resurrect Dirty", 0)
  expectRegister("exact trap count", 21, trapLog + expectedTraps.size * 12)
  addi(6, 0, 1)
  store(6, 20, 0x7fc)
  emit(0x0000006fL) // jal x0,0
  require(pc < handler, "Program overlaps trap handler")

  // Log mcause/mepc/mtval, skip exactly one 32-bit instruction, and resume.
  // Reserved scratch x28..x30 preserve the program's values across exceptions.
  program.pc = handler
  csr(0x342, 2, 28, 0)
  csr(0x341, 2, 29, 0)
  csr(0x343, 2, 30, 0)
  store(28, 21, 0)
  store(29, 21, 4)
  store(30, 21, 8)
  addi(21, 21, 12)
  addi(29, 29, 4)
  csr(0x341, 1, 0, 29)
  emit(0x30200073L) // mret

  // Scenario 1: architectural VS/CSR/saturation checks with memory disabled.
  runCpu("CoralRvvCpuSim", program, withMemory = false, lanes = 1) { dut =>
    val cd = dut.clockDomain
    val data = dut.host[LsuCachelessPlugin].getLsuCachelessBus()
    case class Access(address: Long, id: Int, write: Boolean, value: BigInt, mask: BigInt)
    val dataPending = mutable.Queue[Access]()
    var finished = false
    data.cmd.ready #= true
    StreamMonitor(data.cmd, cd) { p =>
      dataPending.enqueue(Access(p.address.toLong, p.id.toInt, p.write.toBoolean,
        p.data.toBigInt, p.mask.toBigInt))
    }
    FlowDriver(data.rsp, cd) { p =>
      val valid = dataPending.nonEmpty
      if (valid) {
        val access = dataPending.dequeue()
        val bytes = p.p.dataWidth / 8
        val aligned = access.address & ~(bytes.toLong - 1)
        val error = access.address < boot || access.address >= boot + 0x10000
        if (access.write && !error) {
          for (i <- 0 until bytes if access.mask.testBit(i))
            memory(aligned + i) = ((access.value >> (8 * i)) & 0xff).toInt
          if (access.address == doneAddress) finished = true
        }
        p.data #= read(aligned, bytes)
        p.id #= access.id
        p.error #= error
        if (p.scMiss != null) p.scMiss #= false
      }
      valid
    }.setFactor(1.0f)

    // Bound both bridge deadlock and repeated/unexpected exception loops.
    var cycles = 0
    while (!finished && cycles < 100000) { cd.waitSampling(); cycles += 1 }
    assert(finished, s"CPU timed out after $cycles cycles (VS-off issue may be hanging)")
    assert(read(doneAddress, 4) == 1, "Bad completion signature")
    for (((name, expected, mask), index) <- checks.zipWithIndex) {
      val actual = read(reports + index * 4, 4).toLong
      assert((actual & mask) == expected,
        f"$name: actual=0x$actual%08x mask=0x$mask%08x expected=0x$expected%08x")
    }
    for (((expectedPc, instruction), index) <- expectedTraps.zipWithIndex) {
      val address = trapLog + index * 12
      assert(read(address, 4) == 2, s"Trap $index must be illegal instruction")
      assert(read(address + 4, 4) == BigInt(expectedPc), f"Trap $index has wrong mepc; expected 0x$expectedPc%08x")
      assert(read(address + 8, 4) == BigInt(instruction), f"Trap $index has wrong mtval; expected 0x$instruction%08x")
    }
    println(s"CORAL_RVV_CPU_SIM PASS (${checks.size} checks, ${expectedTraps.size} precise traps, $cycles cycles)")
  }

  private def runOrdering(): Unit = {
    val source = boot + 0x2000
    val result = source + 4
    val expected = 0x12345678L
    val delayCycles = 40
    val orderingProgram = new Program
    import orderingProgram._

    writeWord(source, 0xa5a5a5a5L) // stale data must not satisfy the check
    lui(20, source)
    lui(6, expected)
    addi(6, 6, 0x678)
    addi(7, 0, 0x200)
    csr(0x300, 2, 0, 7) // csrs mstatus,x7: VS Initial
    emit(0xcd00f2d7L) // vsetivli x5,1,e32,m1,ta,ma
    store(6, 20, 0)
    // Intentionally adjacent: no fence, CSR, dependency or nop supplies ordering.
    emit((1L << 25) | (20 << 15) | (6 << 12) | (8 << 7) | 7) // vle32.v v8,(x20)
    emit(0x428022d7L) // vmv.x.s x5,v8
    store(5, 20, 4)
    emit(0x0000006fL)

    // Scenario 2: separate native DUT, memory enabled and two dispatch lanes.
    runCpu("CoralRvvCpuSimOrdering", orderingProgram, withMemory = true, lanes = 2) { dut =>
      val cd = dut.clockDomain
      SimTimeout(200000)
      val scalar = dut.host[LsuCachelessPlugin].getLsuCachelessBus()
      val coral = dut.host[CoralRvvPlugin].logic
      val vector = coral.memory
      var storeAccepted = false
      var storeAcknowledged = false
      var heldCycles = 0
      var finished = false
      scalar.cmd.ready #= false
      scalar.rsp.valid #= false
      scalar.rsp.data #= 0
      scalar.rsp.id #= 0
      scalar.rsp.error #= false
      if (scalar.rsp.scMiss != null) scalar.rsp.scMiss #= false
      vector.cmd.ready #= false
      vector.rsp.valid #= false
      vector.rsp.id #= 0
      vector.rsp.data #= 0
      vector.rsp.error #= false
      val vectorPending = mutable.Queue.empty[(Int, Long)]
      val vectorWords = mutable.ArrayBuffer.empty[(Long, Int)]

      cd.onSamplings {
        if (storeAccepted && !storeAcknowledged) {
          heldCycles += 1
          assert(!coral.bus.cmd.valid.toBoolean, "Vector host command issued before scalar store acknowledgement")
          assert(!vector.cmd.valid.toBoolean, "Vector memory command issued before scalar store acknowledgement")
        }
      }
      fork {
        while (true) {
          scalar.cmd.ready #= true
          cd.waitSamplingWhere(scalar.cmd.valid.toBoolean)
          val address = scalar.cmd.address.toLong
          val id = scalar.cmd.id.toInt
          val value = scalar.cmd.data.toBigInt
          val mask = scalar.cmd.mask.toBigInt
          assert(scalar.cmd.write.toBoolean, "Program should issue only scalar stores")
          assert(address == source || address == result, f"Unexpected scalar store at 0x$address%x")
          scalar.cmd.ready #= false
          if (address == source) {
            assert(!storeAccepted, "Source store repeated")
            storeAccepted = true
            cd.waitSampling(delayCycles)
            assert(read(source, 4) == BigInt(0xa5a5a5a5L), "Delayed store became visible early")
          } else {
            assert(storeAcknowledged && vectorWords.nonEmpty, "Result store preceded vector completion")
          }
          scalar.rsp.id #= id
          scalar.rsp.valid #= true
          cd.waitSampling() // Flow response: this edge is the actual acknowledgement.
          val bytes = scalar.p.dataWidth / 8
          val aligned = address & ~(bytes.toLong - 1)
          for (i <- 0 until bytes if mask.testBit(i))
            memory(aligned + i) = ((value >> (8 * i)) & 255).toInt
          if (address == source) storeAcknowledged = true else finished = true
          scalar.rsp.valid #= false
        }
      }
      fork {
        while (true) {
          vector.cmd.ready #= true
          cd.waitSamplingWhere(vector.cmd.valid.toBoolean)
          assert(storeAcknowledged, "Vector read preceded delayed scalar acknowledgement")
          val address = vector.cmd.address.toLong
          val mask = vector.cmd.mask.toInt
          assert(!vector.cmd.write.toBoolean, "Program should issue only vector loads here")
          assert(vector.cmd.size.toInt == CoralRvvMemory.wordShift,
            s"Vector accesses are aligned ${CoralRvvMemory.wordBytes * 8}-bit bus words")
          assert((address & (CoralRvvMemory.wordBytes - 1)) == 0,
            f"Vector word address 0x$address%x is not aligned")
          assert(mask != 0 && (mask & ~((1 << CoralRvvMemory.wordBytes) - 1)) == 0,
            f"Unexpected vector byte mask 0x$mask%x")
          vectorWords += ((address, mask))
          vectorPending.enqueue((vector.cmd.id.toInt, address))
          vector.cmd.ready #= false
          cd.waitSampling() // One handshake per loop preserves consecutive requests.
        }
      }
      fork {
        while (true) {
          if (vectorPending.nonEmpty) {
            val (id, address) = vectorPending.dequeue()
            cd.waitSampling(2)
            vector.rsp.id #= id
            vector.rsp.data #= read(address, CoralRvvMemory.wordBytes)
            vector.rsp.error #= false
            vector.rsp.valid #= true
            cd.waitSamplingWhere(vector.rsp.ready.toBoolean)
            vector.rsp.valid #= false
          } else {
            cd.waitSampling()
          }
        }
      }

      var cycles = 0
      while (!finished && cycles < 10000) { cd.waitSampling(); cycles += 1 }
      assert(finished, "Timed out: delayed scalar store -> vector load -> scalar extraction did not finish")
      assert(storeAccepted && storeAcknowledged && heldCycles >= delayCycles)
      val covered = vectorWords.flatMap { case (address, mask) =>
        (0 until CoralRvvMemory.wordBytes).filter(b => (mask & (1 << b)) != 0).map(b => address + b)
      }.toSet
      assert(covered == Set(source, source + 1, source + 2, source + 3),
        s"Vector word plan covered $covered, expected exactly [$source, ${source + 3}]")
      assert(read(source, 4) == BigInt(expected))
      assert(read(result, 4) == BigInt(expected),
        s"Scalar extraction returned ${read(result, 4).toString(16)}, expected ${expected.toHexString}")
      println("CORAL_RVV_CPU_ORDERING PASS: delayed scalar store acknowledgement orders vector load and extraction")
    }
  }

  runOrdering()
}
