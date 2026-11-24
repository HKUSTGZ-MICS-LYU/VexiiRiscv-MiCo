package vexiiriscv.execute.cvxif

import spinal.core._
import spinal.core.sim._
import spinal.core.fiber.Fiber
import spinal.lib.bus.misc.{AddressMapping, SizeMapping}
import spinal.lib.bus.tilelink.{M2sTransfers, SizeRange}
import spinal.lib.sim.{FlowDriver, StreamMonitor}
import spinal.lib.system.tag.{MemoryTransfers, PmaRegion}
import vexiiriscv.{ParamSimple, VexiiRiscv}
import vexiiriscv.execute.lsu.LsuCachelessPlugin
import vexiiriscv.fetch.FetchCachelessPlugin
import vexiiriscv.misc.PrivilegedPlugin
import scala.collection.mutable

/** Real CPU + native Vicuna, no compiler/ELF required. Not a compliance suite. */
object Vicuna2CpuSim extends App {
  val boot = 0x80000000L
  val reports = boot + 0x2000
  val trapLog = boot + 0x3000
  val doneAddress = reports + 0x7fc
  val memory = mutable.Map.empty[Long, Int]
  var pc = boot
  def word(address: Long, value: Long): Unit =
    for (i <- 0 until 4) memory(address + i) = ((value >>> (8 * i)) & 255).toInt
  def read(address: Long, bytes: Int): BigInt = (0 until bytes).foldLeft(BigInt(0)) {
    (v, i) => v | (BigInt(memory.getOrElse(address + i, 0)) << (8 * i))
  }
  def emit(value: Long): Unit = { word(pc, value); pc += 4 }
  def lui(rd: Int, value: Long): Unit = emit((value & 0xfffff000L) | (rd << 7) | 0x37)
  def addi(rd: Int, rs: Int, value: Int): Unit =
    emit(((value.toLong & 0xfff) << 20) | (rs << 15) | (rd << 7) | 0x13)
  def csr(address: Int, funct3: Int, rd: Int, rs: Int): Unit =
    emit((address.toLong << 20) | (rs << 15) | (funct3 << 12) | (rd << 7) | 0x73)
  def store(rs: Int, base: Int, offset: Int): Unit =
    emit(((offset.toLong >> 5) << 25) | (rs << 20) | (base << 15) |
      (2 << 12) | ((offset & 31) << 7) | 0x23)
  val checks = mutable.ArrayBuffer.empty[(String, Long, Long)]
  val traps = mutable.ArrayBuffer.empty[(Long, Long, Long)]
  def check(name: String, rd: Int, value: Long, mask: Long = 0xffffffffL): Unit = {
    store(rd, 20, checks.size * 4); checks += ((name, value, mask))
  }
  def checkCsr(name: String, address: Int, value: Long, mask: Long = 0xffffffffL): Unit = {
    csr(address, 2, 6, 0); check(name, 6, value, mask)
  }
  def expectTrap(instruction: Long, cause: Long, tval: Long): Unit = {
    traps += ((pc, cause, tval)); emit(instruction)
  }
  def illegal(instruction: Long): Unit = expectTrap(instruction, 2, instruction)
  lui(20, reports); lui(21, trapLog); lui(6, boot + 0x1000); csr(0x305, 1, 0, 6)
  illegal(0xcd0272d7L) // vsetivli while VS Off
  addi(6, 0, 0x200); csr(0x300, 2, 0, 6)
  checkCsr("vlenb", 0xc22, 16)
  emit(0xcd0272d7L) // vsetivli x5,4,e32,m1,ta,ma
  check("VL scalar return", 5, 4)
  checkCsr("vl", 0xc20, 4)
  checkCsr("vtype", 0xc21, 0xd0)
  checkCsr("VS Dirty + SD", 0x300, 0x80000600L, 0x80000600L)
  addi(5, 0, 1); csr(0x009, 1, 0, 5)
  addi(5, 0, 3); csr(0x00a, 1, 0, 5)
  checkCsr("vcsr aliases", 0x00f, 7)
  csr(0x00f, 7, 6, 2)
  check("CSRRCI returns old VCSR", 6, 7)
  checkCsr("CSRRCI preserves unrelated bits", 0x00f, 5)
  csr(0x00f, 6, 6, 2)
  check("CSRRSI returns old VCSR", 6, 5)
  csr(0x009, 7, 6, 1)
  check("VXSAT clear returns old bit", 6, 1)
  checkCsr("VXSAT clear preserves VXRM", 0x00f, 6)
  csr(0x00f, 5, 0, 0)
  checkCsr("vcsr cleared", 0x00f, 0)
  addi(5, 0, 7); csr(0x008, 1, 0, 5)
  checkCsr("vstart sideband", 0x008, 7)
  illegal(0x02000457L) // nonzero vstart unsupported during experimental bring-up
  emit(0xcd0272d7L)
  checkCsr("vset clears vstart", 0x008, 0)
  addi(5, 0, 7); emit(0x5e02c457L) // vmv.v.x v8,x5
  addi(5, 0, 3); emit(0x5e02c4d7L) // vmv.v.x v9,x5
  emit(0x02848457L) // vadd.vv v8,v8,v9
  emit(0x428022d7L) // vmv.x.s x5,v8
  check("native RF completed add/extract", 5, 10)
  if (args.contains("--saturation")) {
    // Opcodes assembled with the same RV32 Zve32x toolchain as production Q8.
    def vectorOperands(a: Long, b: Long): Unit = {
      def scalar(value: Long): Unit = {
        if (value >= -2048 && value <= 2047) addi(5, 0, value.toInt)
        else {
          val low = (value.toInt << 20) >> 20
          lui(5, value - low); addi(5, 5, low)
        }
      }
      scalar(a); emit(0x5e02c457L) // vmv.v.x v8,x5
      scalar(b); emit(0x5e02c4d7L) // vmv.v.x v9,x5
    }
    def rounding(mode: Int): Unit = csr(0x00a, 5, 0, mode)
    def saturationCase(name: String, instruction: Long, expected: Long, saturated: Boolean): Unit = {
      csr(0x009, 5, 0, 0)
      emit(instruction); emit(0x42a022d7L) // vmv.x.s x5,v10
      check(name, 5, expected & 0xffffffffL)
      checkCsr(s"$name VXSAT", 0x009, if (saturated) 1 else 0)
    }
    csr(0x00f, 5, 0, 0)
    emit(0xc80272d7L) // vsetivli x5,4,e8,m1,tu,ma
    vectorOperands(127, 1)
    saturationCase("vsadd signed clamp", 0x86848557L, 127, true)
    emit(0x02948557L); emit(0x42a022d7L) // ordinary vadd.vv v10,v9,v9
    check("ordinary add after saturation", 5, 2)
    checkCsr("VXSAT remains sticky", 0x009, 1)
    vectorOperands(1, 1)
    saturationCase("vsadd exact no clamp", 0x86848557L, 2, false)
    vectorOperands(-1, 1)
    saturationCase("vsaddu clamp", 0x82848557L, -1, true)
    vectorOperands(-128, 1)
    saturationCase("vssub signed clamp", 0x8e848557L, -128, true)
    vectorOperands(0, 1)
    saturationCase("vssubu clamp", 0x8a848557L, 0, true)
    vectorOperands(-128, -128)
    for (mode <- 0 until 4) {
      rounding(mode)
      saturationCase(s"vsmul min*min rm=$mode", 0x9e848557L, 127, true)
    }
    checkCsr("saturation reflected in VCSR alias", 0x00f, 7)
    emit(0xc88272d7L) // e16,m1
    checkCsr("vset preserves sticky VXSAT", 0x009, 1)
    checkCsr("vset preserves VXRM", 0x00a, 3)
    csr(0x00f, 5, 0, 0)
    checkCsr("VCSR clear resets VXSAT", 0x009, 0)
    checkCsr("VCSR clear resets VXRM", 0x00a, 0)
    vectorOperands(-32768, -32768); rounding(1)
    saturationCase("vsmul SEW16 min*min", 0x9e848557L, 32767, true)
    emit(0xc90272d7L) // e32,m1
    vectorOperands(-2147483648L, -2147483648L); rounding(2)
    saturationCase("vsmul SEW32 min*min", 0x9e848557L, 2147483647L, true)
    emit(0xc80272d7L) // e8,m1
    vectorOperands(1, 64); rounding(1)
    saturationCase("vsmul RNE positive tie", 0x9e848557L, 0, false)
    rounding(0)
    saturationCase("vsmul RNU positive tie", 0x9e848557L, 1, false)
    vectorOperands(-1, 64); rounding(2)
    saturationCase("vsmul RDN negative tie", 0x9e848557L, -1, false)
    rounding(1)
    saturationCase("vsmul RNE negative tie", 0x9e848557L, 0, false)
    rounding(0)
    saturationCase("vsmul RNU negative tie", 0x9e848557L, 0, false)
    vectorOperands(1, 1); rounding(3)
    saturationCase("vsmul ROD positive inexact", 0x9e848557L, 1, false)
    vectorOperands(-1, 1)
    saturationCase("vsmul ROD negative inexact", 0x9e848557L, -1, false)
    csr(0x00f, 5, 0, 0)
  }
  emit(0xcd8272d7L) // e64 -> vill, Zve32x ELEN=32
  checkCsr("illegal e64 vtype", 0xc21, 0x80000000L)
  illegal(0x02000457L)
  emit(0xcd0272d7L)
  // A real native exception followed by a host-only rejection must not reuse
  // the buffered exception cause/tval from the older instruction.
  emit(0xcd00f2d7L) // vsetivli x5,1,e32,m1: one-beat native fault
  addi(6, 0, 0x600); csr(0x300, 3, 0, 6)
  addi(6, 0, 0x200); csr(0x300, 2, 0, 6) // VS Initial before the fault
  lui(5, 0x10000000L)
  expectTrap(0x0202e407L, 5, 0x10000000L) // vle32.v v8,(x5), error OBI responder
  checkCsr("accepted native fault marks VS Dirty", 0x300, 0x80000600L, 0x80000600L)
  addi(6, 0, 0x600); csr(0x300, 3, 0, 6) // VS Off
  illegal(0xcd0272d7L)
  illegal(0xc2202373L) // standard VLENB CSR is also disabled with VS Off
  addi(6, 0, 0x200); csr(0x300, 2, 0, 6)
  illegal(0x03000407L) // experimental FOF gate, no OBI request allowed
  addi(5, 0, 1); store(5, 20, 0x7fc); emit(0x0000006fL)
  pc = boot + 0x1000
  csr(0x342, 2, 28, 0); csr(0x341, 2, 29, 0); csr(0x343, 2, 30, 0)
  store(28, 21, 0); store(29, 21, 4); store(30, 21, 8)
  addi(21, 21, 12); addi(29, 29, 4); csr(0x341, 1, 0, 29); emit(0x30200073L)

  val p = new ParamSimple
  p.withVicuna2 = true
  p.disableMmu = true
  p.fetchL1Enable = false
  p.lsuL1Enable = false
  p.resetVector = boot
  val sim = SimConfig.withVerilator.workspaceName("Vicuna2CpuSim")
    .withConfig(SpinalConfig(defaultConfigForClockDomains = ClockDomainConfig(resetKind = SYNC)))
  Vicuna2Core.simulatorFlags().foreach(sim.addSimulatorFlag)
  sim.compile {
    val plugins = p.plugins()
    val regions = mutable.ArrayBuffer[PmaRegion](new PmaRegion {
      override def mapping: AddressMapping = SizeMapping(boot, 0x10000L)
      override def transfers: MemoryTransfers = M2sTransfers(get = SizeRange.all, putFull = SizeRange.all)
      override def isMain = true
      override def isExecutable = true
    })
    plugins.foreach {
      case f: FetchCachelessPlugin => f.regions.load(regions)
      case l: LsuCachelessPlugin => l.regions.load(regions)
      case _ =>
    }
    plugins.collect { case v: Vicuna2Plugin => v }.foreach(_.externalBus = false)
    val cpu = VexiiRiscv(plugins)
    cpu.rework { Fiber build new Area {
      val rvv = cpu.host[Vicuna2Plugin]
      val native = new Vicuna2Core(rvv.parameter)
      native.io.xif <> rvv.logic.xif
      native.io.csr <> rvv.vector.csr
      native.io.obi.gnt := native.io.obi.req
      val faultResponse = RegNext(native.io.obi.req && native.io.obi.gnt) init(False)
      native.io.obi.rvalid := faultResponse
      native.io.obi.rdata := 0
      native.io.obi.err := True
      val retiringMask = native.io.xif.result.fire.mux(
        spinal.lib.UIntToOh(native.io.xif.result.id, 1 << rvv.parameter.xif.idWidth),
        B(0, (1 << rvv.parameter.xif.idWidth) bits))
      val otherActiveIds = (native.io.activeIds & ~retiringMask).orR
      val datapathBusy = native.io.rfPending || native.io.pendingLoad ||
        native.io.pendingStore || faultResponse
      rvv.logic.nativeIdle := !datapathBusy && (!native.io.busy || !otherActiveIds)
      rvv.logic.faultTval := U(0x10000000L, 32 bits)
      assert(!native.io.obi.req || (native.io.obi.addr >= U(0x10000000L, 32 bits) &&
        native.io.obi.addr < U(0x10000010L, 32 bits)), "Unexpected native request in CPU fault smoke")
      rvv.logic.nativeIdle.simPublic()
      rvv.logic.bridge.io.cmd.valid.simPublic()
      rvv.logic.bridge.io.cmd.ready.simPublic()
      rvv.logic.bridge.io.cmd.instr.simPublic()
      rvv.logic.bridge.io.xif.issue.valid.simPublic()
      rvv.logic.bridge.io.xif.issue.ready.simPublic()
      rvv.logic.bridge.io.xif.commit.valid.simPublic()
      rvv.logic.bridge.io.xif.result.valid.simPublic()
      rvv.logic.bridge.state.simPublic()
    }}
    cpu
  }.doSim { dut =>
    SimTimeout(2000000)
    val cd = dut.clockDomain
    val priv = dut.host[PrivilegedPlugin].logic
    priv.rdtime #= 0
    priv.harts.foreach { h => h.int.m.timer #= false; h.int.m.software #= false; h.int.m.external #= false }
    cd.forkStimulus(10)
    val fetch = dut.host[FetchCachelessPlugin].logic.bus
    val fp = mutable.Queue.empty[(Long, Int)]
    fetch.cmd.ready #= true
    var fetchCount = 0
    StreamMonitor(fetch.cmd, cd) { r =>
      fp.enqueue((r.address.toLong, r.id.toInt))
      if (args.contains("--debug") && fetchCount < 128) println(f"FETCH ${r.address.toLong}%08x")
      fetchCount += 1
    }
    FlowDriver(fetch.rsp, cd) { r =>
      val valid = fp.nonEmpty
      if (valid) { val (a, id) = fp.dequeue(); r.word #= read(a, r.p.dataWidth / 8); r.id #= id; r.error #= false }
      valid
    }.setFactor(1.0f)
    val data = dut.host[LsuCachelessPlugin].getLsuCachelessBus()
    case class Access(a: Long, id: Int, w: Boolean, data: BigInt, mask: BigInt)
    val dp = mutable.Queue.empty[Access]
    var finished = false
    data.cmd.ready #= true
    StreamMonitor(data.cmd, cd)(r => dp.enqueue(Access(r.address.toLong, r.id.toInt,
      r.write.toBoolean, r.data.toBigInt, r.mask.toBigInt)))
    FlowDriver(data.rsp, cd) { r =>
      val valid = dp.nonEmpty
      if (valid) {
        val a = dp.dequeue(); val bytes = r.p.dataWidth / 8; val aligned = a.a & ~(bytes.toLong - 1)
        if (a.w) {
          for (i <- 0 until bytes if a.mask.testBit(i)) memory(aligned + i) = ((a.data >> (8 * i)) & 255).toInt
          if (a.a == doneAddress) finished = true
        }
        r.data #= read(aligned, bytes); r.id #= a.id; r.error #= false
        if (r.scMiss != null) r.scMiss #= false
      }
      valid
    }.setFactor(1.0f)
    var cycles = 0
    val host = dut.host[Vicuna2Plugin].logic
    while (!finished && cycles < 100000) {
      cd.waitSampling(); cycles += 1
      if (args.contains("--debug") && cycles % 10000 == 0) println(
        s"CPU_WAIT cycles=$cycles state=${host.bridge.state.toEnum} idle=${host.nativeIdle.toBoolean} " +
          s"cmd=${host.bridge.io.cmd.valid.toBoolean}/${host.bridge.io.cmd.ready.toBoolean} " +
          f"instr=${host.bridge.io.cmd.instr.toLong}%08x issue=${host.bridge.io.xif.issue.valid.toBoolean}/${host.bridge.io.xif.issue.ready.toBoolean} " +
          s"commit=${host.bridge.io.xif.commit.valid.toBoolean} result=${host.bridge.io.xif.result.valid.toBoolean}")
    }
    assert(finished, s"Vicuna2 CPU did not finish in $cycles cycles; checks=${checks.indices.map(i => read(reports+i*4,4))}; firstTrap=${read(trapLog,12)}")
    for (((name, expected, mask), i) <- checks.zipWithIndex)
      assert((read(reports + i * 4, 4).toLong & mask) == expected, s"$name: got ${read(reports + i * 4, 4)} expected $expected")
    assert(read(doneAddress, 4) == 1)
    for (((trapPc, cause, tval), i) <- traps.zipWithIndex) {
      assert(read(trapLog + i * 12, 4) == BigInt(cause), s"Trap $i code: got ${read(trapLog + i * 12, 4)} expected $cause")
      assert(read(trapLog + i * 12 + 4, 4) == BigInt(trapPc), s"Trap $i mepc")
      assert(read(trapLog + i * 12 + 8, 4) == BigInt(tval), s"Trap $i mtval")
    }
    assert(read(trapLog + traps.size * 12, 12) == 0, "Unexpected additional CPU trap")
    println(s"VICUNA2_CPU_SIM PASS checks=${checks.size} precise_traps=${traps.size} cycles=$cycles saturation=${args.contains("--saturation")}")
  }
}
