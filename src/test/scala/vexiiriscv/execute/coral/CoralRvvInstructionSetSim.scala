package vexiiriscv.execute.coral

import spinal.core._
import spinal.core.sim._
import scala.util.Random

/** Functional check of a representative sample of the newly enabled Coral RVV
  * integer instructions.
  *
  * It drives the native core through `CoralRvvBridge` with the unit-stride
  * memory engine attached to a small Scala byte memory. Vector registers are
  * seeded with `vle8/16/32.v` (and `vmv.v.i`), the instruction under test is
  * issued, and the result is read back with `vse8/16/32.v` (and `vmv.x.s`).
  *
  * Full and reduced-LMUL groups are checked by value. Whole-register moves
  * also execute at VL=0, and explicit negative cases check bridge legality.
  *
  * Test / runMain vexiiriscv.execute.coral.CoralRvvInstructionSetSim
  */
class CoralRvvInstructionSetSimDut extends CoralRvvBridge(withMemory = true) {
  val nativeTrap = Bool()
  nativeTrap := core.io.trap.valid
  nativeTrap.simPublic()
  memoryEngine.io.context.flatten.foreach(_.simPublic())
  memoryEngine.io.rvv2lsu(0).flatten.foreach(_.simPublic())
  memoryEngine.io.done.flatten.foreach(_.simPublic())
}

object CoralRvvInstructionSetSim extends App {
  // funct3 classes.
  private val OPIVV = 0
  private val OPMVV = 2
  private val OPIVI = 3
  private val OPIVX = 4
  private val OPMVX = 6

  /** funct6 | vm | [24:20] | [19:15] | funct3 | vd | opcode.
    *
    * Coral's table names instruction[24:20] "vs1" and instruction[19:15] "vs2",
    * which is the opposite of the RVV specification. The arguments here are the
    * raw bit positions, so the call sites can follow the specification:
    * `f24` is spec vs2 (the primary vector source or the .vx/.vi scalar slot)
    * and `f19` is spec vs1.
    */
  private def insn(funct6: Int, vm: Int, f24: Int, f19: Int, funct3: Int, vd: Int): Long =
    ((funct6.toLong & 0x3f) << 26) | ((vm.toLong & 1) << 25) |
      ((f24.toLong & 0x1f) << 20) | ((f19.toLong & 0x1f) << 15) |
      ((funct3.toLong & 7) << 12) | ((vd.toLong & 0x1f) << 7) | 0x57L

  // funct6 opcodes used below.
  private val VADD = 0x00
  private val VREDSUM = 0x00
  private val VRSUB = 0x03
  private val VSLIDEDOWN = 0x0f
  private val VMVXS = 0x10
  private val VZEXT = 0x12
  private val VMV = 0x17
  private val VMSEQ = 0x18
  private val VMAND = 0x19
  private val VMSGT = 0x1f
  private val VSLL = 0x25
  private val VMUL = 0x25
  private val VNSRL = 0x2c
  private val VWREDSUM = 0x31
  private val VWMUL = 0x3b
  private val VWMACC = 0x3d

  private var lastCommand = "before first command"
  private var lastContext = "no memory context"
  private var lastSlot = "no native LSU slot"
  private var lastCompletion = "no memory completion"
  try {
  SimConfig.withVerilator.withConfig(SpinalConfig(defaultConfigForClockDomains =
    ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)))
    .addSimulatorFlag("-Wno-fatal")
    .addSimulatorFlag("-DVLEN_128")
    .addSimulatorFlag("-I" + CoralRvvCore.rtlIncludeDirectory())
    .compile(new CoralRvvInstructionSetSimDut).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      SimTimeout(2000000)
      dut.io.host.cmd.valid #= false
      dut.io.host.cmd.instruction #= 0
      dut.io.host.cmd.pc #= 0x80000000L
      dut.io.host.cmd.rs1 #= 0
      dut.io.host.cmd.rs2 #= 0
      dut.io.host.rsp.ready #= false
      dut.io.host.flush #= false
      dut.io.vstart #= 0
      dut.io.vxrm #= 0
      dut.io.vxsat #= false
      dut.io.memory.cmd.ready #= false
      dut.io.memory.rsp.valid #= false
      dut.io.memory.rsp.data #= 0
      dut.io.memory.rsp.id #= 0
      dut.io.memory.rsp.error #= false
      dut.clockDomain.waitSampling(5)

      // Early host responses do not imply native retirement. Keep observing
      // traps through the result stores, including after whole-move responses.
      dut.clockDomain.onSamplings {
        assert(!dut.nativeTrap.toBoolean, "Native trap: an admitted instruction failed to execute")
        val context = dut.memoryEngine.io.context
        if (context.valid.toBoolean && context.ready.toBoolean) {
          lastContext = f"time=${simTime()} insn=0x${context.instruction.toLong}%08x " +
            s"base=${context.base.toLong} vl=${context.vl.toInt} sew=${context.sew.toInt} " +
            s"groupBytes=${context.groupBytes.toInt} fields=${context.fields.toInt} form=${context.form.toInt}"
        }
        val slot = dut.memoryEngine.io.rvv2lsu(0)
        if (slot.valid.toBoolean && slot.ready.toBoolean) {
          lastSlot = f"time=${simTime()} maskValid=${slot.mask.valid.toBoolean} mask=0x${slot.mask.payload.toInt}%04x " +
            s"idxValid=${slot.idx.valid.toBoolean} idx=${slot.idx.addr.toInt} " +
            s"vregValid=${slot.vregfile.valid.toBoolean} vreg=${slot.vregfile.addr.toInt}"
        }
        val done = dut.memoryEngine.io.done
        if (done.valid.toBoolean) {
          lastCompletion = s"time=${simTime()} error=${done.error.toBoolean} " +
            s"protocolError=${done.protocolError.toBoolean} address=${done.address.toLong}"
        }
      }
      val random = new Random(0x52565631L)
      val memory = Array.fill(32768)(0x5a)

      // One small little-endian byte-memory responder: one aligned bus word at
      // a time, byte-lane steered, one response per command including writes.
      fork {
        while (true) {
          dut.io.memory.cmd.ready #= false
          dut.clockDomain.waitSamplingWhere(dut.io.memory.cmd.valid.toBoolean)
          val id = dut.io.memory.cmd.id.toInt
          val address = dut.io.memory.cmd.address.toLong.toInt
          val write = dut.io.memory.cmd.write.toBoolean
          val data = dut.io.memory.cmd.data.toBigInt
          val mask = dut.io.memory.cmd.mask.toInt
          val wordBytes = CoralRvvMemory.wordBytes
          assert(dut.io.memory.cmd.size.toInt == CoralRvvMemory.wordShift,
            s"expected a ${wordBytes * 8}-bit memory beat")
          assert((address & (wordBytes - 1)) == 0,
            f"expected a bus-word aligned address, got 0x$address%08x")
          assert(address >= 0 && address + wordBytes - 1 < memory.length,
            f"memory beat out of model range: 0x$address%08x")
          assert(mask != 0 && (mask & ~((1 << wordBytes) - 1)) == 0,
            "expected a non-empty byte-lane mask")
          dut.clockDomain.waitSampling(2)
          assert(dut.io.memory.cmd.valid.toBoolean, "memory request changed under backpressure")
          dut.io.memory.cmd.ready #= true
          dut.clockDomain.waitSampling()
          dut.io.memory.cmd.ready #= false
          var response = BigInt(0)
          for (b <- 0 until wordBytes) {
            if (write && ((mask >> b) & 1) == 1) memory(address + b) = ((data >> (8 * b)) & 0xff).toInt
            response |= BigInt(memory(address + b)) << (8 * b)
          }
          dut.io.memory.rsp.data #= response
          dut.io.memory.rsp.id #= id
          dut.io.memory.rsp.error #= false
          dut.io.memory.rsp.valid #= true
          dut.clockDomain.waitSamplingWhere(dut.io.memory.rsp.ready.toBoolean)
          dut.io.memory.rsp.valid #= false
          dut.clockDomain.waitSampling()
        }
      }

      def command(instruction: Long, rs1: Long = 0, rs2: Long = 0,
                  scalar: Option[Long] = None, illegal: Boolean = false, label: String = ""): Unit = {
        lastCommand = f"time=${simTime()} insn=0x$instruction%08x rs1=$rs1 rs2=$rs2 " +
          s"vl=${dut.io.config.vl.toInt} vtype=${dut.io.config.vtype.toBigInt} $label"
        dut.io.host.cmd.instruction #= instruction
        dut.io.host.cmd.rs1 #= rs1
        dut.io.host.cmd.rs2 #= rs2
        dut.io.host.cmd.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.host.cmd.ready.toBoolean)
        dut.io.host.cmd.valid #= false
        dut.clockDomain.waitSamplingWhere(dut.io.host.rsp.valid.toBoolean)
        def response = (dut.io.host.rsp.illegal.toBoolean,
          dut.io.host.rsp.scalarWrite.toBoolean, dut.io.host.rsp.scalarData.toBigInt)
        val held = response
        assert(held._1 == illegal,
          f"0x$instruction%08x: illegal=${held._1}, expected $illegal")
        if (!illegal) {
          assert(held._2 == scalar.isDefined,
            f"0x$instruction%08x: scalarWrite=${held._2}, expected ${scalar.isDefined}")
          scalar.foreach { value =>
            val expected = value & 0xffffffffL
            assert(held._3.toLong == expected,
              f"0x$instruction%08x: scalar=0x${held._3.toLong}%x expected 0x$expected%x")
          }
        }
        dut.clockDomain.waitSampling(3)
        assert(dut.io.host.rsp.valid.toBoolean && response == held,
          f"0x$instruction%08x: response was not held for the host")
        dut.io.host.rsp.ready #= true
        dut.clockDomain.waitSampling()
        dut.io.host.rsp.ready #= false
        dut.io.host.flush #= false
        dut.clockDomain.waitSampling()
      }

      // vsetvli x5, x1, SEW/LMUL, tu, mu with AVL taken from the scalar rs1 port.
      def configure(sew: Int, lmul: Int, vl: Int): Unit = {
        val vtype = (sew << 3) | lmul
        command((vtype.toLong << 20) | (1L << 15) | (7L << 12) | (5L << 7) | 0x57L,
          rs1 = vl.toLong, scalar = Some(vl.toLong))
      }

      def memInsn(store: Boolean, sew: Int, reg: Int): Long =
        (1L << 25) | (1L << 15) | ((Seq(0, 5, 6)(sew)).toLong << 12) | (reg.toLong << 7) |
          (if (store) 0x27L else 0x07L)

      def transfer(store: Boolean, sew: Int, reg: Int, address: Int): Unit =
        command(memInsn(store, sew, reg), rs1 = address.toLong)

      def writeBytes(base: Int, bytes: Seq[Int]): Unit =
        bytes.zipWithIndex.foreach { case (b, i) => memory(base + i) = b & 0xff }

      def writeLE(base: Int, values: Seq[Long], width: Int): Unit = {
        val step = width / 8
        values.zipWithIndex.foreach { case (v, i) =>
          for (b <- 0 until step) memory(base + i * step + b) = ((v >> (8 * b)) & 0xff).toInt
        }
      }

      def readBytes(base: Int, count: Int): Seq[Long] =
        (0 until count).map(i => (memory(base + i) & 0xff).toLong)

      def readLE(base: Int, count: Int, width: Int): Seq[Long] = {
        val step = width / 8
        (0 until count).map { i =>
          (0 until step).foldLeft(0L) { (acc, b) =>
            acc | ((memory(base + i * step + b) & 0xffL) << (8 * b))
          }
        }
      }

      def sext(value: Long, bits: Int): Long = (value << (64 - bits)) >> (64 - bits)

      def check(name: String, got: Seq[Long], expected: Seq[Long]): Unit = {
        assert(got.size == expected.size,
          s"$name: got ${got.size} lanes, expected ${expected.size}")
        for (i <- got.indices)
          assert(got(i) == expected(i),
            f"$name lane $i: got 0x${got(i)}%x expected 0x${expected(i)}%x")
      }

      // ---- OPIVV vadd.vv at e8m1 and e32m1 --------------------------------
      configure(0, 0, 16)
      val addE8A = Seq.fill(16)(random.nextInt(256))
      val addE8B = Seq.fill(16)(random.nextInt(256))
      writeBytes(0x100, addE8A)
      writeBytes(0x120, addE8B)
      transfer(store = false, 0, 2, 0x100)
      transfer(store = false, 0, 3, 0x120)
      command(insn(VADD, 1, 2, 3, OPIVV, 8))
      transfer(store = true, 0, 8, 0x200)
      check("vadd.vv e8m1", readBytes(0x200, 16),
        addE8A.zip(addE8B).map { case (a, b) => ((a + b) & 0xff).toLong })

      configure(2, 0, 4)
      val addE32A = Seq(0x00000001L, 0x7fffffffL, 0xffffffffL, 0x12345678L)
      val addE32B = Seq(0x00000002L, 0x00000003L, 0x80000000L, 0xfedcba98L)
      writeLE(0x300, addE32A, 32)
      writeLE(0x320, addE32B, 32)
      transfer(store = false, 2, 2, 0x300)
      transfer(store = false, 2, 3, 0x320)
      command(insn(VADD, 1, 2, 3, OPIVV, 8))
      transfer(store = true, 2, 8, 0x400)
      check("vadd.vv e32m1", readLE(0x400, 4, 32),
        addE32A.zip(addE32B).map { case (a, b) => (a + b) & 0xffffffffL })

      // ---- OPIVX vadd.vx and OPIVI vsll.vi at e32m1 ------------------------
      val addScalar = 0xfffffffeL // -2
      command(insn(VADD, 1, 2, 5, OPIVX, 9), rs1 = addScalar)
      transfer(store = true, 2, 9, 0x420)
      check("vadd.vx e32m1", readLE(0x420, 4, 32),
        addE32A.map(a => (a + addScalar) & 0xffffffffL))

      command(insn(VSLL, 1, 3, 2, OPIVI, 10)) // vsll.vi v10, v3, 2
      transfer(store = true, 2, 10, 0x440)
      check("vsll.vi e32m1", readLE(0x440, 4, 32),
        addE32B.map(b => (b << 2) & 0xffffffffL))

      // ---- OPMVV vmul.vv at e16m1 -----------------------------------------
      configure(1, 0, 8)
      val mulE16A = Seq(3, -5, 100, -100, 7, 0, 1, -32768)
      val mulE16B = Seq(4, 6, -3, -3, 0, -9, -1, 32767)
      writeLE(0x500, mulE16A.map(_ & 0xffffL), 16)
      writeLE(0x520, mulE16B.map(_ & 0xffffL), 16)
      transfer(store = false, 1, 2, 0x500)
      transfer(store = false, 1, 3, 0x520)
      command(insn(VMUL, 1, 2, 3, OPMVV, 11))
      transfer(store = true, 1, 11, 0x540)
      check("vmul.vv e16m1", readLE(0x540, 8, 16),
        mulE16A.zip(mulE16B).map { case (a, b) => (a.toLong * b.toLong) & 0xffffL })

      // ---- vwmul.vv e8m1 into the two-register e16 destination group ------
      configure(0, 0, 16)
      val wmulVvA = Seq[Int](-128, -1, 0, 1, 127, 3, -7, 12, 100, -100, 55, -55, 2, -2, 9, -9)
      val wmulVvB = Seq[Int](1, -1, 127, -128, 2, -3, 7, -12, -5, 5, -66, 66, 3, -3, 8, -8)
      writeBytes(0x600, wmulVvA)
      writeBytes(0x620, wmulVvB)
      transfer(store = false, 0, 2, 0x600)
      transfer(store = false, 0, 3, 0x620)
      command(insn(VWMUL, 1, 2, 3, OPMVV, 4)) // vd v4..v5, sources v2/v3
      configure(1, 1, 16)
      transfer(store = true, 1, 4, 0x700)
      check("vwmul.vv e8m1", readLE(0x700, 16, 16),
        wmulVvA.zip(wmulVvB).map { case (a, b) => (sext(a, 8) * sext(b, 8)) & 0xffffL })

      // ---- vwmul.vx e16m1 into the two-register e32 destination group -----
      configure(1, 0, 8)
      val wmulVx = Seq[Int](1, -1, 300, -300, 32767, -32768, 0, 123)
      writeLE(0x720, wmulVx.map(_ & 0xffffL), 16)
      transfer(store = false, 1, 2, 0x720)
      val wmulScalar = 0xfffffffeL // -2 at e16
      command(insn(VWMUL, 1, 2, 5, OPMVX, 4), rs1 = wmulScalar)
      configure(2, 1, 8)
      transfer(store = true, 2, 4, 0x740)
      check("vwmul.vx e16m1", readLE(0x740, 8, 32),
        wmulVx.map(v => (sext(v, 16) * sext(wmulScalar, 16)) & 0xffffffffL))

      // ---- vwmacc.vv e8m1 accumulating into the destination group ---------
      configure(1, 1, 16)
      val maccAcc = Seq[Int](1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, -5, -6, -7, -8)
      writeLE(0x760, maccAcc.map(_ & 0xffffL), 16)
      transfer(store = false, 1, 4, 0x760)
      configure(0, 0, 16)
      val maccA = Seq.fill(16)(random.nextInt(256))
      val maccB = Seq.fill(16)(random.nextInt(256))
      writeBytes(0x800, maccA)
      writeBytes(0x820, maccB)
      transfer(store = false, 0, 2, 0x800)
      transfer(store = false, 0, 3, 0x820)
      command(insn(VWMACC, 1, 2, 3, OPMVV, 4))
      configure(1, 1, 16)
      transfer(store = true, 1, 4, 0x900)
      check("vwmacc.vv e8m1", readLE(0x900, 16, 16),
        maccAcc.zip(maccA.zip(maccB)).map { case (acc, (a, b)) =>
          (acc.toLong + sext(a, 8) * sext(b, 8)) & 0xffffL
        })

      // ---- vredsum.vs e8m1 (scalar element 0, seeded by vs1[0]) -----------
      configure(0, 0, 16)
      val redData = Seq(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
      val redSeed = Seq.fill(16)(0).updated(0, 5)
      writeBytes(0x920, redData)
      writeBytes(0x940, redSeed)
      transfer(store = false, 0, 2, 0x920)
      transfer(store = false, 0, 3, 0x940)
      command(insn(VREDSUM, 1, 2, 3, OPMVV, 8))
      transfer(store = true, 0, 8, 0x960)
      check("vredsum.vs e8m1", readBytes(0x960, 1),
        Seq(((5 + redData.sum) & 0xff).toLong))

      // ---- vwredsum.vs e8m1 (widened element 0) ---------------------------
      val wredData = Seq[Int](-128, 127, 1, -1, 50, -50, 3, -3, 100, -100, 20, -20, 7, -7, 9, -9)
      val wredSeed = Seq.fill(16)(0).updated(0, 3)
      writeBytes(0x980, wredData)
      writeBytes(0x9a0, wredSeed)
      transfer(store = false, 0, 2, 0x980)
      transfer(store = false, 0, 3, 0x9a0)
      command(insn(VWREDSUM, 1, 2, 3, OPIVV, 8))
      configure(1, 0, 8)
      transfer(store = true, 1, 8, 0x9c0)
      check("vwredsum.vs e8m1", readLE(0x9c0, 1, 16),
        Seq((3L + wredData.map(v => sext(v, 8)).sum) & 0xffffL))

      // ---- mask-producing compare then mask logic -------------------------
      // A[i] == C[i] on every lane, A[i] == B[i] only on even lanes, so the
      // expected AND mask is 0x5555: non-zero, and both set and clear bits make
      // a dropped compare or a wrong boolean op visible.
      configure(0, 0, 16)
      val cmpA = (0 until 16).map(i => i % 4)
      val cmpB = (0 until 16).map(i => if (i % 2 == 0) i % 4 else (i % 4 + 1) % 6)
      val cmpC = cmpA
      writeBytes(0xa00, cmpA)
      writeBytes(0xa20, cmpB)
      writeBytes(0xa40, cmpC)
      transfer(store = false, 0, 2, 0xa00)
      transfer(store = false, 0, 3, 0xa20)
      transfer(store = false, 0, 4, 0xa40)
      command(insn(VMSEQ, 1, 2, 3, OPIVV, 0)) // v0 = (v2 == v3)
      command(insn(VMSEQ, 1, 2, 4, OPIVV, 1)) // v1 = (v2 == v4)
      command(insn(VMAND, 1, 0, 1, OPMVV, 5)) // v5 = v0 & v1
      transfer(store = true, 0, 5, 0xa60)
      val maskBytes = readBytes(0xa60, 2)
      val maskValue = maskBytes(0) | (maskBytes(1) << 8)
      val maskExpected = 0x5555L
      assert(maskValue == maskExpected,
        f"vmseq.vv/vmand.mm e8m1: got 0x$maskValue%x expected 0x$maskExpected%x")

      // ---- narrowing vnsrl.wv e8m1 (wide e16 source across two registers) -
      configure(1, 1, 16)
      val nsrlSrc = Seq[Int](0x1234, -1, 0x8000, 0x00ff, 256, -256, 0x7fff, -32768,
        1, 2, 4, 8, 16, 32, 64, 0x00f0)
      writeLE(0xb00, nsrlSrc.map(_ & 0xffffL), 16)
      transfer(store = false, 1, 2, 0xb00)
      configure(0, 0, 16)
      writeBytes(0xb40, Seq.fill(16)(3))
      transfer(store = false, 0, 4, 0xb40)
      command(insn(VNSRL, 1, 2, 4, OPIVV, 8))
      transfer(store = true, 0, 8, 0xb60)
      check("vnsrl.wv e8m1", readBytes(0xb60, 16),
        nsrlSrc.map(v => ((v & 0xffffL) >> 3) & 0xff))

      // ---- vzext.vf2 / vsext.vf2 at e16m1 ---------------------------------
      val extBytes = Seq[Int](0x00, 0x01, 0x7f, 0x80, 0xff, 0x55, 0xaa, 0x10)
      configure(0, 0, 8)
      writeBytes(0xb80, extBytes)
      transfer(store = false, 0, 2, 0xb80)
      configure(1, 0, 8)
      command(insn(VZEXT, 1, 2, 6, OPMVV, 8)) // vzext.vf2 v8, v2
      transfer(store = true, 1, 8, 0xba0)
      check("vzext.vf2 e16m1", readLE(0xba0, 8, 16), extBytes.map(b => (b & 0xff).toLong))

      configure(0, 0, 8)
      writeBytes(0xbc0, extBytes)
      transfer(store = false, 0, 2, 0xbc0)
      configure(1, 0, 8)
      command(insn(VZEXT, 1, 2, 7, OPMVV, 8)) // vsext.vf2 v8, v2
      transfer(store = true, 1, 8, 0xbe0)
      check("vsext.vf2 e16m1", readLE(0xbe0, 8, 16), extBytes.map(b => sext(b, 8) & 0xffffL))

      // ---- vwcvt.x.x.v / vwcvtu.x.x.v -------------------------------------
      // MiCo's qmatmul.c calls the `vwcvt` intrinsic, and the words below are the
      // assembler's own output for it -- issued verbatim rather than rebuilt from
      // fields, because the point is that they decode at all. They are not separate
      // instructions on this core: they are the widening .vx forms with rs1 = x0,
      // which is why adding dedicated descriptions collides with vwadd.vx. Checked
      // by value, so a silently dropped uop would leave the destination stale.
      def cvtBytes: Seq[Int] = (0 until 16).map(i => (i * 31 + 120) & 0xff)
      def widened(signExtend: Boolean): Seq[Long] = cvtBytes.flatMap { b =>
        val high = if (signExtend && b >= 128) 0xffL else 0x00L
        Seq((b & 0xff).toLong, high)
      }
      configure(0, 0, 16)
      writeBytes(0xe00, cvtBytes)
      transfer(store = false, 0, 2, 0xe00)
      command(0xc6206457L, rs1 = 0) // vwcvt.x.x.v v8,v2  == vwadd.vx v8,v2,x0
      configure(0, 1, 32) // e8m2: read both destination registers back as bytes
      transfer(store = true, 0, 8, 0xe80)
      check("vwcvt.x.x.v e8->e16", readBytes(0xe80, 32), widened(signExtend = true))

      configure(0, 0, 16)
      writeBytes(0xec0, cvtBytes)
      transfer(store = false, 0, 2, 0xec0)
      command(0xc2206457L, rs1 = 0) // vwcvtu.x.x.v v8,v2 == vwaddu.vx v8,v2,x0
      configure(0, 1, 32)
      transfer(store = true, 0, 8, 0xf00)
      check("vwcvtu.x.x.v e8->e16", readBytes(0xf00, 32), widened(signExtend = false))

      // ---- vmv.v.i and vmv.x.s --------------------------------------------
      configure(2, 0, 4)
      command(insn(VMV, 1, 0, 5, OPIVI, 8)) // vmv.v.i v8, 5
      command(insn(VMVXS, 1, 8, 0, OPMVV, 5), scalar = Some(5L))
      command(insn(VMV, 1, 0, 31, OPIVI, 9)) // vmv.v.i v9, -1
      command(insn(VMVXS, 1, 9, 0, OPMVV, 6), scalar = Some(0xffffffffL))
      transfer(store = true, 2, 8, 0xc00)
      transfer(store = true, 2, 9, 0xc20)
      check("vmv.v.i v8,5", readLE(0xc00, 4, 32), Seq(5L, 5L, 5L, 5L))
      check("vmv.v.i v9,-1", readLE(0xc20, 4, 32), Seq.fill(4)(0xffffffffL))

       // The MiCo RVV target initializes its e32m4 accumulator with vmv.v.i.
       // Keep the full native four-uop destination covered, not only the
       // reduced-LMUL e32m2 vmv.v.x sequence below.
       configure(2, 2, 16) // e32m4, full four-register destination
       command(insn(VMV, 1, 0, 5, OPIVI, 8)) // vmv.v.i v8,5
       configure(2, 0, 4)
       transfer(store = true, 2, 8, 0xc40)
       transfer(store = true, 2, 9, 0xc50)
       transfer(store = true, 2, 10, 0xc60)
       transfer(store = true, 2, 11, 0xc70)
       check("vmv.v.i e32m4", readLE(0xc40, 16, 32), Seq.fill(16)(5L))

       // Match vsetvlmax_e32m4: AVL=x0 and tail/mask agnostic policy.
       val maxVtype = (((2 << 3) | 2 | 0xc0) << 20) | (7 << 12) | (5 << 7) | 0x57
       command(maxVtype, rs1 = 0, scalar = Some(16))
       command(insn(VMV, 1, 0, 0, OPIVI, 8)) // vmv.v.i v8,0
       configure(2, 0, 4)
       transfer(store = true, 2, 8, 0xc80)
       transfer(store = true, 2, 9, 0xc90)
       transfer(store = true, 2, 10, 0xca0)
       transfer(store = true, 2, 11, 0xcb0)
       check("vsetvlmax e32m4 + vmv.v.i", readLE(0xc80, 16, 32), Seq.fill(16)(0L))

      // ---- reduced-LMUL multi-uop matmul shape ------------------------------
      // AVL=5 is intentionally below VLMAX for e32m8/e16m4. This exercises
      // vmv.v.x's two-register destination and vwadd.wv's widened two-uop
      // destination through the same sequence as the software kernel.
      configure(2, 3, 5) // e32m8, reduced native LMUL m2
      command(insn(VMV, 1, 0, 0, OPIVX, 8), rs1 = 0) // vmv.v.x v8,zero
      configure(0, 1, 5) // e8m2, reduced native LMUL mf2
      val reducedInput = Seq(1, 2, 3, 4, 5)
      writeBytes(0x1600, reducedInput)
      transfer(store = false, 0, 2, 0x1600)
      command(insn(VWMUL, 1, 2, 4, OPMVX, 4), rs1 = 3) // vwmul.vx v4,v2,x3
      configure(1, 2, 5) // e16m4, reduced native LMUL m1
      command(insn(0x35, 1, 8, 4, OPMVV, 8)) // vwadd.wv v8,v8,v4
      configure(2, 0, 4) // e32m1 stores the first four elements
      transfer(store = true, 2, 8, 0x1620)
      assert(readLE(0x1620, 4, 32) == Seq(3L, 6L, 9L, 12L),
        "reduced-LMUL multi-uop sequence produced the wrong result")

      // ---- whole-register load/store (vl<nf>re<eew>.v / vs<nf>r.v) ---------
      // The group is nf 128-bit registers and does not follow the vtype LMUL, so
      // these run under an unchanged e8m1 vtype: only the instruction's own nf
      // field decides how many registers move.
      def wholeInsn(store: Boolean, nf: Int, eew: Int, vd: Int, rs1: Int): Long =
        ((nf.toLong & 7) << 29) | (1L << 25) | (8L << 20) | ((rs1.toLong & 0x1f) << 15) |
          (Seq(0, 5, 6)(eew).toLong << 12) | ((vd.toLong & 0x1f) << 7) |
          (if (store) 0x27L else 0x07L)
      def maskInsn(store: Boolean, vd: Int, rs1: Int): Long =
        (1L << 25) | (11L << 20) | ((rs1.toLong & 0x1f) << 15) | ((vd.toLong & 0x1f) << 7) |
          (if (store) 0x27L else 0x07L)

      configure(0, 0, 16) // e8m1: the whole-register forms must ignore this LMUL
      val wholeBytes = (0 until 64).map(i => (i * 37 + 11) & 0xff)
      writeBytes(0x1000, wholeBytes)
      command(wholeInsn(store = false, nf = 3, eew = 0, vd = 4, rs1 = 5), rs1 = 0x1000)
      command(wholeInsn(store = true, nf = 3, eew = 0, vd = 4, rs1 = 6), rs1 = 0x1100)
      check("vl4re8.v/vs4r.v e8", readBytes(0x1100, 64), wholeBytes.map(_.toLong))

      // A 16-bit whole-register move of two registers covers 16 elements.
      val wholeWords = (0 until 16).map(i => ((0x8000 + i * 1013) & 0xffff).toLong)
      writeLE(0x1200, wholeWords, 16)
      command(wholeInsn(store = false, nf = 1, eew = 1, vd = 8, rs1 = 5), rs1 = 0x1200)
      command(wholeInsn(store = true, nf = 1, eew = 0, vd = 8, rs1 = 6), rs1 = 0x1300)
      check("vl2re16.v/vs2r.v e16", readLE(0x1300, 16, 16), wholeWords)

      // A single e32 register is 16 bytes = 4 elements; the store stays e8.
      val wholeE32 = Seq(0x0badf00dL, 0x80000000L, 0x7fffffffL, 0xdeadbeefL)
      writeLE(0x1340, wholeE32, 32)
      command(wholeInsn(store = false, nf = 0, eew = 2, vd = 8, rs1 = 5), rs1 = 0x1340)
      command(wholeInsn(store = true, nf = 0, eew = 0, vd = 8, rs1 = 6), rs1 = 0x1380)
      check("vl1re32.v/vs1r.v e32", readLE(0x1380, 4, 32), wholeE32)

      // ---- whole-register moves (vmv<nr>r.v), independent of VL/LMUL ------
      // Preserve the five words from the kernel diagnostic. The word labelled
      // vmv1r there actually encoded nr=1 (two registers); nr=0 is checked too.
      // The one-register case uses odd registers, legal regardless of LMUL.
      def wholeMove(nr: Int, source: Int, destination: Int): Long =
        insn(0x27, 1, source, nr - 1, OPIVI, destination)
      val wholeMoves = Seq(
        (4, 12, 4, 0x9ec1b257L),
        (4, 8, 4, 0x9e81b257L),
        (4, 12, 24, 0x9ec1bc57L),
        (2, 8, 4, 0x9e80b257L),
        (2, 8, 12, 0x9e80b657L),
        (1, 9, 5, 0x9e9032d7L),
        (8, 16, 8, 0x9f03b457L))
      configure(2, 0, 4) // e32m1, deliberately unrelated to the nr group size
      for (vl <- Seq(4, 0); ((nr, source, destination, word), index) <- wholeMoves.zipWithIndex) {
        assert(wholeMove(nr, source, destination) == word, "Whole-move encoding mismatch")
        val sourceBytes = (0 until nr * 16).map(i => (i * 37 + index * 19 + vl + 11) & 0xff)
        writeBytes(0x5000, sourceBytes)
        writeBytes(0x5100, sourceBytes.map(_ ^ 0xff)) // dropped/partial moves cannot pass
        // Exercise direct whole-register memory as well as the move. In
        // particular, nr=8 must carry all eight registers, not wrap nf+1 to zero.
        command(wholeInsn(store = false, nf = nr - 1, eew = 0, vd = source, rs1 = 5), rs1 = 0x5000,
          label = s"whole-move source seed nr=$nr intendedVL=$vl")
        command(wholeInsn(store = false, nf = nr - 1, eew = 0, vd = destination, rs1 = 5), rs1 = 0x5100,
          label = s"whole-move destination seed nr=$nr intendedVL=$vl")
        if (vl == 0) configure(2, 0, 0)
        command(word, label = s"vmv${nr}r.v v$destination,v$source VL=$vl")
        assert(dut.io.config.vl.toInt == vl, "Whole move must not change architectural VL")
        // Restore VL before the result store: this tests VL=0 arithmetic, not
        // the bridge's separate empty-range memory handling.
        if (vl == 0) configure(2, 0, 4)
        command(wholeInsn(store = true, nf = nr - 1, eew = 0, vd = destination, rs1 = 6), rs1 = 0x5200,
          label = s"whole-move result nr=$nr VL=$vl")
        check(s"vmv${nr}r.v v$destination,v$source VL=$vl", readBytes(0x5200, nr * 16),
          sourceBytes.map(_.toLong))
      }
      for (vl <- Seq(4, 0)) {
        configure(2, 0, vl)
        for (nr <- Seq(2, 4, 8)) {
          command(wholeMove(nr, 16, 9), illegal = true) // misaligned destination
          command(wholeMove(nr, 17, 8), illegal = true) // misaligned source
        }
      }

      // ---- mask load/store (vlm.v / vsm.v) --------------------------------
      // v5 is rebuilt here because the whole-register moves above covered it; an
      // all-ones e8 vmv.v.i gives a mask of 0xffff, and only ceil(vl/8) bytes
      // move, so with vl=16 exactly two 0xff bytes are written.
      configure(0, 0, 16)
      command(insn(VMV, 1, 0, 31, OPIVI, 5)) // vmv.v.i v5, -1
      command(maskInsn(store = true, vd = 5, rs1 = 6), rs1 = 0x1400)
      assert(readBytes(0x1400, 2) == Seq(0xffL, 0xffL),
        f"vsm.v wrote ${readBytes(0x1400, 2).map(b => f"0x$b%02x").mkString(",")}")
      assert(memory(0x1402) == 0x5a, "vsm.v must not touch bytes beyond ceil(vl/8)")
      for (i <- 0 until 2) memory(0x1420 + i) = Seq(0xa5, 0x3c)(i)
      command(maskInsn(store = false, vd = 10, rs1 = 5), rs1 = 0x1420)
      configure(0, 0, 2)
      command(memInsn(store = true, 0, 10), rs1 = 0x1440)
      check("vlm.v e8", readBytes(0x1440, 2), Seq(0xa5L, 0x3cL))

      // ---- constant-stride load/store (vlse<ew>.v / vsse<ew>.v) ------------
      // Bits 24:20 of these forms hold the STRIDE REGISTER, not lumop 00000. An
      // earlier version of this helper left those bits zero, which is why the
      // whole form looked broken on the CPU: the word matched no description.
      def stridedInsn(store: Boolean, sew: Int, vd: Int, rs1: Int, strideReg: Int): Long =
        (2L << 26) | (1L << 25) | ((strideReg.toLong & 0x1f) << 20) |
          ((rs1.toLong & 0x1f) << 15) |
          (Seq(0, 5, 6)(sew).toLong << 12) | ((vd.toLong & 0x1f) << 7) |
          (if (store) 0x27L else 0x07L)

      // Guard against the encoding assumption regressing. These words are the
      // assembler's own output for the same operands:
      //   vlse8.v v8,(a0),a1 = 0x0ab50407   (a0 = x10, a1 = x11)
      //   vlse8.v v8,(a0),t0 = 0x0a550407   (t0 = x5)
      //   vsse8.v v8,(a0),a2 = 0x0ac50427   (a2 = x12)
      assert(stridedInsn(store = false, 0, 8, 10, 11) == 0x0ab50407L,
        f"vlse8.v v8,(a0),a1 encoded as 0x${stridedInsn(store = false, 0, 8, 10, 11)}%08x")
      assert(stridedInsn(store = false, 0, 8, 10, 5) == 0x0a550407L,
        f"vlse8.v v8,(a0),t0 encoded as 0x${stridedInsn(store = false, 0, 8, 10, 5)}%08x")
      assert(stridedInsn(store = true, 0, 8, 10, 12) == 0x0ac50427L,
        f"vsse8.v v8,(a0),a2 encoded as 0x${stridedInsn(store = true, 0, 8, 10, 12)}%08x")

      // e8m1, stride 3: element i comes from base + i*3.
      configure(0, 0, 16)
      val strideBase = 0x1600
      val stride = 3
      val strideSrc = (0 until 16).map(i => (i * 23 + 7) & 0xff)
      for (i <- 0 until 16) memory(strideBase + i * stride) = strideSrc(i)
      command(stridedInsn(store = false, 0, 4, 5, 3), rs1 = strideBase, rs2 = stride)
      command(memInsn(store = true, 0, 4), rs1 = 0x1700)
      check("vlse8.v e8m1", readBytes(0x1700, 16), strideSrc.map(_.toLong))

      // The same stride scatters a register back out; bytes between the elements
      // must stay untouched.
      val strideStore = (0 until 16).map(i => (0xa0 + i) & 0xff)
      writeBytes(0x1800, strideStore)
      for (i <- 0 until 64) memory(0x1900 + i) = 0x5a
      command(memInsn(store = false, 0, 6), rs1 = 0x1800)
      command(stridedInsn(store = true, 0, 6, 5, 3), rs1 = 0x1900, rs2 = stride)
      val strideTouched = (0 until 16).map(i => (i * stride) -> strideStore(i)).toMap
      for (i <- 0 until 64) {
        val expected = strideTouched.getOrElse(i, 0x5a)
        assert(memory(0x1900 + i) == expected,
          f"vsse8.v byte $i: 0x${memory(0x1900 + i)}%02x != 0x$expected%02x")
      }

      // e16m1 with an even stride: two bytes per element.
      configure(1, 0, 8)
      val strideE16 = 6
      val strideSrc16 = (0 until 8).map(i => ((0x3000 + i * 7919) & 0xffff).toLong)
      for (i <- 0 until 8) {
        val want = strideSrc16(i)
        for (b <- 0 until 2) memory(0x1c00 + i * strideE16 + b) = ((want >> (8 * b)) & 0xff).toInt
      }
      command(stridedInsn(store = false, 1, 4, 5, 3), rs1 = 0x1c00, rs2 = strideE16)
      command(memInsn(store = true, 1, 4), rs1 = 0x1d00)
      check("vlse16.v e16m1", readLE(0x1d00, 8, 16), strideSrc16)

      // e8m4 with an odd scalar base register: only vd carries a group, so the
      // base register number must not be alignment-checked.
      configure(0, 2, 64)
      val m4Bytes = (0 until 64).map(i => (i * 11 + 3) & 0xff)
      writeBytes(0x1e00, m4Bytes)
      command((1L << 25) | (7L << 15) | (8L << 7) | 0x07L, rs1 = 0x1e00)
      command(memInsn(store = true, 0, 8), rs1 = 0x1f00)
      check("vle8.v e8m4 odd rs1", readBytes(0x1f00, 64), m4Bytes.map(_.toLong))

      // ---- indexed load/store (vluxei/vloxei/vsuxei/vsoxei) ---------------
      // Only the 1:1 form is enabled: the index EEW the funct3 encodes equals
      // SEW, so the offset group has EMUL == LMUL and slot `s` reads its offsets
      // from register `vs2 + s`, exactly as the native backend numbers them.
      def indexedInsn(store: Boolean, ordered: Boolean, sew: Int, vd: Int, vs2: Int,
                      fields: Int = 1): Long =
        (((fields - 1).toLong & 7) << 29) | ((if (ordered) 3L else 1L) << 26) |
          (1L << 25) | ((vs2.toLong & 0x1f) << 20) |
          (Seq(0, 5, 6)(sew).toLong << 12) | ((vd.toLong & 0x1f) << 7) |
          (if (store) 0x27L else 0x07L)

      configure(0, 0, 16)
      val idxE8 = (0 until 16).map(i => (i * 7 + 3) & 0x1f)
      val gatherSrc = (0 until 32).map(i => (0x40 + i) & 0xff)
      writeBytes(0x2400, idxE8)
      writeBytes(0x2500, gatherSrc)
      command(memInsn(store = false, 0, 2), rs1 = 0x2400) // vle8.v v2, (0x2400)
      command(indexedInsn(store = false, ordered = false, 0, 4, 2), rs1 = 0x2500)
      command(memInsn(store = true, 0, 4), rs1 = 0x2600)
      check("vluxei8.v e8m1", readBytes(0x2600, 16), idxE8.map(o => gatherSrc(o).toLong))

      // The same offsets scatter a register back out; untouched bytes stay put.
      val scatterSrc = (0 until 16).map(i => (0xa0 + i) & 0xff)
      writeBytes(0x2700, scatterSrc)
      command(memInsn(store = false, 0, 6), rs1 = 0x2700)
      for (i <- 0 until 32) memory(0x2800 + i) = 0x5a
      command(indexedInsn(store = true, ordered = false, 0, 6, 2), rs1 = 0x2800)
      val e8Touched = (0 until 16).map(i => idxE8(i) -> scatterSrc(i)).toMap
      for (i <- 0 until 32) {
        val expected = e8Touched.getOrElse(i, 0x5a)
        assert(memory(0x2800 + i) == expected,
          f"vsuxei8.v byte $i: 0x${memory(0x2800 + i)}%02x != 0x$expected%02x")
      }

      configure(1, 0, 8)
      val idxE16 = (0 until 8).map(i => (i * 5 + 1) & 0x3f)
      val srcE16 = (0 until 64).map(i => (i * 3 + 2) & 0xff)
      writeLE(0x2900, idxE16.map(_.toLong), 16)
      writeBytes(0x2a00, srcE16)
      command(memInsn(store = false, 1, 2), rs1 = 0x2900)
      command(indexedInsn(store = false, ordered = true, 1, 4, 2), rs1 = 0x2a00)
      command(memInsn(store = true, 1, 4), rs1 = 0x2b00)
      check("vloxei16.v e16m1", readLE(0x2b00, 8, 16),
        idxE16.map(o => (srcE16(o) | (srcE16(o + 1) << 8)).toLong))

      configure(2, 0, 4)
      val idxE32 = (0 until 4).map(i => (i * 11 + 2) & 0x7f)
      val srcE32 = Seq(0x11223344L, 0xaabbccddL, 0x01020304L, 0xdeadbeefL)
      writeLE(0x2c00, idxE32.map(_.toLong), 32)
      writeLE(0x2d00, srcE32, 32)
      command(memInsn(store = false, 2, 2), rs1 = 0x2c00) // v2 = offsets
      command(memInsn(store = false, 2, 6), rs1 = 0x2d00) // v6 = store data
      for (i <- 0 until 128) memory(0x2e00 + i) = 0x5a
      command(indexedInsn(store = true, ordered = false, 2, 6, 2), rs1 = 0x2e00)
      val e32Touched = (0 until 4).flatMap(i =>
        (0 until 4).map(b => (idxE32(i) + b) -> ((srcE32(i) >> (8 * b)) & 0xff).toInt)).toMap
      for (i <- 0 until 128) {
        val expected = e32Touched.getOrElse(i, 0x5a)
        assert(memory(0x2e00 + i) == expected,
          f"vsuxei32.v byte $i: 0x${memory(0x2e00 + i)}%02x != 0x$expected%02x")
      }

      // e8m2: the offset group is m2 as well, so slot 1 takes its offsets from
      // v3 while slot 0 takes them from v2.
      configure(0, 1, 32)
      val idxM2 = (0 until 32).map(i => (i * 3 + 1) & 0x3f)
      val srcM2 = (0 until 64).map(i => (i * 5 + 7) & 0xff)
      writeBytes(0x3000, idxM2)
      writeBytes(0x3100, srcM2)
      command(memInsn(store = false, 0, 2), rs1 = 0x3000)
      command(indexedInsn(store = false, ordered = false, 0, 4, 2), rs1 = 0x3100)
      command(memInsn(store = true, 0, 4), rs1 = 0x3200)
      check("vluxei8.v e8m2", readBytes(0x3200, 32), idxM2.map(o => srcM2(o).toLong))

      // NF=3 indexed segment: three destination fields share each element's
      // offset, then add field bytes. This passes through the native Coral decode
      // and operand ports, not only the address-engine component test.
      configure(0, 0, 6)
      val idxSeg3 = (0 until 16).map(i => 4 + i * 5)
      val idxSegSrc = (0 until 128).map(i => (i * 17 + 9) & 0xff)
      writeBytes(0x3300, idxSeg3)
      writeBytes(0x3400, idxSegSrc)
      command(memInsn(store = false, 0, 2), rs1 = 0x3300)
      command(indexedInsn(store = false, ordered = false, 0, 8, 2, fields = 3),
        rs1 = 0x3400)
      for (field <- 0 until 3) {
        command(memInsn(store = true, 0, 8 + field), rs1 = 0x3480 + field * 0x20)
        check(s"vluxseg3ei8.v field $field", readBytes(0x3480 + field * 0x20, 6),
          idxSeg3.take(6).map(offset => idxSegSrc(offset + field).toLong))
      }
      for (i <- 0 until 128) memory(0x3600 + i) = 0x5a
      command(indexedInsn(store = true, ordered = false, 0, 8, 2, fields = 3),
        rs1 = 0x3600)
      val indexedSegmentTouched = (0 until 6).flatMap { element =>
        (0 until 3).map { field =>
          (idxSeg3(element) + field) -> idxSegSrc(idxSeg3(element) + field)
        }
      }.toMap
      for (i <- 0 until 128) {
        val expected = indexedSegmentTouched.getOrElse(i, 0x5a)
        assert(memory(0x3600 + i) == expected,
          f"vsuxseg3ei8.v byte $i: 0x${memory(0x3600 + i)}%02x != 0x$expected%02x")
      }

      // Offsets narrower than the data are decoded by the Coral LSU and the port's
      // engine implements the slice arithmetic (`CoralRvvMemoryFormsSim` checks it
      // directly), but issuing one makes the Coral RTL fire its own
      // `inst_encoding_correct` assertion, so the bridge rejects the encoding
      // before issue instead. Keep this negative until that discrepancy is
      // explained.
      configure(1, 0, 8)
      command(indexedInsn(store = false, ordered = false, 0, 4, 2), rs1 = 0x3500,
        illegal = true) // vluxei8.v under SEW=16: offsets narrower than the data

      // ---- unit-stride segment load/store (vlseg<nf>e<ew>.v / vsseg<nf>e<ew>.v)
      // The native backend walks a segmented access lmul-major / field-minor, so
      // slot `lmul*nf + field` writes register `vd + field*lmulCount + lmul`.
      def segInsn(store: Boolean, registers: Int, sew: Int, vd: Int): Long = {
        require(registers >= 1 && registers <= 8)
        val nf = registers - 1
        (nf.toLong << 29) | (1L << 25) | (Seq(0, 5, 6)(sew).toLong << 12) |
          ((vd.toLong & 0x1f) << 7) | (if (store) 0x27L else 0x07L)
      }

      configure(0, 0, 8)
      val segSrc = (0 until 16).map(i => (0x30 + i) & 0xff)
      writeBytes(0x4000, segSrc)
      command(segInsn(store = false, 2, 0, 4), rs1 = 0x4000) // vlseg2e8.v v4, (0x4000)
      command(memInsn(store = true, 0, 4), rs1 = 0x4100)
      command(memInsn(store = true, 0, 5), rs1 = 0x4120)
      check("vlseg2e8.v field 0", readBytes(0x4100, 8), segSrc.zipWithIndex.collect {
        case (b, i) if i % 2 == 0 => b.toLong
      })
      check("vlseg2e8.v field 1", readBytes(0x4120, 8), segSrc.zipWithIndex.collect {
        case (b, i) if i % 2 == 1 => b.toLong
      })

      // Storing the two registers back with the same encoding re-interleaves them.
      val segField0 = (0 until 8).map(i => (0x80 + i) & 0xff)
      val segField1 = (0 until 8).map(i => (0xc0 + i) & 0xff)
      writeBytes(0x4200, segField0)
      writeBytes(0x4220, segField1)
      command(memInsn(store = false, 0, 4), rs1 = 0x4200)
      command(memInsn(store = false, 0, 5), rs1 = 0x4220)
      for (i <- 0 until 32) memory(0x4300 + i) = 0x5a
      command(segInsn(store = true, 2, 0, 4), rs1 = 0x4300)
      check("vsseg2e8.v", readBytes(0x4300, 16), (0 until 8).flatMap(i =>
        Seq(segField0(i).toLong, segField1(i).toLong)))
      assert(memory(0x4310) == 0x5a, "vsseg2e8.v must not touch bytes past the group")

      // nf=3 proves that every Coral NF encoding is represented, not only
      // power-of-two field counts.
      configure(0, 0, 5)
      val seg3Src = (0 until 15).map(i => (0x21 + i * 9) & 0xff)
      writeBytes(0x4380, seg3Src)
      command(segInsn(store = false, 3, 0, 12), rs1 = 0x4380)
      for (f <- 0 until 3) {
        command(memInsn(store = true, 0, 12 + f), rs1 = 0x43c0 + f * 0x20)
        check(s"vlseg3e8.v field $f", readBytes(0x43c0 + f * 0x20, 5),
          (0 until 5).map(i => seg3Src(i * 3 + f).toLong))
      }

      // nf=4 at e8m1 covers four consecutive registers.
      configure(0, 0, 4)
      val seg4Src = (0 until 16).map(i => (0x11 * (i + 1)) & 0xff)
      writeBytes(0x4400, seg4Src)
      command(segInsn(store = false, 4, 0, 8), rs1 = 0x4400) // v8..v11
      for (f <- 0 until 4) {
        command(memInsn(store = true, 0, 8 + f), rs1 = 0x4500 + f * 0x20)
      }
      for (f <- 0 until 4) {
        check(f"vlseg4e8.v field $f", readBytes(0x4500 + f * 0x20, 4),
          (0 until 4).map(i => seg4Src(i * 4 + f).toLong))
      }

      // e8m2 with nf=2: each field occupies its own architectural LMUL group, so
      // field 0 is v4 and field 1 is v6; v5/v7 are tail at vl=16.
      configure(0, 1, 16)
      val segM2Src = (0 until 64).map(i => (0x60 + i) & 0xff)
      writeBytes(0x4800, segM2Src)
      command(segInsn(store = false, 2, 0, 4), rs1 = 0x4800) // v4..v7
      configure(0, 0, 16)
      command(memInsn(store = true, 0, 4), rs1 = 0x4900)
      command(memInsn(store = true, 0, 6), rs1 = 0x4920)
      check("vlseg2e8.v e8m2 field 0", readBytes(0x4900, 16),
        (0 until 16).map(i => segM2Src(i * 2).toLong))
      check("vlseg2e8.v e8m2 field 1", readBytes(0x4920, 16),
        (0 until 16).map(i => segM2Src(i * 2 + 1).toLong))

      // ---- bridge must report deliberately omitted instructions illegal ----
      configure(0, 0, 16)
      command(insn(VRSUB, 1, 2, 3, OPIVV, 8), illegal = true) // vrsub.vv not in table
      command(insn(VMSGT, 1, 2, 3, OPIVV, 0), illegal = true) // vmsgt.vv not in table
      command(insn(VSLIDEDOWN, 1, 2, 3, OPIVV, 8), illegal = true) // vslidedown.vv
      // Masked arithmetic with a v0 destination is forbidden by the bridge.
      command(insn(VADD, 0, 2, 3, OPIVV, 0), illegal = true)
      // e8m2 destination group must be two-register aligned.
      configure(0, 1, 16)
      command(insn(VADD, 1, 4, 6, OPIVV, 9), illegal = true)
      // Widening at architectural m8 needs a 16-register group the backend lacks.
      configure(0, 3, 16)
      command(insn(VWMUL, 1, 8, 16, OPMVV, 0), illegal = true)
      // Whole-register forms: stores are e8 only, nf must be 1/2/4/8, and vm
      // must be set (these encodings have no mask).
      configure(0, 0, 16)
      command(wholeInsn(store = true, nf = 1, eew = 1, vd = 8, rs1 = 6), rs1 = 0x1500,
        illegal = true)
      command(wholeInsn(store = false, nf = 5, eew = 0, vd = 8, rs1 = 5), rs1 = 0x1500,
        illegal = true) // nf=010 is not a power-of-two group
      command(wholeInsn(store = false, nf = 1, eew = 0, vd = 8, rs1 = 5) & ~(1L << 25),
        rs1 = 0x1500, illegal = true) // vm=0
      // Mask forms: only funct6=0 with e8 is decoded.
      command(maskInsn(store = true, vd = 5, rs1 = 6) | (1L << 28), rs1 = 0x1500,
        illegal = true) // mew=1 is not a form this RTL decodes
      command(maskInsn(store = false, vd = 8, rs1 = 5) | (5L << 12), rs1 = 0x1500,
        illegal = true) // e16
      // Strided: EEW must equal SEW, nf must be zero (constant-stride segments are
      // not admitted), and vm must be set.
      command(stridedInsn(store = false, 1, 4, 5, 3), rs1 = 0x1a00, rs2 = 6,
        illegal = true) // EEW 16 while SEW is 8
      command(stridedInsn(store = false, 0, 4, 5, 3) | (1L << 29), rs1 = 0x1600, rs2 = 3,
        illegal = true) // nf = 1: a constant-stride segment, which is not admitted
      command(stridedInsn(store = false, 0, 4, 5, 3) & ~(1L << 25), rs1 = 0x1600, rs2 = 3,
        illegal = true) // vm=0
      // Indexed: only the 1:1 form is implemented. A wider or narrower offset
      // group needs the backend's subvector / index-partition loops.
      command(indexedInsn(store = false, ordered = false, 1, 4, 2), rs1 = 0x2500,
        illegal = true) // index EEW 16 while SEW is 8
      command(indexedInsn(store = false, ordered = false, 2, 4, 2), rs1 = 0x2500,
        illegal = true) // index EEW 32 while SEW is 8
      command(indexedInsn(store = false, ordered = false, 0, 30, 2, fields = 3),
        rs1 = 0x2500, illegal = true) // NF=3 destination runs past v31
      command(indexedInsn(store = false, ordered = false, 0, 8, 8, fields = 3),
        rs1 = 0x2500, illegal = true) // indexed load destination overlaps vs2
      command(indexedInsn(store = false, ordered = false, 0, 4, 2) & ~(1L << 25),
        rs1 = 0x2500, illegal = true) // vm=0
      // The offset group is a vector group: at e8m2 it must be two-register
      // aligned, so an odd vs2 is illegal even though the base register is not.
      configure(0, 1, 32)
      command(indexedInsn(store = false, ordered = false, 0, 4, 3), rs1 = 0x3100,
        illegal = true)
      // Segmented accesses: the whole nf*LMUL group must fit the eight-register
      // backend tables and be aligned.
      configure(0, 3, 16)
      command(segInsn(store = false, 2, 0, 8), rs1 = 0x4000, illegal = true) // nf2*m8
      configure(0, 1, 16)
      command(segInsn(store = false, 2, 0, 5), rs1 = 0x4000, illegal = true) // vd v5
      configure(0, 0, 16)
      // Fault-only-first (lumop 10000) is decoded by the Coral LSU but has no
      // partial-result or restart support in this engine.
      command((1L << 25) | (16L << 20) | (4L << 7) | 0x07L, rs1 = 0x1600,
        illegal = true)

      println("CORAL_RVV_INSTRUCTION_SET PASS")
    }
  } catch {
    case failure: Throwable =>
      println(s"CORAL_RVV_INSTRUCTION_SET FAILURE lastCommand=[$lastCommand] " +
        s"lastContext=[$lastContext] lastSlot=[$lastSlot] lastCompletion=[$lastCompletion]")
      throw failure
  }
}
