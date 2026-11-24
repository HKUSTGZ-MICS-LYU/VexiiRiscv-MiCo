package vexiiriscv.execute.coral

import spinal.core._
import spinal.core.sim._
import scala.collection.mutable.ArrayBuffer

/** Routing/data-placement regression for the 128-bit local VRAM path of
  * CoralRvvMemory: Test / runMain vexiiriscv.execute.coral.CoralRvvMemoryLocalSim
  *
  * Per-slot routing is checked against a byte-level model:
  * - aligned and unaligned contiguous VRAM slots take the local block path
  *   (one request per touched 16-byte block, exact lane masks, low block first);
  * - partial vstart/vl windows mask exactly the active bytes;
  * - scattered strided slots (more than two blocks) and slots that leave the
  *   VRAM window fall back to the unchanged word-based TileLink path;
  * - load placement and store lane steering match the model on both paths;
  * - multi-register groups stay local slot by slot.
  */
object CoralRvvMemoryLocalSim extends App {
  val vramAt = BigInt("a0000000", 16)
  val atL = vramAt.toLong
  val vramBytes = 0x1000

  SimConfig.withVerilator.withConfig(SpinalConfig(defaultConfigForClockDomains =
    ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)))
    .compile(new CoralRvvMemory(vramAt, vramBytes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      SimTimeout(1000000)
      dut.io.context.valid #= false
      dut.io.context.base #= 0
      dut.io.context.instruction #= 0
      dut.io.context.vl #= 0
      dut.io.context.vstart #= 0
      dut.io.context.sew #= 0
      dut.io.context.form #= 0
      dut.io.context.stride #= 0
      dut.io.context.fields #= 1
      dut.io.context.indexShift #= 0
      dut.io.context.groupBytes #= 16
      dut.io.context.registerGroupBytes #= 16
      dut.io.bus.cmd.ready #= true
      dut.io.bus.rsp.valid #= false
      dut.io.bus.rsp.id #= 0
      dut.io.bus.rsp.data #= 0
      dut.io.bus.rsp.error #= false
      dut.io.local.cmd.ready #= true
      dut.io.local.rsp.valid #= false
      dut.io.local.rsp.id #= 0
      dut.io.local.rsp.data #= 0
      dut.io.done.ready #= false
      for (i <- 0 until 2) {
        dut.io.rvv2lsu(i).valid #= false
        dut.io.rvv2lsu(i).idx.valid #= false
        dut.io.rvv2lsu(i).idx.addr #= 0
        dut.io.rvv2lsu(i).idx.data #= 0
        dut.io.rvv2lsu(i).mask.valid #= true
        dut.io.rvv2lsu(i).mask.payload #= 0
        dut.io.rvv2lsu(i).vregfile.valid #= false
        dut.io.rvv2lsu(i).vregfile.addr #= 8
        dut.io.rvv2lsu(i).vregfile.data #= 0
        dut.io.lsu2rvv(i).ready #= true
      }
      dut.clockDomain.waitSampling(5)

      val model = scala.collection.mutable.Map.empty[Long, Int]
      val localCmds = ArrayBuffer.empty[(Int, Boolean, Int, BigInt)]
      val wordCmds = ArrayBuffer.empty[(Int, Boolean, Int, BigInt)]
      val localAddrs = ArrayBuffer.empty[Long]
      val wordAddrs = ArrayBuffer.empty[Long]
      val writebacks = ArrayBuffer.empty[BigInt]
      // In-order fixed-latency response scheduling: (dueCycle, id, address).
      val localScheduled = ArrayBuffer.empty[(Int, Int, Long)]
      val wordScheduled = ArrayBuffer.empty[(Int, Int, Long)]
      var cycle = 0
      var doneFired = 0
      var lastLocal = Seq.empty[(Int, Boolean, Int, BigInt)]
      var lastWord = Seq.empty[(Int, Boolean, Int, BigInt)]
      var lastLocalAddr = Seq.empty[Long]
      var lastWordAddr = Seq.empty[Long]

      def modelByte(address: Long): Int = model.getOrElse(address, 0x33)

      dut.clockDomain.onSamplings {
        cycle += 1
        if (dut.io.local.cmd.valid.toBoolean && dut.io.local.cmd.ready.toBoolean) {
          val id = dut.io.local.cmd.id.toInt
          val address = dut.io.local.cmd.address.toLong
          val write = dut.io.local.cmd.write.toBoolean
          val mask = dut.io.local.cmd.mask.toInt
          val data = dut.io.local.cmd.data.toBigInt
          localCmds += ((id, write, mask, data))
          localAddrs += address
          assert((address & 15) == 0, f"Local request must be 16-byte aligned: $address%x")
          if (write) {
            for (b <- 0 until 16) if (((mask >> b) & 1) == 1) {
              model(address + b) = ((data >> (8 * b)) & 255).toInt
            }
          }
          localScheduled += ((cycle + 1, id, address))
        }
        if (dut.io.bus.cmd.valid.toBoolean && dut.io.bus.cmd.ready.toBoolean) {
          val id = dut.io.bus.cmd.id.toInt
          val address = dut.io.bus.cmd.address.toLong
          val write = dut.io.bus.cmd.write.toBoolean
          val mask = dut.io.bus.cmd.mask.toInt
          val data = dut.io.bus.cmd.data.toBigInt
          wordCmds += ((id, write, mask, data))
          wordAddrs += address
          assert((address & 7) == 0, f"Word request must be 8-byte aligned: $address%x")
          if (write) {
            for (b <- 0 until 8) if (((mask >> b) & 1) == 1) {
              model(address + b) = ((data >> (8 * b)) & 255).toInt
            }
          }
          wordScheduled += ((cycle + 1, id, address))
        }
        if (dut.io.lsu2rvv(0).valid.toBoolean && dut.io.lsu2rvv(0).ready.toBoolean) {
          writebacks += dut.io.lsu2rvv(0).data.toBigInt
        }
        if (dut.io.done.valid.toBoolean && dut.io.done.ready.toBoolean) {
          doneFired += 1
        }
        localScheduled.headOption match {
          case Some((due, id, address)) if due <= cycle =>
            localScheduled.remove(0)
            val data = (0 until 16).foldLeft(BigInt(0)) { (d, b) =>
              d | (BigInt(modelByte(address + b)) << (8 * b))
            }
            dut.io.local.rsp.valid #= true
            dut.io.local.rsp.id #= id
            dut.io.local.rsp.data #= data
          case _ =>
            dut.io.local.rsp.valid #= false
        }
        wordScheduled.headOption match {
          case Some((due, id, address)) if due <= cycle =>
            wordScheduled.remove(0)
            val data = (0 until 8).foldLeft(BigInt(0)) { (d, b) =>
              d | (BigInt(modelByte(address + b)) << (8 * b))
            }
            dut.io.bus.rsp.valid #= true
            dut.io.bus.rsp.id #= id
            dut.io.bus.rsp.data #= data
            dut.io.bus.rsp.error #= false
          case _ =>
            dut.io.bus.rsp.valid #= false
        }
      }

      // ---- Drive choreography ------------------------------------------------
      def context(base: Long, insn: Long, sew: Int, vl: Int, vstart: Int,
                  groupBytes: Int = 16, stride: Int = 0, form: Int = 0): Unit = {
        dut.io.context.base #= base
        dut.io.context.instruction #= insn
        dut.io.context.sew #= sew
        dut.io.context.vl #= vl
        dut.io.context.vstart #= vstart
        dut.io.context.groupBytes #= groupBytes
        dut.io.context.registerGroupBytes #= groupBytes
        dut.io.context.stride #= stride
        dut.io.context.fields #= 1
        dut.io.context.indexShift #= 0
        dut.io.context.form #= form
        dut.io.context.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.context.ready.toBoolean)
        dut.io.context.valid #= false
      }
      def memInsn(store: Boolean, sew: Int, reg: Int, strided: Boolean = false): Long =
        (if (strided) 1L << 27 else 0L) | (1L << 25) | (1 << 15) |
          (Seq(0, 5, 6)(sew) << 12) | (reg << 7) | (if (store) 0x27 else 7)

      def expectedStrobe(sew: Int, vl: Int, vstart: Int, i: Int): Int = {
        val first = vstart << sew
        val last = vl << sew
        (0 until 16).foldLeft(0) { (m, b) =>
          val abs = i * 16 + b
          if (abs >= first && abs < last) m | (1 << b) else m
        }
      }
      def slot(i: Int, strobe: Int, vd: Int, storeData: Option[BigInt]): Unit = {
        dut.io.rvv2lsu(0).mask.valid #= true
        dut.io.rvv2lsu(0).mask.payload #= strobe
        dut.io.rvv2lsu(0).vregfile.valid #= storeData.isDefined
        dut.io.rvv2lsu(0).vregfile.addr #= vd + i
        dut.io.rvv2lsu(0).vregfile.data #= storeData.getOrElse(BigInt(0))
        dut.io.rvv2lsu(0).idx.valid #= false
        dut.io.rvv2lsu(0).valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.rvv2lsu(0).ready.toBoolean)
        dut.io.rvv2lsu(0).valid #= false
      }

      /** Run one transfer (single register slot) and snapshot its requests. */
      def transfer(store: Boolean, base: Long, sew: Int, vl: Int, vstart: Int,
                   storePattern: Int => Int = _ => 0, strided: Boolean = false,
                   stride: Int = 0, reg: Int = 8): Unit = {
        val doneBefore = doneFired
        val wbBefore = writebacks.size
        val localBefore = localCmds.size
        val wordBefore = wordCmds.size
        val insn = memInsn(store, sew, reg, strided)
        context(base, insn, sew, vl, vstart,
          stride = stride, form = if (strided) CoralRvvMemoryForm.Strided else CoralRvvMemoryForm.Regular)
        val storeBytes = (0 until 16).foldLeft(BigInt(0))((d, b) =>
          d | (BigInt(storePattern(b) & 0xff) << (8 * b)))
        slot(0, expectedStrobe(sew, vl, vstart, 0), reg,
          if (store) Some(storeBytes) else None)
        dut.io.done.ready #= true
        dut.clockDomain.waitSamplingWhere(doneFired == doneBefore + 1)
        dut.io.done.ready #= false
        val strobe = expectedStrobe(sew, vl, vstart, 0)
        // Memory address of register byte b under this transfer's addressing.
        val elemMask = (1 << sew) - 1
        def addrAt(b: Int): Long =
          if (strided) base + (b >> sew).toLong * stride + (b & elemMask) else base + b
        if (!store && strobe != 0) {
          val wb = writebacks(wbBefore)
          for (b <- 0 until 16 if ((strobe >> b) & 1) == 1) {
            val got = ((wb >> (8 * b)) & 255).toInt
            assert(got == modelByte(addrAt(b)),
              f"Load placement mismatch at ${addrAt(b)}%x: $got%02x != ${modelByte(addrAt(b))}%02x")
          }
        }
        if (store) {
          for (b <- 0 until 16 if ((strobe >> b) & 1) == 1) {
            assert(modelByte(addrAt(b)) == storePattern(b),
              f"Store lane mismatch at ${addrAt(b)}%x")
          }
        }
        lastLocal = localCmds.drop(localBefore).toSeq
        lastWord = wordCmds.drop(wordBefore).toSeq
        lastLocalAddr = localAddrs.drop(localBefore).toSeq
        lastWordAddr = wordAddrs.drop(wordBefore).toSeq
      }

      // ---- 1. Aligned contiguous load/store: exactly one local block ----------
      for (i <- 0 until 16) model(atL + 0x100 + i) = 0x40 + i
      transfer(false, atL + 0x100, 0, 16, 0)
      assert(lastLocalAddr == Seq(atL + 0x100), "Expected one aligned local block")
      assert(lastLocal.head._3 == 0xffff && !lastLocal.head._2, "Expected full-mask local read")
      assert(lastWord.isEmpty, "Aligned VRAM slot must not use the word path")

      transfer(true, atL + 0x180, 0, 16, 0, storePattern = b => 0x60 + b)
      assert(lastLocalAddr == Seq(atL + 0x180) && lastLocal.head._2,
        "Expected one local write block")
      assert(lastLocal.head._3 == 0xffff, "Expected full-mask local write")
      assert(lastWord.isEmpty)

      // ---- 2. Unaligned contiguous slot: two blocks, complementary masks ------
      for (i <- 0 until 16) model(atL + 0x103 + i) = 0x70 + i
      transfer(false, atL + 0x103, 0, 16, 0)
      assert(lastLocalAddr == Seq(atL + 0x100, atL + 0x110),
        "Unaligned slot must walk low block first")
      assert(lastLocal.map(_._3) == Seq(0xfff8, 0x0007),
        f"Unaligned masks wrong: ${lastLocal.map(_._3)}%s")
      assert(lastWord.isEmpty)

      // ---- 3. Partial vstart/vl window masks exactly the active bytes ---------
      for (i <- 0 until 16) model(atL + 0x140 + i) = 0x80 + i
      transfer(false, atL + 0x140, 0, 6, 2) // active bytes 2..5
      assert(lastLocalAddr == Seq(atL + 0x140) && lastLocal.head._3 == 0x003c,
        f"Partial mask wrong: ${lastLocal.head._3}%04x")
      transfer(true, atL + 0x140, 0, 6, 2, storePattern = b => 0x90 + b)
      assert(lastLocal.head._3 == 0x003c && lastWord.isEmpty)
      assert(model(atL + 0x140) == 0x80 && model(atL + 0x141) == 0x81,
        "Bytes below vstart must be untouched")

      // ---- 4. Scattered strided slot: >2 blocks -> unchanged word path --------
      val stride = 64
      for (i <- 0 until 16) model(atL + 0x200 + i * stride) = 0xa0 + i
      transfer(false, atL + 0x200, 0, 16, 0, strided = true, stride = stride)
      assert(lastLocal.isEmpty, "Scattered strided slot must fall back to the word path")
      assert(lastWordAddr.size == 16 && lastWordAddr.distinct.size == 16,
        "Each scattered byte must touch its own word")
      assert(lastWord.forall(r => r._3 == 0x01), "Each scattered word request has one active byte")

      // ---- 5. Window-edge and out-of-window slots -> word path ----------------
      for (i <- 0 until 8) model(atL - 8 + i) = 0xb0 + i
      for (i <- 0 until 8) model(atL + i) = 0xc0 + i
      transfer(false, atL - 8, 0, 16, 0)
      assert(lastLocal.isEmpty && lastWordAddr.size == 2,
        "Slot straddling the window edge must fall back to the word path")

      transfer(true, 0x500, 0, 16, 0, storePattern = b => 0xd0 + b)
      assert(lastLocal.isEmpty && lastWordAddr.size == 2 && lastWord.forall(_._2),
        "Out-of-window store must use the word path")
      for (b <- 0 until 16) assert(modelByte(0x500 + b) == 0xd0 + b)

      // ---- 6. Multi-register group stays local per slot -----------------------
      for (i <- 0 until 32) model(atL + 0x300 + i) = 0xe0 + i
      locally {
        val doneBefore = doneFired
        val localBefore = localCmds.size
        context(atL + 0x300, memInsn(false, 0, 8), 0, 32, 0, groupBytes = 32)
        dut.io.done.ready #= true
        slot(0, expectedStrobe(0, 32, 0, 0), 8, None)
        slot(1, expectedStrobe(0, 32, 0, 1), 9, None)
        dut.clockDomain.waitSamplingWhere(doneFired == doneBefore + 1)
        dut.io.done.ready #= false
        assert(localCmds.drop(localBefore).map(_._3).toSeq == Seq(0xffff, 0xffff),
          "Each register slot must be one local block")
        assert(localAddrs.drop(localBefore).toSeq == Seq(atL + 0x300, atL + 0x310))
        // Both writebacks carry their own block.
        assert(writebacks.takeRight(2)(0) == (0 until 16).foldLeft(BigInt(0))((d, b) =>
          d | (BigInt(0xe0 + b) << (8 * b))), "First slot writeback mismatch")
        assert(writebacks.takeRight(2)(1) == (0 until 16).foldLeft(BigInt(0))((d, b) =>
          d | (BigInt(0xf0 + b) << (8 * b))), "Second slot writeback mismatch")
      }

      println("CORAL_RVV_MEMORY_LOCAL PASS")
    }
}
