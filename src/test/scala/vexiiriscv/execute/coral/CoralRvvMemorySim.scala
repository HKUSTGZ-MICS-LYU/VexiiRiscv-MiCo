package vexiiriscv.execute.coral

import spinal.core._
import spinal.core.sim._
import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.util.Random

/** Protocol and memory-form request-plan tests without a native or scalar core. Run with:
  * Test / runMain vexiiriscv.execute.coral.CoralRvvMemorySim
  * Native decode/retire integration requires a separate bridge test.
  *
  * The engine's unit of work is a whole register group: one native LSU uop per
  * 128-bit register of the reduced-LMUL group, each carrying the byte strobe of
  * that register. Every uop walks absolute word-aligned addresses inside its own
  * 16-byte register window with an exact byte mask, pipelines its requests into
  * the outstanding window, and matches responses to requests by id, so responses
  * may arrive in any order. The protocol model mirrors that walk per register.
  * Forms retain an independent byte-address plan for strided/indexed/segment
  * requests. Compile once, then run each driver with its own simulator/reset:
  * manual reverse-id responses and the automatic forms responder never mix.
  */
object CoralRvvMemorySim extends App {
  /** One native LSU slot: the register it reads/writes and, per active register
    * byte, the absolute address that byte must be fetched from or stored to.
    * `lmul` is the architectural register index inside the group, which is what
    * the active-byte window is computed from.
    */
  private case class Slot(register: Int, lmul: Int, active: Seq[(Int, Int)])

  /** Expected requests: one per distinct aligned bus word, ordered by the lowest
    * register byte that targets it (the engine's representative-byte rule). The
    * word is the memory bus width (`CoralRvvMemory.wordBytes`), not 4 bytes. A
    * lane claimed by several register bytes (an indexed store with duplicate
    * offsets) is carried by the LOWEST register byte, matching the engine's
    * `firstOfWord` + `cmdData` walk; `active` arrives in ascending register-byte
    * order, so each lane is only filled once.
    */
  private def planOf(active: Seq[(Int, Int)]): Seq[(Int, Int, Map[Int, Int])] = {
    val wordBytes = CoralRvvMemory.wordBytes
    val order = mutable.LinkedHashMap.empty[Int, mutable.LinkedHashMap[Int, Int]]
    for ((registerByte, address) <- active) {
      val entry = order.getOrElseUpdate(address & ~(wordBytes - 1), mutable.LinkedHashMap.empty)
      val lane = address & (wordBytes - 1)
      if (!entry.contains(lane)) entry(lane) = registerByte
    }
    order.toSeq.map { case (word, lanes) =>
      val mask = lanes.keys.foldLeft(0)((m, lane) => m | (1 << lane))
      (word, mask, lanes.toMap)
    }
  }

  /** Small byte-vector helpers shared by the memory sims. */
  private object CoralRvvMemorySimSupport {
    def bits(bytes: Seq[Int]): BigInt =
      bytes.zipWithIndex.foldLeft(BigInt(0)) { case (d, (b, i)) =>
        d | (BigInt(b & 0xff) << (8 * i))
      }
    def toBytes(value: BigInt): Seq[Int] =
      (0 until 16).map(i => ((value >> (8 * i)) & 0xff).toInt)
  }

  /** Each doSim owns its clock/reset, timeout and initially idle interfaces. */
  private def initialize(dut: CoralRvvMemory): Unit = {
    dut.clockDomain.forkStimulus(10)
    SimTimeout(2000000)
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
    dut.io.bus.cmd.ready #= false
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
      dut.io.rvv2lsu(i).vregfile.addr #= 0
      dut.io.rvv2lsu(i).vregfile.data #= 0
      dut.io.lsu2rvv(i).ready #= false
    }
    dut.clockDomain.waitSampling(5)
  }

  private val compiled = SimConfig.withVerilator.withConfig(SpinalConfig(defaultConfigForClockDomains =
    ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)))
    .compile(new CoralRvvMemory)

  compiled.doSim("protocol") { dut =>
    initialize(dut)
    val random = new Random(0x4d454d53L)

    // Exact handshake observer: one entry per accepted bus command, so the
    // pipelined burst is captured even when commands fire back to back.
    val recorded = ArrayBuffer.empty[(Int, Boolean, Int, BigInt)]
    dut.clockDomain.onSamplings {
      if (dut.io.bus.cmd.valid.toBoolean && dut.io.bus.cmd.ready.toBoolean) {
        recorded += ((dut.io.bus.cmd.address.toLong.toInt, dut.io.bus.cmd.write.toBoolean,
          dut.io.bus.cmd.mask.toInt, dut.io.bus.cmd.data.toBigInt))
      }
    }
    def cmdSample: (Int, Boolean, Int, BigInt) =
      (dut.io.bus.cmd.address.toLong.toInt, dut.io.bus.cmd.write.toBoolean,
        dut.io.bus.cmd.mask.toInt, dut.io.bus.cmd.data.toBigInt)

    /** Absolute byte offsets of the active range inside register i. */
    def uopLo(sew: Int, vl: Int, vstart: Int, i: Int): Int =
      math.max(0, (vstart << sew) - i * CoralRvvMemory.registerBytes)
    def uopHi(sew: Int, vl: Int, vstart: Int, i: Int): Int = {
      val last = vl << sew
      val base = i * CoralRvvMemory.registerBytes
      if (base >= last) 0 else math.min(CoralRvvMemory.registerBytes, last - base)
    }

    /** Per-register active byte strobe the engine checks the native uop against. */
    def expectedStrobe(sew: Int, vl: Int, vstart: Int, i: Int): Int = {
      val first = vstart << sew
      val last = vl << sew
      val base = i * CoralRvvMemory.registerBytes
      (0 until CoralRvvMemory.registerBytes).foldLeft(0) { (m, b) =>
        val abs = base + b
        if (abs >= first && abs < last) m | (1 << b) else m
      }
    }

    /** Aligned word walk restricted to one register window. */
    def uopPlan(base: Int, sew: Int, vl: Int, vstart: Int, i: Int): Seq[(Int, Int)] = {
      val lo = uopLo(sew, vl, vstart, i)
      val hi = uopHi(sew, vl, vstart, i)
      if (hi <= lo) Nil
      else {
        val uopBase = base + i * CoralRvvMemory.registerBytes
        val absLo = uopBase + lo
        val absHi = uopBase + hi
        val wordBytes = CoralRvvMemory.wordBytes
        val firstWord = absLo & ~(wordBytes - 1)
        val lastWord = (absHi + wordBytes - 1) & ~(wordBytes - 1) // exclusive
        (firstWord until lastWord by wordBytes).map { word =>
          val mask = (0 until wordBytes).foldLeft(0) { (m, b) =>
            if (word + b >= absLo && word + b < absHi) m | (1 << b) else m
          }
          (word, mask)
        }.toSeq
      }
    }

    // Active byte content of register i, indexed by absolute offset from base.
    def srcByte(offset: Int): Int = 0x80 + (offset & 0x3f)
    def loadByte(offset: Int): Int = 0x40 + (offset & 0x3f)
    def registerValue(byteAt: Int => Int): BigInt =
      (0 until CoralRvvMemory.registerBytes).foldLeft(BigInt(0)) { (d, j) =>
        d | (BigInt(byteAt(j) & 0xff) << (8 * j))
      }

    def finish(error: Boolean): Unit = {
      dut.clockDomain.waitSamplingWhere(dut.io.done.valid.toBoolean)
      assert(dut.io.done.error.toBoolean == error)
      dut.clockDomain.waitSampling(3)
      assert(dut.io.done.valid.toBoolean)
      dut.io.done.ready #= true
      dut.clockDomain.waitSampling()
      dut.io.done.ready #= false
      dut.clockDomain.waitSampling()
    }

    def run(sew: Int, vl: Int, start: Int, store: Boolean, groupBytes: Int,
            vd: Int = 8, fail: Boolean = false): Unit = {
      val base = 0x1003
      val width = Seq(0, 5, 6)(sew)
      val insn = (1L << 25) | (width << 12) | (vd << 7) | (if (store) 0x27 else 7)
      val noop = vl == 0 || start >= vl
      val uopCount = (groupBytes + CoralRvvMemory.registerBytes - 1) / CoralRvvMemory.registerBytes
      dut.io.context.base #= base
      dut.io.context.instruction #= insn
      dut.io.context.vl #= vl
      dut.io.context.vstart #= start
      dut.io.context.sew #= sew
      dut.io.context.form #= 0
      dut.io.context.stride #= 0
      dut.io.context.fields #= 1
      dut.io.context.indexShift #= 0
      dut.io.context.groupBytes #= groupBytes
      dut.io.context.registerGroupBytes #= groupBytes
      dut.io.context.valid #= true
      dut.clockDomain.waitSamplingWhere(dut.io.context.ready.toBoolean)
      dut.io.context.valid #= false
      // Deliberately poison the producer payload after the handshake. All
      // subsequent slot planning must use CoralRvvMemory's registered context.
      dut.io.context.base #= 0xdead0000L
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
      if (noop) {
        // vl == 0 or vstart >= vl: no native issue, no bus traffic, no-op done.
        dut.clockDomain.waitSampling(3)
        assert(!dut.io.bus.cmd.valid.toBoolean)
        assert(!dut.io.rvv2lsu(0).ready.toBoolean)
        finish(error = false)
      } else {
        // A load may not emit any bus access before consuming its native uop.
        dut.clockDomain.waitSampling(3)
        assert(!dut.io.bus.cmd.valid.toBoolean)
        // Models the engine's 16-byte assembly register across the group: a
        // load only refreshes this register's active bytes, a store reloads it
        // from the native vregfile operand.
        val regBytes = Array.fill(CoralRvvMemory.registerBytes)(0)
        for (i <- 0 until uopCount) {
          val lo = uopLo(sew, vl, start, i)
          val hi = uopHi(sew, vl, start, i)
          if (store) {
            for (j <- 0 until CoralRvvMemory.registerBytes) regBytes(j) = srcByte(i * 16 + j)
          } else {
            for (j <- lo until hi) regBytes(j) = loadByte(i * 16 + j)
          }
          val plan = uopPlan(base, sew, vl, start, i)

          // One native LSU uop per register, with that register's strobe.
          dut.io.rvv2lsu(0).vregfile.valid #= store
          dut.io.rvv2lsu(0).vregfile.addr #= vd + i
          dut.io.rvv2lsu(0).vregfile.data #= registerValue(j => regBytes(j))
          dut.io.rvv2lsu(0).mask.payload #= expectedStrobe(sew, vl, start, i)
          dut.io.rvv2lsu(0).valid #= true
          dut.clockDomain.waitSamplingWhere(dut.io.rvv2lsu(0).ready.toBoolean)
          dut.io.rvv2lsu(0).valid #= false

          recorded.clear()
          dut.io.bus.cmd.ready #= false
          if (plan.nonEmpty) {
            // Hold the first request: its payload (including a load's constant
            // data field) must survive backpressure, and no writeback may happen
            // before the response for it returns.
            dut.clockDomain.waitSamplingWhere(dut.io.bus.cmd.valid.toBoolean)
            val held = cmdSample
            dut.clockDomain.waitSampling(2 + random.nextInt(3))
            assert(cmdSample == held, "Bus request changed under backpressure")
            assert(!dut.io.lsu2rvv(0).valid.toBoolean, "Writeback before bus acknowledgement")
            // Release the window: the engine issues the rest back to back while
            // the earlier requests stay outstanding.
            dut.io.bus.cmd.ready #= true
            dut.clockDomain.waitSamplingWhere(recorded.size >= plan.size)
            dut.io.bus.cmd.ready #= false
            assert(recorded.size == plan.size, "Unexpected number of bus requests")
            for (((word, mask), k) <- plan.zipWithIndex) {
              val (addr, write, actualMask, data) = recorded(k)
              assert((addr & (CoralRvvMemory.wordBytes - 1)) == 0,
                s"Expected a bus-word aligned address")
              assert(addr == word, f"word address 0x$word%08x")
              assert(write == store)
              assert(actualMask == mask, f"word 0x$word%08x mask")
              if (store) {
                val expectedData = (0 until CoralRvvMemory.wordBytes).foldLeft(BigInt(0)) { (d, b) =>
                  if (((mask >> b) & 1) == 1) d | (BigInt(srcByte(word + b - base) & 0xff) << (8 * b)) else d
                }
                assert(data == expectedData, f"word 0x$word%08x store data")
              } else {
                assert(data == 0, f"word 0x$word%08x load data must stay constant zero")
              }
            }
            if (fail) {
              dut.io.bus.rsp.id #= 0
              dut.io.bus.rsp.data #= 0
              dut.io.bus.rsp.error #= true
              dut.io.bus.rsp.valid #= true
              dut.clockDomain.waitSamplingWhere(dut.io.bus.rsp.ready.toBoolean)
              dut.io.bus.rsp.valid #= false
            } else {
              // Responses come back out of order (highest id first). Withhold the
              // last one so a premature completion is caught.
              for (k <- (plan.size - 1) to 0 by -1) {
                val (word, mask) = plan(k)
                // Read responses are lane-positioned: lane b is the byte at
                // (wordAddress + b), not right-justified.
                dut.io.bus.rsp.id #= k
                dut.io.bus.rsp.data #= (0 until CoralRvvMemory.wordBytes).foldLeft(BigInt(0)) { (d, b) =>
                  if (((mask >> b) & 1) == 1) d | (BigInt(loadByte(word + b - base) & 0xff) << (8 * b)) else d
                }
                dut.io.bus.rsp.error #= false
                dut.io.bus.rsp.valid #= true
                dut.clockDomain.waitSamplingWhere(dut.io.bus.rsp.ready.toBoolean)
                dut.io.bus.rsp.valid #= false
                dut.clockDomain.waitSampling()
                if (k >= 1) {
                  dut.clockDomain.waitSampling(2)
                  assert(!dut.io.lsu2rvv(0).valid.toBoolean,
                    "Engine completed before every response for the window arrived")
                }
              }
            }
          } else {
            // A fully tail register needs no bus traffic but still needs an answer.
            dut.clockDomain.waitSampling(3)
            assert(!dut.io.bus.cmd.valid.toBoolean)
          }

          if (fail) {
            // The error response already latched fatal; no writeback is allowed.
            dut.clockDomain.waitSampling(3)
            assert(!dut.io.lsu2rvv(0).valid.toBoolean)
            assert(dut.io.fatal.toBoolean)
          } else {
            dut.clockDomain.waitSamplingWhere(dut.io.lsu2rvv(0).valid.toBoolean)
            // One VRF register per uop, in group order.
            assert(dut.io.lsu2rvv(0).addr.toInt == vd + i)
            assert(dut.io.lsu2rvv(0).last.toBoolean == store)
            val expected = registerValue(j => regBytes(j))
            assert(dut.io.lsu2rvv(0).data.toBigInt == expected, f"register ${vd + i}%02d data")
            val held = dut.io.lsu2rvv(0).data.toBigInt
            dut.clockDomain.waitSampling(3)
            assert(dut.io.lsu2rvv(0).valid.toBoolean)
            assert(dut.io.lsu2rvv(0).data.toBigInt == held)
            assert(dut.io.lsu2rvv(0).addr.toInt == vd + i)
            dut.io.lsu2rvv(0).ready #= true
            dut.clockDomain.waitSampling()
            dut.io.lsu2rvv(0).ready #= false
            dut.clockDomain.waitSampling()
          }
        }
        finish(error = fail)
      }
      assert(!dut.io.bus.cmd.valid.toBoolean)
      if (fail) {
        assert(dut.io.fatal.toBoolean)
        assert(!dut.io.lsu2rvv(0).valid.toBoolean)
        assert(!dut.io.context.ready.toBoolean)
      }
    }

    // Single-register (m1) and fractional groups: full, partial and no-op ranges.
    for (sew <- 0 to 2; store <- Seq(false, true)) {
      run(sew, 16 >> sew, 0, store, groupBytes = CoralRvvMemory.registerBytes)
      run(sew, 3, 1, store, groupBytes = CoralRvvMemory.registerBytes)
      run(sew, 0, 0, store, groupBytes = CoralRvvMemory.registerBytes)
      run(sew, 2, 7, store, groupBytes = CoralRvvMemory.registerBytes)
    }
    for (store <- Seq(false, true)) {
      run(0, 4, 0, store, groupBytes = 4)  // e8mf4 fits one register window
      run(1, 4, 0, store, groupBytes = 8)  // e16mf2
    }

    // Full multi-register groups: vd + uopIndex addressing and response ids.
    for (store <- Seq(false, true)) {
      run(0, 32, 0, store, groupBytes = 32, vd = 8)   // e8m2, two uops
      run(0, 64, 0, store, groupBytes = 64, vd = 4)   // e8m4, four uops
      run(1, 32, 1, store, groupBytes = 128, vd = 8)  // e16m8, eight uops, vstart=1
    }

    // Partial multi-register group: the unaligned base splits a word across the
    // register boundary, so the same word is requested twice with disjoint masks.
    for (store <- Seq(false, true)) {
      run(0, 20, 3, store, groupBytes = 32, vd = 8)
    }

    // Tail registers still need an answer but no bus traffic.
    for (store <- Seq(false, true)) {
      run(0, 10, 0, store, groupBytes = 64, vd = 4)
      run(0, 4, 0, store, groupBytes = 32, vd = 8)
    }

    // A fatal bus error is reported and latched; the native state is not faked.
    run(2, 4, 0, store = true, groupBytes = CoralRvvMemory.registerBytes, fail = true)
    println("CORAL_RVV_MEMORY_PROTOCOL PASS")
  }

  compiled.doSim("forms") { dut =>
    initialize(dut)

    val memory = Array.fill(8192)(0x5a)
    def byteAt(address: Int): Int = memory(address) & 0xff

    // In-order responder: every accepted command is answered one cycle later.
    // Ordering is deliberate here so the expected request sequence can be
    // compared position by position; out-of-order matching is CoralRvvMemorySim's.
    val recorded = mutable.ArrayBuffer.empty[(Int, Boolean, Int, BigInt)]
    fork {
      dut.io.bus.cmd.ready #= false
      dut.io.bus.rsp.valid #= false
      while (true) {
        dut.clockDomain.waitSampling()
        if (!dut.io.bus.rsp.valid.toBoolean && dut.io.bus.cmd.valid.toBoolean) {
          // Accept exactly one request, then answer it before looking at the
          // next one, so the recorded order is the engine's issue order.
          val address = dut.io.bus.cmd.address.toLong.toInt
          val write = dut.io.bus.cmd.write.toBoolean
          val mask = dut.io.bus.cmd.mask.toInt
          val data = dut.io.bus.cmd.data.toBigInt
          val id = dut.io.bus.cmd.id.toInt
          recorded += ((address, write, mask, data))
          dut.io.bus.cmd.ready #= true
          dut.clockDomain.waitSampling()
          dut.io.bus.cmd.ready #= false
          if (write) {
            for (b <- 0 until CoralRvvMemory.wordBytes) {
              if (((mask >> b) & 1) == 1) memory(address + b) = ((data >> (8 * b)) & 0xff).toInt
            }
          }
          dut.io.bus.rsp.data #= (0 until CoralRvvMemory.wordBytes).foldLeft(BigInt(0)) { (d, b) =>
            if (((mask >> b) & 1) == 1) d | (BigInt(byteAt(address + b)) << (8 * b)) else d
          }
          dut.io.bus.rsp.id #= id
          dut.io.bus.rsp.error #= false
          dut.io.bus.rsp.valid #= true
        } else if (dut.io.bus.rsp.valid.toBoolean && dut.io.bus.rsp.ready.toBoolean) {
          dut.io.bus.rsp.valid #= false
        }
      }
    }

    var wroteBackTotal = 0

    // Instruction encodings the engine's form gates accept.
    def insn(store: Boolean, sew: Int, vd: Int, mop: Int, umop: Int, nf: Int): Long =
      ((nf.toLong & 7) << 29) | ((mop.toLong & 3) << 26) | (1L << 25) |
        ((umop.toLong & 0x1f) << 20) | (Seq(0, 5, 6)(sew).toLong << 12) |
        ((vd.toLong & 0x1f) << 7) | (if (store) 0x27L else 0x07L)

    /** Active-byte window of one 128-bit slot: bytes of the lmul-th register
      * that hold elements inside [vstart, vl).
      */
    def strobe(lmul: Int, sew: Int, vl: Int, start: Int): Int = {
      val first = start << sew
      val last = vl << sew
      (0 until 16).foldLeft(0) { (m, b) =>
        val absolute = lmul * 16 + b
        if (absolute >= first && absolute < last) m | (1 << b) else m
      }
    }

    /** Drive one instruction and check every slot against the expected plan. */
    def exercise(name: String, instruction: Long, sew: Int, vl: Int, start: Int,
                 groupBytes: Int, fields: Int, form: Int, stride: Long, store: Boolean,
                 slots: Seq[Slot], registerBytes: Int => Seq[Int], base: Int,
                 indexOffsets: Option[Seq[Int]] = None, indexShift: Int = 0): Unit = {
      val noop = vl == 0 || start >= vl
      dut.io.context.base #= base
      dut.io.context.instruction #= instruction
      dut.io.context.vl #= vl
      dut.io.context.vstart #= start
      dut.io.context.sew #= sew
      dut.io.context.form #= form
      dut.io.context.stride #= stride
      dut.io.context.fields #= fields
      dut.io.context.indexShift #= indexShift
      dut.io.context.groupBytes #= groupBytes
      dut.io.context.registerGroupBytes #= groupBytes
      dut.io.context.valid #= true
      dut.clockDomain.waitSamplingWhere(dut.io.context.ready.toBoolean)
      dut.io.context.valid #= false
      dut.clockDomain.waitSampling(3)
      assert(!dut.io.bus.cmd.valid.toBoolean, s"$name: bus traffic before the native uop")
      if (noop) {
        dut.clockDomain.waitSamplingWhere(dut.io.done.valid.toBoolean)
        assert(!dut.io.done.error.toBoolean)
        dut.io.done.ready #= true
        dut.clockDomain.waitSampling()
        dut.io.done.ready #= false
        dut.clockDomain.waitSampling()
        return
      }
      recorded.clear()
      var wroteBack = 0
      for ((slot, index) <- slots.zipWithIndex) {
        dut.io.rvv2lsu(0).vregfile.valid #= store
        dut.io.rvv2lsu(0).vregfile.addr #= slot.register
        dut.io.rvv2lsu(0).vregfile.data #= CoralRvvMemorySimSupport.bits(registerBytes(slot.register))
        dut.io.rvv2lsu(0).mask.payload #= strobe(slot.lmul, sew, vl, start)
        dut.io.rvv2lsu(0).idx.valid #= false
        // Indexed slots carry the offset register for this slot, which the
        // engine numbers `instruction(24:20) + slotIndex`.
        indexOffsets.foreach { offsets =>
          // One offset register holds 16/idxBytes elements packed at the offset
          // width; `parts` data registers share it when the offsets are narrower.
          val idxBytes = 1 << indexShift
          val perReg = 16 / idxBytes
          val parts = 1 << math.max(0, sew - indexShift)
          // Native slots are lmul-major / field-minor. Every field of a
          // segmented indexed element reuses the same offset register.
          val lmul = index / fields
          val offsetRegister = lmul / parts
          // The whole offset register is presented; the engine picks its own
          // slice of it, so every element must sit at its real position.
          val packed = offsets.slice(offsetRegister * perReg, (offsetRegister + 1) * perReg)
            .zipWithIndex.foldLeft(BigInt(0)) { case (d, (v, i)) =>
              d | (BigInt(v & 0xffffffffL) << (8 * idxBytes * i))
            }
          dut.io.rvv2lsu(0).idx.valid #= true
          dut.io.rvv2lsu(0).idx.addr #= offsetRegister
          dut.io.rvv2lsu(0).idx.data #= packed
        }
        dut.io.rvv2lsu(0).valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.rvv2lsu(0).ready.toBoolean)
        dut.io.rvv2lsu(0).valid #= false

        val plan = planOf(slot.active)
        val before = recorded.size
        dut.clockDomain.waitSamplingWhere(dut.io.lsu2rvv(0).valid.toBoolean)
        assert(recorded.size - before == plan.size,
          s"$name slot $index: ${recorded.size - before} requests, expected ${plan.size}")
        for (((word, mask, lanes), k) <- plan.zipWithIndex) {
          val (address, write, actualMask, data) = recorded(before + k)
          assert(address == word, f"$name slot $index request $k: 0x$address%08x != 0x$word%08x")
          assert(write == store, s"$name slot $index request $k write")
          assert(actualMask == mask,
            f"$name slot $index request $k mask 0x$actualMask%x != 0x$mask%x")
          if (store) {
            val expected = lanes.foldLeft(BigInt(0)) { case (d, (lane, registerByte)) =>
              d | (BigInt(registerBytes(slot.register)(registerByte) & 0xff) << (8 * lane))
            }
            assert(data == expected,
              f"$name slot $index request $k data 0x$data%x != 0x$expected%x")
          } else {
            assert(data == 0, s"$name slot $index request $k load data must stay zero")
          }
        }

        // The writeback register and bytes: active bytes carry the fetched data
        // (or the store source), inactive bytes stay zero on a load.
        assert(dut.io.lsu2rvv(0).addr.toInt == slot.register,
          s"$name slot $index: writeback register ${dut.io.lsu2rvv(0).addr.toInt} != ${slot.register}")
        assert(dut.io.lsu2rvv(0).last.toBoolean == store)
        val expectedBytes =
          if (store) registerBytes(slot.register).map(_ & 0xff).toArray
          else slot.active.sortBy(_._1).foldLeft(Array.fill(16)(0)) {
            case (acc, (registerByte, address)) =>
              acc(registerByte) = byteAt(address)
              acc
          }
        val actual = CoralRvvMemorySimSupport.toBytes(dut.io.lsu2rvv(0).data.toBigInt)
        // A store's writeback carries the whole source register. A load's
        // inactive bytes are don't-care: the native core applies its own
        // byte-type strobe (and preserves the old register bytes it does not
        // select), so only the active bytes are part of the contract here.
        val checked = if (store) (0 until 16) else slot.active.map(_._1).distinct.sorted
        for (b <- checked) {
          assert(actual(b) == expectedBytes(b),
            f"$name slot $index writeback byte $b: 0x${actual(b)}%02x != 0x${expectedBytes(b)}%02x")
        }
        wroteBack += 1
        dut.io.lsu2rvv(0).ready #= true
        dut.clockDomain.waitSampling()
        dut.io.lsu2rvv(0).ready #= false
      }
      dut.clockDomain.waitSamplingWhere(dut.io.done.valid.toBoolean)
      assert(!dut.io.done.error.toBoolean, s"$name: unexpected completion error")
      wroteBackTotal += wroteBack
      dut.io.done.ready #= true
      dut.clockDomain.waitSampling()
      dut.io.done.ready #= false
      dut.clockDomain.waitSampling()
    }

    // Constant stride: element i of the slot sits at base + i*stride.
    def stridedSlots(base: Int, sew: Int, vl: Int, stride: Int, lmul: Int,
                     elemsPerRegister: Int): Seq[Slot] = {
      val elems = math.min(elemsPerRegister, math.max(0, vl - lmul * elemsPerRegister))
      val active = (0 until elems).flatMap { e =>
        (0 until (1 << sew)).map { byteInElement =>
          val registerByte = e * (1 << sew) + byteInElement
          (registerByte, base + lmul * elemsPerRegister * stride + e * stride + byteInElement)
        }
      }
      Seq(Slot(8 + lmul, lmul, active))
    }

    for (store <- Seq(false, true)) {
      val mode = if (store) "vsse" else "vlse"
      // e8m1, stride 3, vl 16: every byte lands in its own strided element.
      val e8Base = 0x100
      val e8Stride = 3
      for (i <- 0 until 48) memory(e8Base + i) = (i * 17 + 5) & 0xff
      exercise(s"$mode" + "8.v e8m1", insn(store, 0, 8, 2, 0, 0), 0, 16, 0, 16, 1,
        CoralRvvMemoryForm.Strided, e8Stride, store,
        stridedSlots(e8Base, 0, 16, e8Stride, 0, 16),
        register => if (store) (0 until 16).map(j => (0x40 + j) & 0xff) else Seq.fill(16)(0),
        e8Base)
      // e16m1, stride 6, vl 8: two bytes per element, halfword aligned inside.
      val e16Base = 0x200
      val e16Stride = 6
      for (i <- 0 until 48) memory(e16Base + i) = (i * 29 + 3) & 0xff
      exercise(s"$mode" + "16.v e16m1", insn(store, 1, 8, 2, 0, 0), 1, 8, 0, 16, 1,
        CoralRvvMemoryForm.Strided, e16Stride, store,
        stridedSlots(e16Base, 1, 8, e16Stride, 0, 8),
        register => if (store) (0 until 16).map(j => (0x80 + j) & 0xff) else Seq.fill(16)(0),
        e16Base)
    }

    // Indexed 1:1: byte b of the slot takes the offset held at index element b.
    def indexedSlots(base: Int, sew: Int, vl: Int, offsets: Seq[Int], lmul: Int,
                     elemsPerRegister: Int): Seq[Slot] = {
      val elems = math.min(elemsPerRegister, math.max(0, vl - lmul * elemsPerRegister))
      val active = (0 until elems).flatMap { e =>
        (0 until (1 << sew)).map { byteInElement =>
          val registerByte = e * (1 << sew) + byteInElement
          (registerByte, base + offsets(lmul * elemsPerRegister + e) + byteInElement)
        }
      }
      Seq(Slot(8 + lmul, lmul, active))
    }

    for (store <- Seq(false, true)) {
      val mode = if (store) "vsuxei" else "vluxei"
      val e8Base = 0x400
      val offsets8 = (0 until 16).map(i => (i * 5 + 1) & 0x3f)
      for (i <- 0 until 64) memory(e8Base + i) = (i * 7 + 9) & 0xff
      exercise(mode + "8.v e8m1", insn(store, 0, 8, 1, 0, 0), 0, 16, 0, 16, 1,
        CoralRvvMemoryForm.IndexedUnordered, 0, store,
        indexedSlots(e8Base, 0, 16, offsets8, 0, 16),
        register => if (store) (0 until 16).map(j => (0xc0 + j) & 0xff) else Seq.fill(16)(0),
        e8Base, indexOffsets = Some(offsets8), indexShift = 0)

      val e32Base = 0x600
      val offsets32 = (0 until 4).map(i => (i * 11 + 2) & 0x7f)
      for (i <- 0 until 128) memory(e32Base + i) = (i * 13 + 4) & 0xff
      exercise(mode + "32.v e32m1", insn(store, 2, 8, 1, 0, 0), 2, 4, 0, 16, 1,
        CoralRvvMemoryForm.IndexedUnordered, 0, store,
        indexedSlots(e32Base, 2, 4, offsets32, 0, 4),
        register => if (store) (0 until 16).map(j => (0x20 + j) & 0xff) else Seq.fill(16)(0),
        e32Base, indexOffsets = Some(offsets32), indexShift = 2)
    }

    // Indexed segment with a non-power-of-two NF. All three fields of element
    // e reuse offset[e], then add field*EEW; native slots are lmul-major /
    // field-minor and destination registers are field-major.
    for (store <- Seq(false, true)) {
      val base = 0xa00
      val fields = 3
      val offsets = (0 until 16).map(i => 4 + i * 5)
      for (i <- 0 until 128) memory(base + i) = (i * 37 + 3) & 0xff
      val slots = (0 until fields).map { field =>
        val active = (0 until 6).map { e =>
          (e, base + offsets(e) + field)
        }
        Slot(8 + field, 0, active)
      }
      exercise(s"${if (store) "vsuxseg" else "vluxseg"}3ei8.v e8m1",
        insn(store, 0, 8, 1, 0, 2), 0, 6, 0, 16, fields,
        CoralRvvMemoryForm.IndexedUnordered, 0, store, slots,
        register => if (store) (0 until 16).map(j => (register * 13 + j) & 0xff)
                    else Seq.fill(16)(0),
        base, indexOffsets = Some(offsets), indexShift = 0)
    }

    // Narrow index EEW is rejected by the bridge; its native negative cases
    // remain in InstructionSetSim, not an unreachable positive engine scenario.

    // Segment: consecutive elements of one field are `fields` elements apart,
    // and slot (lmul, field) writes register vd + field*registersPerLmul + lmul.
    def segmentSlots(base: Int, sew: Int, vl: Int, fields: Int, registersPerLmul: Int,
                     vd: Int): Seq[Slot] = {
      val elemsPerRegister = 16 >> sew
      (0 until registersPerLmul).flatMap { lmul =>
        (0 until fields).map { field =>
          val elems = math.min(elemsPerRegister,
            math.max(0, vl - lmul * elemsPerRegister))
          val active = (0 until elems).flatMap { e =>
            (0 until (1 << sew)).map { byteInElement =>
              val registerByte = e * (1 << sew) + byteInElement
              (registerByte,
                base + (lmul * elemsPerRegister + e) * fields * (1 << sew) +
                  field * (1 << sew) + byteInElement)
            }
          }
          Slot(vd + field * registersPerLmul + lmul, lmul, active)
        }
      }
    }

    for (store <- Seq(false, true)) {
      val mode = if (store) "vsseg" else "vlseg"
      val base = 0x1000
      val fields = 2
      for (i <- 0 until 64) memory(base + i) = (i * 23 + 11) & 0xff
      exercise(mode + "2e8.v e8m1", insn(store, 0, 4, 0, 0, 1), 0, 8, 0, 16, fields,
        CoralRvvMemoryForm.Regular, 0, store,
        segmentSlots(base, 0, 8, fields, 1, 4),
        register => if (store) (0 until 16).map(j => (0x10 * register + j) & 0xff) else Seq.fill(16)(0),
        base)

      val base4 = 0x1400
      val fields4 = 4
      for (i <- 0 until 64) memory(base4 + i) = (i * 31 + 7) & 0xff
      exercise(mode + "4e8.v e8m1", insn(store, 0, 8, 0, 0, 3), 0, 4, 0, 16, fields4,
        CoralRvvMemoryForm.Regular, 0, store,
        segmentSlots(base4, 0, 4, fields4, 1, 8),
        register => if (store) (0 until 16).map(j => (0x8 * register + j) & 0xff) else Seq.fill(16)(0),
        base4)

      // e8m2 with two fields: registers run field-major inside each lmul, and
      // the second lmul is entirely tail for vl = 16.
      val baseM2 = 0x1800
      for (i <- 0 until 96) memory(baseM2 + i) = (i * 19 + 13) & 0xff
      exercise(mode + "2e8.v e8m2", insn(store, 0, 4, 0, 0, 1), 0, 16, 0, 32, fields,
        CoralRvvMemoryForm.Regular, 0, store,
        segmentSlots(baseM2, 0, 16, fields, 2, 4),
        register => if (store) (0 until 16).map(j => (0x5 * register + j) & 0xff) else Seq.fill(16)(0),
        baseM2)
    }

    // Indexed with DUPLICATE offsets: several register bytes target the same
    // (word, lane). The lane is carried by the LOWEST register byte (the
    // engine's representative-byte rule); if the plan model kept the highest
    // one instead, the expected store data of this case flips.
    {
      val dupBase = 0xc00
      val offsetsDup = Seq(0, 0, 3, 3, 8, 8, 11, 11, 16, 16, 19, 19, 24, 24, 27, 27)
      for (i <- 0 until 64) memory(dupBase + i) = (i * 5 + 1) & 0xff
      for (store <- Seq(false, true)) {
        val mode = if (store) "vsuxei" else "vluxei"
        exercise(mode + "8.v e8m1 duplicate offsets",
          insn(store, 0, 8, 1, 0, 0), 0, 16, 0, 16, 1,
          CoralRvvMemoryForm.IndexedUnordered, 0, store,
          indexedSlots(dupBase, 0, 16, offsetsDup, 0, 16),
          register => if (store) (0 until 16).map(j => (0x60 + j) & 0xff) else Seq.fill(16)(0),
          dupBase, indexOffsets = Some(offsetsDup), indexShift = 0)
      }
    }

    // The engine cross-checks `context.form` against its own decode of the
    // instruction instead of trusting the bridge, and that check is what keeps
    // "never trust the caller" true now that the fine-grained per-form bit tests
    // were folded into one shared decoder. Drive a unit-stride word while
    // claiming Strided and require a protocol error. This runs last because
    // `fatal` latches until reset.
    {
      dut.io.context.base #= 0x100
      dut.io.context.instruction #= insn(store = false, 0, 4, 0, 0, 0) // plain vle8.v
      dut.io.context.vl #= 16
      dut.io.context.vstart #= 0
      dut.io.context.sew #= 0
      dut.io.context.form #= CoralRvvMemoryForm.Strided // deliberately wrong
      dut.io.context.stride #= 4
      dut.io.context.fields #= 1
      dut.io.context.indexShift #= 0
      dut.io.context.groupBytes #= 16
      dut.io.context.registerGroupBytes #= 16
      dut.io.context.valid #= true
      dut.clockDomain.waitSamplingWhere(dut.io.context.ready.toBoolean)
      dut.io.context.valid #= false
      dut.clockDomain.waitSamplingWhere(dut.io.done.valid.toBoolean)
      assert(dut.io.done.error.toBoolean && dut.io.done.protocolError.toBoolean,
        "a context whose form disagrees with the instruction must be a protocol error")
      assert(dut.io.fatal.toBoolean, "an invalid context must latch fatal")
      dut.io.done.ready #= true
      dut.clockDomain.waitSampling()
      dut.io.done.ready #= false
    }

    assert(wroteBackTotal > 0, "no slot was exercised")
    println(s"CORAL_RVV_MEMORY_FORMS PASS ($wroteBackTotal slots)")
  }
}
