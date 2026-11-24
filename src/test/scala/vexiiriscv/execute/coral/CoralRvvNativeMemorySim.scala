package vexiiriscv.execute.coral

import spinal.core._
import spinal.core.sim._
import scala.collection.mutable.ArrayBuffer
import scala.util.Random

/** Real native frontend/backend plus the word-based LSU; no scalar CPU.
  * Test / runMain vexiiriscv.execute.coral.CoralRvvNativeMemorySim
  */
class CoralRvvNativeMemorySimDut extends CoralRvvBridge(withMemory = true) {
  // Probe top-level mirrors, not BlackBox ports: Verilator may flatten the
  // native instance and cannot expose it through Spinal's generated accessor.
  val nativeValid = Bool()
  val nativeReady = Bool()
  val nativeIdle = Bool()
  nativeValid := core.io.inst(0).valid
  nativeReady := core.io.inst(0).ready
  nativeIdle := core.io.idle
  nativeValid.simPublic()
  nativeReady.simPublic()
  nativeIdle.simPublic()
  contextQueue.io.push.valid.simPublic()
  contextQueue.io.push.ready.simPublic()
  memoryEngine.io.context.valid.simPublic()
  memoryEngine.io.context.ready.simPublic()
  memoryEngine.io.done.valid.simPublic()
  // The reduced-LMUL group the bridge hands the engine, sampled at the context
  // queue push so the expected word plan matches what the native backend emits.
  val contextGroupBytes = UInt(8 bits)
  contextGroupBytes := contextQueue.io.push.groupBytes
  contextGroupBytes.simPublic()
}

object CoralRvvNativeMemorySim extends App {
  SimConfig.withVerilator.withConfig(SpinalConfig(defaultConfigForClockDomains =
    ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)))
    .addSimulatorFlag("-Wno-fatal")
    .addSimulatorFlag("-DVLEN_128")
    .addSimulatorFlag("-I" + CoralRvvCore.rtlIncludeDirectory())
    .compile(new CoralRvvNativeMemorySimDut).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      SimTimeout(4000000)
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
      dut.io.memory.rsp.id #= 0
      dut.io.memory.rsp.data #= 0
      dut.io.memory.rsp.error #= false
      dut.io.local.cmd.ready #= true
      dut.io.local.rsp.valid #= false
      dut.io.local.rsp.id #= 0
      dut.io.local.rsp.data #= 0
      dut.clockDomain.waitSampling(5)

      val random = new Random(0x434f5241L)
      val memory = Array.fill(4096)(0xa5)
      // (word address, write, byte mask, transmitted data)
      val accesses = ArrayBuffer.empty[(Int, Boolean, Int, BigInt)]
      var contextCount, issueCount, doneCount, completedCount = 0
      var currentGroupBytes = CoralRvvMemory.registerBytes
      var cycle = 0
      var lastContextCycle = -1
      var checkingMemory = false
      var checkingEarly = false
      var commandDone = false
      var commandIssued = false
      dut.clockDomain.onSamplings {
        cycle += 1
        if (dut.contextQueue.io.push.valid.toBoolean && dut.contextQueue.io.push.ready.toBoolean) {
          contextCount += 1
          lastContextCycle = cycle
          currentGroupBytes = dut.contextGroupBytes.toInt
        }
        if (dut.nativeValid.toBoolean && dut.nativeReady.toBoolean) {
          issueCount += 1
          if (checkingMemory) {
            commandIssued = true
            assert(lastContextCycle < cycle && lastContextCycle >= 0,
              "Native memory issue must follow a queued context snapshot")
          }
        }
        if (dut.memoryEngine.io.done.valid.toBoolean) {
          doneCount += 1 // bridge holds done.ready high
          commandDone = true
        }
        if (dut.io.host.rsp.valid.toBoolean && checkingMemory) {
          if (checkingEarly) {
            // M2b contract: an early response follows the queued context and the
            // native issue, but not the engine's completion or retirement.
            assert(commandIssued, "Early memory response preceded native issue")
          } else {
            assert(commandDone, "Memory response preceded memory completion")
            assert(dut.nativeIdle.toBoolean, "Memory response preceded native retirement")
          }
        }
        if (dut.io.completed.toBoolean) {
          completedCount += 1
          dut.io.vstart #= 0 // architectural CSR owner, as in the CPU integration
        }
      }

      def expandMask(mask: Int): BigInt =
        (0 until CoralRvvMemory.wordBytes).foldLeft(BigInt(0)) { (d, b) =>
          if (((mask >> b) & 1) == 1) d | (BigInt(0xff) << (8 * b)) else d
        }

      // Accepted requests still waiting for their response. The responder drains
      // this in random order, so ids must be echoed and matched out of order.
      val pending = ArrayBuffer.empty[(Int, Int, Boolean, Int, BigInt)]

      // One aligned 32-bit word per request, one response per request including
      // writes. Command acceptance and response generation share one coroutine:
      // the engine's outstanding window is a register updated on cmd.fire and
      // rsp.fire, so the model never retires a command and a response on the same
      // edge. Up to four requests are still left outstanding before responses
      // start returning, and each response is lane-positioned (lane b is the byte
      // at wordAddress + b, not right-justified) with the request id echoed back.
      fork {
        dut.io.memory.cmd.ready #= false
        dut.io.memory.rsp.valid #= false
        while (true) {
          if (dut.io.memory.cmd.valid.toBoolean && pending.size < 4) {
            // Hold the request under backpressure, then accept it.
            def request = (dut.io.memory.cmd.id.toInt, dut.io.memory.cmd.address.toLong.toInt,
              dut.io.memory.cmd.write.toBoolean, dut.io.memory.cmd.data.toBigInt,
              dut.io.memory.cmd.mask.toInt, dut.io.memory.cmd.size.toInt)
            val held = request
            dut.clockDomain.waitSampling(1 + random.nextInt(3))
            assert(dut.io.memory.cmd.valid.toBoolean && request == held,
              "Memory request changed under backpressure")
            dut.io.memory.cmd.ready #= true
            dut.clockDomain.waitSampling()
            dut.io.memory.cmd.ready #= false
            val (id, address, write, data, mask, size) = held
            assert(address >= 0 && address + CoralRvvMemory.wordBytes - 1 < memory.length)
            assert((address & (CoralRvvMemory.wordBytes - 1)) == 0,
              "Expected a bus-word aligned address")
            assert(size == CoralRvvMemory.wordShift,
              s"Expected a ${CoralRvvMemory.wordBytes * 8}-bit word access")
            assert(mask != 0 && (mask & ~((1 << CoralRvvMemory.wordBytes) - 1)) == 0,
              "Expected a non-empty byte-lane mask")
            assert((data & ~expandMask(mask)) == 0, "Inactive byte lanes must be zero")
            if (write) {
              for (b <- 0 until CoralRvvMemory.wordBytes) {
                if (((mask >> b) & 1) == 1) memory(address + b) = ((data >> (b * 8)) & 255).toInt
              }
            }
            accesses += ((address, write, mask, data))
            pending += ((id, address, write, mask, data))
            // Let the accepted request settle before sampling the next one.
            dut.clockDomain.waitSampling()
          } else if (pending.nonEmpty) {
            // Answer one outstanding request; the rest of the window stays open.
            val index = random.nextInt(pending.size)
            val (id, address, _, _, _) = pending.remove(index)
            val response = (0 until CoralRvvMemory.wordBytes).foldLeft(BigInt(0)) { (d, b) =>
              d | (BigInt(memory(address + b)) << (8 * b))
            }
            // Early-completing loads (M2b) may answer the host while their bus
            // traffic is still draining; only the serialized classes (stores and
            // empty ranges) must not complete before the acknowledgement.
            if (!checkingEarly) {
              assert(!dut.io.host.rsp.valid.toBoolean,
                "Serialized command completed before bus acknowledgement")
            }
            dut.io.memory.rsp.id #= id
            dut.io.memory.rsp.data #= response
            dut.io.memory.rsp.error #= false
            dut.io.memory.rsp.valid #= true
            dut.clockDomain.waitSamplingWhere(dut.io.memory.rsp.ready.toBoolean)
            dut.io.memory.rsp.valid #= false
            dut.clockDomain.waitSampling()
          } else {
            dut.clockDomain.waitSampling()
          }
        }
      }

      def command(insn: Long, rs1: Long = 0, scalar: Option[Long] = None,
                  illegal: Boolean = false, memoryOp: Boolean = false,
                  noOp: Boolean = false): Unit = {
        val before = (contextCount, issueCount, doneCount, completedCount, accesses.size)
        checkingMemory = memoryOp && !illegal
        // Loads early-complete (M2b); stores and empty ranges stay serialized.
        checkingEarly = memoryOp && !illegal && !noOp && (insn & 0x20) == 0
        commandDone = false
        commandIssued = false
        lastContextCycle = -1
        dut.io.host.cmd.instruction #= insn
        dut.io.host.cmd.rs1 #= rs1
        dut.io.host.cmd.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.host.cmd.ready.toBoolean)
        dut.io.host.cmd.valid #= false
        dut.clockDomain.waitSamplingWhere(dut.io.host.rsp.valid.toBoolean)
        def response = (dut.io.host.rsp.illegal.toBoolean,
          dut.io.host.rsp.scalarWrite.toBoolean, dut.io.host.rsp.scalarData.toBigInt)
        val held = response
        assert(held._1 == illegal, f"Unexpected illegal status for 0x$insn%08x")
        if (!illegal) {
          assert(held._2 == scalar.isDefined)
          scalar.foreach(value => assert(held._3 == BigInt(value)))
        }
        dut.clockDomain.waitSampling(3)
        assert(dut.io.host.rsp.valid.toBoolean && response == held)
        assert(completedCount == before._4, "Completion must wait for host response acceptance")
        dut.io.host.rsp.ready #= true
        dut.clockDomain.waitSampling()
        dut.io.host.rsp.ready #= false
        dut.clockDomain.waitSampling()
        assert(completedCount == before._4 + (if (illegal) 0 else 1))
        // Early memory completes after the response; wait for done so the count
        // checks below see the engine's completion either way.
        if (memoryOp && !illegal) {
          dut.clockDomain.waitSamplingWhere(doneCount == before._3 + 1)
        }
        if (memoryOp) {
          assert(contextCount == before._1 + (if (illegal) 0 else 1))
          assert(issueCount == before._2 + (if (illegal || noOp) 0 else 1))
          assert(doneCount == before._3 + (if (illegal) 0 else 1))
          if (illegal || noOp) assert(accesses.size == before._5)
          if (!illegal) assert(dut.io.vstart.toInt == 0)
        }
        checkingMemory = false
        checkingEarly = false
      }
      def configure(sew: Int, lmul: Int, vl: Int): Unit = {
        // vsetvli x5,x1,SEW/LMUL,tu,mu: deterministic undisturbed bytes.
        val vtype = (sew << 3) | lmul
        command((vtype.toLong << 20) | (1 << 15) | (7 << 12) | (5 << 7) | 0x57,
          rs1 = vl, scalar = Some(vl.toLong))
        assert(dut.io.config.vl.toInt == vl)
      }
      def memInsn(store: Boolean, sew: Int, reg: Int): Long =
        (1L << 25) | (1 << 15) | (Seq(0, 5, 6)(sew) << 12) | (reg << 7) | (if (store) 0x27 else 7)
      def transfer(store: Boolean, sew: Int, reg: Int, address: Int,
                   illegal: Boolean = false, noOp: Boolean = false): Unit = {
        command(memInsn(store, sew, reg), rs1 = address, illegal = illegal, memoryOp = true, noOp = noOp)
        if (!illegal && !noOp) {
          assert(currentGroupBytes != 0, "Accepted memory context must carry a group size")
        }
      }
      def readScalar(reg: Int, expected: Long): Unit =
        command((0x10L << 26) | (1L << 25) | (reg << 20) | (2 << 12) | (5 << 7) | 0x57,
          scalar = Some(expected))

      /** Absolute byte offsets of the active range inside register i. */
      def uopLo(sew: Int, vl: Int, vstart: Int, i: Int): Int =
        math.max(0, (vstart << sew) - i * CoralRvvMemory.registerBytes)
      def uopHi(sew: Int, vl: Int, vstart: Int, i: Int): Int = {
        val last = vl << sew
        val base = i * CoralRvvMemory.registerBytes
        if (base >= last) 0 else math.min(CoralRvvMemory.registerBytes, last - base)
      }

      /** Aligned word walk restricted to one 128-bit register window. An unaligned
        * base can split one word across the register boundary, so the same word
        * may be requested twice with disjoint masks.
        */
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

      /** Hardware word walk, one register at a time, for the observed group. */
      def wordPlan(base: Int, sew: Int, vl: Int, vstart: Int, groupBytes: Int): Seq[(Int, Int)] = {
        val uopCount = (groupBytes + CoralRvvMemory.registerBytes - 1) / CoralRvvMemory.registerBytes
        (0 until uopCount).flatMap(i => uopPlan(base, sew, vl, vstart, i))
      }
      // A load never transmits register bytes, so its command data is all zero.
      def loadWords(base: Int, sew: Int, vl: Int, vstart: Int): Seq[(Int, Boolean, Int, BigInt)] =
        wordPlan(base, sew, vl, vstart, currentGroupBytes).map { case (word, mask) =>
          (word, false, mask, BigInt(0))
        }
      def storeWords(base: Int, sew: Int, vl: Int, vstart: Int,
                     byteAt: Int => Int): Seq[(Int, Boolean, Int, BigInt)] =
        wordPlan(base, sew, vl, vstart, currentGroupBytes).map { case (word, mask) =>
          val data = (0 until CoralRvvMemory.wordBytes).foldLeft(BigInt(0)) { (d, b) =>
            if (((mask >> b) & 1) == 1) d | (BigInt(byteAt(word + b - base) & 0xff) << (8 * b)) else d
          }
          (word, true, mask, data)
        }

      // Full and fractional groups, including unaligned halfword/word bases.
      for ((sew, lmul, vl) <- Seq((0, 0, 16), (1, 0, 8), (2, 0, 4), (0, 6, 4), (1, 7, 4))) {
        configure(sew, lmul, vl)
        val count = vl << sew
        val source = 0x101
        val target = 0x203
        for (i <- 0 until count) memory(source + i) = (i * 29 + 17) & 255
        for (i <- -1 to count) memory(target + i) = 0xa5
        val first = accesses.size
        transfer(false, sew, 8, source)
        transfer(true, sew, 8, target)
        assert((0 until count).forall(i => memory(target + i) == memory(source + i)),
          s"e2e roundtrip mismatch for sew=$sew lmul=$lmul vl=$vl " +
            (0 until count).map(i => f"$i%02x:${memory(source + i)}%02x->${memory(target + i)}%02x").mkString(" "))
        assert(memory(target - 1) == 0xa5 && memory(target + count) == 0xa5)
        assert(accesses.drop(first).toSeq ==
          (loadWords(source, sew, vl, 0) ++
            storeWords(target, sew, vl, 0, offset => memory(source + offset))),
          "Unexpected load/store word sequence")
      }

      // Prestart load bytes preserve the old register, not the zero-filled LSU
      // assembly buffer. Also verify no-op loads leave every destination byte.
      configure(0, 0, 4)
      command(0x5e02c457L, rs1 = 0x33) // vmv.v.x v8,x5
      for (i <- 0 until 4) memory(0x301 + i) = 0x50 + i
      val activeBytes = Seq(0x33, 0x33, 0x52, 0x53)
      val beforeVstartLoad = accesses.size
      dut.io.vstart #= 2
      transfer(false, 0, 8, 0x301)
      assert(accesses.drop(beforeVstartLoad).toSeq == loadWords(0x301, 0, 4, 2),
        "Unexpected vstart load word sequence")
      val beforeVstartStore = accesses.size
      transfer(true, 0, 8, 0x383)
      assert(accesses.drop(beforeVstartStore).toSeq ==
        storeWords(0x383, 0, 4, 0, offset => activeBytes(offset)),
        "Unexpected full store word sequence")
      assert((0 until 4).map(i => memory(0x383 + i)) == Seq(0x33, 0x33, 0x52, 0x53))
      val beforePartialStore = accesses.size
      dut.io.vstart #= 2
      transfer(true, 0, 8, 0x3a1)
      assert((0 until 4).map(i => memory(0x3a1 + i)) == Seq(0xa5, 0xa5, 0x52, 0x53))
      assert(accesses.drop(beforePartialStore).toSeq ==
        storeWords(0x3a1, 0, 4, 2, offset => activeBytes(offset)),
        "Unexpected partial-store word sequence")
      for (store <- Seq(false, true)) {
        configure(0, 0, 0)
        dut.io.vstart #= 7
        transfer(store, 0, 8, 0xfff, noOp = true)
        configure(0, 0, 4)
        for (start <- Seq(4, 7, 127)) {
          dut.io.vstart #= start
          transfer(store, 0, 8, 0xfff, noOp = true)
        }
      }
      val beforeFullStore = accesses.size
      transfer(true, 0, 8, 0x393)
      assert(accesses.drop(beforeFullStore).toSeq ==
        storeWords(0x393, 0, 4, 0, offset => activeBytes(offset)),
        "Unexpected aligned-base store word sequence")
      assert((0 until 4).map(i => memory(0x393 + i)) == Seq(0x33, 0x33, 0x52, 0x53))

      // Architectural LMUL, not reduced native execution LMUL, is authoritative
      // for the legality gate; the engine still counts the reduced group's uops.
      configure(0, 0, 4)
      transfer(false, 1, 8, 0x101, illegal = true) // EEW != SEW
      transfer(true, 2, 8, 0x203, illegal = true)
      transfer(false, 0, 8, 0x101) // valid command still works after rejection

      // Signed e8mf4 -> e16mf2 product -> e32m1 accumulation, then store.
      configure(0, 6, 4)
      val inputs = Seq(1, 0xfe, 3, 0xfc)
      for (i <- inputs.indices) memory(0x401 + i) = inputs(i)
      transfer(false, 0, 8, 0x401)
      def wideMul(vd: Int, vm: Boolean = true): Long =
        (0x3bL << 26) | (if (vm) 1L << 25 else 0L) | (8 << 20) | (5 << 15) | (6 << 12) | (vd << 7) | 0x57
      command(wideMul(8), rs1 = 3, illegal = true) // narrow vs1 overlaps vd
      command(wideMul(10), rs1 = 3)
      configure(2, 0, 4)
      command(0x5e02c657L, rs1 = 100) // vmv.v.x v12,x5
      configure(1, 7, 4)
      def wideAdd(vd: Int, vs2: Int = 12, vs1: Int = 10, vm: Boolean = true): Long =
        (0x35L << 26) | (if (vm) 1L << 25 else 0L) | (vs2 << 20) | (vs1 << 15) | (2 << 12) | (vd << 7) | 0x57
      command(wideAdd(10), illegal = true) // narrow vs1 overlaps vd
      command(wideAdd(14)) // distinct same-width vs2 is legal
      command(wideAdd(12)) // widened vs2 == vd is legal
      configure(2, 0, 4)
      readScalar(12, 103)
      readScalar(14, 103)
      // Word stores: 16 bytes from base 0x503/0x603 round to five aligned words.
      val widenedWords = Seq(103L, 94L, 109L, 88L)
      def widenedByte(offset: Int): Int =
        ((widenedWords(offset / 4) >> (8 * (offset % 4))) & 0xff).toInt
      for (base <- Seq(0x503, 0x603)) {
        val first = accesses.size
        transfer(true, 2, if (base == 0x503) 12 else 14, base)
        assert(accesses.drop(first).toSeq == storeWords(base, 2, 4, 0, widenedByte),
          s"Unexpected widened store word sequence at 0x$base%08x")
        for ((expected, i) <- widenedWords.zipWithIndex) {
          val actual = (0 until 4).map(b => memory(base + i * 4 + b).toLong << (8 * b)).reduce(_ | _)
          assert(actual == expected, s"Widened lane $i: $actual != $expected")
        }
      }

      // Multi-register group at vlmax: the native backend emits one LSU uop per
      // 128-bit register and io.lsu2rvv(0).addr walks vd, vd+1, ...
      locally {
        configure(0, 1, 32) // e8m2, vl = vlmax so REDUCE_LMUL keeps the group
        val source = 0x701
        val target = 0x781
        for (i <- 0 until 32) memory(source + i) = (i * 13 + 7) & 255
        for (i <- -4 to 32) memory(target + i) = 0xa5
        val first = accesses.size
        transfer(false, 0, 8, source)
        transfer(true, 0, 8, target)
        assert((0 until 32).forall(i => memory(target + i) == memory(source + i)),
          "e8m2 roundtrip mismatch")
        assert(memory(target - 1) == 0xa5 && memory(target + 32) == 0xa5)
        assert(accesses.drop(first).toSeq ==
          (loadWords(source, 0, 32, 0) ++
            storeWords(target, 0, 32, 0, offset => memory(source + offset))),
          "Unexpected e8m2 load/store word sequence")
      }

      // Widening encodings the description table now admits in place of the old
      // hand-written widening gate: masked widening multiply/add and an SEW-16
      // widening multiply, all with aligned architectural groups. These run after
      // the checks above because they overwrite the registers they touch.
      configure(0, 6, 4)
      command(wideMul(10, vm = false), rs1 = 3) // masked narrow form accepted
      configure(1, 7, 4)
      command(wideMul(10), rs1 = 3)             // 16-bit widening multiply accepted
      command(wideAdd(12, vm = false))          // masked widening add accepted

      // Sequential visibility after explicit engine completion. The transfer
      // helper drains each memory command; these cases do not test overlap or
      // changes to an in-flight context.
      configure(0, 0, 16)
      for (i <- 0 until 16) memory(0x801 + i) = (i * 7 + 3) & 255
      transfer(false, 0, 8, 0x801) // early load into v8
      transfer(true, 0, 8, 0x821)  // store v8 immediately behind it
      assert((0 until 16).forall(i => memory(0x821 + i) == memory(0x801 + i)),
        "Store behind an early load must observe the loaded register")
      transfer(false, 0, 8, 0x821) // load the aliased copy back
      transfer(true, 0, 8, 0x841)  // store again
      assert((0 until 16).forall(i => memory(0x841 + i) == memory(0x821 + i)),
        "Back-to-back early store/load pairs must stay ordered")

      // A later vset* must not change the trace of the completed load.
      configure(0, 0, 16)
      for (i <- 0 until 16) memory(0x861 + i) = (i * 3 + 5) & 255
      val beforeVsetLoad = accesses.size
      transfer(false, 0, 8, 0x861)
      configure(0, 0, 4)
      assert(accesses.drop(beforeVsetLoad).toSeq == loadWords(0x861, 0, 16, 0),
        "later vset* must not change the completed load trace")

      // A scalar read after engine completion observes the loaded VRF.
      configure(0, 0, 16)
      for (i <- 0 until 16) memory(0x881 + i) = 42 + i
      transfer(false, 0, 8, 0x881)
      readScalar(8, 42)

      println("CORAL_RVV_NATIVE_MEMORY PASS")
    }
}
