package vexiiriscv.soc.mico

import spinal.core._
import spinal.core.sim._
import spinal.lib.bus.tilelink
import scala.collection.mutable.ArrayBuffer

/** Self-contained protocol/regression test for the 128-bit VRAM block:
  * Test / runMain vexiiriscv.soc.mico.CoralRvvVectorSramSim
  *
  * Covers the local-port contract (16-byte blocks, byte masks, id echo,
  * one-cycle registered reads), the CPU TileLink side (single-beat Get/Put with
  * lane-positioned data and masks, opcode/source/size echo), cross-port
  * coherence through the shared SRAM, round-robin conflict handling under
  * simultaneous traffic, and response persistence under backpressure.
  */
object CoralRvvVectorSramSim extends App {
  val at = 0xa0000000L
  val bytes = 0x400
  val bp = tilelink.BusParameter.simple(
    addressWidth = 32, dataWidth = 64, sizeBytes = 8, sourceWidth = 4)

  SimConfig.withVerilator.withConfig(SpinalConfig(defaultConfigForClockDomains =
    ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)))
    .compile(new CoralRvvVectorSram(at, bytes, bp)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      SimTimeout(1000000)
      dut.io.bus.d.ready #= true
      dut.io.bus.a.valid #= false
      dut.io.bus.a.opcode #= tilelink.Opcode.A.GET
      dut.io.bus.a.param #= 0
      dut.io.bus.a.size #= 0
      dut.io.bus.a.source #= 0
      dut.io.bus.a.address #= 0
      dut.io.bus.a.mask #= 0
      dut.io.bus.a.data #= 0
      dut.io.bus.a.corrupt #= false
      dut.io.vec.cmd.valid #= false
      dut.io.vec.cmd.id #= 0
      dut.io.vec.cmd.address #= 0
      dut.io.vec.cmd.write #= false
      dut.io.vec.cmd.mask #= 0
      dut.io.vec.cmd.data #= 0
      dut.io.vec.rsp.ready #= true
      dut.clockDomain.waitSampling(5)

      val model = Array.fill(bytes)(0x5a)
      var cycle = 0
      val events = ArrayBuffer.empty[(String, Int, BigInt)]
      val vecRsps = ArrayBuffer.empty[(Int, BigInt)]
      val dRsps = ArrayBuffer.empty[(Int, BigInt, Int, Boolean)]
      dut.clockDomain.onSamplings {
        cycle += 1
        if (dut.io.vec.cmd.valid.toBoolean && dut.io.vec.cmd.ready.toBoolean) {
          events += (("vecCmd", cycle, dut.io.vec.cmd.id.toBigInt))
        }
        if (dut.io.bus.a.valid.toBoolean && dut.io.bus.a.ready.toBoolean) {
          events += (("aCmd", cycle, dut.io.bus.a.source.toBigInt))
        }
        if (dut.io.vec.rsp.valid.toBoolean && dut.io.vec.rsp.ready.toBoolean) {
          vecRsps += ((dut.io.vec.rsp.id.toInt, dut.io.vec.rsp.data.toBigInt))
          events += (("vecRsp", cycle, dut.io.vec.rsp.id.toBigInt))
        }
        if (dut.io.bus.d.valid.toBoolean && dut.io.bus.d.ready.toBoolean) {
          dRsps += ((dut.io.bus.d.source.toInt, dut.io.bus.d.data.toBigInt,
            dut.io.bus.d.size.toInt,
            dut.io.bus.d.opcode.toEnum == tilelink.Opcode.D.ACCESS_ACK_DATA))
          events += (("dRsp", cycle, dut.io.bus.d.source.toBigInt))
        }
      }

      // ---- Local-port helpers -------------------------------------------------
      def vecWriteModel(block: Int, mask: Int, data: BigInt): Unit =
        for (b <- 0 until 16) if (((mask >> b) & 1) == 1) {
          model(block + b) = ((data >> (8 * b)) & 255).toInt
        }
      def vecReadExpect(block: Int): BigInt =
        (0 until 16).foldLeft(BigInt(0))((d, b) => d | (BigInt(model(block + b) & 255) << (8 * b)))

      def vecIssue(id: Int, block: Int, write: Boolean, mask: Int, data: BigInt): Unit = {
        dut.io.vec.cmd.id #= id
        dut.io.vec.cmd.address #= at + block
        dut.io.vec.cmd.write #= write
        dut.io.vec.cmd.mask #= mask
        dut.io.vec.cmd.data #= data
        dut.io.vec.cmd.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.vec.cmd.ready.toBoolean)
        dut.io.vec.cmd.valid #= false
        if (write) vecWriteModel(block, mask, data)
      }
      def vecRead(id: Int, block: Int): Unit = {
        val before = vecRsps.size
        vecIssue(id, block, write = false, mask = 0, data = 0)
        dut.clockDomain.waitSamplingWhere(vecRsps.size == before + 1)
        val (rid, data) = vecRsps(before)
        assert(rid == id, s"Local id echo mismatch: $rid != $id")
        assert(data == vecReadExpect(block),
          f"Local readback mismatch at block $block%x: got $data%032x expect ${vecReadExpect(block)}%032x")
      }
      def vecWrite(id: Int, block: Int, mask: Int, data: BigInt): Unit = {
        val before = vecRsps.size
        vecIssue(id, block, write = true, mask = mask, data = data)
        dut.clockDomain.waitSamplingWhere(vecRsps.size == before + 1)
        assert(vecRsps(before)._1 == id, "Local write ack id mismatch")
      }

      // ---- CPU TileLink helpers ----------------------------------------------
      // TileLink lanes are positioned inside the aligned cpuDataWidth/8 beat.
      def beatBase(addr: Long): Long = addr & ~7L
      def cpuPutModel(addr: Long, mask: Int, data: BigInt): Unit =
        for (i <- 0 until 8) if (((mask >> i) & 1) == 1) {
          model((beatBase(addr) + i - at).toInt) = ((data >> (8 * i)) & 255).toInt
        }
      def cpuGetExpect(addr: Long): BigInt =
        (0 until 8).foldLeft(BigInt(0)) { (d, i) =>
          d | (BigInt(model((beatBase(addr) + i - at).toInt) & 255) << (8 * i))
        }

      def cpuIssue(source: Int, addr: Long, write: Boolean, size: Int,
                   mask: Int, data: BigInt, full: Boolean = false): Unit = {
        dut.io.bus.a.opcode #= (if (!write) tilelink.Opcode.A.GET
          else if (full) tilelink.Opcode.A.PUT_FULL_DATA
          else tilelink.Opcode.A.PUT_PARTIAL_DATA)
        dut.io.bus.a.source #= source
        dut.io.bus.a.address #= addr
        dut.io.bus.a.size #= size
        dut.io.bus.a.mask #= mask
        dut.io.bus.a.data #= data
        dut.io.bus.a.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.bus.a.ready.toBoolean)
        dut.io.bus.a.valid #= false
        if (write) cpuPutModel(addr, mask, data)
      }
      def cpuGet(source: Int, addr: Long, size: Int): Unit = {
        val before = dRsps.size
        cpuIssue(source, addr, write = false, size = size, mask = 0, data = 0)
        dut.clockDomain.waitSamplingWhere(dRsps.size == before + 1)
        val (rsource, data, rsize, isGet) = dRsps(before)
        assert(rsource == source && rsize == size && isGet,
          "CPU read response metadata mismatch")
        assert(data == cpuGetExpect(addr), f"CPU readback mismatch at $addr%x")
      }
      def cpuPut(source: Int, addr: Long, size: Int, mask: Int, data: BigInt,
                 full: Boolean = false): Unit = {
        val before = dRsps.size
        cpuIssue(source, addr, write = true, size = size, mask = mask, data = data, full)
        dut.clockDomain.waitSamplingWhere(dRsps.size == before + 1)
        val (rsource, _, rsize, isGet) = dRsps(before)
        assert(rsource == source && rsize == size && !isGet,
          "CPU write response metadata mismatch")
      }

      // ---- 1. Local port: full/partial masks, id echo, in-order responses -----
      // Partial writes are checked for lane retention, so seed whole blocks
      // first: untouched lanes must keep their previous content.
      vecWrite(3, 0x00, 0xffff, BigInt("00112233445566778899aabbccddeeff", 16))
      vecRead(4, 0x00)
      vecWrite(5, 0x10, 0xffff, BigInt("ffffffffffffffffffffffffffffffff", 16))
      vecWrite(5, 0x10, 0x00ff, BigInt("1122334455667788", 16))
      vecRead(6, 0x10) // lanes 0-7 new, lanes 8-15 retained
      vecWrite(7, 0x20, 0xffff, BigInt("a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5", 16))
      vecWrite(7, 0x20, 0x8002, BigInt("de", 16) << 120 | BigInt("ad", 16) << 8)
      vecRead(8, 0x20) // lanes 1 and 15 new, others retained

      // ---- 2. Local read latency is exactly one cycle with ready held high ----
      events.clear()
      vecRead(9, 0x00)
      val cmdCycle = events.find(_._1 == "vecCmd").get._2
      val rspCycle = events.find(_._1 == "vecRsp").get._2
      assert(rspCycle - cmdCycle == 1,
        s"Local accept->response latency must be 1 cycle, got ${rspCycle - cmdCycle}")

      // ---- 3. CPU side: full/partial/single-byte beats ------------------------
      cpuPut(1, at + 0x100, size = 3, mask = 0xff, data = BigInt("0102030405060708", 16), full = true)
      cpuGet(2, at + 0x100, size = 3)
      cpuPut(3, at + 0x105, size = 2, mask = 0x60, data = BigInt("aa", 16) << 40 | BigInt("bb", 16) << 48)
      cpuPut(3, at + 0x108, size = 3, mask = 0xff, data = BigInt("1112131415161718", 16), full = true)
      cpuPut(4, at + 0x10f, size = 0, mask = 0x80, data = BigInt("cc", 16) << 56)
      cpuGet(5, at + 0x100, size = 3)
      cpuGet(6, at + 0x108, size = 3)
      // Single-byte GET returns its byte lane-positioned in the beat.
      val before = dRsps.size
      cpuIssue(7, at + 0x10f, write = false, size = 0, mask = 0, data = 0)
      dut.clockDomain.waitSamplingWhere(dRsps.size == before + 1)
      assert(((dRsps(before)._2 >> 56) & BigInt(255)) == BigInt("cc", 16),
        "CPU byte read must be lane-positioned")

      // ---- 4. Cross-port coherence: same SRAM, both directions ----------------
      vecWrite(1, 0x80, 0xffff, BigInt("ffeeddccbbaa99887766554433221100", 16))
      cpuGet(8, at + 0x80, size = 3)
      cpuGet(9, at + 0x88, size = 3)
      vecWrite(1, 0x90, 0xffff, BigInt("a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5", 16))
      cpuPut(10, at + 0x90, size = 3, mask = 0xff, data = BigInt("5566778811223344", 16), full = true)
      vecRead(2, 0x90) // beat 0 from the CPU, beat 1 retained from the seed

      // ---- 5. Simultaneous traffic: round-robin progress, no deadlock ---------
      events.clear()
      val vecDone = fork {
        for (i <- 0 until 8) vecWrite(i, 0x200 + i * 16, 0xffff, BigInt(i + 1) * 0x0102030405060708L)
      }
      val cpuDone = fork {
        for (i <- 0 until 8) {
          cpuPut(8 + i, at + 0x300 + i * 8, size = 3, mask = 0xff,
            BigInt(i + 1) * 0x1112131415161718L, full = true)
        }
      }
      vecDone.join()
      cpuDone.join()
      for (i <- 0 until 8) vecRead(8 + i, 0x200 + i * 16)
      for (i <- 0 until 8) cpuGet(8 + i, at + 0x300 + i * 8, size = 3)

      // ---- 6. Response persistence and request stall under backpressure -------
      dut.io.vec.rsp.ready #= false
      dut.io.bus.d.ready #= false
      val pending = vecRsps.size
      vecIssue(12, 0x00, write = false, mask = 0, data = 0)
      dut.clockDomain.waitSamplingWhere(dut.io.vec.rsp.valid.toBoolean)
      val held = (dut.io.vec.rsp.id.toBigInt, dut.io.vec.rsp.data.toBigInt)
      for (_ <- 0 until 3) {
        dut.clockDomain.waitSampling()
        assert(dut.io.vec.rsp.valid.toBoolean &&
          (dut.io.vec.rsp.id.toBigInt, dut.io.vec.rsp.data.toBigInt) == held,
          "Local response must persist under backpressure")
        assert(!dut.io.vec.cmd.ready.toBoolean && !dut.io.bus.a.ready.toBoolean,
          "New requests must stall while the response register is blocked")
      }
      dut.io.vec.rsp.ready #= true
      dut.clockDomain.waitSamplingWhere(vecRsps.size == pending + 1)
      assert(vecRsps(pending)._1 == 12 && vecRsps(pending)._2 == held._2,
        "Drained response payload mismatch")
      dut.io.bus.d.ready #= true

      println("CORAL_RVV_VRAM_SRAM PASS")
    }
}
