package vexiiriscv.execute.cvxif

import spinal.core._
import spinal.core.sim._
import spinal.lib.bus.tilelink
import scala.collection.mutable
import scala.util.Random

/** Standalone OBI/TileLink protocol regression, no native RTL or SoC required.
  * Run: Test / runMain vexiiriscv.execute.cvxif.Vicuna2ObiBridgeSim
  *
  * Both 32/64-bit widths, independent random A stalls and D delays, A+D in the
  * same cycle, all write lanes, sparse reads, zero-BE nop, RAM/window edges,
  * MMIO rejection, denied/corrupt errors, stable raw fault addresses, and one
  * ordered response per grant (including writes) are checked against a model.
  */
object Vicuna2ObiBridgeSim extends App {
  case class Request(address: BigInt, write: Boolean, mask: BigInt, data: BigInt,
                     delay: Int = 2, aBlock: Int = 0,
                     denied: Boolean = false, corrupt: Boolean = false)
  case class Expected(data: BigInt, error: Boolean, rawAddress: BigInt, due: Int)
  case class Reply(request: Request, data: BigInt, due: Int)

  for (width <- Seq(32, 64)) {
    val bytes = width / 8
    val wordSize = log2Up(bytes)
    val fullMask = (BigInt(1) << bytes) - 1
    val dataMask = (BigInt(1) << width) - 1
    val main = BigInt("80000000", 16)
    val odd = BigInt("90000003", 16)
    val top = BigInt("ffffffe0", 16)
    val windows = Seq((main, BigInt(0x1000)), (odd, BigInt(bytes * 4 + 1)),
      (top, BigInt(0x20)))
    // Zero source bits is the actual one-source Node case. A wider negotiated
    // source field must also work, without changing our sole source ID zero.
    val bp = tilelink.BusParameter.simple(addressWidth = 32, dataWidth = width,
      sizeBytes = bytes, sourceWidth = if (width == 32) 0 else 2)

    SimConfig.withVerilator.workspaceName(s"Vicuna2ObiBridgeSim$width")
      .withConfig(SpinalConfig(defaultConfigForClockDomains =
        ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)))
      .compile(new Vicuna2ObiBridge(bp, windows)).doSim { dut =>
        SimTimeout(1000000)
        val cd = dut.clockDomain
        dut.io.obi.req #= false
        dut.io.obi.addr #= 0
        dut.io.obi.we #= false
        dut.io.obi.be #= 0
        dut.io.obi.wdata #= 0
        dut.io.tl.a.ready #= false
        dut.io.tl.d.valid #= false
        dut.io.tl.d.opcode #= tilelink.Opcode.D.ACCESS_ACK_DATA
        dut.io.tl.d.param #= 0
        if (bp.sourceWidth > 0) dut.io.tl.d.source #= 0
        if (bp.sinkWidth > 0) dut.io.tl.d.sink #= 0
        dut.io.tl.d.size #= wordSize
        dut.io.tl.d.denied #= false
        dut.io.tl.d.corrupt #= false
        dut.io.tl.d.data #= 0
        cd.forkStimulus(10)
        cd.waitSampling(5)

        val random = new Random(0x0b1200L + width)
        val traffic = mutable.ArrayBuffer.empty[Request]
        def aligned(address: BigInt): BigInt = address & ~(BigInt(bytes) - 1)
        def legal(address: BigInt): Boolean = windows.exists { case (base, size) =>
          address >= base && address < base + size &&
            aligned(address) >= base && aligned(address) + bytes <= base + size
        }
        def add(address: BigInt, write: Boolean, mask: BigInt, data: BigInt = 0,
                delay: Int = 2, aBlock: Int = 0,
                denied: Boolean = false, corrupt: Boolean = false): Unit =
          traffic += Request(address, write, mask, data & dataMask, delay, aBlock, denied, corrupt)

        // A zero byte-enable is a local successful nop, including illegal/MMIO
        // addresses, both reads and writes, and hostile external error flags.
        add(BigInt("10000001", 16), false, 0, denied = true)
        add(BigInt("ffffffff", 16), true, 0, dataMask, corrupt = true)
        add(main + 1, false, 0)
        add(main + 3, true, 0, dataMask)
        // Directed backpressure, full-word store/read, and unaligned raw address.
        add(main, true, fullMask, BigInt("123456789abcdef0", 16), aBlock = 6)
        add(main + bytes - 1, false, 1, delay = 0)
        for (lane <- 0 until bytes) {
          add(main + 0x40 + lane, true, BigInt(1) << lane,
            BigInt(width, random), delay = lane % 4)
          add(main + 0x40 + lane, false, BigInt(1) << lane, delay = (lane + 1) % 4)
        }
        add(main + 0x80 + bytes - 1, true, fullMask, dataMask - 0x7654, delay = 0)
        add(main + 0x80, false, fullMask, delay = 5)
        // Preserve the original low address bits in delayed and zero-latency faults.
        add(main + 0x123, false, fullMask, denied = true, delay = 6)
        add(main + 0x137, false, 1, corrupt = true, delay = 0)
        add(main + 0x147, true, 1, dataMask, denied = true, delay = 0)
        add(main + 0x153, true, fullMask, dataMask, corrupt = true, delay = 4)
        add(main + 0x80, false, fullMask, delay = 0) // success must not clear faultAddress
        // Explicit RAM coverage, odd window edges, and unsigned 32-bit top address.
        for (address <- Seq(BigInt(0), main - 1, main + 0x1000,
                            BigInt("10000000", 16), odd - 1, odd,
                            odd + bytes, odd + bytes * 4,
                            odd + bytes * 4 + 1, BigInt("ffffffff", 16))) {
          add(address, false, 1, delay = 3)
          add(address, true, 1, dataMask, delay = 1)
        }
        for (_ <- 0 until 320) {
          val address = random.nextInt(6) match {
            case 0 => BigInt("10000000", 16) + random.nextInt(256)
            case 1 => odd - 2 + random.nextInt(bytes * 5 + 5)
            case 2 => top + random.nextInt(32)
            case _ => main + random.nextInt(0x1000)
          }
          val mask = random.nextInt(5) match {
            case 0 => BigInt(0)
            case 1 => fullMask
            case _ => BigInt(bytes, random)
          }
          add(address, random.nextBoolean(), mask, BigInt(width, random),
            delay = random.nextInt(8), aBlock = random.nextInt(4),
            denied = random.nextInt(19) == 0, corrupt = random.nextInt(23) == 0)
        }

        val memory = mutable.Map.empty[BigInt, Int]
        def byte(address: BigInt): Int = memory.getOrElse(address,
          ((address ^ (address >> 8) ^ BigInt(0x5a)) & 255).toInt)
        def word(address: BigInt): BigInt = (0 until bytes).foldLeft(BigInt(0)) {
          (data, lane) => data | (BigInt(byte(aligned(address) + lane)) << (lane * 8))
        }
        val expected = mutable.Queue.empty[Expected]
        var scheduled = Option.empty[Reply]
        var heldA = Option.empty[String]
        var fault = BigInt(0)
        var offeredIndex, offerAge, cycle, tail = 0
        var grants, completions, aFires, dFires = 0
        var aStalls, capacityBlocks, sameCycle, delayed = 0
        var gets, fullPuts, partialPuts, nops, localErrors, denials, corruptions, unaligned = 0

        def driveD(reply: Option[Reply]): Unit = {
          dut.io.tl.d.valid #= reply.nonEmpty
          dut.io.tl.d.opcode #= (if (reply.exists(_.request.write))
            tilelink.Opcode.D.ACCESS_ACK else tilelink.Opcode.D.ACCESS_ACK_DATA)
          dut.io.tl.d.param #= 0
          if (bp.sourceWidth > 0) dut.io.tl.d.source #= 0
          if (bp.sinkWidth > 0) dut.io.tl.d.sink #= 0
          dut.io.tl.d.size #= wordSize
          dut.io.tl.d.denied #= reply.exists(_.request.denied)
          dut.io.tl.d.corrupt #= reply.exists(_.request.corrupt)
          // Poison AccessAck data: OBI write responses must still return zero.
          dut.io.tl.d.data #= reply.map(r => if (r.request.write) dataMask else r.data).getOrElse(BigInt(0))
        }

        while (tail < 5) {
          assert(cycle < 20000, s"$width-bit OBI bridge timed out")
          cd.waitFallingEdge()
          val offered = traffic.lift(offeredIndex)
          dut.io.obi.req #= offered.nonEmpty
          dut.io.obi.addr #= offered.map(_.address).getOrElse(BigInt("deadbeef", 16))
          dut.io.obi.we #= offered.exists(_.write)
          dut.io.obi.be #= offered.map(_.mask).getOrElse(BigInt(0))
          dut.io.obi.wdata #= offered.map(_.data).getOrElse(BigInt(0))
          dut.io.tl.a.ready #= (offered.forall(request => offerAge >= request.aBlock) && random.nextInt(4) != 0)
          val due = scheduled.filter(_.due <= cycle)
          driveD(due)
          sleep(1)

          val pendingBefore = expected.size
          val aFire = dut.io.tl.a.valid.toBoolean && dut.io.tl.a.ready.toBoolean
          var newlyScheduled = Option.empty[Reply]
          if (aFire) {
            assert(scheduled.isEmpty && pendingBefore == 0, "More than one external transaction")
            val request = offered.get
            val reply = Reply(request, word(request.address), cycle + request.delay)
            if (request.delay == 0) driveD(Some(reply)) else newlyScheduled = Some(reply)
          }
          sleep(1) // allow a zero-latency slave D to propagate to OBI
          assert(dut.io.tl.d.ready.toBoolean, "Single-outstanding D must never be backpressured")
          assert(dut.io.faultAddress.toBigInt == fault, "Fault address changed before response edge")
          val response = dut.io.obi.rvalid.toBoolean
          val grant = offered.nonEmpty && dut.io.obi.gnt.toBoolean
          assert(dut.io.idle.toBoolean == (pendingBefore == 0 && offered.isEmpty && !response),
            "Idle asserted before D/local completion or with an offered OBI request")
          if (pendingBefore != 0) {
            assert(!grant && !dut.io.tl.a.valid.toBoolean, "New request accepted before old response drained")
            if (offered.nonEmpty) capacityBlocks += 1
          }
          if (offered.exists(r => r.mask == 0 || !legal(r.address)))
            assert(!dut.io.tl.a.valid.toBoolean, "Zero BE/illegal address created an external side effect")

          if (dut.io.tl.a.valid.toBoolean) {
            val request = offered.get
            assert(request.mask != 0 && legal(request.address), "Unauthorized TileLink request")
            val opcode = dut.io.tl.a.opcode.toEnum
            val expectedOpcode = if (!request.write) tilelink.Opcode.A.GET
              else if (request.mask == fullMask) tilelink.Opcode.A.PUT_FULL_DATA
              else tilelink.Opcode.A.PUT_PARTIAL_DATA
            assert(opcode == expectedOpcode, "Get/PutFull/PutPartial selection mismatch")
            assert(dut.io.tl.a.address.toBigInt == aligned(request.address), "TL address was not word-aligned")
            assert(dut.io.tl.a.mask.toBigInt == (if (request.write) request.mask else fullMask),
              "TL byte mask mismatch (Get must use a full-beat mask)")
            assert(dut.io.tl.a.data.toBigInt == request.data, "OBI lane data was shifted")
            assert(dut.io.tl.a.param.toInt == 0 && dut.io.tl.a.size.toInt == wordSize)
            if (bp.sourceWidth > 0) assert(dut.io.tl.a.source.toInt == 0)
            assert(!dut.io.tl.a.corrupt.toBoolean)
            val signature = s"$opcode:${dut.io.tl.a.address.toBigInt}:${dut.io.tl.a.mask.toBigInt}:${dut.io.tl.a.data.toBigInt}"
            heldA.foreach(previous => assert(signature == previous, "A payload changed while backpressured"))
            heldA = if (dut.io.tl.a.ready.toBoolean) None else Some(signature)
            if (!dut.io.tl.a.ready.toBoolean) aStalls += 1
          } else assert(heldA.isEmpty, "A VALID was withdrawn under backpressure")

          if (grant) {
            val request = offered.get
            val noop = request.mask == 0
            val external = !noop && legal(request.address)
            val error = !noop && (!external || request.denied || request.corrupt)
            assert(aFire == external, "Legal grant must equal A.fire; local grant must not emit A")
            val result = if (!external || request.write || error) BigInt(0) else word(request.address)
            expected.enqueue(Expected(result, error, request.address,
              cycle + (if (external) request.delay else 1)))
            if (noop) nops += 1
            else if (!external) localErrors += 1
            else {
              aFires += 1
              if (request.delay == 0) sameCycle += 1 else delayed += 1
              if (request.address != aligned(request.address)) unaligned += 1
              if (request.denied) denials += 1
              if (request.corrupt) corruptions += 1
              if (!request.write) gets += 1
              else if (request.mask == fullMask) fullPuts += 1 else partialPuts += 1
              if (request.write && !error)
                for (lane <- 0 until bytes if request.mask.testBit(lane))
                  memory(aligned(request.address) + lane) = ((request.data >> (lane * 8)) & 255).toInt
            }
            grants += 1
            offeredIndex += 1
            offerAge = 0
          } else if (offered.nonEmpty) offerAge += 1

          if (response) {
            assert(expected.nonEmpty, "Duplicate/unowned OBI response")
            val want = expected.dequeue()
            assert(cycle == want.due, "OBI completion was early/late relative to D/local response")
            assert(dut.io.obi.err.toBoolean == want.error, "OBI error mismatch")
            assert(dut.io.obi.rdata.toBigInt == want.data, "OBI response data/byte-lane mismatch")
            if (want.error) fault = want.rawAddress
            completions += 1
          } else assert(!dut.io.obi.err.toBoolean, "Error asserted without a response")
          if (dut.io.tl.d.valid.toBoolean) {
            dFires += 1
            scheduled = None
          }
          scheduled = newlyScheduled.orElse(scheduled)
          assert(grants - completions == expected.size && expected.size <= 1,
            "Response reservation violated single-outstanding capacity")
          cd.waitSampling()
          sleep(1)
          assert(dut.io.faultAddress.toBigInt == fault, "Fault address not raw/stable after completion")
          cycle += 1
          if (offeredIndex == traffic.size && expected.isEmpty && scheduled.isEmpty) tail += 1 else tail = 0
        }
        assert(grants == traffic.size && completions == grants && aFires == dFires)
        assert(aStalls > 0 && capacityBlocks > 0 && sameCycle > 0 && delayed > 0)
        assert(gets > 0 && fullPuts > 0 && partialPuts > 0 && nops > 0 && localErrors > 0)
        assert(denials > 0 && corruptions > 0 && unaligned > 0)
        assert(dut.io.idle.toBoolean)
        println(s"VICUNA2_OBI_BRIDGE_SIM PASS width=$width grants=$grants responses=$completions " +
          s"a=$aFires d=$dFires zeroBE=$nops localErrors=$localErrors sameCycle=$sameCycle " +
          s"aStalls=$aStalls capacityBlocks=$capacityBlocks")
      }
  }
}
