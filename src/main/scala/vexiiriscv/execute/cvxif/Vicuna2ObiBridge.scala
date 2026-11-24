package vexiiriscv.execute.cvxif

import spinal.core._
import spinal.lib._
import spinal.lib.bus.tilelink

/** Single-outstanding, ordered OBI manager to noncoherent TileLink Get/Put.
  *
  * OBI's byte address may be unaligned; data and BE are already positioned in
  * aligned-word lanes, so only the TileLink address is rounded down. Nonempty
  * accesses require BOTH the raw address and the entire aligned beat to lie in
  * one explicit RAM window. In particular, sparse reads must not read MMIO or
  * cross a window: Get uses a full-beat TL mask. Zero BE is a successful local
  * nop, even outside RAM, and never creates an external transaction.
  *
  * A grant reserves exactly one response, including writes. D can coincide
  * with A.fire. No new request is accepted while waiting for a previous D, nor
  * during the one-cycle local response. There is deliberately no concurrency,
  * reorder FIFO, caching or implicit MMIO window.
  */
class Vicuna2ObiBridge(val busParameter: tilelink.BusParameter,
                      ramWindows: Seq[(BigInt, BigInt)],
                      val maxOutstanding: Int = 1) extends Component {
  private val dataWidth = busParameter.dataWidth
  private val bytes = dataWidth / 8
  private val byteShift = log2Up(bytes)
  require(Set(32, 64)(dataWidth), "Vicuna2 OBI bridge supports 32/64-bit words")
  require(busParameter.addressWidth == 32, "Vicuna2 OBI addresses are 32 bits")
  require(!busParameter.withBCE && busParameter.withDataA && busParameter.withDataD)
  require(busParameter.sizeBytes >= bytes, "Negotiated TL bus must support one OBI word")
  require(Set(1, 2)(maxOutstanding), "Vicuna2 OBI bridge supports 1 or 2 outstanding requests")
  ramWindows.foreach { case (base, size) =>
    require(base >= 0 && size > 0 && base + size <= (BigInt(1) << 32),
      "RAM windows must fit the unsigned 32-bit address space")
  }

  val io = new Bundle {
    val obi = slave(Vicuna2ObiBus(dataWidth))
    val tl = master(tilelink.Bus(busParameter))
    val idle = out Bool()
    val faultAddress = out UInt(32 bits)
  }

  val alignedAddress = (io.obi.addr(31 downto byteShift).asBits ## B(0, byteShift bits)).asUInt
  val zeroMask = !io.obi.be.orR
  // Use inclusive upper bounds, including the window ending exactly at 2^32.
  // Never union adjacent windows to authorize a beat spanning two mappings.
  val legal = ramWindows.filter(_._2 >= bytes).map { case (base, size) =>
    (io.obi.addr >= U(base, 32 bits)) &&
      (io.obi.addr <= U(base + size - 1, 32 bits)) &&
      (alignedAddress >= U(base, 32 bits)) &&
      (alignedAddress <= U(base + size - bytes, 32 bits))
  }.foldLeft(False: Bool)(_ || _)
  val localRequest = zeroMask || !legal

  if (maxOutstanding == 1) {
    val outstanding = RegInit(False)
    val localPending = RegInit(False)
    val localError = RegInit(False)
    val acceptedAddress = Reg(UInt(32 bits)) init(0)
    val acceptedWrite = RegInit(False)
    val failedAddress = Reg(UInt(32 bits)) init(0)
    val available = !outstanding && !localPending

    io.tl.a.valid := io.obi.req && available && !localRequest
    io.tl.a.opcode := tilelink.Opcode.A.GET
    when(io.obi.we) {
      io.tl.a.opcode := io.obi.be.andR.mux(
        tilelink.Opcode.A.PUT_FULL_DATA, tilelink.Opcode.A.PUT_PARTIAL_DATA)
    }
    io.tl.a.param := 0
    io.tl.a.source := 0
    io.tl.a.address := alignedAddress
    io.tl.a.size := byteShift
    io.tl.a.mask := io.obi.we.mux(io.obi.be, B((BigInt(1) << bytes) - 1, bytes bits))
    io.tl.a.data := io.obi.wdata
    io.tl.a.corrupt := False
    io.obi.gnt := io.obi.req && available && (localRequest || io.tl.a.ready)

    when(localPending) { localPending := False }
    when(io.obi.req && io.obi.gnt) {
      acceptedAddress := io.obi.addr
      acceptedWrite := io.obi.we
      when(localRequest) {
        localPending := True
        localError := !zeroMask && !legal
      } otherwise {
        outstanding := True
      }
    }

    // There is no OBI response ready. Single-outstanding capacity is reserved at
    // grant, so D is never backpressured. Qualify the response with ownership;
    // an unsolicited D must not fabricate an OBI completion.
    io.tl.d.ready := True
    val ownedResponse = io.tl.d.valid && (outstanding || io.tl.a.fire)
    val responseWrite = outstanding.mux(acceptedWrite, io.obi.we)
    val busError = io.tl.d.denied || io.tl.d.corrupt
    io.obi.rvalid := localPending || ownedResponse
    io.obi.err := (localPending && localError) || (ownedResponse && busError)
    io.obi.rdata := 0
    when(ownedResponse && !responseWrite && !busError) { io.obi.rdata := io.tl.d.data }

    when(io.tl.d.valid) {
      assert(outstanding || io.tl.a.fire, "Unowned Vicuna2 TileLink response")
      assert(!localPending, "TileLink response overlaps a local Vicuna2 completion")
      assert(io.tl.d.source === 0, "Unexpected Vicuna2 TileLink source")
      assert(io.tl.d.size === byteShift, "Unexpected Vicuna2 TileLink response size")
      assert(io.tl.d.opcode === responseWrite.mux(
        tilelink.Opcode.D.ACCESS_ACK, tilelink.Opcode.D.ACCESS_ACK_DATA),
        "Unexpected Vicuna2 TileLink response opcode")
    }
    // Later assignment intentionally wins for a zero-latency A/D transaction.
    when(ownedResponse) { outstanding := False }
    assert(!(outstanding && localPending), "Vicuna2 OBI response capacity exceeded")

    when(io.obi.rvalid && io.obi.err) {
      failedAddress := (localPending || outstanding).mux(acceptedAddress, io.obi.addr)
    }
    io.faultAddress := failedAddress
    io.idle := !outstanding && !localPending && !io.obi.req && !io.obi.rvalid
  } else {
    // Two-outstanding pipelined OBI bridge with source-indexed ROB.
    // Vicuna2's VLSU port_queue has depth 2 and no rready backpressure, so at
    // most 2 granted requests may be in flight at any moment.
    val slotBusy = Vec(RegInit(False), 2)
    val slotDone = Vec(RegInit(False), 2)
    val slotLocal = Vec(RegInit(False), 2)
    val slotWrite = Vec(RegInit(False), 2)
    val slotErr = Vec(RegInit(False), 2)
    val slotAddr = Vec(Reg(UInt(32 bits)) init(0), 2)
    val slotData = Vec(Reg(Bits(dataWidth bits)) init(0), 2)
    val allocPtr = RegInit(U(0, 1 bit))
    val retirePtr = RegInit(U(0, 1 bit))
    val failedAddress = Reg(UInt(32 bits)) init(0)

    val canAccept = !slotBusy(allocPtr)
    io.tl.a.valid := io.obi.req && canAccept && !localRequest
    io.tl.a.opcode := tilelink.Opcode.A.GET
    when(io.obi.we) {
      io.tl.a.opcode := io.obi.be.andR.mux(
        tilelink.Opcode.A.PUT_FULL_DATA, tilelink.Opcode.A.PUT_PARTIAL_DATA)
    }
    io.tl.a.param := 0
    io.tl.a.source := allocPtr.resized
    io.tl.a.address := alignedAddress
    io.tl.a.size := byteShift
    io.tl.a.mask := io.obi.we.mux(io.obi.be, B((BigInt(1) << bytes) - 1, bytes bits))
    io.tl.a.data := io.obi.wdata
    io.tl.a.corrupt := False
    io.obi.gnt := io.obi.req && canAccept && (localRequest || io.tl.a.ready)

    when(io.obi.req && io.obi.gnt) {
      slotBusy(allocPtr) := True
      slotDone(allocPtr) := localRequest
      slotLocal(allocPtr) := localRequest
      slotWrite(allocPtr) := io.obi.we
      slotErr(allocPtr) := localRequest && !zeroMask && !legal
      slotAddr(allocPtr) := io.obi.addr
      slotData(allocPtr) := B(0, dataWidth bits)
      allocPtr := allocPtr + 1
    }

    io.tl.d.ready := True
    val dIdx = io.tl.d.source(0 downto 0)
    val dBusError = io.tl.d.denied || io.tl.d.corrupt
    val dSameCycle = io.tl.a.fire && (dIdx === allocPtr)
    val dWrite = dSameCycle.mux(io.obi.we, slotWrite(dIdx))
    val dData = (!dWrite && !dBusError).mux(io.tl.d.data, B(0, dataWidth bits))
    when(io.tl.d.valid) {
      slotDone(dIdx) := True
      slotErr(dIdx) := dBusError
      slotData(dIdx) := dData
    }

    val headBusy = slotBusy(retirePtr)
    val headDone = slotDone(retirePtr)
    val headSameCycleTl = io.tl.d.valid && (dIdx === retirePtr) && ((headBusy && !slotLocal(retirePtr)) || (io.tl.a.fire && !headBusy && (allocPtr === retirePtr)))
    val retireValid = (headBusy && headDone) || headSameCycleTl
    val retireErr = (headBusy && headDone).mux(slotErr(retirePtr), dBusError)
    val retireData = (headBusy && headDone).mux(slotData(retirePtr), dData)
    val retireAddr = headBusy.mux(slotAddr(retirePtr), io.obi.addr)

    io.obi.rvalid := retireValid
    io.obi.err := retireValid && retireErr
    io.obi.rdata := retireValid.mux(retireData, B(0, dataWidth bits))

    when(retireValid) {
      slotBusy(retirePtr) := False
      slotDone(retirePtr) := False
      retirePtr := retirePtr + 1
      when(retireErr) {
        failedAddress := retireAddr
      }
    }
    io.faultAddress := failedAddress
    io.idle := !slotBusy(0) && !slotBusy(1) && !io.obi.req && !io.obi.rvalid
  }
}
