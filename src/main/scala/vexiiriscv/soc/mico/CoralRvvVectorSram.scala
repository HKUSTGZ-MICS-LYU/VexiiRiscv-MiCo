package vexiiriscv.soc.mico

import spinal.core._
import spinal.core.fiber._
import spinal.lib._
import spinal.lib.bus.tilelink
import spinal.lib.bus.tilelink.fabric._
import vexiiriscv.execute.coral.CoralRvvLocalBus

/** Private 128-bit VRAM for Coral vector memory (the M1 local path).
  *
  * One synchronous 128-bit SRAM with byte-mask writes serves two ports:
  * - `vec`: the engine's `CoralRvvLocalBus`, one whole register block (16 bytes)
  *   per request with an id echo;
  * - `bus`: a single-beat TileLink slave (Get/PutFull/PutPartial, 1..cpuWidth/8
  *   bytes) so the CPU can initialize and read the same data (benchmark setup,
  *   scalar reference).
  *
  * A registered round-robin arbiter grants one request per cycle; the single
  * response register (the SRAM read output plus tagged metadata) blocks new
  * grants until consumed, so requests and responses stay in order and the two
  * ports can hammer the block without deadlock. Reads answer one cycle after
  * acceptance; writes also produce a response so both ports share one
  * completion rule. The local responder cannot error: the fabric already
  * guarantees the CPU side stays inside the window, and the engine only sends
  * in-window blocks (checked at slot capture).
  */
class CoralRvvVectorSram(at: BigInt, bytes: Int, busParameter: tilelink.BusParameter) extends Component {
  require(bytes >= 16 && ((bytes & (bytes - 1)) == 0), "VRAM size must be a power of two of at least 16 bytes")
  require((at & 15) == 0, "VRAM base must be 16-byte aligned")
  val io = new Bundle {
    val bus = slave(tilelink.Bus(busParameter))
    val vec = slave(CoralRvvLocalBus())
  }
  val rows = bytes / 16
  val rowBits = log2Up(rows)
  val mem = Mem(Bits(128 bits), rows)

  // CPU beat placement inside the 16-byte block: a 64-bit bus has two beats per
  // block (selected by address(3)), a 32-bit bus four (address(3 downto 2)).
  val cpuDataWidth = busParameter.dataWidth
  val beatBytes = cpuDataWidth / 8
  require(beatBytes == 4 || beatBytes == 8, "VRAM CPU port expects a 32- or 64-bit beat")
  val beatShift = log2Up(beatBytes)
  val beatCount = 16 / beatBytes
  val beatBits = log2Up(beatCount)

  def rowOf(address: UInt): UInt = ((address - U(at, 32 bits)) >> 4).resize(rowBits)
  def beatOf(address: UInt): UInt = address(3 downto beatShift).resize(beatBits max 1)

  // ---- CPU-side A channel ---------------------------------------------------
  // This fabric only sends Get/Put against a memory window (the CPU LSU/fetch
  // refills, the DMA and the CFU loaders), so every non-Get is a masked write.
  val cpuWrite = io.bus.a.opcode =/= tilelink.Opcode.A.GET
  val cpuBeat = beatOf(io.bus.a.address)

  // ---- Registered round-robin arbitration -----------------------------------
  val rspValid = Reg(Bool()) init (False)
  val rspToVec = Reg(Bool()) init (False)
  val rspVecId = Reg(UInt(io.vec.cmd.id.getWidth bits))
  val rspIsGet = Reg(Bool()) init (False)
  val rspSource = Reg(UInt(io.bus.a.source.getWidth bits))
  val rspSize = Reg(UInt(io.bus.a.size.getWidth bits))
  val rspBeat = Reg(UInt(beatBits max 1 bits)) init (0)
  val rspReady = Mux(rspToVec, io.vec.rsp.ready, io.bus.d.ready)
  val rspFree = !rspValid || rspReady
  val lastGrantVec = Reg(Bool()) init (False)

  val pickVec = io.vec.cmd.valid && (!io.bus.a.valid || !lastGrantVec)
  val grant = rspFree && (pickVec || io.bus.a.valid)
  val grantVec = grant && pickVec
  val grantCpu = grant && !pickVec

  io.vec.cmd.ready := rspFree && pickVec
  io.bus.a.ready := rspFree && !pickVec

  // ---- SRAM access ----------------------------------------------------------
  val grantWrite = Mux(grantVec, io.vec.cmd.write, cpuWrite)
  // CPU data/mask lanes are positioned inside their beat; static per-beat shifts
  // plus a Vec select keep this pure wiring (no dynamic barrel shifter).
  val cpuDataOptions = Vec.tabulate(beatCount)(i =>
    (io.bus.a.data.resize(128) |<< (i * beatBytes * 8)).resize(128))
  val cpuMaskOptions = Vec.tabulate(beatCount)(i =>
    (io.bus.a.mask.resize(16) |<< (i * beatBytes)).resize(16))
  val cpuData = cpuDataOptions(cpuBeat)
  val cpuMask = cpuMaskOptions(cpuBeat)
  mem.write(
    address = rowOf(Mux(grantVec, io.vec.cmd.address, io.bus.a.address)),
    data = Mux(grantVec, io.vec.cmd.data, cpuData),
    enable = grant && grantWrite,
    mask = Mux(grantVec, io.vec.cmd.mask, cpuMask))
  val memOut = mem.readSync(
    address = rowOf(Mux(grantVec, io.vec.cmd.address, io.bus.a.address)),
    enable = grant && !grantWrite)

  // ---- Single shared response register --------------------------------------
  when(grant) {
    rspValid := True
    rspToVec := grantVec
    rspVecId := io.vec.cmd.id
    rspIsGet := !cpuWrite
    rspSource := io.bus.a.source
    rspSize := io.bus.a.size
    rspBeat := cpuBeat
    lastGrantVec := grantVec
  } elsewhen (rspReady) {
    rspValid := False
  }

  // ---- Responses ------------------------------------------------------------
  io.vec.rsp.valid := rspValid && rspToVec
  io.vec.rsp.id := rspVecId
  io.vec.rsp.data := memOut

  io.bus.d.valid := rspValid && !rspToVec
  io.bus.d.opcode := rspIsGet.mux(tilelink.Opcode.D.ACCESS_ACK_DATA, tilelink.Opcode.D.ACCESS_ACK)
  io.bus.d.param := 0
  io.bus.d.size := rspSize
  io.bus.d.source := rspSource
  io.bus.d.sink := 0
  io.bus.d.denied := False
  io.bus.d.corrupt := False
  io.bus.d.data := memOut.subdivideIn(cpuDataWidth bits)(rspBeat)
}

object CoralRvvVectorSram {
  def getTilelinkSupport(dataWidth: Int): tilelink.M2sSupport =
    tilelink.M2sSupport(
      transfers = tilelink.M2sTransfers(
        get = tilelink.SizeRange(1, dataWidth / 8),
        putFull = tilelink.SizeRange(1, dataWidth / 8),
        putPartial = tilelink.SizeRange(1, dataWidth / 8)),
      dataWidth = dataWidth,
      addressWidth = 32)
}

/** Fabric integration: TileLink parameter negotiation plus the SRAM component.
  * `vec` is wired to the Coral RVV engine's local port by the SoC.
  */
class CoralRvvVectorSramFiber(at: BigInt, bytes: Int, cpuDataWidth: Int) extends Area {
  val node = tilelink.fabric.Node.slave()
  val logic = Fiber build new Area {
    node.m2s.supported.load(CoralRvvVectorSram.getTilelinkSupport(cpuDataWidth))
    node.s2m.none()
    val core = new CoralRvvVectorSram(at, bytes, node.bus.p)
    core.io.bus <> node.bus
    val vec = core.io.vec
  }
}
