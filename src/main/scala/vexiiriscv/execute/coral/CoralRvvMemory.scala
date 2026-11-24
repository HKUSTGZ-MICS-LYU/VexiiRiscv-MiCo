package vexiiriscv.execute.coral

import spinal.core._
import spinal.lib._

/** Outstanding-request window shared by the bus bundles and the engine. One
  * 128-bit register needs at most four word requests for the contiguous forms,
  * but a strided or indexed register can touch up to sixteen distinct words, so
  * the window is only a concurrency limit, not an upper bound on the walk.
  */
object CoralRvvMemory {
  /** Request-id width, i.e. how many bus requests may be in flight at once.
    *
    * Sized for the worst slot rather than the contiguous case: with 64-bit bus
    * words a contiguous 128-bit register needs only two requests, but a strided or
    * indexed slot can touch sixteen distinct words, and the window must cover that
    * or the walk serializes. The requests of one slot are all issued before any
    * response is required and matched by echoed id, which is the same
    * stream-the-whole-vector pattern `BitNetCfu`'s LOAD uses (`pendingSize`
    * sources, responses routed by `d.source`).
    */
  val idWidth = 4
  val maxOutstanding = 1 << idWidth
  val registerBytes = 16
  val registerIndexWidth = 4

  /** Bytes moved per memory request.
    *
    * 8 matches the memory bus this port attaches to: MiCoSoc clamps
    * `lsuMemDataWidthMin` to 64 under `--sparse-mem` (and with L1 enabled), and the
    * vector port hangs off the same `mainBus`. At this width a 128-bit vector
    * register costs two requests instead of four, and nothing upstream has to be
    * widened. Coral's own LSU is fed 128-bit lines by its 128-bit DTCM, but going
    * wider than the bus here would only be split again by the fabric, so this is
    * deliberately the bus width rather than the register width.
    */
  val wordBytes = 8
  /** log2(wordBytes): TileLink `size` and the byte-address lane width. */
  val wordShift = 3
  val wordAddrBits = 32 - wordShift
  /** log2 of the local VRAM block, which is exactly one 128-bit register. */
  val blockShift = 4
  val blockAddrBits = 32 - blockShift
}

/** Snapshot taken before native instruction issue. `groupBytes` is the number of
  * bytes the architectural LMUL group covers (16 for m1, 32 for m2, 128 for m8,
  * 4 for e8mf4, ...); the native backend's LSU walks that group one 128-bit
  * register (one "slot") at a time, so this engine must answer every slot.
  */
case class CoralRvvMemoryContext() extends Bundle {
  val base = UInt(32 bits)
  val instruction = Bits(32 bits)
  val vl = UInt(8 bits)
  val sew = Bits(3 bits)
  val vstart = UInt(7 bits)
  val groupBytes = UInt(8 bits)
  /** Bytes the architectural (vtype) LMUL group covers. Segmented fields use
    * this as their register stride even when the backend reduces LMUL for
    * execution, because the architectural register group never shrinks.
    */
  val registerGroupBytes = UInt(8 bits)
  /** Constant-stride byte distance between consecutive elements (rs2). Ignored by
    * every other form, but kept zero so the slot advance is well defined.
    */
  val stride = UInt(32 bits)
  /** Number of fields the access covers: 1 for every non-segmented form, else the
    * instruction's `nf` (2, 4 or 8). A segmented access walks one 128-bit slot per
    * field per architectural register, in lmul-major / field-minor order.
    */
  val fields = UInt(4 bits)
  /** Indexed only: log2 of the offset element width. Equal to `sew` for the 1:1
    * form, smaller when the offsets are narrower than the data. When narrower, one
    * offset register feeds several data registers and the slot picks its slice of
    * it. Offsets *wider* than the data need several offset registers per data
    * register and are not implemented, so this never exceeds `sew`.
    */
  val indexShift = UInt(2 bits)
  /** Selects which encoding family the context has been normalised for. See
    * `CoralRvvMemoryForm`.
    */
  val form = UInt(3 bits)
}

object CoralRvvMemoryForm {
  /** lumop/sumop 00000 with mop 00: plain unit-stride, EEW == SEW. */
  val Regular = 0
  /** lumop/sumop 01000: whole-register move, group comes from nf, not vtype. */
  val WholeRegister = 1
  /** lumop/sumop 01011: mask-register move, one register, ceil(vl/8) bytes. */
  val Mask = 2
  /** mop 10: constant stride, EEW == SEW, elements `stride` bytes apart. */
  val Strided = 3
  /** mop 01: indexed, offsets come from the vs2 register on `rvv2lsu.idx`. */
  val IndexedUnordered = 4
  /** mop 11: same address generation, ordered completion. */
  val IndexedOrdered = 5

  /** The single decoder for "which encoding family is this instruction".
    *
    * The bridge calls this to fill `context.form` and the engine calls it to
    * validate the context, so an instruction cannot be classified one way by the
    * producer and another way by the consumer. Note what this deliberately does
    * *not* decide: whether the form is one we admit. Legality stays in the bridge,
    * which rejects forms this engine does not implement (fault-only-first,
    * constant-stride segments) before they ever reach here.
    *
    * Bits 24:20 mean different things per mop -- lumop/sumop for mop 00, the
    * stride register for mop 10, the index vector for mop 01/11 -- so the decode
    * keys off mop first and only reads 24:20 for the unit-stride family.
    */
  def decode(insn: Bits): UInt = {
    val form = UInt(3 bits)
    form := Regular
    when(insn(27 downto 26) === B"10") {
      form := Strided
    } elsewhen (insn(27 downto 26) === B"01") {
      form := IndexedUnordered
    } elsewhen (insn(27 downto 26) === B"11") {
      form := IndexedOrdered
    } elsewhen (insn(24 downto 20) === B"01000") {
      form := WholeRegister
    } elsewhen (insn(24 downto 20) === B"01011") {
      form := Mask
    }
    form
  }
}

/** Little-endian, byte-lane-steered 32-bit bus with a small outstanding window.
  * Address is the actual byte address, size is log2(bytes), mask selects lanes of
  * the aligned 32-bit word. Read responses use those same lanes (NOT right-justified
  * data) and echo the request id, so responses may return out of order. Every cmd,
  * including a write, requires exactly one rsp with the matching id. No
  * combinational rsp is needed: the responder must hold valid until ready.
  */
case class CoralRvvMemoryRequest() extends Bundle {
  val id = UInt(CoralRvvMemory.idWidth bits)
  val address = UInt(32 bits)
  val write = Bool()
  val data = Bits(CoralRvvMemory.wordBytes * 8 bits)
  val mask = Bits(CoralRvvMemory.wordBytes bits)
  val size = UInt(2 bits)
}
case class CoralRvvMemoryResponse() extends Bundle {
  val id = UInt(CoralRvvMemory.idWidth bits)
  val data = Bits(CoralRvvMemory.wordBytes * 8 bits)
  val error = Bool()
}
case class CoralRvvMemoryBus() extends Bundle with IMasterSlave {
  val cmd = Stream(CoralRvvMemoryRequest())
  val rsp = Stream(CoralRvvMemoryResponse())
  override def asMaster(): Unit = { master(cmd); slave(rsp) }
}
object CoralRvvMemoryBus {
  /** Tie off an unused engine memory port from the responder side: accept and
    * drop every request, never answer. One definition for every integration
    * that instantiates the engine without memory.
    */
  def tieOff(bus: CoralRvvMemoryBus): Unit = {
    bus.cmd.ready := True
    bus.rsp.valid := False
    bus.rsp.id := 0
    bus.rsp.data := 0
    bus.rsp.error := False
  }
}

/** 128-bit local VRAM port: one whole register block per request, bypassing the
  * word-based TileLink path and its fabric round trip. The request carries the
  * 16-byte-aligned block address and a byte mask; a read response returns the
  * full block in the same lanes and echoes the request id. Like the word bus,
  * every cmd (including a write) requires exactly one rsp, so the engine's
  * outstanding bookkeeping and completion rule stay path-independent. The
  * responder is a private SRAM with a fixed one-cycle registered read: it must
  * hold rsp.valid until rsp.ready, and may not error.
  */
case class CoralRvvLocalRequest() extends Bundle {
  val id = UInt(CoralRvvMemory.idWidth bits)
  val address = UInt(32 bits) // 16-byte aligned block address
  val write = Bool()
  val data = Bits(CoralRvvMemory.registerBytes * 8 bits)
  val mask = Bits(CoralRvvMemory.registerBytes bits)
}
case class CoralRvvLocalResponse() extends Bundle {
  val id = UInt(CoralRvvMemory.idWidth bits)
  val data = Bits(CoralRvvMemory.registerBytes * 8 bits)
}
case class CoralRvvLocalBus() extends Bundle with IMasterSlave {
  val cmd = Stream(CoralRvvLocalRequest())
  val rsp = Stream(CoralRvvLocalResponse())
  override def asMaster(): Unit = { master(cmd); slave(rsp) }
}
object CoralRvvLocalBus {
  /** Tie off an unused engine local port from the responder side. */
  def tieOff(bus: CoralRvvLocalBus): Unit = {
    bus.cmd.ready := True
    bus.rsp.valid := False
    bus.rsp.id := 0
    bus.rsp.data := 0
  }
}
case class CoralRvvMemoryCompletion() extends Bundle {
  val error = Bool()
  val protocolError = Bool()
  val address = UInt(32 bits)
}

/** Vector-only LSU, deliberately not a complete RVV memory subsystem.
  *
  * Issuer obligations BEFORE issuing to the native core:
  * - a form this engine implements, with EEW/SEW and group already validated;
  * - no scalar/vector memory reordering (drain older scalar accesses upstream);
  * - send context before allowing the native memory uop to execute;
  * - VL=0 or vstart>=VL: bypass native issue entirely, but send context to
  *   obtain a no-op completion. This does not alter destination/tail bytes.
  *
  * The native backend's LSU walks one architectural LMUL group as a sequence of
  * 128-bit "slots": one `rvv2lsu` request arrives per register, the core's mask
  * is the active byte strobe of THAT register, and the destination register is
  * `vd + slotIndex`. This engine answers every slot (a missing response would
  * leave the native ROB stuck; a fully tail slot still arrives and still needs
  * an answer).
  *
  * Address generation is a per-byte address/active table, mirroring Coral's own
  * LsuSlot (`ext/coralnpu/hdl/chisel/src/coralnpu/scalar/Lsu.scala`):
  * - unit-stride and whole-register: byte b of slot s is at `base + 16*s + b`;
  * - mask: the same, with only ceil(vl/8) bytes active;
  * - strided: the slot base advances by `stride * elementsPerRegister`, and byte
  *   b of the slot is element `b >> log2(EEW/8)` at offset `stride` plus the
  *   in-element byte, exactly Coral's `ComputeStridedAddrs`.
  *
  * Requests are the distinct aligned 32-bit words touched by the slot's active
  * bytes, pipelined within the outstanding window and matched by id (the word
  * address of every in-flight id is latched), so any response order is safe and
  * non-contiguous addresses work. On bus/protocol error, report done.error and
  * latch fatal until reset. Never send a fictitious native success: the native
  * state remains occupied and the parent must halt/reset, NOT wait for core idle
  * or claim a restartable trap. Indexed accesses whose offset group is wider or
  * narrower than the data group, constant-stride segments, fault-only-first,
  * partial-fault restart and groups wider than VLEN=128 are not implemented.
  */
class CoralRvvMemory(vramAt: BigInt = 0, vramBytes: Int = 0) extends Component {
  import CoralRvvMemory._
  require(vramBytes >= 0 && vramAt >= 0 && vramAt + vramBytes <= (BigInt(1) << 32),
    "VRAM window must be a positive, non-wrapping 32-bit range")
  require(vramBytes == 0 || (vramAt & 15) == 0,
    "VRAM window base must be 16-byte aligned")
  /** Per-slot routing target: contiguous VRAM slots use the 128-bit local port,
    * everything else keeps the word-based TileLink path. Disabled when no VRAM
    * window is configured, in which case `io.local` stays idle.
    */
  val localEnabled = vramBytes > 0
  val io = new Bundle {
    val context = slave(Stream(CoralRvvMemoryContext()))
    val rvv2lsu = Vec(slave(Stream(CoralRvvLsuRequest())), CoralRvvCore.lsuLanes)
    val lsu2rvv = Vec(master(Stream(CoralRvvLsuResponse())), CoralRvvCore.lsuLanes)
    val bus = master(CoralRvvMemoryBus())
    val local = master(CoralRvvLocalBus())
    val done = master(Stream(CoralRvvMemoryCompletion()))
    val fatal = out Bool()
  }
  object State extends SpinalEnum {
    val IDLE, NATIVE, REQUEST, WRITEBACK, DONE, HALTED = newElement()
  }
  val state = Reg(State()) init (State.IDLE)
  val context = Reg(CoralRvvMemoryContext())
  val bytes = Vec(Reg(Bits(8 bits)), registerBytes)
  // Per-byte address/active table for the slot currently in flight.
  val byteAddr = Vec(Reg(UInt(32 bits)), registerBytes)
  val byteActive = Vec(Reg(Bool()), registerBytes)
  // Representative byte of every word already requested for this slot.
  val issued = Reg(Bits(registerBytes bits)) init (0)
  // Word address of every in-flight request, indexed by request id.
  val issuedAddr = Vec(Reg(UInt(wordAddrBits bits)), maxOutstanding)
  val outstanding = Reg(UInt((idWidth + 1) bits)) init (0)
  val nextId = Reg(UInt(idWidth bits)) init (0)
  val uopIndex = Reg(UInt(registerIndexWidth bits)) init (0)
  /** Path taken by the slot currently in flight, latched with the slot's address
    * table so later context changes cannot retarget it. One slot uses exactly one
    * of the two request paths; they never mix within a slot.
    */
  val useLocal = Reg(Bool()) init (False)
  // A segmented instruction's group is `fields` interleaved register groups of the
  // architectural LMUL, walked lmul-major / field-minor (Coral's LsuVectorLoop).
  // The destination register is `vd + field*registerStride + lmul`, which is
  // exactly what `vd_offset` in the native decode unit produces.
  // Fractional LMUL still occupies one whole register window, so round up.
  // The backend may reduce LMUL to the active prefix, so the slot count uses the
  // reduced group while the architectural register stride uses the original one.
  val registersPerLmul = ((context.groupBytes + 15) >> 4).resize(5)
  val registerStride = ((context.registerGroupBytes + 15) >> 4).resize(5)
  // Decode the native lmul-major / field-minor slot sequence for every legal NF
  // (1 through 8), not only power-of-two field counts. Constant divisors keep
  // this as small compare/subtract logic after elaboration.
  val slotLmul = UInt(5 bits)
  val slotField = UInt(4 bits)
  slotLmul := uopIndex.resize(5)
  slotField := 0
  for (fields <- 2 to 8) {
    when(context.fields === fields) {
      slotLmul := (uopIndex / fields).resize(5)
      slotField := (uopIndex % fields).resize(4)
    }
  }
  // Which offset register and which slice of it this *lmul* uses. Every field of
  // a segmented indexed element reuses the same index, so field must not advance
  // the index register.
  val slotPartsShift = (context.sew(1 downto 0).asUInt - context.indexShift).resize(3)
  val indexRegisterOffset = (slotLmul >> slotPartsShift).resize(registerIndexWidth)
  val indexSliceStart = ((slotLmul - (indexRegisterOffset << slotPartsShift).resize(5))
    << (4 - slotPartsShift).resize(4)).resize(8)
  val registerOffset = (slotField * registerStride).resize(5) + slotLmul
  val uopCount = (registersPerLmul * context.fields).resize(8)
  val completion = Reg(CoralRvvMemoryCompletion())
  val fatal = RegInit(False)
  val store = context.instruction(5)

  // ---- Shared byte-group walks ----------------------------------------------
  // The routing probe, the word walk and the local block walk are the same walk
  // over the per-byte address table at three slice widths, and the two request
  // payloads and the two response placements are likewise the same lane
  // steering. These helpers are structural (a Scala def generates one instance
  // per call site); the paths stay physically distinct, only the duplication
  // goes away.

  /** One-hot "first active byte of its aligned group": byte b represents the
    * group of address bits [31:sliceLo] when no lower active byte shares it.
    */
  def firstOfGroup(active: Int => Bool, addrs: Vec[UInt], sliceLo: Int): Bits = {
    val representatives = Bits(registerBytes bits)
    for (b <- 0 until registerBytes) {
      val earlier = (0 until b).map(k =>
        active(k) && addrs(k)(31 downto sliceLo) === addrs(b)(31 downto sliceLo))
      representatives(b) := active(b) && !earlier.orR
    }
    representatives
  }

  /** Lowest-index pending representative wins, so the walk is deterministic:
    * returns its group address and its one-hot bit.
    */
  def selectGroup(pending: Bits, addrs: Vec[UInt], sliceLo: Int): (UInt, Bits) = {
    val group = UInt((32 - sliceLo) bits)
    val oneHot = Bits(registerBytes bits)
    group := 0
    oneHot := 0
    for (b <- (0 until registerBytes).reverse) {
      when(pending(b)) {
        group := addrs(b)(31 downto sliceLo)
        oneHot := B(BigInt(1) << b, registerBytes bits)
      }
    }
    (group, oneHot)
  }

  /** Lane-steered request payload for the selected group: lane i carries the
    * register byte planned onto byte i of the group (lowest register byte wins a
    * collision, matching `firstOfGroup`'s representative rule). A load never
    * transmits register bytes, so its data lanes stay zero.
    */
  def requestPayload(selected: Vec[Bool], sliceLo: Int, laneCount: Int): (Bits, Bits) = {
    val mask = Bits(laneCount bits)
    val data = Bits(laneCount * 8 bits)
    for (lane <- 0 until laneCount) {
      val hit = (0 until registerBytes).map(r =>
        byteActive(r) && byteAddr(r)(sliceLo - 1 downto 0) === U(lane, sliceLo bits) &&
          selected(r))
      mask(lane) := hit.orR
      data(lane * 8, 8 bits) := 0
      for (r <- (0 until registerBytes).reverse) {
        when(hit(r) && store) { data(lane * 8, 8 bits) := bytes(r) }
      }
    }
    (mask, data)
  }

  /** Place one addressed group of response lanes into the register bytes planned
    * onto them (loads only).
    */
  def placeResponse(group: UInt, sliceLo: Int, lanes: Vec[Bits]): Unit = {
    when(!store) {
      for (r <- 0 until registerBytes) {
        when(byteActive(r) && byteAddr(r)(31 downto sliceLo) === group) {
          bytes(r) := lanes(byteAddr(r)(sliceLo - 1 downto 0))
        }
      }
    }
  }

  io.fatal := fatal
  io.context.ready := state === State.IDLE
  io.done.valid := state === State.DONE
  io.done.payload := completion
  io.done.assertPersistence()
  io.bus.cmd.assertPersistence()
  io.local.cmd.assertPersistence()

  for (i <- 0 until CoralRvvCore.lsuLanes) {
    io.rvv2lsu(i).ready := (if (i == 0) state === State.NATIVE else False)
    io.lsu2rvv(i).valid := (if (i == 0) state === State.WRITEBACK else False)
    // One VRF register per slot, in group order.
    io.lsu2rvv(i).addr := (context.instruction(11 downto 7).asUInt + registerOffset).resized
    io.lsu2rvv(i).data := bytes.asBits
    io.lsu2rvv(i).last := store
    io.lsu2rvv(i).assertPersistence()
  }

  // ---- Incoming context decode ---------------------------------------------
  // `incoming` is used only while accepting a new context. Everything below
  // the context handshake must derive from the registered snapshot so a
  // producer changing its payload cannot retarget the slot in flight.
  val incoming = io.context.payload
  val insn = incoming.instruction
  val strided = context.form === CoralRvvMemoryForm.Strided
  val indexed = context.form === CoralRvvMemoryForm.IndexedUnordered ||
    context.form === CoralRvvMemoryForm.IndexedOrdered
  val elemShift = context.sew(1 downto 0).asUInt
  // Offsets narrower than the data pack `parts` data registers per offset
  // register; the slot takes its own `sliceBytes`-sized slice of that register.
  val indexShift = context.indexShift
  val partsShift = (elemShift - indexShift).resize(3)
  val sliceBytes = (U(registerBytes, 6 bits) >> partsShift).resize(6)
  val elemsPerRegister = (U(registerBytes, 6 bits) >> elemShift).resize(6)
  val widthMatches = (incoming.sew === B"000" && insn(14 downto 12) === B"000") ||
    (incoming.sew === B"001" && insn(14 downto 12) === B"101") ||
    (incoming.sew === B"010" && insn(14 downto 12) === B"110")
  val incomingMaxVl = incoming.groupBytes |>> incoming.sew.asUInt
  val loadStoreOpcode = insn(6 downto 0) === B"0000111" || insn(6 downto 0) === B"0100111"
  // Which encoding family this instruction is, decoded in exactly one place. The
  // bridge uses the same function to fill `context.form`, so the two can no longer
  // disagree: an earlier version re-derived the form here with its own bit tests
  // and required 24:20 == 0 for constant stride, which is a stride register, not a
  // lumop. The result was a form the bridge accepted and the engine rejected.
  // Cross-checking the context against the decoder still keeps this component's
  // "never trust the caller" property.
  val validContext = loadStoreOpcode &&
    CoralRvvMemoryForm.decode(insn) === incoming.form &&
    widthMatches && incoming.groupBytes =/= 0 && incoming.vl <= incomingMaxVl
  val noOp = incoming.vl === 0 || incoming.vstart.resize(8) >= incoming.vl

  when(io.context.fire) {
    context := incoming
    completion.error := False
    completion.protocolError := False
    completion.address := incoming.base
    uopIndex := 0
    issued := 0
    outstanding := 0
    nextId := 0
    useLocal := False
    for (i <- 0 until registerBytes) {
      bytes(i) := 0
      byteActive(i) := False
      byteAddr(i) := 0
    }
    state := State.NATIVE
    when(noOp) { state := State.DONE }
    when(!validContext) {
      completion.error := True
      completion.protocolError := True
      fatal := True
      state := State.DONE
    }
  }

  // ---- Slot address plan ---------------------------------------------------
  val operand = io.rvv2lsu(0).payload
  // Instruction-wide byte window [vstart, vl) in element bytes, and this slot's
  // window inside it. The active strobe is address-form independent: it only
  // says which bytes of the destination register hold elements in range.
  val contextFirst = (context.vstart.resize(10) |<< elemShift).resize(10)
  val contextLast = (context.vl.resize(10) |<< elemShift).resize(10)
  // The active-byte window follows the lmul part only: every field covers the
  // same elements of its own register.
  val uopByteBase = (slotLmul.resize(10) << 4).resize(10)
  val elemBytes = (U(1, 32 bits) << elemShift).resize(32)
  // A segmented unit-stride access interleaves `fields` fields, so consecutive
  // elements of one field sit `fields` elements apart. That is the same address
  // shape as a constant stride of fields*elemBytes plus a per-field base offset,
  // which is exactly Coral's `elemStride = unitStride + nfields*unitStride`.
  val elemStride = Mux(strided, context.stride, (context.fields * elemBytes).resize(32))
  val stridePerRegister = (elemStride * elemsPerRegister).resize(32)
  val fieldOffset = (slotField * elemBytes).resize(32)
  // Indexed registers all start from the same scalar base: each element carries
  // its own offset instead of advancing the base. The per-field offset still
  // applies, which is what `segmentStride` does in Coral's LsuVectorLoop.
  // For indexed segments this places field f at base + index[element] + f*EEW.
  val slotAdvance = Mux(indexed, fieldOffset,
    (slotLmul * stridePerRegister).resize(32) + fieldOffset)
  val slotBase = context.base + slotAdvance

  // Zero-extended offset element `e` of the register the core presents on the
  // rvv2lsu idx port: element `e` of this slot's slice, at the offset element
  // width. For the 1:1 form the slice is the whole register and the width is SEW.
  val indexBytes = operand.idx.data.subdivideIn(8 bits)
  def indexElement(e: UInt): UInt = {
    val value = UInt(32 bits)
    value := 0
    for (j <- 0 until 4) {
      val byteAt = ((indexSliceStart + (e << indexShift).resize(8)).resize(8) + j) & 15
      when(U(j, 10 bits) < (U(1, 10 bits) << indexShift)) {
        value(j * 8, 8 bits) := indexBytes(byteAt.resize(4)).asUInt
      }
    }
    value
  }

  val plannedActive = Bits(registerBytes bits)
  val plannedAddr = Vec(UInt(32 bits), registerBytes)
  for (b <- 0 until registerBytes) {
    val absolute = uopByteBase + b
    plannedActive(b) := absolute >= contextFirst && absolute < contextLast
    val elementLocal = (U(b, 10 bits) >> elemShift).resize(10)
    val byteInElement = (U(b, 10 bits) - (elementLocal << elemShift).resize(10)).resize(10)
    // Unit-stride (plain: stride of one element), strided (scalar stride) and
    // segmented unit-stride (stride of `fields` elements) share this shape;
    // indexed adds a per-element offset from the index register instead.
    val stridedAddress = slotBase + (elementLocal * elemStride).resize(32) + byteInElement.resize(32)
    val indexedAddress = slotBase + indexElement(elementLocal) + byteInElement.resize(32)
    plannedAddr(b) := Mux(indexed, indexedAddress, stridedAddress)
  }

  // Per-slot expected strobe: bytes of this registered context inside [vstart, vl).
  // It doubles as the operand check for the native slot request.
  val expectedStrobe = plannedActive

  val expectedAddr = (context.instruction(11 downto 7).asUInt + registerOffset).resized
  // Indexed slots carry the offset register for this lmul slice; all fields of a
  // segmented element reuse that register.
  val expectedIndexAddr =
    (context.instruction(24 downto 20).asUInt + indexRegisterOffset).resized
  val indexOperandOk = Mux(indexed,
    operand.idx.valid && operand.idx.addr === expectedIndexAddr, !operand.idx.valid)
  val operandMaskOk = operand.mask.valid && operand.mask.payload === expectedStrobe
  val storeOperandOk = !store || (operand.vregfile.valid && operand.vregfile.addr === expectedAddr)
  val validOperand = indexOperandOk && operandMaskOk && storeOperandOk

  // Slot routing decision, computed from the same planned address table the
  // request walks use: the local 128-bit path covers a slot only when every
  // active byte is inside the VRAM window and the touched bytes fit in at most
  // two 16-byte blocks (the contiguous case, unaligned base included). A
  // scattered strided or indexed slot can touch up to sixteen blocks and keeps
  // the word-based TileLink path, whose meaning is unchanged.
  val slotInVram = if (!localEnabled) False else
    (0 until registerBytes).map(b => !plannedActive(b) ||
      ((plannedAddr(b) - U(vramAt, 32 bits)).resize(32) < U(vramBytes, 32 bits))).andR
  val slotFirstOfBlock = firstOfGroup(b => plannedActive(b), plannedAddr, blockShift)
  val slotUseLocal = slotInVram && CountOne(slotFirstOfBlock) <= 2

  when(io.rvv2lsu(0).fire) {
    when(operand.vregfile.valid) {
      for (i <- 0 until registerBytes) bytes(i) := operand.vregfile.data(i * 8, 8 bits)
    }
    for (i <- 0 until registerBytes) {
      byteActive(i) := plannedActive(i)
      byteAddr(i) := plannedAddr(i)
    }
    issued := 0
    outstanding := 0
    nextId := 0
    useLocal := slotUseLocal
    state := State.REQUEST
    when(!validOperand) {
      completion.error := True
      completion.protocolError := True
      completion.address := plannedAddr(0)
      fatal := True
      state := State.DONE
    }
  }

  // ---- Request generation --------------------------------------------------
  // One request per distinct aligned bus word touched by the slot. A byte is the
  // representative of its word when no lower-numbered active byte shares it. The
  // word is `wordBytes` wide, i.e. the memory bus width, not the 128-bit register.
  val firstOfWord = firstOfGroup(b => byteActive(b), byteAddr, wordShift)
  val pending = firstOfWord & ~issued
  val hasPendingWord = pending.orR
  // Low byte index wins so the walk is deterministic.
  val (selWord, selBit) = selectGroup(pending, byteAddr, wordShift)
  val wordSelected = Vec(Bool(), registerBytes)
  for (b <- 0 until registerBytes) {
    wordSelected(b) := byteAddr(b)(31 downto wordShift) === selWord
  }

  // ---- Local block walk ----------------------------------------------------
  // The same walk over 16-byte blocks for the local VRAM path: one request per
  // distinct aligned block, each with an exact byte mask. `slotUseLocal` already
  // bounded this to at most two blocks; the walk shape is identical for one.
  val firstOfBlock = firstOfGroup(b => byteActive(b), byteAddr, blockShift)
  val pendingBlock = firstOfBlock & ~issued
  val hasPendingBlock = pendingBlock.orR
  val hasPending = Mux(useLocal, hasPendingBlock, hasPendingWord)
  val (selBlock, selBlockBit) = selectGroup(pendingBlock, byteAddr, blockShift)
  val blockSelected = Vec(Bool(), registerBytes)
  for (b <- 0 until registerBytes) {
    blockSelected(b) := byteAddr(b)(31 downto blockShift) === selBlock
  }

  io.bus.cmd.valid := state === State.REQUEST && !useLocal && hasPendingWord &&
    outstanding < U(maxOutstanding, outstanding.getWidth bits)
  io.bus.cmd.id := nextId
  io.bus.cmd.address := (selWord @@ U(0, wordShift bits)).resize(32)
  io.bus.cmd.write := store
  // TileLink size is log2(bytes); one beat always carries the whole bus word.
  io.bus.cmd.size := wordShift
  // A load never transmits register bytes, so its request data stays zero.
  val (cmdMask, cmdData) = requestPayload(wordSelected, wordShift, wordBytes)
  io.bus.cmd.mask := cmdMask
  io.bus.cmd.data := cmdData

  // Local request payload: 16 byte lanes steered by the block compare. A load
  // never transmits register bytes, mirroring the word path.
  io.local.cmd.valid := state === State.REQUEST && useLocal && hasPendingBlock &&
    outstanding < U(maxOutstanding, outstanding.getWidth bits)
  io.local.cmd.id := nextId
  io.local.cmd.address := (selBlock @@ U(0, blockShift bits)).resize(32)
  io.local.cmd.write := store
  // Local request payload: 16 byte lanes steered by the block compare. A load
  // never transmits register bytes, mirroring the word path.
  val (localMask, localData) = requestPayload(blockSelected, blockShift, registerBytes)
  io.local.cmd.mask := localMask
  io.local.cmd.data := localData

  val requestFire = io.bus.cmd.fire || io.local.cmd.fire
  // Local responses are only meaningful while the slot in flight took the local
  // path; gating on `useLocal` keeps stray/undriven rsp.valid from corrupting
  // the outstanding bookkeeping of a word-path slot.
  val localResponseFire = io.local.rsp.fire && useLocal
  val responseFire = io.bus.rsp.fire || localResponseFire
  when(requestFire) {
    issued := issued | Mux(useLocal, selBlockBit, selBit)
    issuedAddr(nextId) := Mux(useLocal, selBlock.resize(wordAddrBits), selWord)
    nextId := nextId + 1
  }
  // The window is updated once per cycle, in a single assignment: a command and a
  // response can complete on the same edge, and two separate `when` blocks would
  // let the response overwrite the command's increment.
  when(requestFire || responseFire) {
    outstanding := (outstanding + requestFire.asUInt - responseFire.asUInt)
      .resize(outstanding.getWidth bits)
  }

  val responseWord = issuedAddr(io.bus.rsp.id)
  io.bus.rsp.ready := True
  // Local responses match by echoed id against the block addresses recorded at
  // request fire. The local responder cannot error and its data lanes are the
  // full 16-byte block, so placement is a block compare per register byte.
  val responseBlock = issuedAddr(io.local.rsp.id).resize(blockAddrBits)
  io.local.rsp.ready := True
  when(state === State.REQUEST && !hasPending && outstanding === 0 && !fatal) {
    state := State.WRITEBACK
  }
  when(io.bus.rsp.fire) {
    when(io.bus.rsp.error) {
      completion.error := True
      completion.address := (responseWord @@ U(0, wordShift bits)).resize(32)
      fatal := True
      state := State.DONE
    } otherwise {
      placeResponse(responseWord, wordShift, io.bus.rsp.data.subdivideIn(8 bits))
    }
  }
  when(localResponseFire) {
    placeResponse(responseBlock, blockShift, io.local.rsp.data.subdivideIn(8 bits))
  }

  when(io.lsu2rvv(0).fire) {
    when(uopIndex + 1 === uopCount) { state := State.DONE } otherwise {
      uopIndex := uopIndex + 1
      state := State.NATIVE
    }
  }
  when(io.done.fire) {
    state := State.IDLE
    when(fatal) { state := State.HALTED }
  }
}
