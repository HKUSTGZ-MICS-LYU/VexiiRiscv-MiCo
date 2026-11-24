package vexiiriscv.execute.coral

import spinal.core._
import spinal.lib._

/** Native-protocol adapter with a small accept queue: commands are accepted one
  * per cycle, issued to the native core in accept order and answered strictly in
  * order, with several commands allowed in flight at once. Independent from CPU
  * pipeline APIs so instruction timing and response backpressure can be tested
  * in isolation. Accepts CoralRvvInstructions.supportedDescriptions, plus the
  * memory descriptions when `withMemory`.
  */
class CoralRvvBridge(repositoryRoot: String = ".", withMemory: Boolean = false,
                     vramAt: BigInt = 0, vramBytes: Int = 0) extends Component {
  val io = new Bundle {
    val host = slave(CoralRvvBus())
    val vstart = in UInt(7 bits)
    val vxrm = in Bits(2 bits)
    val vxsat = in Bool()
    val config = out(CoralRvvConfig())
    val completed = out Bool()
    val saturation = master(Flow(Bool()))
    val memory = master(CoralRvvMemoryBus())
    val local = master(CoralRvvLocalBus())
  }
  val core = new CoralRvvCore(repositoryRoot)
  core.io.vstart := io.vstart
  core.io.vxrm := io.vxrm
  core.io.vxsat := io.vxsat
  core.io.vcsr.ready := True
  io.saturation << core.io.saturation
  val memoryEngine = new CoralRvvMemory(vramAt, vramBytes)
  memoryEngine.io.rvv2lsu <> core.io.rvv2lsu
  memoryEngine.io.lsu2rvv <> core.io.lsu2rvv
  io.memory <> memoryEngine.io.bus
  io.local <> memoryEngine.io.local
  memoryEngine.io.done.ready := True

  object State extends SpinalEnum {
    // Only HALT is driven today (fatal memory/protocol fault, see `memoryFault`);
    // the FSM states of the earlier serialized bridge are gone, and the accept
    // queue plus issue engine below replaced them.
    val IDLE, HALT = newElement()
  }
  val state = Reg(State()) init(State.IDLE)

  // ---- Queued command entries ----------------------------------------------
  // Accept is 1 command/cycle into this queue; the issue sequence and the
  // completion events run ahead of the (strictly in-order) response stream.
  // Verdicts and payloads are captured at accept, where the legality gate and
  // live CSR state give exactly the same answers the old serialized FSM saw.
  case class CoralRvvTrack() extends Bundle {
    val command = CoralRvvCommand()
    val rs2Bits = Bits(32 bits)      // accept-time rs2 (vsetvl mutation included)
    val inst = Bits(25 bits)        // native payload (bits 31:7), accept-time
    val context = CoralRvvMemoryContext()
    val illegal = Bool()            // rejected at accept: never issued
    val early = Bool()              // done once issued to the native core
    val awaitScalar = Bool()        // done on the scalar writeback
    val awaitMemory = Bool()        // done on the engine's done event
    val hasContext = Bool()         // memory instruction: push context first
    val noIssue = Bool()            // empty-range memory: context only
    val usesOperands = Bool()       // consumes scalar rs1/rs2 (operand phase)
    val eventsDone = Bool()         // this command's completion event(s) seen
    val memSeq = UInt(4 bits)       // ordinal of this command's engine done event
    val rdSeq = UInt(4 bits)        // ordinal of this command's scalar writeback
    val done = Bool()
    val scalarWrite = Bool()
    val scalarData = Bits(32 bits)
  }
  val entries = Vec(Reg(CoralRvvTrack()), 4)
  val entryValid = Vec(Reg(Bool()) init (False), 4)
  val entryIssued = Vec(Reg(Bool()) init (False), 4)
  val acceptPtr = Reg(UInt(2 bits)) init (0)
  val issuePtr = Reg(UInt(2 bits)) init (0)
  val respPtr = Reg(UInt(2 bits)) init (0)
  val queueCount = Reg(UInt(3 bits)) init (0)
  // Issue engine registers (used by the operand drivers above their sequencing
  // logic, so they must be constructed first).
  val issueActive = Reg(Bool()) init (False)
  val issuePhase = Reg(UInt(2 bits)) init (0)
  val issueIsNoOp = Reg(Bool()) init (False)

  val issueEntry = entries(issuePtr)
  // A command may be issued to the native core in the cycle it is accepted, so
  // the instruction presented to the core must come from the host port while one
  // is being presented and from the latched command afterwards. With the accept
  // queue the gate keys the presented command continuously: accept-time
  // verdicts (rejected/early/context) are captured into the entry, and the
  // issue side later reads only those captured fields.
  val presented = io.host.cmd
  // One naming family for the command currently on the host port (`incoming`).
  // Every accept-time verdict samples this cycle's payload and live CSR state,
  // never latched state; latched snapshots live in the queue entries below.
  val incoming = io.host.cmd.instruction
  val currentRs2 = io.host.cmd.rs2
  val incomingConfig = incoming(6 downto 0) === B"1010111" && incoming(14 downto 12) === B"111"
  val incomingMemory = incoming(6 downto 0) === B"0000111" || incoming(6 downto 0) === B"0100111"
  // Upstream frontend only consumes vtype[7:0]. Unsupported reserved bits must
  // still set vill/VL=0, not be silently ignored or become an instruction trap.
  // Present a reserved SEW to the native vset path to use its normal vill update.
  val vsetvl = incoming === CoralRvvInstructions.VSETVL.keys.head
  val vsetivli = incoming === CoralRvvInstructions.VSETIVLI.keys.head
  val unsupportedVtype = incomingConfig && Mux(vsetvl,
    currentRs2(31 downto 8).orR,
    Mux(vsetivli, incoming(29 downto 28).orR,
      incoming(30 downto 28).orR))
  val nativeInstruction = CombInit(incoming)
  val nativeRs2 = CombInit(currentRs2)
  // ---- Program-order configuration shadow -----------------------------------
  // vset* results are computed at accept, so every accept-time consumer of the
  // vector configuration (vl checks, memory context snapshots, the legality
  // gate, the CPU CSR mirror) reads this shadow rather than the native's
  // in-flight state. The formulas below mirror the native frontend exactly
  // (RvvFrontEnd.sv:137-330): the three-branch AVL rule, the vill table, the
  // vlmax table (VLENB=16) and the REDUCE_LMUL execution-LMUL recomputation.
  val shadowVl = Reg(UInt(8 bits)) init (0)
  val shadowSew = Reg(Bits(3 bits)) init (0)
  val shadowLmulOrig = Reg(Bits(3 bits)) init (0)
  val shadowLmul = Reg(Bits(3 bits)) init (0)
  val shadowTa = Reg(Bool()) init (False)
  val shadowMa = Reg(Bool()) init (False)
  val shadowVill = Reg(Bool()) init (True)

  // vtype source: vsetvl carries it in rs2, the other two in bits 27:20. The
  // reserved-encoding mutation feeds the frontend a sew of 111 and relies on
  // its vill update; the shadow reproduces that by the same sew override.
  val presentedVtype = Mux(vsetvl, nativeRs2(7 downto 0), incoming(27 downto 20))
  val newLmulOrig = presentedVtype(2 downto 0)
  val newSew = Mux(unsupportedVtype, B"111", presentedVtype(5 downto 3))
  val newTa = presentedVtype(6)
  val newMa = presentedVtype(7)
  // LMUL codes: 000=1, 001=2, 010=4, 011=8, 100=reserved,
  // 101=1/8, 110=1/4, 111=1/2 (the fractional codes run "backwards").
  val newVill = newSew === B"000" mux (
    (newLmulOrig === B"100") || (newLmulOrig === B"101"),
    newSew === B"001" mux (
      (newLmulOrig === B"100") || (newLmulOrig === B"101") || (newLmulOrig === B"110"),
      newSew === B"010" mux (
        (newLmulOrig === B"100") || (newLmulOrig === B"101") ||
          (newLmulOrig === B"110") || (newLmulOrig === B"111"), True)))
  /** LMUL code -> architectural group size in bytes (VLENB scaled by LMUL, with
    * the fractional codes dividing). The single source for the accept-time
    * vlmax, the architectural memory group and the REDUCE_LMUL execution group,
    * which used to be three copies of this one mapping.
    */
  def lmulGroupBytes(code: Bits): UInt = {
    val bytes = UInt(8 bits)
    bytes := 0
    switch(code) {
      is(B"101") { bytes := CoralRvvCore.vlen / 64 }
      is(B"110") { bytes := CoralRvvCore.vlen / 32 }
      is(B"111") { bytes := CoralRvvCore.vlen / 16 }
      is(B"000") { bytes := CoralRvvCore.vlen / 8 }
      is(B"001") { bytes := CoralRvvCore.vlen / 4 }
      is(B"010") { bytes := CoralRvvCore.vlen / 2 }
      is(B"011") { bytes := CoralRvvCore.vlen }
    }
    bytes
  }
  // vlmax = LMUL group bytes >> SEW, computed from the presented vtype at accept
  // time; `architecturalVlMax` below re-evaluates the same expression from the
  // latched shadow for consumers that run after accept.
  val newVlmax = lmulGroupBytes(newLmulOrig) |>> newSew.asUInt
  // AVL three-branch rule: rd=x0,rs1=x0 keeps the old vl; rd!=x0,rs1=x0 takes
  // all-ones; rs1!=x0 takes rs1; vsetivli takes its uimm5.
  val presentedAvl = UInt(32 bits)
  presentedAvl := Mux(incoming(19 downto 15) === 0,
    Mux(incoming(11 downto 7) === 0,
      shadowVl.resize(32), U(BigInt("ffffffff", 16), 32 bits)),
    presented.rs1.asUInt)
  when(vsetivli) {
    presentedAvl := incoming(19 downto 15).asUInt.resize(32)
  }
  val computedVl = UInt(8 bits)
  computedVl := Mux(newVill, U(0, 8 bits),
    Mux(presentedAvl > newVlmax.resize(32), newVlmax, presentedAvl.resized))
  // REDUCE_LMUL: execution LMUL is recomputed from vl so small vectors shrink
  // the group; priority-encode (vl - 1) per SEW exactly as the frontend does.
  val vlMinusOne = Mux(computedVl === 0, U(0, 8 bits), (computedVl - 1).resize(8))
  val newLmul = Bits(3 bits)
  newLmul := newLmulOrig
  switch(newSew) {
    is(B"000") {
      newLmul := B"110"
      when(vlMinusOne(2)) { newLmul := B"111" }
      when(vlMinusOne(3)) { newLmul := B"000" }
      when(vlMinusOne(4)) { newLmul := B"001" }
      when(vlMinusOne(5)) { newLmul := B"010" }
      when(vlMinusOne(7 downto 6).orR) { newLmul := B"011" }
    }
    is(B"001") {
      newLmul := B"111"
      when(vlMinusOne(2)) { newLmul := B"000" }
      when(vlMinusOne(3)) { newLmul := B"001" }
      when(vlMinusOne(4)) { newLmul := B"010" }
      when(vlMinusOne(6 downto 5).orR) { newLmul := B"011" }
    }
    is(B"010") {
      newLmul := B"000"
      when(vlMinusOne(2)) { newLmul := B"001" }
      when(vlMinusOne(3)) { newLmul := B"010" }
      when(vlMinusOne(5 downto 4).orR) { newLmul := B"011" }
    }
  }
  // (shadow state registers are updated in the accept block below, which runs
  // after the legality gate so its `rejected` verdict is in scope)
  when(unsupportedVtype) {
    when(vsetvl) { nativeRs2(5 downto 3) := B"111" }
      .otherwise { nativeInstruction(25 downto 23) := B"111" }
  }
  // Empty memory range: no native uop is issued, and the engine's done event is
  // the command's completion (the only event that clears vstart).
  val memoryNoOp = shadowVl === 0 || io.vstart.resize(8) >= shadowVl

  // ---- Requirements of the instruction currently on the host port ----------
  // The native frontend legalizes vill/SEW/LMUL for the active vtype, but it does
  // NOT check the per-instruction EMUL of a widening or narrowing destination,
  // register-group alignment, or group overlap; the backend checks them and then
  // SILENTLY drops a uop that fails instead of trapping. Those checks therefore
  // have to happen here, decoded from the typed description table, before
  // anything reaches the native core.
  val masked = !incoming(25)
  val vdIndex = incoming(11 downto 7)
  val vs1Index = incoming(24 downto 20)
  val vs2Index = incoming(19 downto 15)

  val bridgeDescriptions = CoralRvvInstructions.supportedDescriptions ++
    (if (withMemory) CoralRvvInstructions.memoryDescriptions else Nil)
  val supported = bridgeDescriptions.map(d => incoming === d.microOp.keys.head).orR

  val vdEmulHalves = UInt(3 bits)
  val vs1EmulHalves = UInt(3 bits)
  val vs2EmulHalves = UInt(3 bits)
  vdEmulHalves := 2
  vs1EmulHalves := 2
  vs2EmulHalves := 2
  val forbidMaskedV0 = False
  val requireVstartZero = False
  val destNoOverlapVs1 = False
  val destNoOverlapVs2 = False
  val instructionMaskable = True
  val scalarDestination = False
  val writesMaskInstruction = False
  val vdSingleRegister = False
  val vs1SingleRegister = False
  val vs2SingleRegister = False
  val rawVs2IsVector = True
  for (description <- bridgeDescriptions) {
    when(incoming === description.microOp.keys.head) {
      vdEmulHalves := description.vdEmulHalves
      vs1EmulHalves := description.vs1EmulHalves
      vs2EmulHalves := description.vs2EmulHalves
      forbidMaskedV0 := Bool(description.forbidsMaskedV0Destination)
      requireVstartZero := Bool(description.requiresVstartZero)
      destNoOverlapVs1 := Bool(description.destMustNotOverlapNarrowVs1)
      destNoOverlapVs2 := Bool(description.destMustNotOverlapVs2)
      instructionMaskable := Bool(description.maskable)
      scalarDestination := Bool(description.scalar.scalarRd)
      writesMaskInstruction := Bool(description.writesMask)
      vdSingleRegister := Bool(description.vdSingleRegister)
      vs1SingleRegister := Bool(description.vs1SingleRegister)
       vs2SingleRegister := Bool(description.vs2SingleRegister)
      // Raw [19:15] is a scalar register or immediate on .vx/.vi forms.
      rawVs2IsVector := Bool(description.scalarKind == CoralRvvInstructions.NoScalarOperand)
    }
  }

  // Architectural LMUL group size in registers; fractional LMUL occupies one.
  val lmulRegisters = UInt(4 bits)
  lmulRegisters := 1
  switch(shadowLmulOrig) {
    is(B"001") { lmulRegisters := 2 }
    is(B"010") { lmulRegisters := 4 }
    is(B"011") { lmulRegisters := 8 }
  }
  // EMUL register count = ceil(architectural LMUL registers * emulHalves / 2).
  def emulRegisters(halves: UInt): UInt = ((lmulRegisters * halves + 1) >> 1).resize(5 bits)

  // `vmv<nr>r.v` sizes its group from the instruction's nr sub-opcode
  // (0b000/0b001/0b011/0b111 -> 1/2/4/8 registers), not from the vtype LMUL.
  // The nr code lives in raw [19:15] with [19:18]=00; raw [24:20] is the SOURCE
  // register and must not be part of this detection (an earlier form pinned it
  // to zero and every real vmv<nr>r, whose source is rarely v0, fell through to
  // the EMUL checks and was rejected).
  val wholeRegisterMove = incoming(31 downto 26) === B"100111" &&
    incoming(14 downto 12) === B"011" && incoming(25) &&
    incoming(19 downto 18) === 0
  val nrRegisters = UInt(5 bits)
  nrRegisters := 1
  switch(incoming(17 downto 15)) {
    is(B"001") { nrRegisters := 2 }
    is(B"011") { nrRegisters := 4 }
    is(B"111") { nrRegisters := 8 }
  }


  // Immediates travel in the instruction, not through an integer register read.
  val commandImmediateForms = CoralRvvInstructions.supportedDescriptions
    .filter(_.scalarKind == CoralRvvInstructions.ImmediateOperand)
  val commandImmediate = commandImmediateForms.map(d => incoming === d.microOp.keys.head).orR
  // Issue-side mirror keyed on the queued entry's instruction.
  val issueImmediate = commandImmediateForms
    .map(d => issueEntry.command.instruction === d.microOp.keys.head).orR

  io.host.cmd.ready := queueCount =/= 4 && state =/= State.HALT && !io.host.flush

  // The native instruction ports are driven after the legality section below, so
  // that a command can be issued in the same cycle it is accepted: `rejected` has to
  // be known before `inst.valid` may be asserted, otherwise an encoding this port
  // does not admit would reach the native decoder.
  for (i <- 0 until 8) {
    core.io.rs(i).valid := (if (i < 2) issueActive && issuePhase === 2 else False)
    core.io.rs(i).data := (i match {
      // OPIVI forms carry imm[4:0] sign-extended, not an integer register value.
      case 0 => Mux(issueImmediate,
        issueEntry.command.instruction(19 downto 15).asSInt.resize(32).asBits,
        issueEntry.command.rs1)
      case 1 => issueEntry.rs2Bits
      case _ => B(0, 32 bits)
    })
  }
  // The async scalar writeback stream is acknowledged whenever the bridge is
  // running: its event routes to the oldest awaiting entry (the old
  // state-dependent gating predates the accept queue and would deadlock it).
  core.io.asyncRd.ready := state =/= State.HALT
  // Accept context independently: ready falls once the engine waits for the
  // native uop, so it cannot also qualify the later instruction handshake.
  // Architectural LMUL group size in bytes. The memory engine needs it because
  // the native backend emits one LSU uop per 128-bit register of the group and
  // marks neither the first nor the last one.
  val legalMemoryLmul = shadowLmulOrig =/= B"100"
  val memoryGroupBytes = lmulGroupBytes(shadowLmulOrig)
  // The native backend executes with the REDUCE_LMUL value, which shrinks the
  // group when vl does not fill it. The engine must count uops from that value:
  // asking for the architectural group would wait forever on uops that the
  // backend does not emit (for example e8m2 at vl=5 is executed as e8mf2).
  val reducedGroupBytes = lmulGroupBytes(shadowLmul)

  // ---- Memory form decode ---------------------------------------------------
  // Regular unit-stride is driven straight from the vector CSRs. The
  // whole-register and mask forms ignore the vtype LMUL for their group size and
  // force their own element count, so the context is normalised here instead of
  // teaching the engine three different active-range rules.
  val memoryMop = incoming(27 downto 26)
  val memoryUmop = incoming(24 downto 20)
  val wholeRegisterMemory = incomingMemory && memoryMop === B"00" && memoryUmop === B"01000"
  val maskMemory = incomingMemory && memoryMop === B"00" && memoryUmop === B"01011"
  // Ordinary unit-stride, including the segmented form: mop 00, lumop 00000, with
  // nf in bits 31:29. nf == 0 is the plain access, otherwise the access is split
  // into nf interleaved fields.
  val unitStrideMemory = incomingMemory && memoryMop === B"00" && memoryUmop === 0
  val segmentedMemory = unitStrideMemory && incoming(31 downto 29) =/= 0
  // Constant stride: mop 10. The 24:20 field carries the scalar stride register;
  // segmented forms are still held illegal below while plain strided is unresolved.
  val stridedMemory = incomingMemory && memoryMop === B"10" && incoming(31 downto 29) === 0
  // Indexed: mop 01 (unordered) or 11 (ordered). The 24:20 field is the index
  // vector vs2, while 31:29 encodes (field count - 1), including segmented forms.
  val indexedMemory = incomingMemory && (memoryMop === B"01" || memoryMop === B"11")
  val orderedIndexedMemory = indexedMemory && memoryMop === B"11"
  val memoryNf = incoming(31 downto 29)
  // Architectural field count is encoded as nf+1, for every value 1 through 8.
  val memoryNfRegisters = memoryNf.asUInt.resize(4 bits) + 1
  // EEW comes from funct3 for every memory form (000/101/110 -> 8/16/32 bits).
  val memoryEew = Bits(3 bits)
  memoryEew := B"000"
  switch(incoming(14 downto 12)) {
    is(B"101") { memoryEew := B"001" }
    is(B"110") { memoryEew := B"010" }
  }
  // Log2 of the offset element width, from the funct3 the indexed form uses for
  // the *index* EEW (the data width comes from vtype).
  val memoryIndexShift = UInt(2 bits)
  memoryIndexShift := 0
  when(incoming(14 downto 12) === B"101") { memoryIndexShift := 1 }
  when(incoming(14 downto 12) === B"110") { memoryIndexShift := 2 }
  val wholeRegisterBytes = (memoryNfRegisters << 4).resize(8 bits)
  val wholeRegisterVl = (wholeRegisterBytes >> memoryEew.asUInt).resize(8 bits)
  // A mask register is VLEN bits: the transfer length is ceil(vl / 8) bytes.
  val maskVl = ((shadowVl + 7) >> 3).resize(8 bits)
  val maskVstart = (io.vstart + 7) >> 3

  // The memory context is snapshotted into a small registered queue so the host
  // port can move on while the engine is still walking an earlier instruction:
  // the payload is built from latched command fields plus live CSR state, and
  // the engine consumes the snapshot strictly in order. Depth 2 absorbs
  // back-to-back memory commands; a full queue simply holds the bridge in
  // CONTEXT (registered backpressure, no combinational path to rsp.valid).
  val contextQueue = new StreamFifo(CoralRvvMemoryContext(), 2)
  contextQueue.io.flush := False
  memoryEngine.io.context << contextQueue.io.pop
  val memoryContext = contextQueue.io.push
  // Accept-time snapshot of the memory context: these builders read the
  // presented command and live CSR state exactly where the old serialized FSM
  // sampled them, and the captured copy is what the issue engine later sends.
  val presentedContext = CoralRvvMemoryContext()
  presentedContext.base := presented.rs1.asUInt
  presentedContext.instruction := nativeInstruction
  presentedContext.form := CoralRvvMemoryForm.decode(incoming)
  // The constant stride comes from the scalar rs2 port; every other form ignores
  // it, so present zero there rather than a stale scalar. Indexed offsets come
  // from the vs2 register the native core presents on the rvv2lsu idx port.
  presentedContext.stride := Mux(stridedMemory, presented.rs2.asUInt, U(0, 32 bits))
  // Unit-stride and indexed segments use the same field×LMUL slot loop;
  // whole-register and mask moves size their own groups and remain single-field.
  presentedContext.fields :=
    Mux(unitStrideMemory || indexedMemory, memoryNfRegisters, U(1, 4 bits))
  // Only indexed forms read the offset register; every other form gets zero so a
  // stale value can never turn into an address.
  presentedContext.indexShift := Mux(indexedMemory, memoryIndexShift, U(0, 2 bits))
  presentedContext.vl := Mux(wholeRegisterMemory, wholeRegisterVl,
    Mux(maskMemory, maskVl, shadowVl))
  presentedContext.sew := Mux(wholeRegisterMemory || maskMemory, memoryEew, shadowSew)
  presentedContext.vstart := Mux(wholeRegisterMemory, U(0, 7 bits),
    Mux(maskMemory, maskVstart.resize(7 bits), io.vstart))
  presentedContext.groupBytes := Mux(wholeRegisterMemory, wholeRegisterBytes,
    Mux(maskMemory, U(16, 8 bits), reducedGroupBytes))
  presentedContext.registerGroupBytes := Mux(wholeRegisterMemory, wholeRegisterBytes,
    Mux(maskMemory, U(16, 8 bits), memoryGroupBytes))

  io.config.vl := shadowVl
  io.config.vtype := 0
  io.config.vtype(2 downto 0) := shadowLmulOrig
  io.config.vtype(5 downto 3) := shadowSew
  io.config.vtype(6) := shadowTa
  io.config.vtype(7) := shadowMa
  io.config.vtype(31) := shadowVill
  when(shadowVill) { io.config.vtype := B(BigInt("80000000", 16), 32 bits) }

  // Memory instructions still need their own architectural gate. The generic
  // group checks above cover them too, because their description carries the
  // architectural LMUL as the accessed group.

  // Group sizes: EMUL-derived by default, then overridden by the forms whose
  // group does not come from the vtype LMUL.
  val vdGroupSize = UInt(5 bits)
  val vs1GroupSize = UInt(5 bits)
  val vs2GroupSize = UInt(5 bits)
  vdGroupSize := emulRegisters(vdEmulHalves)
  vs1GroupSize := emulRegisters(vs1EmulHalves)
  vs2GroupSize := emulRegisters(vs2EmulHalves)
  // `vmv<nr>r.v` sizes its group from the instruction's nr sub-opcode.
  when(wholeRegisterMove) {
    vdGroupSize := nrRegisters
    vs1GroupSize := nrRegisters
    vs2GroupSize := nrRegisters
    // Raw [19:15] holds the nr code, not a vector register: its group must take
    // no part in the operand alignment/EMUL checks.
    rawVs2IsVector := False
  }
  // A mask destination is always exactly one register, whatever the LMUL is.
  // A scalar-result instruction's rd is an integer register, not an LMUL
  // vector group. In particular vmv.x.s may write any x register under m4/m8.
  when(writesMaskInstruction || vdSingleRegister || scalarDestination) { vdGroupSize := 1 }
  when(vs1SingleRegister) { vs1GroupSize := 1 }
  when(vs2SingleRegister) { vs2GroupSize := 1 }

  def groupMisaligned(index: Bits, size: UInt): Bool = {
    val alignmentMask = (size - 1).resize(3 bits).asBits
    (index(2 downto 0) & alignmentMask).orR
  }
  def groupsOverlap(a: Bits, aSize: UInt, b: Bits, bSize: UInt): Bool = {
    val aBase = a.asUInt.resize(6)
    val bBase = b.asUInt.resize(6)
    aBase < (bBase + bSize).resize(6) && bBase < (aBase + aSize).resize(6)
  }

  // Whole-register accesses a group of nf registers and mask accesses exactly one
  // register, both independent of the vtype LMUL, so their alignment is not the
  // architectural group's.
  when(wholeRegisterMemory) {
    vdGroupSize := memoryNfRegisters.resize(5 bits)
    vs1GroupSize := 1
    vs2GroupSize := 1
  }
  when(maskMemory) {
    vdGroupSize := 1
    vs1GroupSize := 1
    vs2GroupSize := 1
  }

  // Accept-time early-class verdict for the host: admitted AND nothing left to
  // report once issued (pure arithmetic and non-trivial memory loads). A
  // rejected command never belongs to this class, so its uop stays in the lane
  // for its precise trap exactly as before. Whole-register moves join the
  // early class: they write no scalar, touch no memory, cannot trap past the
  // gate, and their VRF effects are ordered by the native ROB like any
  // arithmetic uop — the same four tests that justify early arithmetic.
  val incomingEarly = (!incomingConfig && !scalarDestination &&
    (!incomingMemory || (!incoming(5) && !memoryNoOp)))
  // Does the command consume scalar rs1/rs2 values? OPIVX (101) and OPMVX
  // (110) read scalar registers; vsetvl/vsetvli read AVL while vsetivli takes
  // it from the immediate; memory forms read the base. OPMVV (010) is kept in
  // the operand phase as well: although it reads no scalar architectural
  // register, the native backend samples its rs pins one cycle after
  // acceptance and results depend on them (measured with vmv.x.s).
  val readsScalarRs = incomingMemory || (incomingConfig && !vsetivli) ||
    (!incomingConfig && incoming(14 downto 12) =/= B"000" &&
      incoming(14 downto 12) =/= B"011")
  // Responses are emitted strictly in accept order, from completed entries.
  io.host.rsp.valid := entryValid(respPtr) && entries(respPtr).done && state =/= State.HALT
  io.host.rsp.payload.illegal := entries(respPtr).illegal
  io.host.rsp.payload.scalarWrite := entries(respPtr).scalarWrite
  io.host.rsp.payload.scalarData := entries(respPtr).scalarData
  io.completed := io.host.rsp.fire && !entries(respPtr).illegal
  io.host.rsp.assertPersistence()

  // A segmented access covers nf interleaved groups, one per field.
  when(segmentedMemory || (indexedMemory && memoryNf =/= 0)) {
    vdGroupSize := (memoryNfRegisters * lmulRegisters).resize(5)
  }

  // A memory instruction's source fields are not vector register groups: bits
  // 24:20 hold lumop/mop/nf and bits 19:15 hold the scalar base register number,
  // so only vd carries a group that can be misaligned.
  val vectorOperandGroups = !incomingMemory
  val emulOutOfRange = !wholeRegisterMove && !wholeRegisterMemory && !maskMemory &&
    (vdGroupSize > 8 || (vectorOperandGroups &&
      (vs1GroupSize > 8 || (rawVs2IsVector && vs2GroupSize > 8))))
  // Segment destination alignment is the per-field EMUL (LMUL in the enabled
  // EEW==SEW forms), while its range covers NF×EMUL registers.
  val vdAlignmentSize = UInt(5 bits)
  vdAlignmentSize := vdGroupSize
  when(segmentedMemory || (indexedMemory && memoryNf =/= 0)) {
    vdAlignmentSize := lmulRegisters.resize(5)
  }
  val groupMisalignedBad = groupMisaligned(vdIndex, vdAlignmentSize) ||
    (vectorOperandGroups &&
      (groupMisaligned(vs1Index, vs1GroupSize) ||
        (rawVs2IsVector && groupMisaligned(vs2Index, vs2GroupSize))))
  val vdGroupOutOfRange = vdIndex.asUInt.resize(6) + vdGroupSize.resize(6) > 32
  val overlapBad = !wholeRegisterMove && !wholeRegisterMemory && !maskMemory &&
    ((destNoOverlapVs1 && groupsOverlap(vdIndex, vdGroupSize, vs1Index, vs1GroupSize)) ||
      (destNoOverlapVs2 && groupsOverlap(vdIndex, vdGroupSize, vs2Index, vs2GroupSize)))
  val maskedV0Bad = masked && forbidMaskedV0 && vdIndex === 0
  val maskFormBad = masked && !instructionMaskable
  val vstartBad = requireVstartZero && io.vstart =/= 0

  val architecturalVlMax = memoryGroupBytes |>> shadowSew.asUInt
  val memoryWidthMatches = (shadowSew === B"000" && incoming(14 downto 12) === B"000") ||
    (shadowSew === B"001" && incoming(14 downto 12) === B"101") ||
    (shadowSew === B"010" && incoming(14 downto 12) === B"110")
  // Regular unit-stride: unmasked, EEW == SEW, vd aligned to the architectural
  // LMUL group. Whole-register: vm=1, mop=00, lumop/sumop=01000, nf in
  // {1,2,4,8}, and stores are e8 only. Mask: vm=1, funct6=0, nf=1, e8 only.
  // Whole-register transfers are the only forms whose NF is restricted to
  // 1/2/4/8; segmented regular/indexed forms accept every count 1 through 8.
  val wholeRegisterNfLegal = memoryNf === B"000" || memoryNf === B"001" ||
    memoryNf === B"011" || memoryNf === B"111"
  // `incoming(5)` is the opcode bit that separates vle* (0000111) from vse*
  // (0100111), the same bit the memory engine reads as `context.instruction(5)`.
  val incomingStore = incoming(5)
  // Unit-stride (plain or segmented): EEW == SEW, vd aligned to the whole nf*LMUL
  // group, and that group must fit the backend's eight-register tables.
  val unitStrideGroupFits = (memoryNfRegisters * lmulRegisters).resize(5) <= 8
  val regularMemoryLegal = unitStrideMemory && shadowLmulOrig =/= B"100" &&
    shadowSew.asUInt <= 2 && memoryWidthMatches &&
    shadowVl <= architecturalVlMax && unitStrideGroupFits
  // Whole-register loads cover any EEW the funct3 encodes; stores exist only for
  // e8 in this RTL, so a wider store must be rejected (not blindly accepted).
  val wholeRegisterMemoryLegal = wholeRegisterMemory && incoming(25) &&
    wholeRegisterNfLegal && (!incomingStore || incoming(14 downto 12) === B"000")
  val maskMemoryLegal = maskMemory && incoming(25) && incoming(31 downto 26) === 0 &&
    incoming(14 downto 12) === B"000"
  // Strided: vm=1, mop=10, nf=0, EEW == SEW, and the same architectural group and
  // VL rules as unit-stride. Any scalar stride is legal, including zero and
  // negative, because the engine forms byte addresses from it directly.
  //
  // The earlier "hangs on the real core" failure was NOT an engine or operand
  // problem: bits 24:20 of this form hold the stride register, not lumop 00000, so
  // pinning them in the description made the encoding match nothing (illegal
  // trap), and the engine's form check rejected the same field once the trap was
  // suppressed. Both are fixed; the field is a don't-care in the description and
  // is not constrained by the engine's strided form.
  val stridedMemoryLegal = stridedMemory && incoming(25) &&
    shadowLmulOrig =/= B"100" && shadowSew.asUInt <= 2 &&
    memoryWidthMatches && shadowVl <= architecturalVlMax
  // Indexed: vm=1, mop 01/11, nf=0. Only the 1:1 form is enabled, i.e. the index
  // EEW the funct3 encodes must equal SEW. Both directions away from 1:1 stay
  // illegal:
  //  - offsets *wider* than the data need the backend's `max_subvector` split
  //    (several offset registers per data register), which the engine has no loop
  //    for;
  //  - offsets *narrower* than the data (Coral's `indexParition` split, which the
  //    engine's per-byte table does implement and `CoralRvvMemoryFormsSim`
  //    exercises directly) cannot be enabled yet: reproducing
  //    `vluxei8.v` under SEW=16 makes the Coral RTL fire its own
  //    `rvv_forbid(inst_valid & !inst_encoding_correct)` assertion in
  //    `rvv_backend_decode_unit_lsu.sv`, even though the `{SEW_8,SEW16}` case is
  //    present in that unit's EEW/EMUL tables and Coral has cocotb tests for the
  //    form. Until that discrepancy is explained the encoding stays rejected
  //    before issue rather than being issued into an RTL assertion.
  val offsetsMatchWidth = memoryIndexShift === shadowSew(1 downto 0).asUInt
  val indexedIndexGroupAligned = !groupMisaligned(incoming(24 downto 20), lmulRegisters)
  val indexedSegmentFits = (memoryNfRegisters * lmulRegisters).resize(5) <= 8
  val indexedDataEnd = vdIndex.asUInt.resize(6) + vdGroupSize.resize(6)
  val indexedIndexEnd = incoming(24 downto 20).asUInt.resize(6) + lmulRegisters.resize(6)
  val indexedGroupsOverlap = vdIndex.asUInt.resize(6) < indexedIndexEnd &&
    incoming(24 downto 20).asUInt.resize(6) < indexedDataEnd
  val indexedMemoryLegal = indexedMemory && incoming(25) && offsetsMatchWidth &&
    shadowLmulOrig =/= B"100" && shadowSew.asUInt <= 2 &&
    shadowVl <= architecturalVlMax && indexedIndexGroupAligned &&
    indexedSegmentFits && indexedDataEnd <= 32 &&
    (incomingStore || !indexedGroupsOverlap)
  // Fault-only-first remains illegal: the external LSU contract has no fault
  // element index / vl-update channel. Strided remains independently gated above.
  val legalMemoryConfig = regularMemoryLegal || wholeRegisterMemoryLegal ||
    maskMemoryLegal || stridedMemoryLegal || indexedMemoryLegal

  val rejected = !supported || (incomingMemory && !legalMemoryConfig) ||
    (!incomingConfig &&
      (shadowVill || emulOutOfRange || vdGroupOutOfRange ||
        groupMisalignedBad || overlapBad || maskedV0Bad || maskFormBad || vstartBad))
  io.host.cmdEarly := incomingEarly && !rejected

  // ---- Issue engine ---------------------------------------------------------
  // Walks queued entries in accept order: phase 0 pushes the captured memory
  // context, phase 1 hands the native instruction over, phase 2 presents the
  // scalar operands (the native contract samples them one cycle after
  // acceptance). Completion is tracked per entry and never blocks issue, so
  // several commands sit in the native core at once while responses are still
  // produced strictly in order from completed entries.
  memoryContext.valid := issueActive && issuePhase === 0 && issueEntry.hasContext
  memoryContext.payload := issueEntry.context
  val contextPushed = !issueEntry.hasContext || memoryContext.fire

  val instIssue = issueActive && issuePhase === 1 && !issueIsNoOp
  for (i <- 0 until 4) {
    core.io.inst(i).valid := (if (i == 0) instIssue else False)
    core.io.inst(i).pc := issueEntry.command.pc
    // rvv_backend.svh RVVOpCode: LOAD=0, STORE=1, RVV=2.
    core.io.inst(i).opcode := issueEntry.hasContext.mux(
      issueEntry.command.instruction(5).mux(B(1, 2 bits), B(0, 2 bits)), B(2, 2 bits))
    core.io.inst(i).bits := issueEntry.inst
  }

  // Entries marked issued at accept (rejected) are never presented to the
  // engine; advance the issue pointer over them.
  when(!issueActive && queueCount =/= 0 && entryValid(issuePtr) && entryIssued(issuePtr)) {
    issuePtr := issuePtr + 1
  }
  when(!issueActive && queueCount =/= 0 && entryValid(issuePtr) &&
    !entryIssued(issuePtr) && state =/= State.HALT) {
    issueActive := True
    issuePhase := 0
    issueIsNoOp := entries(issuePtr).noIssue
  }
  when(issueActive) {
    switch(issuePhase) {
      is(0) {
        when(contextPushed) {
          // Empty-range memory commands have no native uop: their completion
          // comes from the engine's done event.
          when(issueIsNoOp) {
            entryIssued(issuePtr) := True
            issueActive := False
            issuePtr := issuePtr + 1
          } otherwise {
            issuePhase := 1
          }
        }
      }
      is(1) {
        when(core.io.inst(0).ready) {
          // rs-free commands (OPIVV/OPMVV/OPIVI arithmetic, vmv.x.s,
          // vmv<nr>r, vsetivli) retire from the issue cycle itself: the native
          // contract only delays scalar rs by one cycle for the forms that
          // actually read it.
          when(issueEntry.usesOperands) {
            issuePhase := 2
          } otherwise {
            entryIssued(issuePtr) := True
            when(entries(issuePtr).early) { entries(issuePtr).done := True }
            issueActive := False
            issuePtr := issuePtr + 1
          }
        }
      }
      is(2) {
        // Scalar operands presented this cycle; early commands are complete
        // once the native core has sampled them. The rest arm their completion
        // and finish at native idle, the old conservative rule.
        entryIssued(issuePtr) := True
        when(entries(issuePtr).early) { entries(issuePtr).done := True }
        issueActive := False
        issuePtr := issuePtr + 1
      }
    }
  }

  // ---- Completion tracking --------------------------------------------------
  // Every accepted command owns exactly one completion event per class, in
  // command order (a scalar writeback, an engine done). Events are matched by
  // per-class sequence number, which stays correct when entry slots are
  // recycled while an event is still in flight.
  val memEvents = Reg(UInt(4 bits)) init (0)
  val rdEvents = Reg(UInt(4 bits)) init (0)
  val memAccepts = Reg(UInt(4 bits)) init (0)
  val rdAccepts = Reg(UInt(4 bits)) init (0)
  val scalarIdx, trapIdx = UInt(2 bits)
  val scalarHit, trapHit = Bool()
  scalarIdx := 0; trapIdx := 0
  scalarHit := False; trapHit := False
  for (i <- 3 downto 0) {
    when(entryValid(i) && entries(i).awaitScalar && entries(i).rdSeq === rdEvents) {
      scalarIdx := i
      scalarHit := True
    }
  }
  // A native trap belongs to the OLDEST issued command that has not completed
  // yet. Issue and accept are both in program order, so that entry is the first
  // match walking the ring from the response head `respPtr`; slot indices are
  // recycled, so priority by slot number would misattribute the trap after a
  // wrap. Successive trap cycles then mark successive entries in accept order,
  // one per trapped native instruction.
  for (age <- 3 downto 0) {
    val slot = respPtr + U(age, 2 bits)
    when(entryValid(slot) && entryIssued(slot) && !entries(slot).done) {
      trapIdx := slot
      trapHit := True
    }
  }
  when(core.io.rd(0).valid || core.io.asyncRd.fire) {
    rdEvents := rdEvents + 1
    when(scalarHit) {
      entries(scalarIdx).scalarWrite := True
      entries(scalarIdx).scalarData := Mux(core.io.rd(0).valid,
        core.io.rd(0).data, core.io.asyncRd.data)
      // The scalar writeback IS the retirement event for scalar-result
      // commands: no further wait is required or test-contracted.
      entries(scalarIdx).done := True
    }
  }
  when(memoryEngine.io.done.fire) {
    memEvents := memEvents + 1
    for (i <- 0 until 4) {
      when(entryValid(i) && entries(i).awaitMemory && entries(i).memSeq === memEvents) {
        entries(i).eventsDone := True
      }
    }
  }
  // Conservative completion for memory commands: their response waits for native
  // retirement as well as their engine event (the memory response contract).
  // Scalar results complete at their writeback above.
  when(core.io.idle) {
    for (i <- 0 until 4) {
      when(entryValid(i) && entries(i).eventsDone && !entries(i).done) {
        entries(i).done := True
      }
    }
  }
  when(core.io.trap.valid) {
    when(trapHit) {
      entries(trapIdx).illegal := True
      entries(trapIdx).done := True
    }
  }

  when(io.host.cmd.fire) {
    when(incomingConfig && !rejected) {
      shadowVl := computedVl
      shadowSew := newSew
      shadowLmulOrig := newLmulOrig
      shadowLmul := newLmul
      shadowTa := newTa
      shadowMa := newMa
      shadowVill := newVill
    }
    entries(acceptPtr).command := io.host.cmd.payload
    entries(acceptPtr).rs2Bits := nativeRs2
    entries(acceptPtr).inst := nativeInstruction(31 downto 7)
    entries(acceptPtr).context := presentedContext
    entries(acceptPtr).illegal := rejected
    // vset* completes at issue like early commands: its architectural rd value
    // is the accept-time computed vl, so no native rd wait is needed. The
    // native rd event still occurs and is consumed by the ordinal bookkeeping.
    entries(acceptPtr).early := (incomingEarly || incomingConfig) && !rejected
    entries(acceptPtr).usesOperands := readsScalarRs && !rejected
    entries(acceptPtr).awaitScalar := scalarDestination && !incomingConfig && !rejected
    entries(acceptPtr).awaitMemory := incomingMemory && !rejected
    entries(acceptPtr).hasContext := incomingMemory && !rejected
    entries(acceptPtr).noIssue := incomingMemory && memoryNoOp && !rejected
    entries(acceptPtr).eventsDone := False
    entries(acceptPtr).memSeq := memAccepts
    entries(acceptPtr).rdSeq := rdAccepts
    entries(acceptPtr).done := rejected
    entries(acceptPtr).scalarWrite := incomingConfig && !rejected
    entries(acceptPtr).scalarData := Mux(incomingConfig,
      computedVl.resize(32).asBits, B(0, 32 bits))
    entryValid(acceptPtr) := True
    entryIssued(acceptPtr) := rejected
    acceptPtr := acceptPtr + 1
  }
  when(io.host.cmd.fire) {
    when(incomingMemory && !rejected) { memAccepts := memAccepts + 1 }
    when(scalarDestination && !rejected) { rdAccepts := rdAccepts + 1 }
  }
  when(io.host.rsp.fire) {
    entryValid(respPtr) := False
    respPtr := respPtr + 1
  }
  when(io.host.cmd.fire =/= io.host.rsp.fire) {
    queueCount := queueCount + io.host.cmd.fire.asUInt - io.host.rsp.fire.asUInt
  }
  when(io.host.flush) {
    // Host-side trap/flush: drop every queued command. Issued commands are
    // older than the trap and drain natively; their entries stay and respond.
    for (i <- 0 until 4) {
      when(!entryIssued(i)) {
        entryValid(i) := False
        entries(i).done := True
      }
    }
    issueActive := False
    issuePtr := acceptPtr
    queueCount := (0 until 4).foldLeft(U(0, 3 bits))((acc, i) =>
      acc + (entryValid(i) && (entryIssued(i) || entries(i).done)).asUInt)
  }

  // Experimental limitation: a partial memory fault cannot be restarted and
  // may leave native ROB/LSU state occupied. Never report it as an illegal
  // instruction and resume execution; require a system reset instead.
  val memoryFault = memoryEngine.io.fatal || (memoryEngine.io.done.valid &&
    (memoryEngine.io.done.error || memoryEngine.io.done.protocolError))
  when(memoryFault) {
    state := State.HALT
    assert(False, "Coral RVV fatal memory/protocol fault: reset required")
  }
}
