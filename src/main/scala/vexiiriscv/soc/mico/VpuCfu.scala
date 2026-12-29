package vexiiriscv.soc.mico

import spinal.core._

import spinal.lib._
import spinal.lib.bus._
import spinal.lib.bus.misc._
import spinal.lib.bus.tilelink._
import spinal.lib.misc._
import spinal.lib.misc.pipeline._


import vexiiriscv.execute.cfu._

object VectorDotCompute extends AreaObject {

    def DotProduct(op_a : Bits, op_b : Bits, elen : Int) : SInt = {
        val a_vec = op_a.subdivideIn(elen bits)
        val b_vec = op_b.subdivideIn(elen bits)
        val a_tmp = Vec(a_vec.zip(b_vec).map{case (a_i, b_i) => a_i.asSInt * b_i.asSInt})
        a_tmp.reduceBalancedTree(_ +^ _).resized
    }

    def DotProductSym1Bit(op_a : Bits, op_b : Bits) : SInt = {
        val xor = (op_a ^ op_b).asBools
        val count_n = xor.sCount(True)         // True is -1
        (S(op_a.getWidth) - (count_n << 1).asSInt).resized
    }

    def Extend1bTo2b(op : Bits) : Bits = {
        val ext = op.subdivideIn(1 bits).reverse.map{
            i => i ## B"1"}.reduce(_ ## _)
        ext
    }

    def Extend2bTo4b(op : Bits) : Bits = {
        // Sign Extend 2-bit to 4-bit
        val ext = op.subdivideIn(2 bits).reverse.map{
            i => i.asSInt.resize(4).asBits
        }.reduce(_ ## _)
        ext
    }

    def ExtendTo8b(op : Bits, bitWidth: Int) : Bits = {
        // Sign Extend 4-bit to 8-bit
        val ext = op.subdivideIn(bitWidth bits).reverse.map{
            i => i.asSInt.resize(8).asBits
        }.reduce(_ ## _)
        ext
    }
}

case class VpuCfuParameter(
  var vlen : Int = 128,
  var xlen : Int = 64,
  var maclen : Int = 32,
  var vregs : Int = 2,
  var noWaitCompute : Boolean = false,
  var rfRam : Boolean = true,
  var computePipe : Boolean = true,
  var asyncLoad : Boolean = false,
  var scoreboard : Boolean = false,
  var chaining : Boolean = false
){
    def posted = asyncLoad || scoreboard || chaining
    def loadSlots = if (scoreboard) 2 else 1
    def pendingSize = loadSlots * (vlen / xlen)
    def singleCycle = noWaitCompute && (vlen == maclen) && !computePipe
}

class VpuCfu(cfuParam: CfuBusParameter, 
            busParam: BusParameter, 
            p: VpuCfuParameter) extends Component {

    val xlen = busParam.dataWidth
    val vlen = p.vlen
    val vregs = p.vregs
    val maclen = p.maclen
    require(List(vlen, xlen, maclen, vregs).forall(i => i > 0 && (i & (i - 1)) == 0))
    require(xlen >= 8 && maclen >= 8 && vlen >= xlen && vlen >= maclen)
    require(vregs >= 2 && vregs <= 32)
    require(busParam.sourceWidth >= log2Up(p.loadSlots * (vlen / xlen)), "not enough TileLink source IDs")
    val offset_max = maclen % vlen // when maclen == vlen, offset_max = 0
    val vlenLog2 = log2Up(vlen)
    val vregsLog2 = log2Up(vregs)
    val nLoad = vlen / xlen
    val nCompute = vlen / maclen
    val reslen = cfuParam.CFU_OUTPUT_DATA_W


    val io = new Bundle {
        val bus = slave(CfuBus(cfuParam))         // Linking CPU
        val dBus = master(tilelink.Bus(busParam)) // Linking Memory
    }

    import VectorDotCompute._
    val func3 = io.bus.cmd.function_id.asBits

    // Vector Register File
    val vectorRegsReg = Vec(Reg(Bits(vlen bits)) init(0), vregs)
    val vectorRegsBank = p.rfRam generate new Area {
        val banks = Seq.fill(nLoad)(
            Mem(Bits(xlen bits), wordCount = vregs)
        )
        val wdata = Bits(xlen bits)
        val wen = Vec.fill(nLoad)(Bool())
        val waddr = UInt(vregsLog2 bits)

        // Defaults
        wdata := 0
        wen.foreach(_ := False)
        waddr := 0

        for(i <- 0 until nLoad){
            banks(i).write(
                address = waddr,
                data = wdata,
                enable = wen(i)
            )
        }
    }

    def vectorRead(addr: UInt): Bits = {
        if (p.rfRam){
            val reads = vectorRegsBank.banks.map(_.readAsync(addr))
            reads.reverse.reduce(_ ## _)
        } else {
            vectorRegsReg(addr)
        }
    }
    def vectorWrite(addr: UInt, index: UInt, data: Bits): Unit = {
        if (p.rfRam){
            vectorRegsBank.waddr := addr
            vectorRegsBank.wdata := data
            vectorRegsBank.wen(index) := True
        } else {
            val offset = index.resized << log2Up(xlen)
            vectorRegsReg(addr)(offset, xlen bits) := data
        }
    }

    val isLoad   = func3 === B"100"
    val isConfig = func3 === B"010"
    val isVDot   = func3 === B"001"

    // CFU response defaults
    io.bus.rsp.valid := False
    io.bus.rsp.response_id := io.bus.cmd.request_id
    if (cfuParam.CFU_WITH_STATUS) io.bus.rsp.status := B"000"

    val decode = new Area {
        val RS1 = UInt(vregsLog2 bits)
        val RS2 = UInt(vregsLog2 bits)
        val QA = UInt(4 bits) // Element width for vector register 8/4/2/1 bits
        val QB = UInt(4 bits) // Element width for vector register 8/4/2/1 bits
        QA := io.bus.cmd.raw_insn(19 downto 15).resize(4).asUInt // rs1
        QB := io.bus.cmd.raw_insn(24 downto 20).resize(4).asUInt // rs2
        RS1 := io.bus.cmd.raw_insn(19 downto 15).resize(vregsLog2).asUInt // rs1
        RS2 := io.bus.cmd.raw_insn(24 downto 20).resize(vregsLog2).asUInt // rs2
    }

    val dotBusy = RegInit(False)

    val rs1_offset = Reg(UInt(vlenLog2 bits)) init(0)
    val rs2_offset = Reg(UInt(vlenLog2 bits)) init(0)
    
    val config = new Area {
        val qa = Reg(UInt(4 bits)) init(8) // Element width for vector register 8/4/2/1 bits
        val qb = Reg(UInt(4 bits)) init(8) // Element width for vector register 8/4/2/1 bits
        val inc = UInt(vlenLog2 bits) // Increment for vector register offset

        inc := qa.mux(
            U(8) -> qb.mux(
                U(4) -> U(maclen / 2, vlenLog2 bits),
                U(2) -> U(maclen / 4, vlenLog2 bits),
                U(1) -> U(maclen / 8, vlenLog2 bits),
                default -> U(offset_max, vlenLog2 bits)
            ),
            U(4) -> qb.mux(
                U(2) -> U(maclen / 2, vlenLog2 bits),
                U(1) -> U(maclen / 4, vlenLog2 bits),
                default -> U(offset_max, vlenLog2 bits)
            ),
            U(2) -> qb.mux(
                U(1) -> U(maclen / 2, vlenLog2 bits),
                default -> U(offset_max, vlenLog2 bits)
            ),
            default -> U(offset_max, vlenLog2 bits)
        )
    }

    val rfRead = new Area {
        val RS1 = Reg(UInt(vregsLog2 bits)) init(0)
        val RS2 = Reg(UInt(vregsLog2 bits)) init(0)
        when(io.bus.cmd.fire && isVDot){
            RS1 := decode.RS1
            RS2 := decode.RS2
        }
        // The bus can already carry other indices while DOT waits for a beat.
        val isFirst = p.noWaitCompute.mux(!dotBusy, False)
        val rs1 = vectorRead(isFirst.mux(decode.RS1, RS1))
        val rs2 = vectorRead(isFirst.mux(decode.RS2, RS2))
    }

    val compute = new Area {

        // Global Signals
        val acc = Reg(SInt(reslen bits)) init(0)
        val sel = Bool()
        val doneNow = (rs1_offset === (vlen - maclen)) && sel

        sel := False // Default Unsel

        // Pipeline Nodes
        val usePipe = p.computePipe
        val nStages = if(usePipe) 1 else 0
        
        val stages = Array.fill(nStages + 1)(Node())

        val extractStage = stages(0)
        val computeStage = stages(nStages)

        val SEL = Payload(Bool())
        val DONE = Payload(Bool())
        val OPA = Payload(Bits(maclen bits))
        val OPB = Payload(Bits(maclen bits))

        // Advance both cursors only when a slice is actually consumed.
        when(sel){
            rs1_offset := rs1_offset + offset_max
            rs2_offset := rs2_offset + config.inc
        }
        
        // Extract Stage
        val extract = new extractStage.Area {
            val opa = rfRead.rs1(rs1_offset, maclen bits)
            val opb = rfRead.rs2
            val opb_d1 = opb(rs2_offset, maclen bits)
            val opb_d2 = opb(rs2_offset, maclen / 2 bits)
            val opb_d4 = opb(rs2_offset, maclen / 4 bits)
            val opb_d8 = opb(rs2_offset, maclen / 8 bits)

            val opbDot8 = config.qb.mux(
                U(8) -> opb_d1,
                U(4) -> ExtendTo8b(opb_d2, 4),
                U(2) -> ExtendTo8b(opb_d4, 2),
                U(1) -> ExtendTo8b(Extend1bTo2b(opb_d8), 2),
                default -> B(0, maclen bits)
            )
            val opbDot4 = config.qb.mux(
                U(4) -> opb_d1,
                U(2) -> Extend2bTo4b(opb_d2),
                U(1) -> Extend2bTo4b(Extend1bTo2b(opb_d4)),
                default -> B(0, maclen bits)
            )
            val opbDot2 = config.qb.mux(
                U(2) -> opb_d1,
                U(1) -> Extend1bTo2b(opb_d2),
                default -> B(0, maclen bits)
            )
            val opbDot1 = opb_d1
            val opbExtract = config.qa.mux(
                U(8) -> opbDot8,
                U(4) -> opbDot4,
                U(2) -> opbDot2,
                U(1) -> opbDot1,
                default -> B(0, maclen bits)
            )

            // Pipeline Signals
            SEL := sel
            DONE := doneNow
            OPA := opa
            OPB := opbExtract
        }

        val dotproduct = new computeStage.Area {
            val partial = SInt(reslen bits)
            val res = acc + partial

            val opaStage = OPA
            val opbStage = OPB
            val doAcc = SEL

            partial := config.qa.mux(
                U(8) -> DotProduct(opaStage, opbStage, 8),
                U(4) -> DotProduct(opaStage, opbStage, 4),
                U(2) -> DotProduct(opaStage, opbStage, 2),
                U(1) -> DotProductSym1Bit(opaStage, opbStage),
                default -> S(0, reslen bits)
            )
            if (nCompute != 1) when(doAcc) {
                // Preserve partial sums through bubbles, and finish even if
                // two noWaitCompute dots have no idle cycle between them.
                acc := DONE.mux(S(0, reslen bits), res)
            }
        }

        val res = dotproduct.res
        val done = computeStage(DONE)

        // Pipeline Stages
        if (usePipe){
            val links = for (i <- 0 to nStages - 1) yield StageLink(stages(i), stages(i + 1))
            Builder(links)
        }
    }

    // The A sequencer can start another vector on the last A handshake.
    // A slot owns a disjoint range of source IDs until all D beats arrive.
    val slots = Array.fill(p.loadSlots)(new Area {
        val busy = RegInit(False)
        val dst = Reg(UInt(vregsLog2 bits)) init(0)
        val seen = Reg(Bits(nLoad bits)) init(0)
    })
    val loadBusy = slots.map(_.busy).reduce(_ || _)
    val full = slots.map(_.busy).reduce(_ && _)
    val waw = slots.map(s => s.busy && s.dst === decode.RS2).reduce(_ || _)
    val second = if (p.scoreboard) slots(0).busy else False
    val issue = RegInit(False)
    val address = Reg(UInt(32 bits)) init(0)
    val beatBits = log2Up(nLoad)
    val beat = Reg(UInt(beatBits bits)) init(0)
    val slotId = RegInit(False)
    val lastA = io.dBus.a.fire && beat === nLoad - 1
    val launch = io.bus.cmd.fire && isLoad
    when(io.dBus.a.fire) {
        address := address + xlen/8
        if (nLoad > 1) beat := beat + 1
        when(lastA) { issue := False }
    }
    when(launch) {
        issue := True
        address := io.bus.cmd.inputs(0).asUInt.resized
        beat := 0
        slotId := second
        if (p.posted) io.bus.rsp.valid := True
    }
    
    // Tilelink bus defaults
    val mask = B(xlen / 8 bits, default -> True)

    io.dBus.a.opcode  := tilelink.Opcode.A.GET
    io.dBus.a.param   := tilelink.Param.Hint.NO_ALLOCATE_ON_MISS
    io.dBus.a.source  := (slotId ## beat).asUInt.resized
    io.dBus.a.data    := 0
    io.dBus.a.address := address
    io.dBus.a.mask    := mask
    io.dBus.a.size    := log2Up(xlen / 8)
    io.dBus.a.corrupt := False
    io.dBus.a.valid   := issue
    io.dBus.d.ready   := loadBusy

    val dSlot = if (p.scoreboard) io.dBus.d.source(beatBits) else False
    val dBeat = io.dBus.d.source.resize(beatBits)
    val dDst = if (p.scoreboard) dSlot.mux(slots(1).dst, slots(0).dst) else slots(0).dst
    when(io.dBus.d.fire) { vectorWrite(dDst, dBeat, io.dBus.d.data) }
    for ((s,i) <- slots.zipWithIndex) {
        when(launch && (if (i == 0) !second else second)) {
            s.busy := True
            s.dst := decode.RS2
            s.seen := 0
        }
        when(io.dBus.d.fire && (if (i == 0) !dSlot else dSlot)) {
            val next = s.seen | UIntToOh(dBeat, nLoad)
            s.seen := next
            when(next.andR) {
                s.busy := False
                if (!p.posted) io.bus.rsp.valid := True
            }
        }
    }

    // A slice is naturally aligned. The packed RHS consumes between 1/8
    // and all of the LHS bit count. Check registered bits only: no dependence
    // on memory read-during-write semantics or TileLink response ordering.
    def arrived(seen: Bits, offset: UInt, bits: Int): Bool = {
        val group = bits max xlen
        val ready = seen.subdivideIn(group/xlen bits).map(_.andR)
        if (ready.length == 1) ready.head else Vec(ready)(offset >> log2Up(group))
    }
    val srcA = dotBusy.mux(rfRead.RS1, decode.RS1)
    val srcB = dotBusy.mux(rfRead.RS2, decode.RS2)
    val operandsReady = slots.map { s =>
        val aHit = s.busy && s.dst === srcA
        val bHit = s.busy && s.dst === srcB
        if (p.chaining) {
            val aOk = arrived(s.seen, rs1_offset, maclen)
            val bOk = config.inc.mux(
                U(maclen/2) -> arrived(s.seen, rs2_offset, maclen/2),
                U(maclen/4) -> arrived(s.seen, rs2_offset, maclen/4),
                U(maclen/8) -> arrived(s.seen, rs2_offset, maclen/8),
                default -> arrived(s.seen, rs2_offset, maclen))
            (!aHit || aOk) && (!bHit || bOk)
        } else if (p.scoreboard) !aHit && !bHit else !s.busy
    }.reduce(_ && _)

    // Keep scalar replies ordered. A DOT holds its read operands until
    // completion (WAR); earlier LOADs continue to run. CONFIG drains the LSU.
    val canDot = if (p.chaining && !p.noWaitCompute) True else operandsReady
    val canLoad = !full && !waw && (!issue || lastA)
    io.bus.cmd.ready := !dotBusy && isLoad.mux(canLoad, isVDot.mux(canDot, !loadBusy))
    io.bus.rsp.outputs(0) := 0
    when(io.bus.cmd.fire && isConfig) {
        io.bus.rsp.valid := True
        config.qa := decode.QA
        config.qb := decode.QB
        rs1_offset := 0
        rs2_offset := 0
        compute.acc := 0
    }
    when(io.bus.cmd.fire && isVDot) {
        if (p.noWaitCompute) compute.sel := True
        if (p.singleCycle) {
            io.bus.rsp.valid := True
            io.bus.rsp.outputs(0) := compute.res.asBits
        } else dotBusy := True
    }
    when(dotBusy) {
        // Do not inject an extra slice while retiring the last pipelined one.
        compute.sel := (if (p.computePipe) operandsReady && !compute.done else operandsReady)
        when(compute.done) {
            io.bus.rsp.valid := True
            io.bus.rsp.outputs(0) := compute.res.asBits
            dotBusy := False
        }
    }
}
