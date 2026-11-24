package vexiiriscv.execute.cvxif

import spinal.core._
import spinal.core.sim._
import spinal.core.fiber.Fiber
import spinal.lib._
import spinal.lib.bus.misc.{AddressMapping, SizeMapping}
import spinal.lib.bus.tilelink.{M2sTransfers, SizeRange}
import spinal.lib.sim.{FlowDriver, StreamMonitor}
import spinal.lib.system.tag.{MemoryTransfers, PmaRegion}
import vexiiriscv.{ParamSimple, VexiiRiscv}
import vexiiriscv.execute.lsu.LsuCachelessPlugin
import vexiiriscv.fetch.FetchCachelessPlugin
import vexiiriscv.misc.PrivilegedPlugin
import scala.collection.mutable
import scala.util.Random

/** WRITE-ONLY DELIVERY: not compiled or simulated by its author.
  * Real CPU + real CvXIfPlugin, synthetic provider, no native vector RTL/ELF.
  * Tests the CURRENT local/draft-shaped profile, NOT standard CV-X-IF compliance.
  * C1 is mandatory: rejected issue handshakes also require exactly one commit.
  * Current CvXIfBridge is expected RED for C1 (it bypasses COMMIT on rejection).
  * --require-kill adds a non-vacuity assertion; current non-speculative host has
  * no kill generator and is expected RED for missing coverage. No fabricated kill.
  * --negative=wrong-id|precommit|duplicate deliberately violates the provider
  * contract and must fail (monitor/RTL assertion), never an expected-error PASS.
  */
object CvXIfConformanceSim extends App {
  val negative = args.find(_.startsWith("--negative=")).map(_.split("=", 2)(1)).getOrElse("")
  require(Set("", "wrong-id", "precommit", "duplicate")(negative))
  val rng = new Random(0x43565849L)
  val boot = 0x80000000L
  val reportAt = boot + 0x2000
  val trapAt = boot + 0x3000
  val doneAt = reportAt + 0x7fc
  val memory = mutable.Map.empty[Long, Int]
  def word(a: Long, v: Long): Unit = for (i <- 0 until 4) memory(a+i) = ((v >>> (8*i)) & 255).toInt
  def read(a: Long, n: Int): BigInt = (0 until n).foldLeft(BigInt(0))((v,i) => v | (BigInt(memory.getOrElse(a+i,0)) << (8*i)))
  var pc = boot
  def emit(v: Long): Unit = { word(pc,v); pc += 4 }
  def lui(rd: Int, v: Long): Unit = emit((v & 0xfffff000L) | (rd << 7) | 0x37)
  def addi(rd: Int, rs: Int, v: Int): Unit = emit(((v.toLong & 0xfff) << 20) | (rs << 15) | (rd << 7) | 0x13)
  def csr(a: Int, f: Int, rd: Int, rs: Int): Unit = emit((a.toLong << 20) | (rs << 15) | (f << 12) | (rd << 7) | 0x73)
  def store(rs: Int, base: Int, offset: Int): Unit = emit(((offset.toLong >> 5) << 25) | (rs << 20) | (base << 15) | (2 << 12) | ((offset & 31) << 7) | 0x23)
  def custom(tag: Int, kind: Int): Long = (tag.toLong << 25) | (2 << 20) | (1 << 15) | (kind << 12) | (5 << 7) | 0x5b
  def value(tag: Int): Long = 0x123L + 0x45L + (tag << 8)
  def faultAddress(tag: Int): Long = 0x80009000L + 4*tag
  val checks = mutable.ArrayBuffer.empty[Long]
  val expectedTraps = mutable.ArrayBuffer.empty[(Long,Long,Long)]
  lui(20,reportAt); lui(21,trapAt); lui(6,boot+0x1000); csr(0x305,1,0,6)
  addi(1,0,0x123); addi(2,0,0x45)
  // Older scalar store response is deliberately delayed by the data responder.
  store(1,20,0x600); emit(0x0ff0000fL) // fence iorw,iorw
  for (tag <- 0 until 42) {
    val kind = tag % 7
    addi(5,0,-1)
    val insn = custom(tag,kind)
    if (Set(2,3,4)(kind)) expectedTraps += ((pc,if(kind==2) 5L else 2L,if(kind==2) faultAddress(tag) else insn))
    emit(insn)
    checks += (if(Set(2,3,4)(kind)) 0xffffffffL else value(tag))
    store(5,20,(checks.size-1)*4)
    if (tag % 7 == 6) emit(0x0ff0000fL)
  }
  // Taken older branch: the prefetched younger custom instruction must not issue.
  emit(0x00000463L) // beq x0,x0,+8
  emit(custom(127,0))
  addi(5,0,1); store(5,20,0x7fc); emit(0x0000006fL)
  pc=boot+0x1000
  csr(0x342,2,28,0); csr(0x341,2,29,0); csr(0x343,2,30,0)
  store(28,21,0); store(29,21,4); store(30,21,8)
  addi(21,21,12); addi(29,29,4); csr(0x341,1,0,29); emit(0x30200073L)

  /** Test-only link stall, not a production-ready modification. Provider sees
    * randomized result.ready. Once presented to the host, permit stays asserted
    * until handshake. Native host first-result ready is not itself randomized.
    */
  class Ports(val h: CvXIfPlugin) extends Area {
    val provider = master(CvXIfBus(h.busParameter))
    val nativeIdle = in Bool()
    val faultTval = in UInt(32 bits) // local fault metadata, NOT inside CvXIfBus
    val permitResult = in Bool()
    val trapValid = out Bool()
    val trapCode = out Bits(6 bits)
    val trapTval = out Bits(32 bits)
    val trapInstruction = out Bits(32 bits)
    val hostResponse = out Bool()
    val hostBusy = out Bool()
    val hostResultReady = out Bool()
    val l = h.logic
    provider.issue.valid := l.xif.issue.valid
    provider.issue.payload := l.xif.issue.payload
    l.xif.issue.ready := provider.issue.ready
    l.xif.issueResponse := provider.issueResponse
    provider.commit.valid := l.xif.commit.valid
    provider.commit.payload := l.xif.commit.payload
    l.xif.result.valid := provider.result.valid && permitResult
    l.xif.result.payload := provider.result.payload
    provider.result.ready := l.xif.result.ready && permitResult
    l.nativeIdle := nativeIdle
    l.faultTval := faultTval
    // Existing generic pre-issue legality hook, test-only function 4.
    l.preIssueIllegal := l.bridge.io.cmd.instr(14 downto 12) === B(4,3 bits)
    trapValid := l.trap.valid
    trapCode := l.trap.code.asBits.resized
    trapTval := l.trap.tval.resized
    trapInstruction := l.bridge.io.cmd.instr
    hostResponse := l.bridge.io.rsp.valid
    hostBusy := l.bridge.io.busy
    hostResultReady := l.xif.result.ready
    require(provider.elements.map(_._1).toSet == Set("issue","issueResponse","commit","result"),
      "G1: generic local bus must not silently acquire CSR/fault sidebands")
    require(!provider.commit.elements.exists(_._1 == "ready"), "B0: commit has no ready/backpressure")
  }
  val p = new ParamSimple
  p.withCvXIf = true
  p.withVicuna2 = false
  p.disableMmu = true
  p.fetchL1Enable = false
  p.lsuL1Enable = false
  p.resetVector = boot
  var ports: Ports = null
  SimConfig.withVerilator.workspaceName("CvXIfConformanceSim")
    .withConfig(SpinalConfig(defaultConfigForClockDomains=ClockDomainConfig(resetKind=SYNC)))
    .compile {
      val plugins=p.plugins()
      val regions=mutable.ArrayBuffer[PmaRegion](new PmaRegion {
        override def mapping: AddressMapping=SizeMapping(boot,0x10000L)
        override def transfers: MemoryTransfers=M2sTransfers(get=SizeRange.all,putFull=SizeRange.all)
        override def isMain=true
        override def isExecutable=true
      })
      plugins.foreach {
        case f: FetchCachelessPlugin => f.regions.load(regions)
        case l: LsuCachelessPlugin => l.regions.load(regions)
        case _ =>
      }
      val host=plugins.collect {case x: CvXIfPlugin => x}
      require(host.size==1 && host.head.getClass==classOf[CvXIfPlugin], "must test the generic plugin, no native provider")
      host.head.externalBus=false
      val cpu=VexiiRiscv(plugins)
      cpu.rework { Fiber build new Area { ports=new Ports(host.head) } }
      cpu
    }.doSim { dut =>
      SimTimeout(3000000)
      val cd=dut.clockDomain
      val priv=dut.host[PrivilegedPlugin].logic
      priv.rdtime #= 0
      priv.harts.foreach(h => {h.int.m.timer #= false;h.int.m.software #= false;h.int.m.external #= false})
      val x=ports.provider
      ports.nativeIdle #= true;ports.faultTval #= 0;ports.permitResult #= false
      x.issue.ready #= false
      x.issueResponse.accept #= false;x.issueResponse.writeback #= false
      x.issueResponse.dualwrite #= false;x.issueResponse.dualread #= 0
      x.issueResponse.loadstore #= false;x.issueResponse.exc #= false
      x.result.valid #= false;x.result.id #= 0;x.result.data #= 0;x.result.rd #= 0
      x.result.we #= false;x.result.exc #= false;x.result.exccode #= 0;x.result.err #= false;x.result.dbg #= false
      cd.forkStimulus(10)
      val fetch=dut.host[FetchCachelessPlugin].logic.bus
      val fq=mutable.Queue.empty[(Long,Int)]
      fetch.cmd.ready #= true
      StreamMonitor(fetch.cmd,cd)(r => fq.enqueue((r.address.toLong,r.id.toInt)))
      FlowDriver(fetch.rsp,cd) { r =>
        val yes=fq.nonEmpty
        if(yes) {val(a,id)=fq.dequeue();r.word #= read(a,r.p.dataWidth/8);r.id #= id;r.error #= false}
        yes
      }.setFactor(1.0f)
      val data=dut.host[LsuCachelessPlugin].getLsuCachelessBus()
      case class Access(a:Long,id:Int,w:Boolean,v:BigInt,mask:BigInt,due:Long)
      val dq=mutable.Queue.empty[Access]
      var cycles=0L;var finished=false;var pendingStores=0
      data.cmd.ready #= true
      StreamMonitor(data.cmd,cd) {r =>
        if(r.write.toBoolean) pendingStores+=1
        dq.enqueue(Access(r.address.toLong,r.id.toInt,r.write.toBoolean,r.data.toBigInt,r.mask.toBigInt,cycles+11))
      }
      FlowDriver(data.rsp,cd) {r =>
        val yes=dq.nonEmpty && dq.front.due<=cycles
        if(yes) {
          val a=dq.dequeue();val n=r.p.dataWidth/8;val aligned=a.a & ~(n.toLong-1)
          if(a.w) {
            for(i <- 0 until n if a.mask.testBit(i)) memory(aligned+i)=((a.v>>(8*i))&255).toInt
            pendingStores-=1
            if(a.a==doneAt) finished=true
          }
          r.data #= read(aligned,n);r.id #= a.id;r.error #= false
          if(r.scMiss!=null) r.scMiss #= false
        }
        yes
      }.setFactor(1.0f)
      case class Tx(id:Int,instr:Long,tag:Int,kind:Int,accepted:Boolean,issueCycle:Long,
                    var commits:Int=0,var commitCycle:Long = -1,var killed:Boolean=false,var results:Int=0)
      val ledger=mutable.ArrayBuffer.empty[Tx]
      var current:Option[Tx]=None
      var issueWait=0;var drain=0;var heldResult=false;var permitHeld=false;var resultWait=0
      var issueHeld:Option[(Int,Long,BigInt,BigInt)]=None
      var resultHeld:Option[(Int,BigInt,Int,Boolean,Boolean,BigInt)]=None
      var resultStalls=0;var kills=0;var nextCycleCommits=0;var sameCycleResults=0;var traps=0
      while(!finished && cycles<200000) {
        cd.waitFallingEdge();sleep(1)
        val issueValid=x.issue.valid.toBoolean
        val insn=if(issueValid) x.issue.instr.toLong else 0L
        val kind=((insn>>>12)&7).toInt;val tag=(insn>>>25).toInt
        x.issue.ready #= issueValid && issueWait>=2+(tag%3)
        x.issueResponse.accept #= (kind!=3)
        x.issueResponse.writeback #= (kind!=3)
        x.issueResponse.exc #= (kind==2)
        val commitNow=x.commit.valid.toBoolean
        val mayReturn=current.exists(t => t.accepted && !t.killed && t.results==0 &&
          (t.commits==1 || (commitNow && x.commit.id.toInt==t.id && !x.commit.kill.toBoolean)))
        val earliest=current.exists(_.kind==6) && commitNow
        if(mayReturn && (earliest || current.exists(t => cycles>=t.commitCycle+4))) heldResult=true
        if(negative=="precommit" && issueValid && issueWait==1) heldResult=true
        if(negative=="duplicate" && current.exists(_.results==1)) heldResult=true
        if(heldResult && negative.nonEmpty) permitHeld=true // expose malformed packet to the real host link
        if(heldResult && !permitHeld && (earliest || resultWait>=8 || (resultWait>=2 && rng.nextBoolean()))) permitHeld=true
        ports.permitResult #= permitHeld
        x.result.valid #= heldResult
        val t=current
        x.result.id #= t.map(q => (if(negative=="wrong-id") q.id^1 else q.id).toLong).getOrElse(x.issue.id.toLong)
        x.result.rd #= 5
        x.result.data #= t.map(q => value(q.tag)).getOrElse(0L)
        x.result.we #= t.exists(_.kind!=2)
        x.result.exc #= t.exists(_.kind==2)
        x.result.exccode #= (if(t.exists(_.kind==2)) 5 else 0)
        // Deliberately stale non-error tval: it must never override a later trap.
        ports.faultTval #= t.map(q => if(q.kind==2) faultAddress(q.tag) else 0xdead0000L+q.tag).getOrElse(0xdeadbeefL)
        ports.nativeIdle #= (current.forall(q => !q.accepted || q.killed || q.results==1) && drain==0)
        sleep(1)
        issueHeld.foreach { old =>
          assert(issueValid && (x.issue.id.toInt,x.issue.instr.toLong,x.issue.rs(0).toBigInt,x.issue.rs(1).toBigInt)==old,"A2: issue lost/changed while stalled")
        }
        issueHeld=if(issueValid && !x.issue.ready.toBoolean) Some((x.issue.id.toInt,insn,x.issue.rs(0).toBigInt,x.issue.rs(1).toBigInt)) else None
        val packet=(x.result.id.toInt,x.result.data.toBigInt,x.result.rd.toInt,x.result.we.toBoolean,x.result.exc.toBoolean,x.result.exccode.toBigInt)
        resultHeld.foreach(old => assert(heldResult && packet==old,"C3: provider result changed/lost under ready backpressure"))
        resultHeld=if(heldResult && !x.result.ready.toBoolean) Some(packet) else None
        val issueFire=issueValid && x.issue.ready.toBoolean
        val resultFire=heldResult && x.result.ready.toBoolean
        if(issueFire) {
          assert(current.forall(q => !q.accepted || q.killed || q.results==1),"A1: more than one outstanding accepted issue")
          assert(pendingStores==0,"E3: issue bypassed older scalar memory drain")
          assert(tag!=127 && kind!=4,"E1: flushed/pre-issue-illegal instruction reached provider")
          assert(x.issue.mode.toInt==3 && x.issue.rsValid.toInt==3,"A3: machine/two-inline-operand profile mismatch")
          assert(x.issue.rs(0).toLong==0x123 && x.issue.rs(1).toLong==0x45,"A3: operand values wrong")
          val q=Tx(x.issue.id.toInt,insn,tag,kind,kind!=3,cycles)
          ledger+=q;current=Some(q);issueWait=0
        } else if(issueValid) issueWait+=1 else issueWait=0
        if(commitNow) {
          val q=current.getOrElse(throw new AssertionError("B1: commit without issue"))
          assert(x.commit.id.toInt==q.id && cycles>=q.issueCycle,"B1: commit ownership/order")
          q.commits+=1;assert(q.commits==1,"B2: duplicate commit pulse")
          q.commitCycle=cycles;q.killed=x.commit.kill.toBoolean
          if(q.commitCycle==q.issueCycle+1) nextCycleCommits+=1
          if(q.killed) {if(q.accepted) kills+=1;heldResult=false;permitHeld=false}
        }
        if(heldResult) {
          val q=current.getOrElse(throw new AssertionError("F1: unowned provider result"))
          assert(q.accepted && q.commits==1 && !q.killed,"F1: rejected/precommit/killed result")
          assert(packet._1==q.id,"C2: wrong result ID")
          assert(q.results==0,"F2: duplicate result valid")
          if(!x.result.ready.toBoolean) {resultStalls+=1;resultWait+=1}
        }
        if(resultFire) {
          val q=current.get;q.results+=1
          if(commitNow) sameCycleResults+=1
          heldResult=false;permitHeld=false;resultWait=0;drain=6
        }
        if(ports.trapValid.toBoolean) {
          val w=ports.trapInstruction.toLong;val k=((w>>>12)&7).toInt;val n=(w>>>25).toInt
          assert(Set(2,3,4)(k),"D1: non-error instruction raised/overrode trap")
          assert(ports.trapCode.toInt==(if(k==2)5 else 2),"D2: exc/exccode propagation")
          assert(ports.trapTval.toLong==(if(k==2)faultAddress(n) else w),"D3: stale fault tval override")
          traps+=1
        }
        if(current.exists(q => q.results==1) && drain>0)
          assert(!ports.hostResponse.toBoolean,"E2: response released before native drain")
        cd.waitSampling();cycles+=1
        if(drain>0) drain-=1
      }
      assert(finished,"T0: CPU/provider did not finish within bounded simulation")
      assert(read(doneAt,4)==1,"T1: architectural completion marker")
      ledger.zipWithIndex.foreach {case(q,i) => assert(q.id==(i & 7),s"A4: serialized ID wrap at issue $i")}
      for((want,i) <- checks.zipWithIndex) assert(read(reportAt+i*4,4)==BigInt(want),s"architectural writeback check $i")
      for(((at,cause,tval),i) <- expectedTraps.zipWithIndex) {
        assert(read(trapAt+i*12,4)==BigInt(cause),s"trap $i cause")
        assert(read(trapAt+i*12+4,4)==BigInt(at),s"trap $i precise PC")
        assert(read(trapAt+i*12+8,4)==BigInt(tval),s"trap $i tval")
      }
      assert(read(trapAt+expectedTraps.size*12,12)==0,"D4: unexpected extra trap")
      assert(ledger.size==36 && ledger.count(_.accepted)==30,"coverage: 42 ops minus 6 pre-issue rejections, 6 provider rejects")
      for(q <- ledger) {
        if(q.accepted) assert(q.commits==1,"B3: accepted instruction not committed exactly once")
        assert(q.results==(if(q.accepted && !q.killed)1 else 0),"C4: missing/extra/rejected/killed result")
      }
      assert(resultStalls>0 && nextCycleCommits>0 && sameCycleResults>0,"coverage: ready stalls/next-cycle commit/same-cycle commit-result")
      println(s"CVXIF_LOCAL_PROFILE_OBSERVED issues=${ledger.size} accepted=30 result_stalls=$resultStalls next_cycle_commits=$nextCycleCommits same_cycle_results=$sameCycleResults kills=$kills traps=$traps; NOT_STANDARD_COMPLIANCE")
      if(args.contains("--require-kill")) assert(kills>0,"K0 KNOWN_HOST_GAP: no accepted instruction commit_kill exercised; cannot claim kill/flush conformance")
      // Mandatory C1, intentionally LAST so positive checks can be diagnosed.
      // No deadline stronger than the draft: the entire test has drained before
      // checking every transaction. Current reject -> RESPONSE produces RED.
      for(q <- ledger) assert(q.commits==1,
        s"C1: every issue including reject requires exactly one commit; id=${q.id} tag=${q.tag} accept=${q.accepted} commits=${q.commits}")
      println("CVXIF_LOCAL_PROFILE_INVARIANTS PASS C1_INCLUDED; standard_conformance=NOT_ESTABLISHED")
    }
}
