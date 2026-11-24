package vexiiriscv.execute.cvxif

import spinal.core._
import spinal.core.sim._

/** Standalone protocol test: no native RTL/toolchain, explicit runMain required. */
object CvXIfBridgeSim extends App {
  SimConfig.withVerilator.workspaceName("CvXIfBridgeSim").compile(new CvXIfBridge(CvXIfBusParameter())).doSim { dut =>
    dut.clockDomain.forkStimulus(10)
    SimTimeout(100000)
    dut.io.cmd.valid #= false
    dut.io.rsp.ready #= false
    dut.io.nativeIdle #= true
    dut.io.faultTval #= 0x80000400L
    dut.io.xif.issue.ready #= false
    dut.io.xif.issueResponse.accept #= false
    dut.io.xif.issueResponse.writeback #= false
    dut.io.xif.issueResponse.dualwrite #= false
    dut.io.xif.issueResponse.dualread #= 0
    dut.io.xif.issueResponse.loadstore #= false
    dut.io.xif.issueResponse.exc #= false
    dut.io.xif.result.valid #= false
    dut.io.xif.result.id #= 0
    dut.io.xif.result.data #= 0
    dut.io.xif.result.rd #= 0
    dut.io.xif.result.we #= false
    dut.io.xif.result.exc #= false
    dut.io.xif.result.exccode #= 0
    dut.io.xif.result.err #= false
    dut.io.xif.result.dbg #= false
    dut.clockDomain.waitSampling(5)
    for (index <- 0 until 32) {
      val reject = index % 5 == 0
      val writes = index % 2 == 0
      val fault = !reject && index % 7 == 0
      val instruction = 0x02000057L + (index << 7)
      dut.io.cmd.instr #= instruction
      dut.io.cmd.mode #= 3
      dut.io.cmd.rs(0) #= 0x12340000L + index
      dut.io.cmd.rs(1) #= 0x56780000L + index
      dut.io.cmd.rsValid #= 3
      dut.io.cmd.writesRd #= writes
      dut.io.cmd.valid #= true
      dut.clockDomain.waitSamplingWhere(dut.io.cmd.ready.toBoolean)
      dut.io.cmd.valid #= false
      dut.io.nativeIdle #= false
      dut.clockDomain.waitSamplingWhere(dut.io.xif.issue.valid.toBoolean)
      for (_ <- 0 until 3) {
        assert(dut.io.xif.issue.instr.toLong == instruction)
        assert(dut.io.xif.issue.id.toInt == (index & 7))
        assert(!dut.io.xif.commit.valid.toBoolean)
        dut.clockDomain.waitSampling()
      }
      dut.io.xif.issueResponse.accept #= !reject
      dut.io.xif.issueResponse.writeback #= writes
      dut.io.xif.issue.ready #= true
      dut.clockDomain.waitSampling()
      dut.io.xif.issue.ready #= false
      if (!reject) {
        sleep(1)
        assert(dut.io.xif.commit.valid.toBoolean)
        assert(dut.io.xif.commit.id.toInt == (index & 7))
        assert(!dut.io.xif.commit.kill.toBoolean)
        dut.clockDomain.waitSampling()
        dut.io.xif.result.id #= (index & 7)
        dut.io.xif.result.data #= (0xabcdef00L + index)
        dut.io.xif.result.rd #= index
        dut.io.xif.result.we #= writes
        dut.io.xif.result.exc #= fault
        dut.io.xif.result.exccode #= (if (fault) 5 else 0)
        dut.io.xif.result.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.xif.result.ready.toBoolean)
        dut.io.xif.result.valid #= false
        // Early empty/scalar results must not complete before actual drain.
        for (_ <- 0 until 4) {
          dut.clockDomain.waitSampling()
          assert(!dut.io.rsp.valid.toBoolean)
          assert(!dut.io.xif.commit.valid.toBoolean)
        }
      }
      dut.io.nativeIdle #= true
      dut.clockDomain.waitSamplingWhere(dut.io.rsp.valid.toBoolean)
      for (_ <- 0 until 3) {
        assert(dut.io.rsp.accepted.toBoolean == !reject)
        if (!reject) {
          assert(dut.io.rsp.result.data.toLong == 0xabcdef00L + index)
          assert(dut.io.rsp.result.exc.toBoolean == fault)
          assert(dut.io.rsp.tval.toLong == 0x80000400L)
        }
        assert(!dut.io.xif.commit.valid.toBoolean)
        dut.clockDomain.waitSampling()
      }
      dut.io.rsp.ready #= true
      dut.clockDomain.waitSampling()
      dut.io.rsp.ready #= false
    }
    println("CVXIF_BRIDGE_SIM PASS transactions=32 rejects=7 id_wraps=4")
  }
}
