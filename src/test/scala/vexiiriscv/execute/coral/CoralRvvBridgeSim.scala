package vexiiriscv.execute.coral

import spinal.core._
import spinal.core.sim._

/** Standalone native bridge test: no scalar CPU, CRT or instruction simulator. */
object CoralRvvBridgeSim extends App {
  SimConfig.withVerilator.withConfig(SpinalConfig(defaultConfigForClockDomains =
    ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)))
    .addSimulatorFlag("-Wno-fatal")
    .addSimulatorFlag("-DVLEN_128")
    .addSimulatorFlag("-I" + CoralRvvCore.rtlIncludeDirectory())
    .compile(new CoralRvvBridge()).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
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
      dut.io.memory.rsp.data #= 0
      dut.io.memory.rsp.error #= false
      dut.clockDomain.waitSampling(5)
      SimTimeout(200000)
      var saturations = 0
      dut.clockDomain.onSamplings {
        if (dut.io.saturation.valid.toBoolean && dut.io.saturation.payload.toBoolean) saturations += 1
      }

      var cmdCount = 0
      def command(insn: Long, rs1: Long = 0, rs2: Long = 0,
                  scalar: Boolean = false, expected: Long = 0,
                  illegal: Boolean = false): Unit = {
        cmdCount += 1
        println(s"CORAL_RVV_BRIDGE_SMOKE step=$cmdCount insn=0x${insn}%08x")
        dut.io.host.cmd.instruction #= insn
        dut.io.host.cmd.rs1 #= rs1
        dut.io.host.cmd.rs2 #= rs2
        dut.io.host.cmd.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.host.cmd.ready.toBoolean)
        dut.io.host.cmd.valid #= false
        dut.clockDomain.waitSamplingWhere(dut.io.host.rsp.valid.toBoolean)
        assert(dut.io.host.rsp.illegal.toBoolean == illegal)
        if (!illegal) {
          assert(dut.io.host.rsp.scalarWrite.toBoolean == scalar)
          if (scalar) assert(dut.io.host.rsp.scalarData.toBigInt == BigInt(expected))
        }
        def response = (dut.io.host.rsp.scalarWrite.toBoolean,
          dut.io.host.rsp.scalarData.toBigInt, dut.io.host.rsp.illegal.toBoolean)
        val held = response
        dut.clockDomain.waitSampling(3)
        assert(dut.io.host.rsp.valid.toBoolean)
        assert(response == held)
        dut.io.host.rsp.ready #= true
        dut.clockDomain.waitSampling()
        dut.io.host.rsp.ready #= false
        dut.clockDomain.waitSampling()
      }
      // Arithmetic under reset vill must report an illegal instruction.
      command(0x02000457L, illegal = true) // vadd.vv v8,v0,v0
      command(0xcd0272d7L, scalar = true, expected = 4) // vsetivli x5,4,e32,m1,ta,ma
      assert(dut.io.config.vl.toInt == 4)
      command(0x5e02c457L, rs1 = 7) // vmv.v.x v8,x5
      command(0x5e02c4d7L, rs1 = 3) // vmv.v.x v9,x5
      command(0x02848457L) // vadd.vv v8,v8,v9
      command(0x428022d7L, scalar = true, expected = 10) // vmv.x.s x5,v8
      // Configuration results are still acknowledged when architectural rd=x0.
      command(0xcd027057L, scalar = true, expected = 4)
      for (bit <- 28 to 29) {
        command(0xcd0272d7L | (1L << bit), scalar = true, expected = 0)
        assert(dut.io.config.vtype.toBigInt == BigInt("80000000", 16))
        command(0xcd0272d7L, scalar = true, expected = 4)
      }
      command(0x8002f2d7L, rs1 = 4, rs2 = 0x80000010L, scalar = true, expected = 0)
      assert(dut.io.config.vtype.toBigInt == BigInt("80000000", 16))
      command(0xcd1272d7L, scalar = true, expected = 4) // architectural LMUL2
      command(0x5e02c4d7L, rs1 = 1, illegal = true) // odd vd even with reduced LMUL
      command(0x02848457L, illegal = true) // odd vs1=v9
      command(0xcd0272d7L, scalar = true, expected = 4)
      command(0x00848057L, illegal = true) // masked arithmetic destination v0
      command(0xcc0272d7L, scalar = true, expected = 4) // e8,m1
      command(0x5e02c457L, rs1 = 120)
      command(0x5e02c4d7L, rs1 = 20)
      val beforeSaturation = saturations
      command(0x86848457L) // vsadd.vv v8,v8,v9
      command(0x428022d7L, scalar = true, expected = 127)
      assert(saturations > beforeSaturation, "Missing retire-qualified saturation event")
      // GCC may allocate an unaligned single-register reduction seed under m4.
      // [24:20] is the full source group; [19:15] is one seed register.
      command(0xcd2872d7L, scalar = true, expected = 16) // e32,m4,vl16
      command(0x5e02c457L, rs1 = 1) // sixteen 1s in v8..v11
      command(0x4202eb57L, rs1 = 3) // vmv.s.x v22,x5, seed 3 (not m4 aligned)
      command(0x028b2457L) // vredsum.vs v8,v8,v22, destination overlaps source
      command(0x428022d7L, scalar = true, expected = 19) // x5 need not be m4 aligned
      command(0x02ab2457L, illegal = true) // source v10 is not m4 aligned
      command(0x429022d7L, scalar = true, expected = 1) // vmv.x.s x5,v9: odd single source
      command(0x4202ebd7L, rs1 = 7) // vmv.s.x v23,x5: odd single destination
      command(0x437022d7L, scalar = true, expected = 7) // vmv.x.s x5,v23
      command(0x437822d7L, scalar = true, expected = 3) // vcpop.m x5,v23: three bits
      command(0x4378a2d7L, scalar = true, expected = 0) // vfirst.m x5,v23: first bit 0
      // Overlap and attribution: the 4-entry accept queue keeps several commands
      // in flight and completes them strictly in accept order, so responses must
      // land on the right entries. Three back-to-back accepts guarantee overlap
      // (accept is 1/cycle, completion is never faster than the issue engine).
      // The trap attribution path itself cannot be provoked through this port:
      // the legality gate rejects exactly what the native frontend would trap
      // on (the vill trap), so it needs a fault-injection sim of its own.
      def fire(insn: Long, rs1: Long = 0): Unit = {
        dut.io.host.cmd.instruction #= insn
        dut.io.host.cmd.rs1 #= rs1
        dut.io.host.cmd.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.host.cmd.ready.toBoolean)
        dut.io.host.cmd.valid #= false
      }
      def takeResponse(): (Boolean, Boolean, BigInt) = {
        dut.clockDomain.waitSamplingWhere(dut.io.host.rsp.valid.toBoolean)
        val response = (dut.io.host.rsp.illegal.toBoolean,
          dut.io.host.rsp.scalarWrite.toBoolean, dut.io.host.rsp.scalarData.toBigInt)
        dut.io.host.rsp.ready #= true
        dut.clockDomain.waitSampling()
        dut.io.host.rsp.ready #= false
        dut.clockDomain.waitSampling()
        response
      }
      fire(0xcd0272d7L, rs1 = 4) // vsetivli x5,4,e32,m1,ta,ma
      fire(0x5e02c457L, rs1 = 7) // vmv.v.x v8,x5 (early class)
      fire(0x428022d7L)          // vmv.x.s x5,v8 (scalar writeback)
      val overlappingFirst = takeResponse()
      assert(!overlappingFirst._1 && overlappingFirst._2 && overlappingFirst._3 == 4,
        s"overlapping response 1 must be the vsetivli scalar write, got $overlappingFirst")
      val overlappingSecond = takeResponse()
      assert(!overlappingSecond._1 && !overlappingSecond._2,
        s"overlapping response 2 must be the early arithmetic, got $overlappingSecond")
      val overlappingThird = takeResponse()
      assert(!overlappingThird._1 && overlappingThird._2 && overlappingThird._3 == 7,
        s"overlapping response 3 must be the vmv.x.s scalar write, got $overlappingThird")
      println("CORAL_RVV_BRIDGE_SMOKE PASS")
    }
}
