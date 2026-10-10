package vexiiriscv.execute.coral

import org.scalatest.funsuite.AnyFunSuite
import vexiiriscv.riscv._

class CoralRvvInstructionsSpec extends AnyFunSuite {
  import CoralRvvInstructions._

  test("initial instruction masks are pairwise disjoint") {
    for (a <- supportedDescriptions; b <- supportedDescriptions if a.name < b.name)
      assert(!a.overlaps(b), s"${a.name} overlaps ${b.name}")
  }

  test("vector register fields do not create integer register dependencies") {
    assert(VADD_VV.resources.filter(_.isInstanceOf[RfResource]).isEmpty)
    assert(VMV_V_X.resources.filter(_.isInstanceOf[RfResource]) == Seq(IntRegFile -> RS1))
    assert(VMV_X_S.resources.filter(_.isInstanceOf[RfResource]) == Seq(IntRegFile -> RD))
    assert(VSETIVLI.resources.filter(_.isInstanceOf[RfResource]) == Seq(IntRegFile -> RD))
    assert(VSETVL.resources.contains(IntRegFile -> RS2))
  }

  test("vset forms reject reserved encodings rather than broad funct3 decode") {
    val descriptors = configDescriptions
    for (upper <- 0 until 4096) {
      val instruction = (BigInt(upper) << 20) | BigInt(0x7057)
      val matches = descriptors.count(_.matches(instruction))
      val legalForm = (upper & 0x800) == 0 || (upper & 0xc00) == 0xc00 || (upper & 0xfe0) == 0x800
      assert(matches == (if (legalForm) 1 else 0), s"upper=$upper")
    }
  }

  test("reduction seed is single raw 19:15, while raw 24:20 retains LMUL") {
    val reductions = supportedDescriptions.filter(d =>
      d.name.startsWith("vred") || d.name.startsWith("vwredsum"))
    assert(reductions.size == 10)
    reductions.foreach { d =>
      assert(d.vdSingleRegister, d.name)
      assert(!d.vs1SingleRegister, s"${d.name}: raw 24:20 is the LMUL source")
      assert(d.vs2SingleRegister, s"${d.name}: raw 19:15 is the scalar seed")
    }
    val gccWord = BigInt("028b2457", 16) // vredsum.vs v8,v8,v22
    assert(supportedDescriptions.find(_.matches(gccWord)).exists(_.name == "vredsum.vs"))
  }

  test("scalar-result unary instructions read one primary vector register") {
    Seq("vmv.x.s", "vcpop.m", "vfirst.m").foreach { name =>
      val d = supportedDescriptions.find(_.name == name).get
      assert(d.vs1SingleRegister, name)
      assert(d.scalar.scalarRd, name)
    }
    assert(supportedDescriptions.find(_.name == "vmv.s.x").get.vdSingleRegister)
  }

  test("floating vector and vector memory instructions are not enabled by the milestone") {
    for (instruction <- Seq(BigInt("02056007", 16), BigInt("02056027", 16), BigInt("02001057", 16)))
      assert(!supportedDescriptions.exists(_.matches(instruction)))
  }
}
