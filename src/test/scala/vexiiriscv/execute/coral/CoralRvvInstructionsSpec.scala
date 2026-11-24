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

  // Mechanical coverage is opcode-level, not proof of every legal operand form.
  // Native execution and negative form checks live in CoralRvvInstructionSetSim.
  test("Coral's integer opcode table has no silently omitted opcodes") {
    val source = scala.io.Source.fromFile("ext/coralnpu/hdl/verilog/rvv/inc/rvv_backend_opcode.svh")
    val lines = try source.getLines().toVector finally source.close()
    val param6 = """\s*parameter\s+([A-Za-z0-9_]+)\s*=\s*6'b([01_]+);.*""".r
    val param5 = """\s*parameter\s+([A-Za-z0-9_]+)\s*=\s*5'b([01_]+);.*""".r
    def value(bits: String): BigInt = BigInt(bits.replace("_", ""), 2)
    val opiStart = lines.indexWhere(_.contains("// OPI* instructions"))
    val opmStart = lines.indexWhere(_.contains("// OPM* instructions"))
    val unaryStart = lines.indexWhere(_.contains("// vwxunary0"))
    assert(opiStart >= 0 && opmStart > opiStart && unaryStart > opmStart)
    def table(from: Int, until: Int) = lines.slice(from, until).collect {
      case param6(name, bits) => name -> value(bits)
    }
    val opi = table(opiStart, opmStart)
    val opm = table(opmStart, unaryStart)
    val selectors = lines.collect { case param5(name, bits) => name -> value(bits) }.toMap
    val opmValues = opm.toMap
    assert(opi.size >= 40 && opm.size >= 40, "Incomplete upstream opcode table")
    def accepts(funct6: BigInt, funct3: Int, vm: Int = 1, code: BigInt = 0,
                inVs2: Boolean = false): Boolean = {
      val word = (funct6 << 26) | (BigInt(vm) << 25) | (BigInt(funct3) << 12) |
        (code << (if (inVs2) 20 else 15)) | BigInt(0x57)
      supportedDescriptions.exists(_.matches(word))
    }
    val parents = Set("VWRXUNARY0", "VXUNARY0", "VMUNARY0")
    for ((table, classes) <- Seq(opi -> Seq(0, 3, 4), opm -> Seq(2, 6));
         (name, funct6) <- table if !parents(name)) {
      assert(classes.exists(c => accepts(funct6, c) || accepts(funct6, c, vm = 0)), name)
    }
    val subOps = Seq(
      ("VMV_X_S", "VWRXUNARY0", 2, false), ("VCPOP", "VWRXUNARY0", 2, false),
      ("VFIRST", "VWRXUNARY0", 2, false), ("VMV_S_X", "VWRXUNARY0", 6, true),
      ("VZEXT_VF4", "VXUNARY0", 2, false), ("VSEXT_VF4", "VXUNARY0", 2, false),
      ("VZEXT_VF2", "VXUNARY0", 2, false), ("VSEXT_VF2", "VXUNARY0", 2, false),
      ("VMSBF", "VMUNARY0", 2, false), ("VMSOF", "VMUNARY0", 2, false),
      ("VMSIF", "VMUNARY0", 2, false), ("VIOTA", "VMUNARY0", 2, false),
      ("VID", "VMUNARY0", 2, false))
    for ((name, parent, funct3, inVs2) <- subOps) {
      assert(selectors.contains(name) && opmValues.contains(parent), name)
      assert(accepts(opmValues(parent), funct3, code = selectors(name), inVs2 = inVs2), name)
    }
  }

  test("floating vector and vector memory instructions are not enabled by the milestone") {
    for (instruction <- Seq(BigInt("02056007", 16), BigInt("02056027", 16), BigInt("02001057", 16)))
      assert(!supportedDescriptions.exists(_.matches(instruction)))
  }
}
