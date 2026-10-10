package vexiiriscv.execute.coral

import org.scalatest.funsuite.AnyFunSuite
import java.io.File
import scala.io.Source

/** Mechanical cross-check of the enabled instruction set against Coral's own
  * opcode table, so "every instruction the ARI decoder implements" is enumerated
  * from the RTL rather than asserted from memory.
  *
  * Source of truth: `coralnpu/hdl/verilog/rvv/inc/rvv_backend.svh`, the same file
  * `rvv_backend_decode_unit_ari.sv` switches on. Every `parameter NAME = 6'b...`
  * under the OPI banner must be matched by a description under one of the OPI
  * funct3 classes (OPIVV/OPIVX/OPIVI), every OPM entry under OPMVV/OPMVX, and
  * every 5-bit `vm*unary0` sub-opcode under its parent funct6 with the code in the
  * field Coral documents for it.
  *
  * Scope, stated honestly: this proves every Coral ARI opcode has at least one
  * enabled form. It does not prove every *form* of every opcode is enabled, because
  * deciding which funct3 classes Coral accepts for a given opcode would mean
  * parsing the decoder's nested case structure, which is not reliable enough to
  * gate on. Per-form legality is covered instead by the negative cases in
  * `CoralRvvInstructionSetSim`.
  *
  * Anything unmatched must appear in `deliberatelyUnsupported` with a reason; the
  * spec also fails if a listed name becomes supported, so the list cannot rot.
  */
class CoralRvvDecodeCoverageSpec extends AnyFunSuite {
  private val rvvRoot = new File("coralnpu/hdl/verilog/rvv").getCanonicalFile
  private val header = rvvRoot.toPath.resolve("inc/rvv_backend.svh").toFile
  require(header.isFile, s"Coral RVV header not found at $header")

  private val lines = Source.fromFile(header).getLines().toVector
  private val param6 = """\s*parameter\s+([A-Za-z0-9_]+)\s*=\s*6'b([01_]+);.*""".r
  private val param5 = """\s*parameter\s+([A-Za-z0-9_]+)\s*=\s*5'b([01_]+);.*""".r
  private def value(bits: String): BigInt = BigInt(bits.replace("_", ""), 2)
  private def bin6(v: Int): String = v.toBinaryString.reverse.padTo(6, '0').reverse

  /** The OPI and OPM tables are each introduced by a banner, so the same 6-bit
    * value legitimately appears in both (`VADD` and `VREDSUM` are both 000000).
    */
  private val opiStart = lines.indexWhere(_.contains("// OPI* instructions"))
  private val opmStart = lines.indexWhere(_.contains("// OPM* instructions"))
  require(opiStart >= 0 && opmStart > opiStart, "Coral RVV opcode banners not found")

  private def table(from: Int, until: Int): Seq[(String, BigInt)] =
    lines.slice(from, until).flatMap { case param6(n, b) => Some(n -> value(b)); case _ => None }

  private val opiTable = table(opiStart, opmStart)
  private val opmTable = table(opmStart, lines.indexWhere(_.contains("// vwxunary0")))
  private val opmValues: Map[String, BigInt] = opmTable.toMap

  private val fiveBit: Map[String, BigInt] = lines.flatMap {
    case param5(n, b) => Some(n -> value(b))
    case _ => None
  }.toMap

  /** `vmv.s.x` is the odd one out: Coral documents its selector as living in the
    * vs2 field because the OPMVX form has no vs1 operand.
    */
  private case class SubOp(name: String, parent: String, funct3: Int, codeInVs2: Boolean)
  private val subOps = Seq(
    SubOp("VMV_X_S", "VWXUNARY0", 2, codeInVs2 = false),
    SubOp("VCPOP", "VWXUNARY0", 2, codeInVs2 = false),
    SubOp("VFIRST", "VWXUNARY0", 2, codeInVs2 = false),
    SubOp("VMV_S_X", "VWXUNARY0", 6, codeInVs2 = true),
    SubOp("VZEXT_VF4", "VXUNARY0", 2, codeInVs2 = false),
    SubOp("VSEXT_VF4", "VXUNARY0", 2, codeInVs2 = false),
    SubOp("VZEXT_VF2", "VXUNARY0", 2, codeInVs2 = false),
    SubOp("VSEXT_VF2", "VXUNARY0", 2, codeInVs2 = false),
    SubOp("VMSBF", "VMUNARY0", 2, codeInVs2 = false),
    SubOp("VMSOF", "VMUNARY0", 2, codeInVs2 = false),
    SubOp("VMSIF", "VMUNARY0", 2, codeInVs2 = false),
    SubOp("VIOTA", "VMUNARY0", 2, codeInVs2 = false),
    SubOp("VID", "VMUNARY0", 2, codeInVs2 = false)
  )

  private val descriptions = CoralRvvInstructions.supportedDescriptions
  private def matches(encoding: BigInt): Boolean = descriptions.exists(_.matches(encoding))

  /** funct6 in bits 31:26, vm = 1, operand fields free, funct3 = the class, and
    * the shared OP-V opcode.
    */
  private def ariEncoding(funct6: BigInt, funct3: Int, code: BigInt = 0,
                          codeInVs2: Boolean = false, vm: Int = 1): BigInt = {
    val base = (funct6 << 26) | (BigInt(vm) << 25) | (BigInt(funct3) << 12) | BigInt(0x57)
    if (codeInVs2) base | (code << 20) else base | (code << 15)
  }

  private val opiClasses = Seq(0, 3, 4) // OPIVV, OPIVI, OPIVX
  private val opmClasses = Seq(2, 6)    // OPMVV, OPMVX

  private def subOpEncoding(spec: SubOp): BigInt =
    ariEncoding(opmValues(spec.parent), spec.funct3, fiveBit(spec.name), spec.codeInVs2)

  /** The carry/borrow forms only exist with vm = 0 (v0 supplies the carry), so both
    * vm values are tried.
    */
  private def covered(funct6: BigInt, classes: Seq[Int]): Boolean =
    classes.exists(c =>
      matches(ariEncoding(funct6, c, vm = 1)) || matches(ariEncoding(funct6, c, vm = 0)))

  /** `vwxunary0` / `vxunary0` / `vmxunary0` are selectors, not instructions: their
    * only valid encodings carry a sub-opcode in vs1 (or vs2), which the sub-op
    * checks below cover, so they are not checked as standalone opcodes.
    */
  private val selectorParents = Set("VWXUNARY0", "VXUNARY0", "VMUNARY0")

  /** Encodings this port deliberately does not accept. Each entry needs a reason;
    * the second test fails if one of them becomes supported and the list rots.
    */
  private val deliberatelyUnsupported: Map[String, String] = Map.empty

  private def isCovered(name: String): Boolean =
    opiTable.find(_._1 == name).exists { case (_, v) => covered(v, opiClasses) } ||
      opmTable.find(_._1 == name).exists { case (_, v) => covered(v, opmClasses) } ||
      subOps.find(_.name == name).exists(s => matches(subOpEncoding(s)))

  test("the Coral opcode table was parsed") {
    assert(opiTable.size >= 40, s"only ${opiTable.size} OPI opcodes parsed")
    assert(opmTable.size >= 40, s"only ${opmTable.size} OPM opcodes parsed")
    assert(subOps.forall(s => fiveBit.contains(s.name) && opmValues.contains(s.parent)))
  }

  test("every Coral ARI opcode has at least one enabled form") {
    val missing = scala.collection.mutable.ArrayBuffer.empty[String]

    for ((name, funct6) <- opiTable) {
      if (!covered(funct6, opiClasses) && !deliberatelyUnsupported.contains(name)) {
        missing += f"OPI $name%-14s 6'b${bin6(funct6.toInt)}"
      }
    }
    for ((name, funct6) <- opmTable if !selectorParents.contains(name)) {
      if (!covered(funct6, opmClasses) && !deliberatelyUnsupported.contains(name)) {
        missing += f"OPM $name%-14s 6'b${bin6(funct6.toInt)}"
      }
    }
    for (spec <- subOps) {
      if (!matches(subOpEncoding(spec)) && !deliberatelyUnsupported.contains(spec.name)) {
        missing += f"SUB ${spec.name}%-14s ${spec.parent}%s code ${fiveBit(spec.name).toInt}%02d"
      }
    }

    assert(missing.isEmpty,
      s"${missing.size} Coral ARI opcodes have no enabled description:\n  " +
        missing.mkString("\n  "))
  }

  test("the exclusion list is valid, current and expected to stay empty") {
    // The list is empty today because every Coral ARI opcode has an enabled form
    // (checked above), so this spec claims full coverage with zero exclusions.
    // Pin that claim: an empty list can otherwise never fail and silently absorb
    // a coverage gap. Adding an exclusion is a deliberate act that must show up
    // in review, together with the entry checks below (real opcode, real reason,
    // genuinely still unsupported).
    assert(deliberatelyUnsupported.isEmpty,
      "new exclusions added, update this expectation and justify them in review: " +
        deliberatelyUnsupported.keys.mkString(", "))
    val known = opiTable.map(_._1).toSet ++ opmTable.map(_._1).toSet ++ subOps.map(_.name)
    for ((name, reason) <- deliberatelyUnsupported) {
      assert(known.contains(name), s"$name is not a parsed Coral ARI opcode: $reason")
      assert(reason.trim.nonEmpty, s"$name is excluded without a reason")
      assert(!isCovered(name), s"$name is now supported but still excluded: $reason")
    }
  }
}
