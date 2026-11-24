package vexiiriscv.execute.cvxif

import spinal.core.{AreaObject, MaskedLiteral}
import vexiiriscv.riscv._

/** Host operand classification, NOT an instruction legality/compliance claim.
  * The native decoder checks funct6/sub-op/config/group legality and can reject.
  * Scalar FP encodings (funct3=001/101, memory widths 010/011) never match.
  */
object Vicuna2Instructions extends AreaObject {
  case class Description(name: String, pattern: String, rs1: Boolean = false,
                         rs2: Boolean = false, rd: Boolean = false) {
    require(pattern.length == 32)
    val value = BigInt(pattern.map(c => if (c == '1') '1' else '0'), 2)
    val mask = BigInt(pattern.map(c => if (c == '-') '0' else '1'), 2)
    val resources: Seq[Resource] =
      (if (rs1) Seq(IntRegFile -> RS1) else Nil) ++
      (if (rs2) Seq(IntRegFile -> RS2) else Nil) ++
      (if (rd) Seq(IntRegFile -> RD) else Nil) ++ Seq(PC_READ)
    val microOp = SingleDecoding(new MaskedLiteral(value, mask, 32), resources)
    microOp.setName(name)
    def matches(instruction: BigInt): Boolean = (instruction & mask) == value
    def overlaps(that: Description): Boolean = ((value ^ that.value) & mask & that.mask) == 0
  }
  private def binary(value: Int, width: Int): String =
    ("0" * width + value.toBinaryString).takeRight(width)
  val config = Seq(
    Description("vsetvli", "0----------------111-----1010111", rs1 = true, rd = true),
    Description("vsetivli", "11---------------111-----1010111", rd = true),
    Description("vsetvl", "1000000----------111-----1010111", rs1 = true, rs2 = true, rd = true))
  val arithmetic = (for (f3 <- Seq(0, 2, 3, 4, 6); f6 <- 0 until 64) yield {
    if (f3 == 2 && f6 == 16) {
      // OPMVV unary: only vmv.x.s, vcpop.m and vfirst.m return an x register.
      (0 until 32).map { sub =>
        Description(s"opmvv_unary_$sub", s"${binary(f6, 6)}------${binary(sub, 5)}${binary(f3, 3)}-----1010111",
          rd = Set(0, 16, 17)(sub))
      }
    } else Seq(Description(s"opv_${f3}_$f6",
      s"${binary(f6, 6)}-----------${binary(f3, 3)}-----1010111", rs1 = f3 == 4 || f3 == 6))
  }).flatten
  val memory = for (store <- Seq(false, true); width <- Seq(0, 5, 6); mop <- 0 until 4) yield {
    Description(s"vector_${if (store) "store" else "load"}_${width}_$mop",
      s"----${binary(mop, 2)}-----------${binary(width, 3)}-----${if (store) "0100111" else "0000111"}",
      rs1 = true, rs2 = mop == 2)
  }
  val descriptions = config ++ arithmetic ++ memory
  val microOps = descriptions.map(_.microOp)
}
