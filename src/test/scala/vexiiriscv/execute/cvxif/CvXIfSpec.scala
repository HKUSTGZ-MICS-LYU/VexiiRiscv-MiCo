package vexiiriscv.execute.cvxif

import org.scalatest.funsuite.AnyFunSuite

class CvXIfSpec extends AnyFunSuite {
  test("legacy profile rejects unimplemented register widths/counts") {
    intercept[IllegalArgumentException](CvXIfBusParameter(xlen = 64))
    intercept[IllegalArgumentException](CvXIfBusParameter(sourceCount = 3))
    intercept[IllegalArgumentException](CvXIfBusParameter(idWidth = 0))
  }
  test("host encoding masks are disjoint") {
    val all = Vicuna2Instructions.descriptions
    for (a <- all.indices; b <- 0 until a)
      assert(!all(a).overlaps(all(b)), s"${all(a).name} overlaps ${all(b).name}")
  }
  private def decoded(word: Long) = {
    val matches = Vicuna2Instructions.descriptions.filter(_.matches(BigInt(word)))
    assert(matches.size == 1, f"Expected one description for $word%08x, got $matches")
    matches.head
  }
  test("config immediates and vector indices are not integer source registers") {
    val setImmediate = decoded(0xc0007057L)
    assert(!setImmediate.rs1 && !setImmediate.rs2 && setImmediate.rd)
    val setRegister = decoded(0x80007057L)
    assert(setRegister.rs1 && setRegister.rs2 && setRegister.rd)
    val vv = decoded(0x02000057L)
    assert(!vv.rs1 && !vv.rs2 && !vv.rd)
    val vx = decoded(0x02004057L)
    assert(vx.rs1 && !vx.rs2 && !vx.rd)
    val extract = decoded(0x42002057L)
    assert(!extract.rs1 && !extract.rs2 && extract.rd)
    val stride = decoded(0x0a006007L)
    assert(stride.rs1 && stride.rs2 && !stride.rd)
  }
  test("native scalar FPU, CSRs and CFU encodings are never intercepted") {
    for (word <- Seq(0x00002007L, 0x00002027L, 0x00003007L, 0x00001057L,
      0x00005057L, 0xc2002573L, 0x0000000bL, 0x0000002bL))
      assert(!Vicuna2Instructions.descriptions.exists(_.matches(BigInt(word))))
  }
}
