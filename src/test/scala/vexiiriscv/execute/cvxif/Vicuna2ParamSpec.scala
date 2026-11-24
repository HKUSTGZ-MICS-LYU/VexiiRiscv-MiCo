package vexiiriscv.execute.cvxif

import org.scalatest.funsuite.AnyFunSuite
import vexiiriscv.{ParamSimple, VexiiRiscv}
import vexiiriscv.soc.mico.MiCoSocParam

class Vicuna2ParamSpec extends AnyFunSuite {
  private def configure(args: String*): MiCoSocParam = {
    val p = new MiCoSocParam
    val parser = new scopt.OptionParser[Unit]("vicuna-param") { p.addOptions(this) }
    assert(parser.parse(args, ()).nonEmpty)
    p.legalize()
    p
  }
  test("Vicuna implies CV-X-IF without stealing the CFU") {
    val p = configure("--mico-vicuna2", "--mico-bitnet-cfu")
    assert(p.vexii.withVicuna2 && p.vexii.withCvXIf && p.vexii.withCfu)
    assert(!p.vexii.withCoralRvvExperimental)
  }
  test("cached memory requires a real coherent home") {
    val rejected = intercept[IllegalArgumentException] { configure("--mico-vicuna2", "--lsu-l1") }
    assert(rejected.getMessage.contains("actual L2"))
    val p = configure("--mico-vicuna2", "--l2-cache")
    assert(p.vexii.lsuL1Enable && p.vexii.lsuL1Coherency)
  }
  test("bare custom2 host is not silently instantiated without an extension in MiCo") {
    intercept[IllegalArgumentException] { configure("--with-cvx-if") }
  }
  test("width validation rejects unsupported values") {
    intercept[IllegalArgumentException] { Vicuna2Parameter(vlen = 64) }
    intercept[IllegalArgumentException] { Vicuna2Parameter(laneWidth = 128) }
  }
}
