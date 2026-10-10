package vexiiriscv.execute.coral

import org.scalatest.funsuite.AnyFunSuite
import vexiiriscv.soc.mico.MiCoSocParam

/** Configuration gates only; the SoC software regression checks actual visibility. */
class CoralRvvCacheMaintenanceParamSpec extends AnyFunSuite {
  private val mode = "--coral-rvv-software-cache-maintenance"
  private val valid = Seq(mode, "--lsu-l1", "--with-rvZcbm")

  private def configure(arguments: Seq[String]): MiCoSocParam = {
    val p = new MiCoSocParam
    val parser = new scopt.OptionParser[Unit]("cache-maintenance-param-test") {
      p.addOptions(this)
    }
    assert(parser.parse(arguments, ()).nonEmpty)
    p.legalize()
    p
  }

  test("explicit maintenance implies vector memory but keeps non-coherent L1 and no L2") {
    val p = configure(valid)
    assert(p.vexii.coralRvvSoftwareCacheMaintenance)
    assert(p.vexii.withCoralRvvExperimental && p.vexii.withCoralRvvMemory)
    assert(p.vexii.lsuL1Enable)
    assert(!p.vexii.lsuL1Coherency && !p.vexii.withRvcbmLlc)
    assert(p.vexii.extension.withZicbom)
    assert(!p.withL2Cache && !p.withHub)
  }

  test("unsupported CLI memory modes are rejected by their intended gate") {
    val cases = Seq(
      ("without local Zicbom", valid.filterNot(_ == "--with-rvZcbm"),
        "requires --with-rvZcbm (Zicbom)"),
      ("without D-cache", valid.filterNot(_ == "--lsu-l1"),
        "requires vector memory and enabled LSU L1"),
      ("coherent L1", valid :+ "--lsu-l1-coherency",
        "requires non-coherent L1 and local (not LLC) CBO"),
      ("LLC CBO", valid :+ "--with-rvZcbm-llc",
        "requires non-coherent L1 and local (not LLC) CBO"),
      ("L2", valid :+ "--l2-cache",
        "requires L1 without L2 or Hub"),
      ("Hub", valid :+ "--with-hub",
        "requires L1 without L2 or Hub"),
      ("private VRAM", valid :+ "--coral-rvv-vram",
        "uses ordinary shared memory, not private VRAM"),
      ("non-coherent L1 without opt-in", Seq("--with-coral-rvv-memory", "--lsu-l1"),
        "requires no MMU and coherent LSU L1 or explicit software cache maintenance")
    )
    for ((name, arguments, message) <- cases) {
      withClue(s"$name (${arguments.mkString(" ")}): ") {
        val error = intercept[IllegalArgumentException] { configure(arguments) }
        assert(error.getMessage.contains(message))
      }
    }
  }

  test("maintenance cannot enable an MMU") {
    val p = configure(valid)
    p.vexii.addISA("s")
    p.vexii.disableMmu = false
    val error = intercept[IllegalArgumentException] { p.legalize() }
    assert(error.getMessage.contains("requires no MMU and coherent LSU L1 or explicit software cache maintenance"))
  }

  test("the old cacheless RVV path is unchanged") {
    val p = configure(Seq("--with-coral-rvv-memory"))
    assert(!p.vexii.lsuL1Enable && !p.vexii.coralRvvSoftwareCacheMaintenance)
  }

  test("the old coherent L2 path is unchanged and Hub-only remains rejected") {
    val p = configure(Seq("--with-coral-rvv-memory", "--l2-cache"))
    assert(p.withL2Cache && p.vexii.lsuL1Enable && p.vexii.lsuL1Coherency)
    assert(!p.vexii.coralRvvSoftwareCacheMaintenance)
    val error = intercept[IllegalArgumentException] {
      configure(Seq("--with-coral-rvv-memory", "--with-hub"))
    }
    assert(error.getMessage.contains("requires the L2 coherent home or explicit software cache maintenance"))
  }
}
