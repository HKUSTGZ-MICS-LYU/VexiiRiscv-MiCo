package vexiiriscv.execute.coral

import java.io.File
import java.nio.file.Files
import scala.io.Source
import org.scalatest.funsuite.AnyFunSuite
import spinal.core._

/** Boundary consistency only: this does not test RVV architectural behavior. */
class CoralRvvCoreAbiSpec extends AnyFunSuite {
  private val repositoryRoot = new File(".").getCanonicalFile
  private val wrapperPath = "src/main/resources/coralnpu/CoralNpuRvvCoreWrapper.sv"
  private case class Port(direction: String, width: Int)

  private def read(relativePath: String): String = {
    val source = Source.fromFile(new File(repositoryRoot, relativePath))
    try source.mkString finally source.close()
  }

  private def declaredPorts: Map[String, Port] = {
    val text = read(wrapperPath).replaceAll("(?m)//.*$", "")
    val header = "(?s)module\\s+CoralNpuRvvCoreWrapper\\s*\\((.*?)\\);".r
      .findFirstMatchIn(text).getOrElse(fail("Cannot locate flat wrapper declaration")).group(1)
    val declaration =
      "(input|output)\\s+(?:logic\\s+)?(?:\\[\\s*(\\d+)\\s*:\\s*(\\d+)\\s*\\]\\s*)?([A-Za-z_][A-Za-z0-9_]*)".r
    val ports = header.split(",").toSeq.map(_.trim).map {
      case declaration(direction, high, low, name) =>
        val width = if (high == null) 1 else high.toInt - low.toInt + 1
        assert(width > 0, s"Invalid packed range for $name")
        name -> Port(direction, width)
      case unsupported => fail(s"Unparsed wrapper port: $unsupported")
    }
    assert(ports.map(_._1).distinct.size == ports.size, "Duplicate SV port name")
    ports.toMap
  }

  private class AbiHarness extends Component {
    val core = new CoralRvvCore(repositoryRoot.getPath)
    // Clock/reset are already connected by mapClockDomain. Drive the rest
    // without adding policy to the BlackBox and retain all output leaves.
    core.io.flatten.filter(p => p.isInput && p != core.io.clk && p != core.io.rstn)
      .foreach(p => p.assignFromBits(B(0, p.getBitsWidth bits)))
    val outputLeaves = core.io.flatten.filter(_.isOutput)
    val observed = out Bits(outputLeaves.map(_.getBitsWidth).sum bits)
    observed := outputLeaves.map(_.asBits).reduce(_ ## _)
  }

  test("elaborated Coral RVV BlackBox matches every flat SV port") {
    val expected = declaredPorts
    assert(expected.nonEmpty)
    assert(expected("saturation_valid") == Port("output", 1))
    assert(expected("saturation_payload") == Port("output", 1))
    assert(!expected.contains("saturation_ready"), "Saturation is a non-stallable event")

    val directory = Files.createTempDirectory("coral-rvv-abi-").toFile
    val report = SpinalConfig(
      targetDirectory = directory.getPath,
      defaultConfigForClockDomains = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)
    ).generateVerilog(new AbiHarness)
    val core = report.toplevel.core
    assert(core.definitionName == "CoralNpuRvvCoreWrapper")
    val leaves = core.getAllIo.toSeq
    assert(leaves.size == expected.size)
    assert(leaves.map(_.getName()).distinct.size == leaves.size, "Duplicate elaborated port name")
    val actual = leaves.map { pin =>
      val direction = if (pin.isInput) "input" else if (pin.isOutput) "output" else "inout"
      pin.getName() -> Port(direction, pin.getBitsWidth)
    }.toMap
    assert(actual.keySet == expected.keySet,
      s"Missing pins: ${expected.keySet -- actual.keySet}; extra pins: ${actual.keySet -- expected.keySet}")
    expected.toSeq.sortBy(_._1).foreach { case (name, port) =>
      assert(actual(name) == port, s"ABI mismatch at $name")
    }
    assert(core.listRTLPath.toSeq == CoralRvvCore.rtlSources(repositoryRoot.getPath))
  }

  test("canonical manifest resolves checked-in sources in upstream dependency order") {
    val entries = read(CoralRvvCore.manifest).linesIterator
      .map(_.takeWhile(_ != '#').trim).filter(_.nonEmpty).toVector
    assert(entries.nonEmpty)
    assert(entries.distinct.size == entries.size)
    assert(entries.forall(path => !new File(path).isAbsolute), "Manifest paths must be repository-relative")
    val resolved = CoralRvvCore.rtlSources(repositoryRoot.getPath)
    assert(resolved == entries.map(path => new File(repositoryRoot, path).getCanonicalPath))
    assert(resolved.forall(path => new File(path).isFile))
    assert(new File(CoralRvvCore.rtlIncludeDirectory(repositoryRoot.getPath)).isDirectory)

    // The upstream addResource list also names Bazel-only externals (cvfpu,
    // common_cells) and floating-point/VME units. The Vexii boundary is
    // integer-only and does not define ZVE32F_ON or ZVT_ON, so those units are
    // a documented opt-out rather than silently missing sources.
    val fpuVmeOptOut = Set(
      "hdl/verilog/rvv/inc/rvv_backend_falu.svh",
      "hdl/verilog/rvv/design/rvv_backend_falu.sv",
      "hdl/verilog/rvv/design/rvv_backend_falu_unit.sv",
      "hdl/verilog/rvv/design/rvv_backend_fdiv_unit.sv",
      "hdl/verilog/rvv/design/rvv_backend_fdiv_wrapper.sv",
      "hdl/verilog/rvv/design/rvv_backend_freduction.sv")
    def isOptOut(path: String): Boolean =
      fpuVmeOptOut.contains(path) || path.startsWith("hdl/verilog/rvv/design/Zvt/")
    val upstreamHdl = "addResource\\(\"([^\"]+)\"\\)".r.findAllMatchIn(
      read("ext/coralnpu/hdl/chisel/src/coralnpu/rvv/RvvCore.scala"))
      .map(_.group(1)).filter(_.startsWith("hdl/verilog/rvv/")).toVector
    assert(upstreamHdl.nonEmpty)
    upstreamHdl.filter(isOptOut).foreach { path =>
      assert(new File(repositoryRoot, "ext/coralnpu/" + path).isFile,
        s"Opted-out Coral source is missing from the submodule: $path")
    }
    val upstream = upstreamHdl.filterNot(isOptOut).map("ext/coralnpu/" + _)
    assert(entries.filter(_.startsWith("ext/coralnpu/")) == upstream)
    val shim = "src/main/resources/coralnpu/CoralNpuRvvIncludes.h"
    assert(entries.contains(shim))
    assert(entries.indexOf(shim) < entries.indexWhere(_.endsWith(".sv")),
      "Shared declarations must precede SV modules when Spinal filters .svh units")
    assert(entries.last == wrapperPath)
  }
}
