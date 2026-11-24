"""Offline Large Coral RVV generator regressions; never launch HDL tools."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "gen_large_coral_rvv", ROOT / "tools/gen_large_coral_rvv.py")
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)

VRF_RTL = """module rvv_backend_vrf_reg (vreg, wen, wdata, clk, rst_n);
output wire [4095:0] vreg;
input wire [511:0] wen;
input wire [4095:0] wdata;
input wire clk;
input wire rst_n;
reg [4095:0] storage;
assign vreg = storage;
always @(posedge clk or negedge rst_n)
  if (!rst_n) storage <= 4096'b0;
  else if (wen[0]) storage[7:0] <= wdata[7:0];
endmodule"""
CORAL_MODULES = ("CoralNpuRvvCoreWrapper", "RvvCore", "rvv_backend",
                 "rvv_backend_vrf")
CORAL_RTL = "\n".join("module " + name + " ();\nendmodule"
                      for name in CORAL_MODULES) + "\n" + VRF_RTL
SPINAL_RTL = """module MiCoSoc ();
Ram_1w_1rs #(
  .wordCount(512), .wordWidth(32), .wrAddressWidth(9),
  .wrDataWidth(32), .rdAddressWidth(9), .rdDataWidth(32),
  .readUnderWrite("dontCare"), .rdLatency(1)
) main_ram ();
Ram_1w_1rs #(.wordCount(64), .wordWidth(32)) cache_ram ();
Ram_1w_1ra #(.wordCount(32), .wordWidth(32)) cpu_rf ();
CoralNpuRvvCoreWrapper coral ();
endmodule
"""


class ConfigurationTests(unittest.TestCase):
    def test_large_configuration_and_no_l2_vram_or_cfu(self):
        args = GEN.generator_args(Path("output"), "MiCoSoc", 512, "all")
        required_flags = ("--with-rvc", "--with-rvf", "--with-rvm",
                          "--with-aligner-buffer", "--with-dispatcher-buffer",
                          "--with-ras", "--with-btb", "--with-gshare",
                          "--with-late-alu", "--regfile-async", "--fetch-l1",
                          "--lsu-l1", "--sparse-mem", "--with-rvZcbm",
                          "--with-coral-rvv-memory", "--with-coral-rvv-external",
                          "--coral-rvv-software-cache-maintenance")
        for flag in required_flags:
            with self.subTest(flag=flag):
                self.assertIn(flag, args)
        for flag, value in (("--decoders", "2"), ("--lanes", "2"),
                            ("--fetch-l1-ways", "2"), ("--fetch-l1-sets", "64"),
                            ("--lsu-l1-ways", "2"), ("--lsu-l1-sets", "64"),
                            ("--allow-bypass-from", "0"), ("--div-radix", "4"),
                            ("--ram-kbytes", "512")):
            with self.subTest(flag=flag):
                self.assertEqual(args[args.index(flag) + 1], value)
        self.assertFalse(any("l2" in arg.lower() or "hub" in arg.lower()
                             or "vram" in arg.lower() or "cfu" in arg.lower()
                             or "mico-vpu" in arg.lower() for arg in args))

    def test_sram_policies_are_exclusive(self):
        for policy, selected, excluded in (("all", "--blackbox-all", "--asic-sram"),
                                           ("asic", "--asic-sram", "--blackbox-all")):
            with self.subTest(policy=policy):
                args = GEN.generator_args(Path("out"), "CustomSoc", 1024, policy)
                self.assertEqual(args.count(selected), 1)
                self.assertNotIn(excluded, args)
                self.assertEqual(args[-4:], ["--netlist-directory", "out/spinal",
                                             "--netlist-name", "CustomSoc"])


class ManifestTests(unittest.TestCase):
    def test_manifest_comments_order_and_paths_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="coral source space ") as directory:
            root = Path(directory)
            first, second = root / "first unit.sv", root / "second.svh"
            first.write_text("module first; endmodule")
            second.write_text("// header")
            manifest = root / "sources.f"
            manifest.write_text("# header\nfirst unit.sv # comment\n\nsecond.svh\n")
            with mock.patch.object(GEN, "ROOT", root), mock.patch.object(GEN, "MANIFEST", manifest):
                self.assertEqual(GEN.source_paths(), [first, second])

    def test_duplicate_or_missing_dependency_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "unit.sv").write_text("")
            manifest = root / "sources.f"
            with mock.patch.object(GEN, "ROOT", root), mock.patch.object(GEN, "MANIFEST", manifest):
                manifest.write_text("unit.sv\nunit.sv # duplicate\n")
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    GEN.source_paths()
                manifest.write_text("missing.sv\n")
                with self.assertRaisesRegex(FileNotFoundError, "Missing Coral dependency"):
                    GEN.source_paths()


class VrfTests(unittest.TestCase):
    def test_blackbox_has_exact_abi_and_preserves_other_rtl(self):
        result, original = GEN.blackbox_vrf(CORAL_RTL)
        self.assertEqual(original, VRF_RTL)
        self.assertIn("`ifndef MICO_EXTERNAL_CORAL_VRF", result)
        self.assertIn("(* blackbox, syn_black_box = 1 *)", result)
        for declaration in ("output wire [4095:0] vreg;", "input wire [511:0] wen;",
                            "input wire [4095:0] wdata;", "input wire clk;",
                            "input wire rst_n;"):
            self.assertIn(declaration, result)
        self.assertNotIn("storage", result)
        self.assertEqual(GEN.module_names(result), list(CORAL_MODULES) + [GEN.VRF])
        self.assertTrue(result.startswith(CORAL_RTL.split(VRF_RTL)[0]))

    def test_changed_abi_is_rejected(self):
        changes = (("[4095:0] vreg", "[2047:0] vreg"),
                   ("[511:0] wen", "[31:0] wen"),
                   ("[4095:0] wdata", "[127:0] wdata"),
                   ("input wire clk;", "output wire clk;"),
                   ("input wire rst_n;", ""),
                   ("input wire rst_n;", "input wire rst_n;\ninput extra;"),
                   ("input wire rst_n;", "input logic rst_n;"))
        for old, new in changes:
            with self.subTest(change=new):
                with self.assertRaisesRegex(ValueError, "VRF (ABI changed|port)"):
                    GEN.blackbox_vrf(CORAL_RTL.replace(old, new))

    def test_missing_duplicate_or_unexpected_header_is_rejected(self):
        for text in (CORAL_RTL.replace(VRF_RTL, ""), CORAL_RTL + "\n" + VRF_RTL):
            with self.subTest(text=text[:40]):
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    GEN.blackbox_vrf(text)
        malformed = VRF_RTL.replace("module rvv_backend_vrf_reg (",
                                    "module rvv_backend_vrf_reg #(parameter WIDTH=4096) (")
        with self.assertRaisesRegex(ValueError, "header"):
            GEN.blackbox_vrf(malformed)

    def test_rtl_mode_retains_storage_without_macro_or_saved_model(self):
        result, memories, model = GEN.bundle(SPINAL_RTL, CORAL_RTL, "rtl")
        self.assertIn(VRF_RTL, result)
        self.assertNotIn("MICO_EXTERNAL_CORAL_VRF", result)
        self.assertIsNone(model)
        self.assertEqual(len(memories), 3)


class RamAndBundleTests(unittest.TestCase):
    def test_inventory_preserves_parameters_and_ignores_comments(self):
        text = (SPINAL_RTL + '\n// Ram_bad #(.wordCount(99)) commented ();\n'
                + '/* Ram_bad #(.wordCount(88)) also_commented (); */')
        inventory = GEN.ram_inventory(text)
        self.assertEqual([item["instance"] for item in inventory],
                         ["main_ram", "cache_ram", "cpu_rf"])
        self.assertEqual(inventory[0]["module"], "Ram_1w_1rs")
        self.assertEqual(inventory[0]["parameters"], {
            "wordCount": "512", "wordWidth": "32", "wrAddressWidth": "9",
            "wrDataWidth": "32", "rdAddressWidth": "9", "rdDataWidth": "32",
            "readUnderWrite": '"dontCare"', "rdLatency": "1"})

    def test_supported_ram_stubs_have_expected_ports_and_no_behavior(self):
        expected = {
            "Ram_1wrs": ("input clk, en, wr", "wrData", "rdData", "maskWidth", "duringWrite"),
            "Ram_1wra": ("input clk, en, wr", "wrData", "rdData", "maskWidth", "duringWrite"),
            "Ram_1w_1rs": ("input wr_clk, wr_en, rd_clk, rd_en, rd_dataEn",
                           "wr_mask", "rd_addr", "rd_data", "rdLatency=1", "clockCrossing=0"),
            "Ram_1w_1ra": ("input clk, wr_en", "wr_mask", "rd_addr", "rd_data"),
            "Ram_2wrs": ("portA_clk", "portB_clk", "portA_mask", "portB_mask",
                         "portA_rdData", "portB_rdData", "clockCrossing=0"),
        }
        for kind, fragments in expected.items():
            with self.subTest(kind=kind):
                stub = GEN.ram_stub(kind)
                self.assertEqual(GEN.module_names(stub), [kind])
                self.assertIn("(* blackbox, syn_black_box = 1 *)", stub)
                self.assertNotIn("always", stub)
                self.assertNotIn("assign", stub)
                for fragment in fragments:
                    self.assertIn(fragment, stub)
        self.assertNotIn("rd_clk", GEN.ram_stub("Ram_1w_1ra"))
        with self.assertRaisesRegex(ValueError, "Unsupported Spinal RAM"):
            GEN.ram_stub("Ram_unrecognized")

    def test_bundle_keeps_real_modules_and_emits_one_stub_per_ram_kind(self):
        result, inventory, original = GEN.bundle(SPINAL_RTL, CORAL_RTL, "blackbox")
        self.assertEqual(original, VRF_RTL)
        self.assertEqual(inventory, GEN.ram_inventory(SPINAL_RTL))
        self.assertIn("`ifndef MICO_EXTERNAL_SRAM", result)
        self.assertIn("`timescale 1ns/1ps", result)
        self.assertIn(SPINAL_RTL, result)
        names = GEN.module_names(result)
        self.assertEqual(len(names), len(set(names)))
        for name in (*CORAL_MODULES, GEN.VRF, "MiCoSoc", "Ram_1w_1rs", "Ram_1w_1ra"):
            self.assertEqual(names.count(name), 1)

    def test_bundle_rejects_no_ram_duplicate_missing_modules_and_includes(self):
        with self.assertRaisesRegex(ValueError, "No Spinal RAM"):
            GEN.bundle("module MiCoSoc; endmodule", CORAL_RTL, "blackbox")
        with self.assertRaisesRegex(ValueError, "Duplicate module"):
            GEN.bundle(SPINAL_RTL, CORAL_RTL + "\nmodule RvvCore; endmodule", "blackbox")
        for name in (*CORAL_MODULES, GEN.VRF):
            with self.subTest(missing=name):
                missing = (CORAL_RTL.replace(VRF_RTL, "") if name == GEN.VRF else
                           CORAL_RTL.replace("module " + name + " ();\nendmodule", ""))
                with self.assertRaisesRegex(ValueError, "Missing real Coral module"):
                    GEN.bundle(SPINAL_RTL, missing, "rtl")
        for include in ('`include "external.v"\n', '  `include "external.svh"\n'):
            with self.subTest(include=include):
                with self.assertRaisesRegex(ValueError, "external include"):
                    GEN.bundle(SPINAL_RTL + include, CORAL_RTL, "blackbox")
        with self.assertRaisesRegex(ValueError, "Unsupported Spinal RAM"):
            GEN.bundle(SPINAL_RTL.replace("Ram_1w_1ra", "Ram_unknown"), CORAL_RTL, "rtl")

    def test_module_names_ignore_commented_definitions(self):
        self.assertEqual(GEN.module_names(
            "// module fake; endmodule\n/* module other; endmodule */\nmodule real; endmodule"),
            ["real"])


class CliTests(unittest.TestCase):
    def test_dry_run_writes_nothing_and_quotes_paths_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="coral cli space ") as directory:
            out = Path(directory) / "not created" / "run one"
            dependencies = [Path(directory) / "type defs.svh", Path(directory) / "core unit.sv"]
            capture = io.StringIO()
            with mock.patch.object(GEN, "source_paths", return_value=dependencies), \
                    mock.patch.object(GEN.shutil, "which") as which, \
                    mock.patch.object(GEN, "run") as run, contextlib.redirect_stdout(capture):
                status = GEN.main(["--dry-run", "--out-dir", str(out), "--lint",
                                   "--sram-policy", "asic", "--vector-rf", "rtl",
                                   "--sbt-command", "'/tool path/sbt' --batch",
                                   "--sv2v", "/tool path/sv2v"])
            self.assertEqual(status, 0)
            self.assertFalse(out.parent.exists())
            which.assert_not_called()
            run.assert_not_called()
            plan = json.loads(capture.getvalue())
            self.assertEqual(plan["generation"][:2], ["/tool path/sbt", "--batch"])
            tokens = shlex.split(plan["generation"][-1])
            self.assertEqual(tokens[tokens.index("--netlist-directory") + 1], str(out / "spinal"))
            self.assertIn("--asic-sram", tokens)
            self.assertNotIn("--blackbox-all", tokens)
            self.assertEqual(plan["conversion"][0], "/tool path/sv2v")
            self.assertIn(str(dependencies[1]), plan["conversion"])
            self.assertNotIn(str(dependencies[0]), plan["conversion"])
            self.assertEqual(plan["lint"][-1], str(out / "MiCoSoc.v"))
            self.assertEqual(plan["vector_rf"], "rtl")

    def test_lint_is_default_and_can_be_explicitly_skipped(self):
        for options, expected in (([], True), (["--lint"], True), (["--skip-lint"], False)):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                out = Path(directory) / "never created"
                capture = io.StringIO()
                with mock.patch.object(GEN, "source_paths", return_value=[]), \
                        mock.patch.object(GEN, "run") as run, \
                        contextlib.redirect_stdout(capture):
                    self.assertEqual(GEN.main(["--dry-run", "--out-dir", str(out), *options]), 0)
                plan = json.loads(capture.getvalue())
                self.assertEqual(plan["lint"] is not None, expected)
                if expected:
                    for flag in ("-Werror-PINMISSING", "-Werror-MODDUP", "-Werror-IMPLICIT"):
                        self.assertIn(flag, plan["lint"])
                self.assertFalse(out.exists())
                run.assert_not_called()

    def test_invalid_cli_options_are_rejected_without_running_tools(self):
        invalid_names = ("bad-name", "module", "endmodule", "always", "wire", "input",
                         "generate", "automatic", "weak1", "config", "Söc", "_顶")
        cases = [["--netlist-name", name] for name in invalid_names]
        cases += [["--ram-kbytes", value] for value in ("0", "-1", "3")]
        cases += [["--sbt-command", " "], ["--sram-policy", "both"], ["--vector-rf", "sync"],
                  ["--lint", "--skip-lint"]]
        with mock.patch.object(GEN, "run") as run, contextlib.redirect_stderr(io.StringIO()):
            for args in cases:
                with self.subTest(args=args):
                    with self.assertRaises(SystemExit) as error:
                        GEN.main(args + ["--dry-run"])
                    self.assertEqual(error.exception.code, 2)
            run.assert_not_called()

    def test_existing_output_is_refused_without_touching_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "existing"
            out.mkdir()
            sentinel = out / "keep.txt"
            sentinel.write_text("do not overwrite")
            with mock.patch.object(GEN, "source_paths", return_value=[]), \
                    mock.patch.object(GEN.shutil, "which", return_value="/fake/tool"), \
                    mock.patch.object(GEN, "run") as run:
                with self.assertRaises(FileExistsError):
                    GEN.main(["--out-dir", str(out), "--skip-lint"])
                run.assert_not_called()
            self.assertEqual(sentinel.read_text(), "do not overwrite")
            self.assertEqual(list(out.iterdir()), [sentinel])

    def test_mocked_generation_bundles_outputs_and_metadata(self):
        for mode, lint_enabled in (("blackbox", True), ("rtl", False)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(prefix="coral build space ") as directory:
                out = Path(directory) / "fresh output"
                calls = []

                def fake_run(command, log, stdout=None):
                    calls.append(command)
                    log.write_text("mocked tool; no external process\n")
                    if stdout is not None:
                        stdout.write(CORAL_RTL)
                    elif len(calls) == 1:
                        (out / "spinal").mkdir()
                        (out / "spinal/MiCoSoc.v").write_text(SPINAL_RTL)

                def fake_which(executable):
                    # A skipped lint run must work without Verilator installed.
                    return None if executable == "verilator" and not lint_enabled else "/fake/tool"

                environment = {"test": "mocked provenance; no external commands"}
                capture = io.StringIO()
                with mock.patch.object(GEN, "source_paths", return_value=[]), \
                        mock.patch.object(GEN.shutil, "which", side_effect=fake_which) as which, \
                        mock.patch.object(GEN, "run", side_effect=fake_run), \
                        mock.patch.object(GEN, "provenance", return_value=environment) as provenance, \
                        mock.patch.object(Path, "rglob", return_value=iter(())), \
                        mock.patch.object(GEN.subprocess, "run") as subprocess_run, \
                        contextlib.redirect_stdout(capture):
                    options = [] if lint_enabled else ["--skip-lint"]
                    status = GEN.main(["--out-dir", str(out), "--vector-rf", mode, *options])
                subprocess_run.assert_not_called()
                provenance.assert_called_once_with("sv2v")
                self.assertEqual(status, 0)
                self.assertEqual(len(calls), 3 if lint_enabled else 2)
                if lint_enabled:
                    self.assertEqual(calls[-1][0], "verilator")
                    self.assertIn(mock.call("verilator"), which.call_args_list)
                else:
                    self.assertNotIn(mock.call("verilator"), which.call_args_list)
                    self.assertIn("UNVERIFIED", capture.getvalue())
                output = out / "MiCoSoc.v"
                text = output.read_text()
                metadata = json.loads((out / "manifest.json").read_text())
                plan = json.loads((out / "commands.json").read_text())
                self.assertEqual(metadata["sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
                self.assertEqual(metadata["generator_args"],
                                 GEN.generator_args(out, "MiCoSoc", 512, "all"))
                self.assertEqual(metadata["spinal_ram_definitions"], GEN.ram_inventory(SPINAL_RTL))
                self.assertEqual(metadata["rvv_vlen"], 128)
                self.assertEqual(metadata["rvv_registers"], 32)
                self.assertIs(metadata["lint_passed"], True if lint_enabled else None)
                self.assertEqual(metadata["output"], plan["output"])
                self.assertEqual(metadata["environment"], environment)
                self.assertEqual(metadata["intermediate_sha256"], {
                    "spinal/MiCoSoc.v": hashlib.sha256(SPINAL_RTL.encode()).hexdigest(),
                    "coral_rvv.v": hashlib.sha256(CORAL_RTL.encode()).hexdigest()})
                self.assertIn("no L2/Hub/VRAM", metadata["memory"])
                self.assertIn("not macro-inclusive PPA", metadata["scope"])
                model = out / "coral_vrf_functional_model.v"
                if mode == "blackbox":
                    self.assertEqual(metadata["vrf_blackboxed_bits"], 4096)
                    self.assertEqual(model.read_text(), VRF_RTL + "\n")
                    self.assertNotIn("storage", text)
                else:
                    self.assertEqual(metadata["vrf_blackboxed_bits"], 0)
                    self.assertFalse(model.exists())
                    self.assertIn(VRF_RTL, text)

    def test_run_passes_argument_list_without_shell_evaluation(self):
        with tempfile.TemporaryDirectory(prefix="coral run space ") as directory:
            log = Path(directory) / "tool log.txt"
            command = ["/tool path/sv2v", "source path/unit.sv", "semi;literal"]
            with mock.patch.object(GEN.subprocess, "run") as process, \
                    contextlib.redirect_stdout(io.StringIO()):
                GEN.run(command, log)
            args, kwargs = process.call_args
            self.assertEqual(args, (command,))
            self.assertEqual(kwargs["cwd"], GEN.ROOT)
            self.assertTrue(kwargs["check"])
            self.assertNotIn("shell", kwargs)
            self.assertEqual(kwargs["stderr"], GEN.subprocess.STDOUT)


if __name__ == "__main__":
    unittest.main()
