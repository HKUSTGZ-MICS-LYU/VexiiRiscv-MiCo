"""Vicuna2 S0 build-boundary regressions; no Scala/sw/Coral changes."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("vicuna2_sources", ROOT / "tools/vicuna2_sources.py")
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)


class SourceLockTests(unittest.TestCase):
    def test_checked_in_lock_matches_actual_bytes(self):
        self.assertEqual(GEN.verify()["schema"], 1)

    def test_complete_integer_source_inventory(self):
        sources = GEN.PREFIX_SOURCES + GEN.SUFFIX_SOURCES
        self.assertEqual(len(sources), len(set(sources)))
        for name in ("vproc_queue_dyn_flow.sv", "cv32e40x_div.sv", "vproc_div.sv",
                     "vproc_div_shift_clz.sv", "cv32e40x_pkg.sv", "cv32e40x_ff_one.sv",
                     "fpnew_pkg.sv", "cf_math_pkg.sv", "fifo_v3.sv", "obi_pkg.sv", "obi_intf.sv"):
            self.assertTrue(any(Path(path).name == name for path in sources), name)
        self.assertFalse(any("reference" in path for path in sources))
        self.assertEqual(GEN.DEFINES, ("RISCV_ZVE32X",))
        self.assertEqual(set((ROOT / "ext/vicuna2_core/rtl").rglob("*.sv")),
                         {ROOT / "ext/vicuna2_core/rtl" / name for name in GEN.RTL_SOURCES} |
                         {ROOT / "ext/vicuna2_core/rtl/vproc_pkg.sv"})

    def test_official_package_is_full_and_pinned(self):
        package = (ROOT / GEN.VENDOR / "cv32e40x_pkg.sv").read_text()
        self.assertGreater(len(package.splitlines()), 1000)
        self.assertIn("div_state_e", package)
        self.assertIn("DIV_DIVU= 2'b00", package)
        self.assertIn("DIV_REM = 2'b11", package)
        lock = GEN.verify()
        self.assertEqual(lock["upstream"]["cv32e40x"]["commit"], GEN.CV32_COMMIT)
        self.assertEqual(lock["upstream"]["cv32e40x"]["license"], "SHL-0.51")
        self.assertIn("SOLDERPAD HARDWARE LICENSE version 0.51",
                      (ROOT / GEN.VENDOR / "LICENSE").read_text())

    def test_digest_drift_and_inventory_drift_rejected_without_source_edits(self):
        lock = json.loads(GEN.LOCK.read_text())
        with tempfile.TemporaryDirectory() as directory:
            candidate = Path(directory) / "bad.lock.json"
            lock["files"][0]["sha256"] = "0" * 64
            GEN.write_json(candidate, lock)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                GEN.verify(candidate)
            lock["files"].pop()
            GEN.write_json(candidate, lock)
            with self.assertRaisesRegex(ValueError, "inventory"):
                GEN.verify(candidate)
            lock["upstream"]["cv32e40x"]["commit"] = "0" * 40
            GEN.write_json(candidate, lock)
            with self.assertRaisesRegex(ValueError, "provenance"):
                GEN.verify(candidate)

    def test_wrapper_preserves_native_flat_protocol_and_status(self):
        wrapper = (ROOT / GEN.WRAPPER).read_text()
        for name in ("busy_o", "active_ids_o", "rf_pending_o", "csr_vstart_set_i",
                     "csr_vxrm_set_i", "csr_vxsat_set_i", "result_exccode_o",
                     "issue_dualread_o", "obi_gnt_i", "obi_rvalid_i"):
            self.assertIn(name, wrapper)
        self.assertIn(".busy_o(busy_o)", wrapper)
        self.assertIn(".active_ids_o(active_ids_o)", wrapper)
        self.assertIn(".rf_pending_o(rf_pending_o)", wrapper)
        self.assertIn("parameter int unsigned PORT_QUEUE_DEPTH = 2", wrapper)
        self.assertNotIn("assign busy_o", wrapper)


@unittest.skipUnless(shutil.which("make"), "local make is required")
class ConfigurationTests(unittest.TestCase):
    def test_default_config_order_hashes_and_no_upstream_write(self):
        upstream = ROOT / "ext/vicuna2_core/vproc_config.sv"
        before = upstream.read_bytes() if upstream.exists() else None
        with tempfile.TemporaryDirectory(prefix="vicuna2 output space ") as directory:
            out = Path(directory)
            manifest = GEN.generate(out)
            config = (out / "vproc_config.sv").read_text()
            self.assertIn("VREG_W                      = 128;", config)
            self.assertIn("PIPE_W           [PIPE_CNT] = '{32, 32};", config)
            self.assertIn("UNIT_DIV", config)
            self.assertNotIn("UNIT_FPU)", config)
            paths = [item["path"] for item in manifest["sources"]]
            self.assertTrue(all(Path(path).is_absolute() for path in paths))
            self.assertLess(paths.index(str(out / "vproc_config.sv")),
                            paths.index(str(ROOT / "ext/vicuna2_core/rtl/vproc_core.sv")))
            for item in manifest["sources"]:
                self.assertEqual(item["sha256"], GEN.digest(Path(item["path"])))
            self.assertEqual(manifest["configuration"]["name"], "dual-zve32x")
            self.assertEqual(manifest["configuration"]["port_queue_depth"], 2)
            self.assertEqual(paths[-1], str(ROOT / GEN.WRAPPER))
            self.assertEqual((out / "sources.f").read_text().splitlines(), paths)
            self.assertEqual((out / "includes.f").read_text().splitlines(), manifest["include_dirs"])
            self.assertEqual((out / "defines.f").read_text().splitlines(), ["RISCV_ZVE32X"])
            self.assertIn('-DRISCV_ZVE32X', (out / "verilator.f").read_text())
        after = upstream.read_bytes() if upstream.exists() else None
        self.assertEqual(before, after)

    def test_configuration_is_environment_isolated_and_reproducible(self):
        poison = {"VPROC_CONFIG": "legacy", "VPROC_PIPELINES": "999:VFPU",
                  "VPORT_POLICY": "many", "VPIPE_W_DFLT": "999", "TIMEPRED": "1",
                  "VMEM_W": "999", "VREG_W": "999", "VLANE_W": "999",
                  "MAKEFLAGS": "--just-print", "MAKEFILES": "/no/such/file"}
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            GEN.generate(Path(one))
            with mock.patch.dict(os.environ, poison):
                GEN.generate(Path(two))
            self.assertEqual((Path(one) / "vproc_config.sv").read_bytes(),
                             (Path(two) / "vproc_config.sv").read_bytes())

    def test_two_configurations_do_not_contaminate_each_other(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            first = Path(one)
            second = Path(two)
            GEN.generate(first)
            original = (first / "vproc_config.sv").read_bytes()
            manifest = GEN.generate(second, vreg_w=256, vlane_w=64, vmem_w=32)
            self.assertEqual((first / "vproc_config.sv").read_bytes(), original)
            self.assertIn("PIPE_W           [PIPE_CNT] = '{32, 64};",
                          (second / "vproc_config.sv").read_text())
            self.assertEqual(manifest["configuration"]["vreg_w"], 256)

    def test_make_receives_absolute_private_target_and_no_cmake(self):
        original = subprocess.run
        commands = []

        def capture(command, **kwargs):
            commands.append((command, kwargs))
            return original(command, **kwargs)

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(GEN.subprocess, "run", side_effect=capture):
            GEN.generate(Path(directory))
        self.assertEqual(len(commands), 1)
        command, kwargs = commands[0]
        self.assertEqual(command[0], "make")
        target = next(arg.split("=", 1)[1] for arg in command if arg.startswith("VPROC_CONFIG_PKG="))
        self.assertTrue(Path(target).is_absolute())
        self.assertNotEqual(Path(kwargs["cwd"]), ROOT / "ext/vicuna2_core")
        self.assertIn("VPROC_CONFIG=dual-zve32x", command)
        self.assertNotIn("cmake", " ".join(command).lower())

    def test_invalid_dimensions_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            for kwargs in ({"vreg_w": 96}, {"vlane_w": 16}, {"vmem_w": 24},
                           {"vlane_w": 256}, {"xif_id_w": 0}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    GEN.generate(Path(directory), **kwargs)

    def test_cli_from_unrelated_cwd_with_explicit_output(self):
        with tempfile.TemporaryDirectory(prefix="vicuna2 caller ") as directory:
            result = subprocess.run([sys.executable, str(ROOT / "tools/vicuna2_sources.py"),
                                     "generate", "--out", "local build"], cwd=directory,
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = json.loads((Path(directory) / "local build/manifest.json").read_text())
            self.assertEqual(manifest["repo_root"], str(ROOT))

    def test_cli_requires_out_and_rejects_source_directories(self):
        result = subprocess.run([sys.executable, str(ROOT / "tools/vicuna2_sources.py"), "generate"],
                                text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--out", result.stderr)
        for value in (ROOT, ROOT / "ext/vicuna2_core/generated", ROOT / GEN.RESOURCES / "generated",
                      ROOT / "tools/build"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                GEN.output_path(str(value))

    def test_snapshot_is_review_candidate_not_installed(self):
        before = GEN.LOCK.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(GEN.main(["snapshot", "--out", directory]), 0)
            candidate = Path(directory) / "sources.lock.json"
            self.assertTrue(candidate.is_file())
            GEN.verify(candidate)
        self.assertEqual(GEN.LOCK.read_bytes(), before)


@unittest.skipUnless(shutil.which("verilator") and shutil.which("make"), "local Verilator and make required")
class ActualWrapperLintTests(unittest.TestCase):
    def test_actual_wrapper_both_reset_modes_in_space_path(self):
        with tempfile.TemporaryDirectory(prefix="vicuna2 actual lint ") as directory:
            out = Path(directory)
            manifest = GEN.generate(out)
            GEN.lint(out, manifest)
            result = json.loads((out / "lint.json").read_text())
            self.assertTrue(result["passed"])
            self.assertEqual([run["async_reset"] for run in result["runs"]], [0, 1])
            for run in result["runs"]:
                self.assertEqual(run["returncode"], 0)
                self.assertIn("--assert", run["command"])
                self.assertIn("-Werror-USERFATAL", run["command"])
                self.assertNotIn("-Wno-ENUMVALUE", run["command"])
                self.assertNotIn("%Error", Path(run["log"]).read_text())
                self.assertNotIn("-f", run["command"])
                self.assertTrue(any(arg.startswith("-I") for arg in run["command"]))
            # The optional convenience file is tested separately, not trusted by
            # the lint implementation for source/include argument boundaries.
            optional = subprocess.run([shutil.which("verilator"), "--lint-only", "--assert", "-Wno-fatal",
                                       "-Werror-USERFATAL", "--top-module", "Vicuna2CoreWrapper",
                                       "-f", str(out / "verilator.f")], cwd=out,
                                      text=True, capture_output=True)
            self.assertEqual(optional.returncode, 0, optional.stdout + optional.stderr)


if __name__ == "__main__":
    unittest.main()
