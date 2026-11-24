"""Offline tests for the Vicuna2 software runner; never start Make/SBT/RTL."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("run_vicuna2_tests", ROOT / "tools/run_vicuna2_tests.py")
RUN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN)

ASM = """80000000 <MiCo_Q8_MatMul>:
  80000000: 00000000 vle8.v v1,(a0)
  80000004: 00000000 vwcvt.x.x.v v2,v1
  80000008: 00000000 vwmacc.vv v4,v2,v2
  8000000c: 00000000 vredsum.vs v8,v4,v1
  80000010: 00000000 vmv.x.s a0,v8
80000100 <MiCo_Q8_MatMul_Ref>:
  80000100: 00000000 mul a0,a1,a2
"""


def plan(out="/tmp/vicuna2_runner_unit_unused", *extra):
    return RUN.make_plan(RUN.parser().parse_args(["--out", str(out), *extra]))


def log_for(p):
    cfg = p["config"]
    records = [("CASE", case) for case in RUN.smoke_cases(cfg["vlen"])]
    if cfg["benchmark"]:
        records += [("BENCH", case) for case in RUN.benchmark_cases(cfg["long_k"])]
    lines = [f"[info] VICUNA2_Q8_CONFIG vlenb={cfg['vlen']//8} vlmax={cfg['vlen']//8} "
             f"benchmark={int(cfg['benchmark'])} long_k={cfg['long_k']} "
             "layout=weights_NxK oracle=int64 eew_eq_sew=1 conformance=experimental"]
    checks = 2
    for kind, (case, m, k, n, name) in records:
        for epoch in range(2):
            row = f"VICUNA2_Q8_{kind} case={case} epoch={epoch} M={m} K={k} N={n}"
            checks += m*n + 2*66 + 64 + (m+n)*k
            if kind == "BENCH":
                row += f" macs={m*k*n} rvv_api_cycles=100 ref_api_cycles=300"
            lines.append(row + f" failures=0 name={name}")
    calls = len(records) * 2
    lines += [f"VICUNA2_Q8_SMOKE PASS cases=12 repeats=2 benchmark_cases={3 if cfg['benchmark'] else 0} "
              f"kernel_calls={calls} profile_calls={calls} checks={checks} failures=0",
              "[Done] Simulation done in 1 ms", "[success] Total time: 1 s"]
    return "\n".join(lines) + "\n"


class PlanTests(unittest.TestCase):
    def test_default_integer_cacheless_isolated_plan(self):
        p = plan()
        build = p["commands"]["build"]
        self.assertEqual(build[:2], ["make", "-B"])
        for flag in ("TARGET=vexii_soc", "OPT=rvv ref", "SPRAM=1", "RVV_BACKEND=vicuna2",
                     "RVV_Q8_EEW_EQ_SEW=1", "RVV_CACHE_MAINTENANCE=0", "MABI=ilp32",
                     "MARCH=rv32im_zve32x_zicsr_zifencei", "RAM_SIZE=512K"):
            self.assertIn(flag, build)
        self.assertNotIn("clean", build)
        for prefix in ("MAIN=", "BUILD="):
            value = next(item[len(prefix):] for item in build if item.startswith(prefix))
            self.assertTrue(Path(value).is_absolute())
            self.assertTrue(Path(value).is_relative_to(Path(p["out"])))
        sim = p["commands"]["sim_args"]
        for flag in ("--mico-vicuna2", "--with-rvm", "--with-rdtime", "--sparse-mem"):
            self.assertIn(flag, sim)
        for flag in ("--with-rvf", "--with-rvc", "--lsu-l1", "--l2-cache", "--with-coral-rvv-memory",
                     "--speed-printer"):
            self.assertNotIn(flag, sim)
        self.assertEqual(p["config"]["speed_printer"], "disabled")
        self.assertIn("not complete Zve32x", p["config"]["conformance"])
        self.assertEqual(p["config_sha256"], RUN.object_hash(p["config"]))
        self.assertEqual(p["commands_sha256"], RUN.object_hash(p["commands"]))

    def test_widths_benchmark_and_configuration_hash(self):
        p = plan("/tmp/vicuna2_width_unit", "--vlen", "256", "--lane-width", "64", "--mem-width", "64",
                 "--benchmark", "--long-k", "2048")
        self.assertEqual(p["config"]["vlen"], 256)
        self.assertTrue(p["config"]["benchmark"])
        self.assertEqual(RUN.benchmark_cases(2048), [(0, 8, 8, 8, "api_small"),
                                                    (1, 8, 256, 8, "api_medium"),
                                                    (2, 8, 2048, 8, "api_long")])
        self.assertNotEqual(p["config_sha256"], plan()["config_sha256"])
        extra = next(item for item in p["commands"]["build"] if item.startswith("EXTRA_CFLAGS="))
        self.assertIn("-DVICUNA2_BENCHMARK=1", extra)
        self.assertIn("-DVICUNA2_EXPECT_VLEN=256", extra)

    def test_invalid_configurations(self):
        for extra in (("--vlen", "96"), ("--vlen", "32"), ("--mem-width", "256"),
                      ("--lane-width", "256"), ("--timeout-cycles", "0"),
                      ("--wall-timeout", "0"), ("--long-k", "256"),
                      ("--long-k", "4097"), ("--conda-env", "name bad")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                plan("/tmp/vicuna2_invalid_unit", *extra)
        with self.assertRaisesRegex(ValueError, "whitespace"):
            plan("/tmp/vicuna2 invalid unit")

    def test_dry_run_does_not_create_files_or_probe_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "does_not_exist"
            with mock.patch.object(RUN, "compiler_info") as compiler, \
                 mock.patch.object(RUN, "execute") as execute, \
                 mock.patch.object(RUN, "snapshot_sources") as snapshot, \
                 contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(RUN.main(["--out", str(out), "--dry-run"]), 0)
            self.assertFalse(out.exists())
            compiler.assert_not_called(); execute.assert_not_called(); snapshot.assert_not_called()
            parsed = json.loads(stdout.getvalue())
            self.assertEqual(parsed["out"], str(out))


class LogTests(unittest.TestCase):
    def test_complete_smoke_with_exact_coverage(self):
        p = plan()
        result = RUN.check_log(log_for(p), p)
        self.assertTrue(result["passed"])
        self.assertEqual(result["kernel_calls"], 24)
        self.assertEqual(result["benchmark"], [])

    def test_benchmark_has_three_shapes_two_epochs(self):
        p = plan("/tmp/vicuna2_benchmark_unit", "--benchmark")
        result = RUN.check_log(log_for(p), p)
        self.assertEqual(result["kernel_calls"], 30)
        self.assertEqual([r["shape"] for r in result["benchmark"]],
                         [[8, 8, 8]]*2 + [[8, 256, 8]]*2 + [[8, 1024, 8]]*2)
        self.assertTrue(all(row["scalar_speedup"] == 3 for row in result["benchmark"]))

    def test_width_dependent_boundaries(self):
        p = plan("/tmp/vicuna2_width_log_unit", "--vlen", "256")
        text = log_for(p)
        self.assertIn("case=6 epoch=0 M=2 K=31 N=5", text)
        self.assertIn("case=11 epoch=1 M=2 K=65 N=7", text)
        self.assertTrue(RUN.check_log(text, p)["passed"])

    def test_speed_printer_may_split_uart(self):
        p = plan()
        text = log_for(p).replace("VICUNA2_Q8_SMOKE PASS", "VICUNA2_Q8_S[Info] Simulation speed : 1.0 kHz\nMOKE PASS")
        self.assertTrue(RUN.check_log(text, p)["passed"])

    def test_real_sbt_prefix_speed_interleaving_reassembles_case_and_pass(self):
        p = plan()
        original = log_for(p)
        text = "\n".join(line if line.startswith(("[info]", "[success]")) else "[info] " + line
                         for line in original.splitlines()) + "\n"
        text = text.replace("N=5 failures=0 name=VL_exact",
                            "N=[Info] Simulation speed :   19 kcycles/s\n[info] 5 failures=0 name=VL_exact", 1)
        text = text.replace("VICUNA2_Q8_CASE case=11",
                            "VICUNA2_Q8_CASE case[Info] Simulation speed :   19 kcycles/s\n[info] =11", 1)
        text = text.replace("VICUNA2_Q8_SMOKE PASS",
                            "VICUNA2_Q8_S[Info] Simulation speed :   19 kcycles/s\n[info] MOKE PASS", 1)
        self.assertEqual(RUN.normalize(text), RUN.normalize(original))
        result = RUN.check_log(text, p)
        self.assertEqual(result["checks"], 12490)
        self.assertEqual(result["kernel_calls"], 24)

    def test_split_path_annotated_mismatch_never_becomes_pass(self):
        p = plan()
        for path in ("rvv", "ref"):
            diagnostic = ("[info] VICUNA2_Q8_MIS[Info] Simulation speed : 19 kcycles/s\n"
                          f"[info] MATCH path={path} case=1 epoch=1 word=1 got_bits=0 expected_bits=507904\n")
            with self.subTest(path=path), self.assertRaises(ValueError):
                RUN.check_log(diagnostic + log_for(p), p)

    def test_rejects_incomplete_duplicate_and_wrong_order(self):
        p = plan(); text = log_for(p)
        for bad in (text.replace("[Done] Simulation done in 1 ms\n", ""),
                    text.replace("[success] Total time: 1 s\n", ""),
                    text + "[success] Total time: 2 s\n",
                    text + "unexpected trailing output\n",
                    text.replace("[Done] Simulation done in 1 ms", "[Done] Simulation done\n[Done] Simulation done"),
                    text.replace("VICUNA2_Q8_SMOKE PASS", "[Done] Simulation done\nVICUNA2_Q8_SMOKE PASS"),
                    text.replace("VICUNA2_Q8_SMOKE PASS cases=12", "VICUNA2_Q8_SMOKE PASS cases=13"),
                    text.replace("profile_calls=24", "profile_calls=23"),
                    text.replace("checks=", "checks=9", 1)):
            with self.subTest(bad=bad[-300:]), self.assertRaises(ValueError):
                RUN.check_log(bad, p)
        summary = next(line for line in text.splitlines() if line.startswith("VICUNA2_Q8_SMOKE"))
        with self.assertRaises(ValueError):
            RUN.check_log(text.replace(summary, summary + "\n" + summary), p)

    def test_rejects_traps_failures_timeouts_and_uart_faults(self):
        p = plan(); text = log_for(p)
        for diagnostic in ("VICUNA2_Q8_TRAP mcause=2", "TRAP", "simulation timeout", "timed out",
                           "[error] build failed", "UART FRAME ERROR", "Exception in thread main",
                           "Assertion failed: context", "VICUNA2_Q8_FAIL oracle_overflow",
                           "VICUNA2_Q8_MISMATCH word=1"):
            with self.subTest(diagnostic=diagnostic), self.assertRaises(ValueError):
                RUN.check_log(diagnostic + "\n" + text, p)
        with self.assertRaises(ValueError):
            RUN.check_log(text.replace("failures=0 name=small", "failures=1 name=small", 1), p)

    def test_rejects_missing_malformed_duplicate_or_reordered_case(self):
        p = plan(); text = log_for(p)
        first = next(line for line in text.splitlines() if line.startswith("VICUNA2_Q8_CASE"))
        for bad in (text.replace(first + "\n", ""), text.replace(first, first + "\n" + first),
                    text.replace("case=0 epoch=0", "case=0 epoch=2", 1),
                    text.replace("M=1 K=3 N=5", "M=1 K=4 N=5", 1),
                    text.replace("name=Kzero", "name=other", 1),
                    text.replace("failures=0 name=small", "failure=0 name=small", 1)):
            with self.subTest(bad=bad[:500]), self.assertRaises(ValueError):
                RUN.check_log(bad, p)

    def test_rejects_config_mismatch_or_duplicate(self):
        p = plan(); text = log_for(p)
        config = text.splitlines()[0]
        for bad in (text.replace("vlenb=16", "vlenb=32"), text.replace("eew_eq_sew=1", "eew_eq_sew=0"),
                    text.replace(config, config + "\n" + config)):
            with self.assertRaises(ValueError):
                RUN.check_log(bad, p)

    def test_benchmark_requires_positive_cycles_and_exact_macs(self):
        p = plan("/tmp/vicuna2_bench_bad_unit", "--benchmark"); text = log_for(p)
        for bad in (text.replace("rvv_api_cycles=100", "rvv_api_cycles=0", 1),
                    text.replace("ref_api_cycles=300", "ref_api_cycles=0", 1),
                    text.replace("macs=512", "macs=513", 1)):
            with self.assertRaises(ValueError):
                RUN.check_log(bad, p)


class AssemblyAndExecutionTests(unittest.TestCase):
    def test_smoke_diagnostics_keep_local_budget_and_both_path_labels(self):
        text = (ROOT / "sw/tests/vicuna2_q8_smoke.c").read_text()
        self.assertIn('text("VICUNA2_Q8_MISMATCH path="); text(path);', text)
        self.assertIn('field(" case=", case_id); field(" epoch=", epoch);', text)
        self.assertIn("unsigned printed = 0;", text)
        self.assertIn("if (printed < 4)", text)
        self.assertNotIn("if (failures < 4)", text)
        self.assertIn('check_output(output, expected, m * n, epoch, "rvv", id);', text)
        self.assertIn('check_output(ref_output, expected, m * n, epoch, "ref", id);', text)

    def test_disassembly_chain_and_scalar_reference(self):
        self.assertTrue(RUN.check_assembly(ASM)["scalar_reference_present"])
        for missing in ("vle8.v", "vwcvt.x.x.v", "vwmacc.vv", "vredsum.vs", "vmv.x.s"):
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                RUN.check_assembly(ASM.replace(missing, "nop"))
        with self.assertRaises(ValueError):
            RUN.check_assembly(ASM.replace("mul a0,a1,a2", "vsetvli a0,a1,e8,m1"))
        with self.assertRaises(ValueError):
            RUN.check_assembly(ASM.replace("MiCo_Q8_MatMul_Ref", "not_the_ref"))

    def test_build_only_never_starts_simulator_and_never_claims_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            commands = []
            def fake_execute(command, log, env, timeout):
                commands.append(command)
                self.assertEqual(command[0], "make")
                main = Path(next(value[5:] for value in command if value.startswith("MAIN=")))
                main.with_suffix(".elf").write_bytes(b"fake ELF")
                main.with_suffix(".asm").write_text(ASM)
            with mock.patch.object(RUN, "snapshot_sources", return_value={}), \
                 mock.patch.object(RUN, "verify_sources"), \
                 mock.patch.object(RUN, "compiler_info", return_value={"version": "mock"}), \
                 mock.patch.object(RUN, "execute", side_effect=fake_execute), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(RUN.main(["--out", str(out), "--build-only"]), 0)
            self.assertEqual(len(commands), 1)
            result = json.loads((out / "result.json").read_text())
            self.assertEqual(result["status"], "built_not_simulated")
            self.assertFalse(result["passed"])
            self.assertFalse(result["simulation_ran"])
            self.assertEqual(result["elf_sha256"], RUN.digest(out / "vicuna2_q8_smoke.elf"))
            self.assertFalse((out / "simulation.log").exists())
            self.assertTrue((out / "commands.json").exists())
            with self.assertRaises(FileExistsError), contextlib.redirect_stdout(io.StringIO()):
                RUN.main(["--out", str(out), "--build-only"])

    def test_command_failure_is_recorded_not_published_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "failed"
            with mock.patch.object(RUN, "snapshot_sources", return_value={}), \
                 mock.patch.object(RUN, "compiler_info", return_value={}), \
                 mock.patch.object(RUN, "execute", side_effect=RuntimeError("failed build")), \
                 self.assertRaisesRegex(RuntimeError, "failed build"):
                RUN.main(["--out", str(out), "--build-only"])
            result = json.loads((out / "result.json").read_text())
            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["passed"])

    def test_source_drift_and_inventory_changes_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "source.c"; file.write_text("one")
            hashes = {"source.c": RUN.digest(file)}
            with mock.patch.object(RUN, "ROOT", root), mock.patch.object(RUN, "source_paths", return_value=[file]):
                RUN.verify_sources(hashes)
                file.write_text("two")
                with self.assertRaisesRegex(ValueError, "source drift"):
                    RUN.verify_sources(hashes)
                with mock.patch.object(RUN, "source_paths", return_value=[]), \
                     self.assertRaisesRegex(ValueError, "inventory changed"):
                    RUN.verify_sources(hashes)

    def test_conservative_backend_is_explicit_in_makefile(self):
        text = (ROOT / "sw/MiCo-Lib/targets/vexii_soc.mk").read_text()
        self.assertIn("RVV_BACKEND ?= coral", text)
        self.assertIn("RVV_Q8_EEW_EQ_SEW ?= 1", text)
        self.assertIn("-DMICO_RVV_BACKEND_CORAL=1", text)
        self.assertIn("-DMICO_RVV_BACKEND_VICUNA2=1", text)
        self.assertIn("ifneq ($(RVV_Q8_EEW_EQ_SEW),1)", text)
        self.assertIn("mixed-EEW gate is implemented", text)


if __name__ == "__main__":
    unittest.main()
