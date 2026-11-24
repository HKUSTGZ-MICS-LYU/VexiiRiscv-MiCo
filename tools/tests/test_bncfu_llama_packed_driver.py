"""Estimator-only fixture/provenance tests; builds and simulators are mocked."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bncfu_e2e_llama_benchmark as driver
from bncfu_llama_fixtures import fixture_keys, parse_model_metadata


def arguments(switch=1, **overrides):
    values = dict(bncfu_int8_matmul=switch, bncfu_packed_vlen=256,
        bncfu_packed_qtype="1.5b", verify_q8_fixtures=False, no_quantized_weights=False,
        dry_run=False, force_build=False, force_sim=False, compare_mode="all_selected",
        extra_cflag=None, case="best", prefill_len=64, decode_steps=1,
        decode_context_len=64, prefill_lm_heads=1, profile_repeats=1, kv_group_size=32)
    values.update(overrides)
    return argparse.Namespace(**values)


def raw_model(w8=False):
    header = bytearray(256)
    struct.pack_into("<II7i", header, 0, 0x616B3432, 1, 32, 64, 2, 2, 2, 5, 64)
    header[36] = 1
    return bytes(header) + bytes(5 * 32 * 4) + bytes([8 if w8 else 2, 8] * 14) + b"opaque raw weights"


def evidence(case, args):
    lines = []
    keys = fixture_keys(parse_model_metadata(case.bin_path.read_bytes()))
    for n, d, _, _ in keys:
        lines.append(f"[info] LLAMA_Q8_FIXTURE_VERIFY n={n} d={d} elements={d} status=PASS format={driver.q8_weight_format(args)}")
    lines += ["[info] MODEL_CONFIG dim=32 hidden_dim=64 n_layers=2 n_heads=2 n_kv_heads=2 vocab_size=5 seq_len=64",
              "[info] MATMUL_SAMPLE n=32 d=5 wq=8 aq=8 total=100 qmatmul=80 quant=10 fmatmul=0"]
    for name in ("PREFILL_PROFILE", "PREFILL_PER_TOKEN_PROFILE", "DECODE_PROFILE",
                 "DECODE_PER_TOKEN_PROFILE", "TOTAL_ESTIMATE"):
        lines.append(f"[info] {name} total=1000 qmatmul=100 quant=100 fmatmul=0 attention=100 softmax=10 rmsnorm=10 rope=10 kv_quant=10 swiglu=10 residual=10 lm_head=100")
    return "\n".join(lines + ["[info] [Done] Simulation done in 10 ms", "[success] Total time: 1 s"]) + "\n"


class PackedDriverTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="llama-packed-driver-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.vexii = self.root / "vexii"
        self.sw = self.vexii / "sw"
        self.sw.mkdir(parents=True)
        for name in ("Makefile", "llama2_perf_est.c", "llama2_config.h", "llama2_q8_fixture_verify.h"):
            (self.sw / name).write_text("/* temporary mocked source: " + name + " */\n")
        self.kernel = self.sw / "MiCo-Lib/targets/vexii_soc/bncfu"
        self.kernel.mkdir(parents=True)
        recoder = TOOLS.parent / "sw/MiCo-Lib/targets/vexii_soc/bncfu/weight_recode.py"
        (self.kernel / "weight_recode.py").write_bytes(recoder.read_bytes())
        for name in ("kernel.c", "kernel.h", "crt.S", "target.mk", "soc.ld"):
            (self.kernel / name).write_text("temporary source\n")
        self.scala = self.vexii / "src/Test.scala"
        self.scala.parent.mkdir()
        self.scala.write_text("// temporary Scala source\n")
        self.launcher = self.vexii / "sim_soc_bncfu.sh"
        self.launcher.write_text("# temporary launcher\n")
        self.out = self.root / "out"
        self.model = self.root / "tiny.bin"
        self.model.write_bytes(raw_model())
        self.case = driver.LlamaCase("tiny", self.model)
        self.hw = driver.HardwarePreset("bncfu_256_quant64", True, backend="bncfu",
            vlen=256, width=128, reg_depth=3, quant_width=64, with_q2=False,
            with_q2t=True, with_q8=True)
        self.variant = driver.VARIANTS["kivi_bncfu"]
        self.args = arguments()
        self.calls = []
        self.sim_text = None
        self.compiler = {"command": "mock-cc", "path": None, "sha256": "mock-A"}
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.object(driver, "SW", self.sw))
        self.stack.enter_context(mock.patch.object(driver, "VEXII_ROOT", self.vexii))
        self.stack.enter_context(mock.patch.object(driver, "REPO_ROOT", self.root))
        self.stack.enter_context(mock.patch.object(driver, "compiler_identity", side_effect=lambda hw: dict(self.compiler)))
        self.runner = self.stack.enter_context(mock.patch.object(driver, "run_command", side_effect=self.fake_run))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def fake_run(self, command, log_path, cwd, env, dry_run):
        self.calls.append(command)
        if dry_run:
            return 0
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if command[0] == "make":
            values = dict(arg.split("=", 1) for arg in command if "=" in arg)
            main = Path(values["MAIN"])
            self.assertTrue(main.is_absolute())
            self.assertTrue(Path(str(main) + ".c").exists())
            Path(str(main) + ".elf").write_bytes(b"mock ELF " + str(len(self.calls)).encode())
            log_path.write_text("mock build completed\n")
        else:
            log_path.write_text(self.sim_text if self.sim_text is not None else evidence(self.case, self.args))
        return 0

    def generate(self):
        driver.generate_case_fixtures(self.case, self.out, self.args)
        self.assertTrue(driver.fixture_export_valid(self.case, self.out, self.args))

    def build(self):
        elf, rc = driver.build_elf(self.case, self.hw, self.variant, self.out, self.args)
        self.assertEqual(rc, 0)
        return elf

    def simulate(self, elf):
        return driver.simulate(self.case, self.hw, self.variant, elf, self.out, self.args)

    def test_compile_flags_format_selection_and_legacy_names(self):
        legacy = arguments(0)
        values = driver.make_vars(self.case, self.hw, self.variant, legacy)
        self.assertNotIn("LLAMA_Q8_FIXTURE_VERIFY", values["EXTRA_CFLAGS"])
        self.assertNotIn("LLAMA_BNCFU_PACKED_FIXTURES", values["EXTRA_CFLAGS"])
        self.assertEqual(driver.artifact_variant_name(self.variant, legacy), "kivi_bncfu_best_int8mm0")
        verify = arguments(0, verify_q8_fixtures=True)
        flags = driver.make_vars(self.case, self.hw, self.variant, verify)["EXTRA_CFLAGS"]
        self.assertIn("-DLLAMA_Q8_FIXTURE_VERIFY=1", flags)
        self.assertNotIn("LLAMA_BNCFU_PACKED_FIXTURES", flags)
        driver.configure_int8_matmul(self.args, [self.hw], [self.variant])
        self.assertTrue(self.args.verify_q8_fixtures)
        values = driver.make_vars(self.case, self.hw, self.variant, self.args)
        self.assertIn("-DLLAMA_BNCFU_PACKED_FIXTURES=1", values["EXTRA_CFLAGS"])
        self.assertIn("-DLLAMA_Q8_FIXTURE_VERIFY=1", values["EXTRA_CFLAGS"])
        self.assertEqual(values["BNCFU_WITH_Q2"], "0")
        self.assertTrue(driver.artifact_variant_name(self.variant, self.args).endswith("_v256_ternary3_q8verify1"))
        q2 = driver.HardwarePreset("q2", True, with_q2=True)
        args = arguments()
        driver.configure_int8_matmul(args, [q2], [self.variant])
        self.assertEqual(driver.q8_weight_format(args), "bncfu-radix4-v1")
        self.assertEqual(driver.make_vars(self.case, q2, self.variant, args)["BNCFU_WITH_Q2"], "1")

    def test_rejects_generic_mixed_empty_unquantized_or_conflicting_flags(self):
        generic = driver.HardwarePreset("generic", False)
        other = driver.HardwarePreset("v128", True, vlen=128)
        q2 = driver.HardwarePreset("q2", True, with_q2=True)
        for hws, variants, message in (
            ([generic], [driver.VARIANTS["kivi_generic"]], "BNCFU hardware"),
            ([self.hw], [driver.VARIANTS["kivi_generic"]], "OPT=bncfu"),
            ([self.hw, other], [self.variant], "one common VLEN/qtype"),
            ([self.hw, q2], [self.variant], "one common VLEN/qtype"),
            ([], [self.variant], "at least one selected")):
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                driver.configure_int8_matmul(arguments(), hws, variants)
        with self.assertRaisesRegex(SystemExit, "quantized"):
            driver.configure_int8_matmul(arguments(no_quantized_weights=True), [self.hw], [self.variant])
        for flag in ("-DUSE_ALT_LAYOUT", "-UVLEN", "-DBNCFU_INT8_MATMUL=0", "-DLLAMA_Q8_FIXTURE_VERIFY=0"):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                driver.configure_int8_matmul(arguments(extra_cflag=[flag]), [self.hw], [self.variant])

    def test_dry_run_missing_model_generates_no_fixtures_or_workspace(self):
        args = arguments(dry_run=True)
        case = driver.LlamaCase("missing", self.root / "missing.bin")
        driver.generate_case_fixtures(case, self.out, args)
        elf, rc = driver.build_elf(case, self.hw, self.variant, self.out, args)
        self.assertEqual(rc, 0)
        driver.simulate(case, self.hw, self.variant, elf, self.out, args)
        self.assertFalse(self.out.exists())
        self.assertEqual(len(self.calls), 2)
        make = self.calls[0]
        self.assertTrue(any(arg.startswith("EXTRA_INCLUDES=") and "fixtures" in arg for arg in make))
        self.assertTrue(any(arg.startswith("MAIN=") and "/workspaces/" in arg for arg in make))

    def test_fixture_hashes_producers_and_raw_model_preservation(self):
        raw = self.model.read_bytes()
        self.generate()
        self.assertEqual(self.model.read_bytes(), raw)
        paths = driver.fixture_paths(self.case, self.out, self.args)
        for path in paths:
            original = path.read_bytes()
            path.write_bytes(original + b"tampered")
            self.assertFalse(driver.fixture_export_valid(self.case, self.out, self.args))
            path.write_bytes(original)
            self.assertTrue(driver.fixture_export_valid(self.case, self.out, self.args))
        recoder = self.kernel / "weight_recode.py"
        original = recoder.read_bytes()
        recoder.write_bytes(original + b"\n# producer changed\n")
        self.assertFalse(driver.fixture_export_valid(self.case, self.out, self.args))
        recoder.write_bytes(original)
        self.model.write_bytes(raw + b"changed opaque weights")
        self.assertFalse(driver.fixture_export_valid(self.case, self.out, self.args))
        self.generate()
        self.assertEqual(self.model.read_bytes(), raw + b"changed opaque weights")
        packing = json.loads(paths[2].read_text())
        self.assertEqual(packing["model_sha256"], driver.sha256_file(self.model))

    def test_missing_verified_fixtures_fail_before_cached_elf(self):
        name = driver.artifact_variant_name(self.variant, self.args)
        cached = self.out / "elfs" / f"tiny__{self.hw.name}__{name}.elf"
        cached.parent.mkdir(parents=True)
        cached.write_bytes(b"unverified cached ELF")
        with self.assertRaisesRegex(SystemExit, "requires verified fixtures"):
            self.build()
        self.runner.assert_not_called()

    def test_isolated_build_cache_binds_sources_flags_elf_and_compiler(self):
        shared = self.sw / "llama2_perf_est.elf"
        shared.write_bytes(b"shared staging must survive")
        self.generate()
        elf = self.build()
        values = driver.execution_make_vars(self.case, self.hw, self.variant, self.out, self.args)
        self.assertTrue(values["MAIN"].startswith(str(self.out.resolve() / "workspaces")))
        self.assertTrue(values["BUILD"].endswith("/objects"))
        self.assertIn(str(driver.fixture_paths(self.case, self.out, self.args)[0].parent), values["EXTRA_INCLUDES"])
        self.assertEqual(values["LLAMA2_BIN"], str(self.model.resolve()))
        self.assertEqual(shared.read_bytes(), b"shared staging must survive")
        calls = len(self.calls)
        self.assertEqual(self.build(), elf)
        self.assertEqual(len(self.calls), calls)
        elf.write_bytes(b"modified ELF")
        self.build()
        self.assertEqual(len(self.calls), calls + 1)
        for path in (self.sw / "llama2_config.h", self.sw / "llama2_q8_fixture_verify.h",
                     self.kernel / "kernel.c", self.kernel / "kernel.h", self.kernel / "crt.S",
                     self.kernel / "target.mk", self.kernel / "soc.ld"):
            before = len(self.calls)
            path.write_text(path.read_text() + "changed\n")
            self.build()
            self.assertEqual(len(self.calls), before + 1, str(path))
        before = len(self.calls)
        self.args.extra_cflag = ["-DTEST_FINGERPRINT=1"]
        self.build()
        self.assertEqual(len(self.calls), before + 1)
        self.compiler["sha256"] = "mock-B"
        self.build()
        self.assertEqual(len(self.calls), before + 2)
        self.assertEqual(shared.read_bytes(), b"shared staging must survive")

    def test_verify_raw_mode_is_isolated_without_packed_fixture_export(self):
        self.args = arguments(0, verify_q8_fixtures=True)
        shared = self.sw / "llama2_perf_est.elf"
        shared.write_bytes(b"do not overwrite")
        elf = self.build()
        self.assertFalse((self.out / "fixtures").exists())
        log, rc = self.simulate(elf)
        self.assertEqual(rc, 0)
        self.assertIn("format=raw-int8", log.read_text())
        self.assertEqual(shared.read_bytes(), b"do not overwrite")
        self.assertIn("_int8mm0_q8verify1", str(elf))
        self.assertTrue(driver.verified_elf(self.case, self.hw, self.variant, elf, self.out, self.args))

    def test_sim_cache_binds_elf_command_source_and_log_hash(self):
        self.generate()
        elf = self.build()
        log, rc = self.simulate(elf)
        self.assertEqual(rc, 0)
        before = len(self.calls)
        self.simulate(elf)
        self.assertEqual(len(self.calls), before)
        log.write_text(log.read_text() + "untrusted appended bytes\n")
        self.simulate(elf)
        self.assertEqual(len(self.calls), before + 1)
        self.scala.write_text("// changed Scala\n")
        self.simulate(elf)
        self.assertEqual(len(self.calls), before + 2)
        self.launcher.write_text("# changed launcher\n")
        self.simulate(elf)
        self.assertEqual(len(self.calls), before + 3)
        original = driver.sim_command
        with mock.patch.object(driver, "sim_command", side_effect=lambda hw, path: original(hw, path) + ["--extra-test-option"]):
            self.simulate(elf)
        self.assertEqual(len(self.calls), before + 4)
        elf.write_bytes(b"tampered ELF")
        with self.assertRaisesRegex(SystemExit, "provenance-bound ELF"):
            self.simulate(elf)

    def test_missing_wrong_duplicate_late_or_incomplete_verification_fails(self):
        self.generate()
        elf = self.build()
        good = evidence(self.case, self.args)
        first, rest = good.split("\n", 1)
        malformed = (rest, first + "\n" + good,
            good.replace("elements=5", "elements=4"), good.replace("status=PASS", "status=FAIL"),
            good.replace("format=bncfu-ternary3-v1", "format=raw-int8"),
            rest + first + "\n", good.replace("[success]", "[not-success]"),
            good.replace("[Done] Simulation done", "[not-done]"), good + "[error] simulator crash\n")
        for text in malformed:
            with self.subTest(text=text[-100:]):
                self.sim_text = text
                _, rc = self.simulate(elf)
                self.assertEqual(rc, 1)
        self.sim_text = good
        log, rc = self.simulate(elf)
        self.assertEqual(rc, 0)
        self.assertTrue(log.with_suffix(".log.fixture.json").exists())

    def test_multiple_shapes_require_complete_coverage_and_report_all_elements(self):
        self.model.write_bytes(raw_model(w8=True))
        self.generate()
        elf = self.build()
        log, rc = self.simulate(elf)
        self.assertEqual(rc, 0)
        row = driver.parse_log(self.case, self.hw, self.variant, self.args, log, 0, rc)
        self.assertTrue(row["q8_fixture_verified"])
        self.assertEqual(row["q8_fixture_verify_samples"], 4)
        self.assertEqual(row["q8_fixture_verify_elements"], 32 + 64 + 32 + 5)
        self.assertEqual(row["benchmark_scope"], "estimator-only")
        self.assertEqual(row["model_file_format"], "raw-metadata")
        self.assertEqual(row["q8_weight_format"], "bncfu-ternary3-v1")
        self.assertEqual(row["model_sha256"], driver.sha256_file(self.model))
        self.args.force_sim = True
        self.sim_text = "\n".join(log.read_text().splitlines()[1:])
        self.assertEqual(self.simulate(elf)[1], 1)

    def test_completed_verified_log_accepts_ansi_colored_sbt_markers(self):
        good = evidence(self.case, self.args)
        colored = good.replace(
            "[Done] Simulation done",
            "\x1b[0m[Done]\x1b[0m Simulation done",
        ).replace(
            "[success]",
            "\x1b[0m[\x1b[32msuccess\x1b[0m]",
        )
        self.assertNotIn("[success]", colored)
        self.assertTrue(driver.completed_verified_log(colored, self.case, self.args))

    def test_interleaved_speed_reports_preserve_verify_fields_and_profile_numbers(self):
        self.model.write_bytes(raw_model(w8=True))
        good = evidence(self.case, self.args)
        speed = "\x1b[36m[Info] Simulation speed : 31 kcycles/s\x1b[0m\n"
        injected = (good.replace("n=32", "n=3" + speed + "2")
                    .replace("d=32", "d=3" + speed + "2")
                    .replace("elements=32", "elements=3" + speed + "2")
                    .replace("TOTAL_ESTIMATE total=1000", "TOTAL_ESTIMATE total=10" + speed + "00")
                    .replace("qmatmul=100", "qmatmul=1" + speed + "00"))
        self.assertNotEqual(injected, good)
        self.assertEqual(driver.normalize_sim_text(injected), driver.normalize_sim_text(good))
        self.assertTrue(driver.completed_verified_log(injected, self.case, self.args))
        log = self.root / "interleaved.log"
        log.write_text(injected)
        row = driver.parse_log(self.case, self.hw, self.variant, self.args, log, 0, 0)
        self.assertTrue(row["q8_fixture_verified"])
        self.assertEqual(row["q8_fixture_verify_samples"], 4)
        self.assertEqual(row["q8_fixture_verify_elements"], 133)
        self.assertEqual(row["primary_cycles"], 1000)
        self.assertEqual(row["qmatmul_cycles"], 100)
        self.assertEqual(row["prefill_per_token_cycles"], 1000)
        self.assertEqual(row["decode_per_token_cycles"], 1000)

    def test_real_cli_estimator_uses_runlocal_artifacts_and_records_scope(self):
        raw = self.model.read_bytes()
        shared = self.sw / "llama2_perf_est.elf"
        shared.write_bytes(b"shared ELF untouched")
        argv = [driver.__name__, "--models", str(self.model), "--variants", "kivi_bncfu",
                "--compare-mode", "all_selected", "--bncfu-int8-matmul", "1",
                "--case", "best", "--prefill-len", "64", "--decode-context-len", "64",
                "--out-dir", str(self.out), "--force-build", "--force-sim"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(driver, "select_hardware", return_value=[self.hw]):
            driver.main()
        manifest = json.loads((self.out / "manifest.json").read_text())
        rows = json.loads((self.out / "results.json").read_text())
        self.assertTrue(manifest["args"]["verify_q8_fixtures"])
        self.assertEqual(manifest["benchmark_scope"], "estimator-only")
        self.assertEqual(manifest["q8_weight_format"], "bncfu-ternary3-v1")
        self.assertTrue(rows[0]["q8_fixture_verified"])
        self.assertEqual(self.model.read_bytes(), raw)
        self.assertEqual(shared.read_bytes(), b"shared ELF untouched")
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(any(arg.startswith("MAIN=") and "/workspaces/" in arg for arg in self.calls[0]))

    def test_fixture_hardware_mismatch_rejects_before_build_or_sim(self):
        self.generate()
        elf = self.build()
        other = driver.HardwarePreset("v128", True, vlen=128)
        before = len(self.calls)
        with self.assertRaisesRegex(SystemExit, "matching BNCFU"):
            driver.build_elf(self.case, other, self.variant, self.out, self.args)
        with self.assertRaisesRegex(SystemExit, "matching BNCFU"):
            driver.simulate(self.case, other, self.variant, elf, self.out, self.args)
        self.assertEqual(len(self.calls), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
