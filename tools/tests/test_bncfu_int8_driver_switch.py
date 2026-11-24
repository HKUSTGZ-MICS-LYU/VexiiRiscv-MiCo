"""Offline driver-switch regressions: no Torch, build, or RTL simulation needed."""
import argparse
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
# Fail explicitly if a driver starts importing the expensive model stack.
_original_import = __import__


def lightweight_import(name, *args, **kwargs):
    if name.split(".")[0] in ("torch", "torchvision"):
        raise AssertionError("Benchmark driver tests must not import Torch")
    return _original_import(name, *args, **kwargs)


with mock.patch("builtins.__import__", side_effect=lightweight_import):
    llama = importlib.import_module("bncfu_e2e_llama_benchmark")
    kivi = importlib.import_module("bncfu_e2e_kivi_benchmark")
DRIVERS = (llama, kivi)


def arguments(switch=0, **overrides):
    values = dict(
        bncfu_int8_matmul=switch, bncfu_packed_vlen=256,
        bncfu_packed_qtype="1.5b", reuse_raw_models=None,
        dry_run=True, force_build=False,
        force_sim=False, force_codegen=False, compare_mode="all_selected",
        extra_cflag=None, test_num=1, case="legacy", prefill_len=128,
        decode_steps=1, decode_context_len=128, prefill_lm_heads=1,
        profile_repeats=1, kv_group_size=32, num_workers=0, benchmark_mode=True,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def model_for(driver):
    if driver is llama:
        return llama.LlamaCase("fixture", Path("/missing/raw.bin"))
    return kivi.ModelCase("fixture", "fixture", None)


def make_vars(driver, hw, variant, args):
    if driver is llama:
        return driver.make_vars(model_for(driver), hw, variant, args)
    return driver.make_vars(hw, variant, args)


class Int8DriverSwitchTests(unittest.TestCase):
    def setUp(self):
        self.hw = llama.HardwarePreset(
            "bncfu_quant64", enable_bncfu=True, backend="bncfu",
            with_q2t=True, with_q8=True,
        )

    def test_make_switch_is_explicit_and_independent_of_quant_hardware(self):
        for driver in DRIVERS:
            variant = driver.VARIANTS["kivi_bncfu"]
            for quant in (False, True):
                hw = llama.HardwarePreset("bncfu", True, with_q8=quant)
                for switch in (0, 1):
                    with self.subTest(driver=driver.__name__, quant=quant, switch=switch):
                        values = make_vars(driver, hw, variant, arguments(switch))
                        self.assertEqual(values["BNCFU_INT8_MATMUL"], str(switch))
                        self.assertEqual(values["BNCFU_Q8"], str(int(quant)))
                        self.assertEqual(values["OPT"], "bncfu")
                        self.assertEqual(values["SPRAM"], "1")

    def test_non_bncfu_baseline_selection_and_flags_are_unchanged(self):
        hw = llama.HardwarePreset("baseline_fpu", enable_bncfu=False)
        for driver in DRIVERS:
            variant = driver.VARIANTS["kivi_generic"]
            zero = make_vars(driver, hw, variant, arguments(0))
            one = make_vars(driver, hw, variant, arguments(1))
            for values in (zero, one):
                self.assertNotIn("OPT", values)
                self.assertNotIn("BNCFU_Q8", values)
                self.assertEqual(values["MARCH"], hw.march)
            self.assertEqual(zero["EXTRA_CFLAGS"], one["EXTRA_CFLAGS"])
            self.assertEqual(
                {k: v for k, v in zero.items() if k not in ("BUILD", "BNCFU_INT8_MATMUL")},
                {k: v for k, v in one.items() if k not in ("BUILD", "BNCFU_INT8_MATMUL")},
            )
            old_args = arguments()
            del old_args.bncfu_int8_matmul
            self.assertEqual(make_vars(driver, hw, variant, old_args), zero)

    def test_build_and_sim_caches_do_not_cross_switch_values(self):
        for driver in DRIVERS:
            with self.subTest(driver=driver.__name__), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                model = model_for(driver)
                variant = driver.VARIANTS["kivi_bncfu"]
                with mock.patch.object(driver, "run_command", return_value=0) as run, contextlib.redirect_stdout(io.StringIO()):
                    elf0, _ = driver.build_elf(model, self.hw, variant, out, arguments(0))
                    elf0.parent.mkdir(parents=True)
                    elf0.write_bytes(b"cached switch 0")
                    log0, _ = driver.simulate(model, self.hw, variant, elf0, out, arguments(0))
                    log0.parent.mkdir(parents=True)
                    log0.write_text("[success]\n")
                    run.reset_mock()
                    driver.build_elf(model, self.hw, variant, out, arguments(0))
                    driver.simulate(model, self.hw, variant, elf0, out, arguments(0))
                    run.assert_not_called()
                    elf1, _ = driver.build_elf(model, self.hw, variant, out, arguments(1))
                    self.assertTrue(run.called)
                    self.assertIn("BNCFU_INT8_MATMUL=1", run.call_args.args[0])
                    run.reset_mock()
                    log1, _ = driver.simulate(model, self.hw, variant, elf1, out, arguments(1))
                    run.assert_called_once()
                self.assertNotEqual(elf0, elf1)
                self.assertNotEqual(log0, log1)
                self.assertNotEqual(
                    make_vars(driver, self.hw, variant, arguments(0))["BUILD"],
                    make_vars(driver, self.hw, variant, arguments(1))["BUILD"],
                )
                self.assertIn("int8mm0", str(elf0))
                self.assertEqual(variant.name, "kivi_bncfu")

    def test_real_flag_one_requires_supported_verified_inputs_before_cached_build(self):
        for driver in DRIVERS:
            with self.subTest(driver=driver.__name__), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                variant = driver.VARIANTS["kivi_bncfu"]
                model = model_for(driver)
                with mock.patch.object(driver, "run_command", return_value=0), contextlib.redirect_stdout(io.StringIO()):
                    elf, _ = driver.build_elf(model, self.hw, variant, out, arguments(1))
                elf.parent.mkdir(parents=True)
                elf.write_bytes(b"must not bypass guard")
                with mock.patch.object(driver, "run_command") as run:
                    message = "requires verified fixtures" if driver is llama else "requires a verified export"
                    with self.assertRaisesRegex(SystemExit, message):
                        driver.build_elf(model, self.hw, variant, out, arguments(1, dry_run=False))
                    run.assert_not_called()
                driver.ensure_int8_matmul_supported(arguments(0, dry_run=False))

    def test_codegen_cache_is_switch_specific_and_dry_run_never_copies(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            generated = out / "generated_models" / "int8mm0"
            generated.mkdir(parents=True)
            for suffix in ("model.generated", "h", "bin"):
                (generated / f"fixture.{suffix}").write_text("cached raw export")
            model = model_for(kivi)
            with mock.patch.object(kivi, "run_command", return_value=0) as run, mock.patch.object(kivi.shutil, "copy2") as copy, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(kivi.generate_model(model, out, arguments(0)), 0)
                run.assert_not_called()
                copy.assert_not_called()
                self.assertEqual(kivi.generate_model(model, out, arguments(1)), 0)
                run.assert_called_once()
                run.reset_mock()
                with self.assertRaisesRegex(SystemExit, "validated VLEN/qtype"):
                    kivi.generate_model(model, out, arguments(1, dry_run=False, bncfu_packed_vlen=None))
                run.assert_not_called()
                copy.assert_not_called()

    def test_cli_default_and_flag_one_preview_record_metadata(self):
        for driver in DRIVERS:
            for switch in (0, 1):
                with self.subTest(driver=driver.__name__, switch=switch), tempfile.TemporaryDirectory() as directory:
                    out = Path(directory)
                    argv = [str(TOOLS / f"{driver.__name__}.py"), "--dry-run", "--models", "fixture",
                            "--variants", "kivi_bncfu", "--compare-mode", "all_selected", "--out-dir", str(out)]
                    if switch:
                        argv += ["--bncfu-int8-matmul", "1"]
                    stdout = io.StringIO()
                    with mock.patch.object(sys, "argv", argv), mock.patch.object(driver, "select_hardware", return_value=[self.hw]), mock.patch.object(driver, "run_command", return_value=0) as run, contextlib.redirect_stdout(stdout):
                        driver.main()
                    manifest = json.loads((out / "manifest.json").read_text())
                    self.assertEqual(manifest["args"]["bncfu_int8_matmul"], switch)
                    expected_format = "bncfu-ternary3-v1" if switch else "raw-int8"
                    self.assertEqual(manifest["q8_weight_format"], expected_format)
                    rows = json.loads((out / "results.json").read_text())
                    self.assertEqual(rows[0]["bncfu_int8_matmul"], switch)
                    self.assertEqual(rows[0]["q8_weight_format"], expected_format)
                    builds = [call.args[0] for call in run.call_args_list if call.args[0][0] == "make"]
                    self.assertTrue(builds)
                    for command in builds:
                        self.assertIn(f"BNCFU_INT8_MATMUL={switch}", command)
                        self.assertIn("-B", command)
                        self.assertIn("compile", command)
                        self.assertNotIn("clean", command)
                    self.assertNotIn("WARNING:", stdout.getvalue())
                    if driver is llama:
                        self.assertEqual(manifest["benchmark_scope"], "estimator-only")
                        self.assertEqual(manifest["model_file_format"], "raw-metadata")
                        self.assertFalse((out / "fixtures").exists())
                        self.assertFalse((out / "workspaces").exists())
                    if switch:
                        self.assertIn("[fixture preview]" if driver is llama else "[pack preview]", stdout.getvalue())
                        self.assertIn("VLEN=256", stdout.getvalue())
                        self.assertNotIn("not a valid E2E INT8 run", stdout.getvalue())

    def test_llama_cli_real_one_rejects_generic_before_preflight_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "must-not-exist"
            argv = [llama.__name__, "--bncfu-int8-matmul", "1", "--out-dir", str(out)]
            generic = llama.HardwarePreset("baseline_fpu", enable_bncfu=False)
            with mock.patch.object(sys, "argv", argv), mock.patch.object(llama, "select_hardware", return_value=[generic]), mock.patch.object(llama, "ensure_preflight") as preflight, mock.patch.object(llama, "run_command") as run:
                with self.assertRaisesRegex(SystemExit, "require BNCFU hardware"):
                    llama.main()
                preflight.assert_not_called()
                run.assert_not_called()
            self.assertFalse(out.exists())

    def test_kivi_packed_selection_rejects_generic_or_mixed_hardware(self):
        generic = kivi.HardwarePreset("baseline_fpu", enable_bncfu=False)
        with self.assertRaisesRegex(SystemExit, "requires BNCFU hardware"):
            kivi.configure_int8_matmul(arguments(1), [generic], [kivi.VARIANTS["kivi_generic"]])
        other = kivi.HardwarePreset("bncfu128", enable_bncfu=True, vlen=128)
        with self.assertRaisesRegex(SystemExit, "one common VLEN/qtype"):
            kivi.configure_int8_matmul(arguments(1), [self.hw, other], [kivi.VARIANTS["kivi_bncfu"]])
        q2 = kivi.HardwarePreset("bncfu_q2", enable_bncfu=True, vlen=256, with_q2=True)
        args = arguments(1)
        kivi.configure_int8_matmul(args, [q2], [kivi.VARIANTS["kivi_bncfu"]])
        self.assertEqual(kivi.q8_weight_format(args), "bncfu-radix4-v1")
        self.assertEqual(args.bncfu_packed_vlen, 256)
        self.assertEqual(args.bncfu_packed_qtype, "2b")

    def test_cli_help_and_choices(self):
        for driver in DRIVERS:
            with self.subTest(driver=driver.__name__):
                stdout = io.StringIO()
                with mock.patch.object(sys, "argv", [driver.__name__, "--help"]), contextlib.redirect_stdout(stdout):
                    with self.assertRaises(SystemExit) as result:
                        driver.main()
                self.assertEqual(result.exception.code, 0)
                help_text = " ".join(stdout.getvalue().split())
                self.assertIn("--bncfu-int8-matmul {0,1}", help_text)
                self.assertIn("default: 0", help_text)
                for invalid in ("-1", "2", "true"):
                    with mock.patch.object(sys, "argv", [driver.__name__, "--bncfu-int8-matmul", invalid]), contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as result:
                            driver.main()
                    self.assertEqual(result.exception.code, 2)

    def test_legacy_ablation_labels_are_preserved(self):
        noquant = llama.HardwarePreset("bncfu256_noquant", True)
        self.assertEqual(llama.ablation_path_name(noquant, llama.VARIANTS["kivi_bncfu"]),
                         "bncfu256_noquant_kivi_kv")
        self.assertEqual(kivi.ablation_path_name(noquant, kivi.VARIANTS["kivi_bncfu_per_token"]),
                         "bncfu256_noquant_kivi_attn")


if __name__ == "__main__":
    unittest.main()
