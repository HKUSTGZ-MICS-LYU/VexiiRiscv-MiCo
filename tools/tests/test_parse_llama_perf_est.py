"""Offline CLI regressions; no software build or RTL simulation is started."""
import importlib.util
import json
from pathlib import Path
import shlex
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PARSER = ROOT / "tools/parse_llama_perf_est.py"
FIELDS = ("total", "qmatmul", "quant", "fmatmul", "attention", "softmax",
          "rmsnorm", "rope", "kv_quant", "swiglu", "residual", "lm_head")


def fixture(prefill_tokens=128, zero=False):
    lines = [
        f"PREFILL_LEN={prefill_tokens} DECODE_STEPS=1 DECODE_CONTEXT_LEN=128 PREFILL_LM_HEADS=1 PROFILE_REPEATS=1",
        "MODEL_CONFIG dim=256 hidden_dim=256 n_layers=6 n_heads=8 n_kv_heads=8 vocab_size=4096 seq_len=256",
        "MATMUL_SAMPLE n=256 d=256 wq=2 aq=8 total=50 qmatmul=30 quant=10 fmatmul=0",
        "MATMUL_SAMPLE n=256 d=4096 wq=8 aq=8 total=100 qmatmul=80 quant=10 fmatmul=0",
        f"PREFILL_RAW tokens={prefill_tokens} attention_pos=111 lm_heads=1 layer_count=6 kv_quant_events=3",
        "DECODE_RAW tokens=1 attention_pos=111 lm_heads=1 layer_count=6 kv_quant_events=1",
    ]
    for name, scale in (("PREFILL_PROFILE", prefill_tokens),
                        ("PREFILL_PER_TOKEN_PROFILE", 1),
                        ("DECODE_PROFILE", 1), ("DECODE_PER_TOKEN_PROFILE", 1),
                        ("TOTAL_ESTIMATE", prefill_tokens + 1)):
        fields = " ".join(f"{f}={0 if zero else scale * (1000 if f == 'total' else 10)}"
                          for f in FIELDS)
        lines.append(f"{name} {fields}")
    lines.extend(("[Done] Simulation done in 123.456 ms", "[success] Total time: 1 s"))
    return "\n".join(lines) + "\n"


class ParserTests(unittest.TestCase):
    def parse(self, text, *options):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "simulation.log"
            log.write_text(text)
            result = subprocess.run([sys.executable, str(PARSER), str(log), *options],
                                    capture_output=True, text=True)
            return result, json.loads(result.stdout) if result.stdout else None

    def assert_rejected(self, text):
        result, report = self.parse(text)
        self.assertEqual(result.returncode, 1, result.stderr)
        run = report["runs"][0]
        self.assertFalse(run["passed"])
        for key in ("prefill_tok_per_s", "decode_tok_per_s", "prefill_seconds_per_token",
                    "prefill_total_cycles"):
            self.assertNotIn(key, run)

    def test_valid_conversion_uses_per_token_not_total_estimate(self):
        result, report = self.parse(fixture())
        self.assertEqual(result.returncode, 0, result.stderr)
        run = report["runs"][0]
        self.assertTrue(run["passed"])
        self.assertEqual(run["prefill_tok_per_s"], 500000)
        self.assertEqual(run["prefill_total_cycles"], 128000)

    def test_sbt_prefix_ansi_and_interleaved_speed(self):
        text = fixture().replace("PREFILL_PER_TOKEN_PROFILE", "PREFILL_PER_TOKEN_PROFIL[Info] Simulation speed : 31 kcycles/s\nE")
        text = text.replace("attention=1280", "attention=12[Info] Simulation speed : 30 kcycles/s\n80")
        text = "\n".join(line if line.startswith("[success]") else "[info] " + line
                         for line in text.splitlines())
        result, report = self.parse("\x1b[32m" + text + "\x1b[0m\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(report["runs"][0]["passed"])

    def test_failed_logs_do_not_expose_derived_metrics(self):
        for error in ("[error] crash", "FAILURE HDL assertion", "[Info] [Error] Simulation failed at time=1",
                      '\x1b[31m[error] crash\x1b[0m',
                      'Exception in thread "main" spinal.sim.SimFailure: timeout', 'UART FRAME ERROR'):
            with self.subTest(error=error):
                text = fixture().replace("[Done]", error + "\n[Done]")
                self.assert_rejected(text)
                _, report = self.parse(text)
                self.assertTrue(report["runs"][0]["contains_error"])

    def test_missing_completion_markers(self):
        for marker in ("[Done] Simulation done in 123.456 ms\n", "[success] Total time: 1 s\n"):
            with self.subTest(marker=marker):
                self.assert_rejected(fixture().replace(marker, ""))

    def test_every_required_record_is_required(self):
        for line in fixture().splitlines()[:11]:
            with self.subTest(record=line.split()[0]):
                self.assert_rejected(fixture().replace(line + "\n", ""))

    def test_inconsistent_extrapolation(self):
        self.assert_rejected(fixture().replace("PREFILL_PROFILE total=128000", "PREFILL_PROFILE total=128001"))
        self.assert_rejected(fixture().replace("TOTAL_ESTIMATE total=129000", "TOTAL_ESTIMATE total=129001"))

    def test_zero_cycles_or_tokens(self):
        self.assert_rejected(fixture(zero=True))
        self.assert_rejected(fixture(prefill_tokens=0))
        self.assert_rejected(fixture().replace("total=50", "total=0"))

    def test_duplicate_records_and_concatenated_runs(self):
        for line in fixture().splitlines()[:11]:
            with self.subTest(record=line.split()[0]):
                self.assert_rejected(fixture().replace(line, line + "\n" + line))
        self.assert_rejected(fixture() + fixture())

    def test_completion_must_follow_profiles(self):
        end = "[Done] Simulation done in 123.456 ms\n[success] Total time: 1 s\n"
        self.assert_rejected(end + fixture().replace(end, ""))

    def test_malformed_profile_suffix(self):
        self.assert_rejected(fixture().replace("lm_head=1280", "lm_head=1280oops"))

    def test_success_cannot_certify_later_truncated_run(self):
        self.assert_rejected(fixture() + "[info] MiCo LLaMa Performance Estimate\n")

    def test_malformed_extra_record_is_not_silently_ignored(self):
        self.assert_rejected(fixture().replace("[Done]", "MATMUL_SAMPLE n=256 incomplete\n[Done]"))

    def test_multiple_logs_and_out_file(self):
        with tempfile.TemporaryDirectory() as directory:
            good = Path(directory) / "good.log"
            bad = Path(directory) / "bad.log"
            out = Path(directory) / "results.json"
            good.write_text(fixture())
            bad.write_text(fixture().replace("TOTAL_ESTIMATE", "INCOMPLETE"))
            result = subprocess.run([sys.executable, str(PARSER), str(good), str(bad),
                                     "--out", str(out), "--clock-hz", "250000000"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(json.loads(out.read_text()), report)
            self.assertEqual(report["runs"][0]["prefill_tok_per_s"], 250000)
            self.assertTrue(report["runs"][0]["passed"])
            self.assertFalse(report["runs"][1]["passed"])
            self.assertNotIn("prefill_tok_per_s", report["runs"][1])

    def test_model_metadata_must_match_3m_shape(self):
        for field, value in (("dim", 256), ("hidden_dim", 256), ("n_layers", 6),
                             ("n_heads", 8), ("n_kv_heads", 8), ("vocab_size", 4096), ("seq_len", 256)):
            with self.subTest(field=field):
                self.assert_rejected(fixture().replace(f"{field}={value}", f"{field}={value + 1}"))

    def test_benchmark_header_must_match_raw_records(self):
        for old, new in (("PREFILL_LEN=128", "PREFILL_LEN=64"),
                         ("DECODE_STEPS=1", "DECODE_STEPS=2"),
                         ("PREFILL_LM_HEADS=1", "PREFILL_LM_HEADS=2"),
                         ("PROFILE_REPEATS=1", "PROFILE_REPEATS=0"),
                         ("layer_count=6", "layer_count=5"),
                         ("attention_pos=111", "attention_pos=256")):
            with self.subTest(field=old):
                self.assert_rejected(fixture().replace(old, new))

    def test_clock_must_be_positive_and_finite(self):
        for clock in ("0", "-1", "nan", "inf"):
            with self.subTest(clock=clock):
                result, _ = self.parse(fixture(), "--clock-hz", clock)
                self.assertEqual(result.returncode, 2)


class RunnerTests(unittest.TestCase):
    def check_mode(self, backend, mode):
        spec = importlib.util.spec_from_file_location("est_runner", ROOT / "tools/run_llama_perf_est_cache.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        args = SimpleNamespace(kv_cache=mode, timeout_cycles=100000000,
                               conda=Path("/opt/conda"), conda_env="mico_env")
        out = ROOT / "benchmark_results/command_test"
        source = out / "sources/sw/llama2_perf_est.c"
        build, simulation, sim = runner.commands(backend, out / backend, args, out / "sources/model.bin")
        values = dict(item.split("=", 1) for item in build[5:])
        flags = shlex.split(values["EXTRA_CFLAGS"])
        mode_flags = (["-DUSE_KIVI_KV"] if mode == "kivi" else ["-UUSE_KIVI_KV", "-UUSE_INT8_KV"])
        expected = runner.BENCH_FLAGS.split()
        expected[1:1] = mode_flags
        self.assertEqual(flags, expected + (["-DMICO_RVV_PROFILE"] if backend == "rvv" else []))
        self.assertIn("-DQUANTIZED", flags)
        self.assertTrue(Path(values["MAIN"]).is_absolute() and Path(values["BUILD"]).is_absolute())
        self.assertEqual(values["OPT"], backend)
        self.assertEqual(shlex.split(simulation[-1]), sim)
        self.assertEqual(sim[4:4 + len(runner.COMMON_SIM)], runner.COMMON_SIM)
        if backend == "rvv":
            self.assertEqual(values["RVV_CACHE_MAINTENANCE"], "1")
            self.assertIn("--coral-rvv-software-cache-maintenance", sim)
        else:
            self.assertEqual({key: values[key] for key in ("VLEN", "BNCFU_REG_DEPTH", "BNCFU_QUANT_WIDTH", "BNCFU_Q2T", "BNCFU_Q8")},
                             dict(VLEN="256", BNCFU_REG_DEPTH="3", BNCFU_QUANT_WIDTH="64", BNCFU_Q2T="1", BNCFU_Q8="1"))
            self.assertIn("--bitnet-cfu-rf-sync", sim)
            self.assertIn("--bitnet-cfu-pipe", sim)
        self.assertIn(f'#include "{source}"', runner.wrapper(source, backend, mode))
        marker = runner.attention_marker(mode)
        text = f"PERF_EST_BACKEND {backend} cpu_cache=noncoherent_L1 L2=none Zicbom=enabled\n{marker}\n"
        if backend == "rvv":
            text += "RVV_KERNEL_CALLS q8=1 q8x2=1 explicit_cache=1\n"
        record = dict(passed=True, raw={"PREFILL": {"kv_events": 0}, "DECODE": {"kv_events": 0}},
                      profiles={"PREFILL": {"kv_quant": 0}, "DECODE": {"kv_quant": 0}})
        runner.verify_evidence(text + "[Done] Simulation done\n", record, backend, mode)
        if mode == "fp32":
            for row, field in ((record["raw"]["PREFILL"], "kv_events"),
                               (record["profiles"]["DECODE"], "kv_quant")):
                row[field] = 1
                with self.assertRaises(RuntimeError):
                    runner.verify_evidence(text + "[Done] Simulation done\n", record, backend, mode)
                row[field] = 0
        if backend == "rvv":
            with self.assertRaises(RuntimeError):
                runner.verify_evidence(text + "RVV_KERNEL_CALLS q8=1 q8x2=1 explicit_cache=1\n[Done] Simulation done\n",
                                       record, backend, mode)
        for malformed in (text + marker + "\n[Done] Simulation done\n",
                          text.replace(marker + "\n", "") + "[Done] Simulation done\n" + marker + "\n"):
            with self.assertRaises(RuntimeError):
                runner.verify_evidence(malformed, record, backend, mode)

    def test_rvv_kivi(self):
        self.check_mode("rvv", "kivi")

    def test_rvv_fp32(self):
        self.check_mode("rvv", "fp32")

    def test_bncfu_kivi(self):
        self.check_mode("bncfu", "kivi")

    def test_bncfu_fp32(self):
        self.check_mode("bncfu", "fp32")


if __name__ == "__main__":
    unittest.main()
