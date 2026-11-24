import argparse
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_vicuna2_llama_perf as bench


MODEL_3M = {"dim": 256, "hidden_dim": 256, "n_layers": 6, "n_heads": 8,
            "n_kv_heads": 8, "vocab_size": 4096, "seq_len": 256}
MODEL_28M = {"dim": 512, "hidden_dim": 1408, "n_layers": 8, "n_heads": 8,
             "n_kv_heads": 8, "vocab_size": 4096, "seq_len": 256}


def profile_line(name, values):
    return name + " " + " ".join(f"{field}={values[field]}" for field in bench.PROFILE_FIELDS)


def fake_log(config=MODEL_3M, model_name="llama3m_w2a8", attention_pos=127,
             calls=(1, 1), add_error=False, missing_samples=()):
    pre = {"total": 1000, "qmatmul": 200, "quant": 50, "fmatmul": 0, "attention": 500,
           "softmax": 100, "rmsnorm": 50, "rope": 20, "kv_quant": 0, "swiglu": 40,
           "residual": 30, "lm_head": 10}
    dec = {"total": 2000, "qmatmul": 300, "quant": 60, "fmatmul": 0, "attention": 1200,
           "softmax": 200, "rmsnorm": 100, "rope": 40, "kv_quant": 0, "swiglu": 70,
           "residual": 20, "lm_head": 10}
    pre_total = {field: value * 128 for field, value in pre.items()}
    total = {field: pre_total[field] + dec[field] for field in bench.PROFILE_FIELDS}
    dim, hidden, vocab = config["dim"], config["hidden_dim"], config["vocab_size"]
    sample_keys = {
        (dim, dim, 2, 8), (dim, hidden, 2, 8), (hidden, dim, 2, 8),
        (dim, vocab, 8, 8),
    } - set(missing_samples)
    matmul_lines = [
        f"MATMUL_SAMPLE n={n} d={d} wq={wq} aq={aq} total=100 qmatmul=80 quant=20 fmatmul=0"
        for n, d, wq, aq in sorted(sample_keys)
    ]
    lines = [
        "VICUNA2_PERF_CONFIG backend=vicuna2 vlen=256 lane_width=128 mem_width=64 cpu=l1x2 ram=512k",
        "VICUNA2_PERF_ATTENTION mode=fp32 kv_quant=0 use_kivi_kv=0 use_int8_kv=0",
        "MiCo LLaMa Performance Estimate",
        "PREFILL_LEN=128 DECODE_STEPS=1 DECODE_CONTEXT_LEN=128 PREFILL_LM_HEADS=1 PROFILE_REPEATS=1",
        "MODEL_CONFIG " + " ".join(f"{field}={config[field]}" for field in bench.MODEL_FIELDS),
        *matmul_lines,
        f"PREFILL_RAW tokens=128 attention_pos={attention_pos} lm_heads=1 layer_count={config['n_layers']} kv_quant_events=0",
        f"DECODE_RAW tokens=1 attention_pos={attention_pos} lm_heads=1 layer_count={config['n_layers']} kv_quant_events=0",
        profile_line("PREFILL_PROFILE", pre_total),
        profile_line("PREFILL_PER_TOKEN_PROFILE", pre),
        profile_line("DECODE_PROFILE", dec),
        profile_line("DECODE_PER_TOKEN_PROFILE", dec),
        profile_line("TOTAL_ESTIMATE", total),
        "PROFILE_SINK=0.000000",
        "VICUNA2_PERF_KERNELS q8=%d q8x2=%d" % calls,
        "[Done] Simulation done in 1 ms",
    ]
    if add_error:
        lines.append("FAIL injected simulation error")
    lines.append("[success] Total time: 1 s")
    return "\n".join(lines) + "\n"


class ParseLogTests(unittest.TestCase):
    def test_accepts_3m_fp32_attention_and_derives_speed(self):
        result = bench.parse_log(fake_log(), MODEL_3M, "llama3m_w2a8")
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["derived"]["prefill_cycles_per_token"], 1000)
        self.assertEqual(result["derived"]["decode_cycles_per_token"], 2000)
        self.assertEqual(result["rvv_calls"], {"q8": 1, "q8x2": 1})
        self.assertEqual(result["raw"]["PREFILL"]["kv_events"], 0)

    def test_accepts_28m_complete_unique_model_shapes(self):
        result = bench.parse_log(fake_log(MODEL_28M, "llama28m_w2a8", calls=(1, 3)),
                                 MODEL_28M, "llama28m_w2a8")
        self.assertTrue(result["passed"], result)
        self.assertTrue(result["expected_kernel_samples_complete"])
        self.assertEqual(result["expected_kernel_calls"], {"q8": 1, "q8x2": 3})

    def test_rejects_missing_28m_ffn_sample_or_wrong_call_counts(self):
        hidden_shapes = ((512, 1408, 2, 8), (1408, 512, 2, 8))
        for missing in hidden_shapes:
            with self.subTest(missing=missing):
                result = bench.parse_log(
                    fake_log(MODEL_28M, "llama28m_w2a8", calls=(1, 2), missing_samples=(missing,)),
                    MODEL_28M, "llama28m_w2a8")
                self.assertFalse(result["passed"])
                self.assertFalse(result["expected_kernel_samples_complete"])
                self.assertFalse(result["expected_kernel_call_counts_valid"])
        for calls in ((1, 2), (1, 4)):
            with self.subTest(calls=calls):
                result = bench.parse_log(fake_log(MODEL_28M, "llama28m_w2a8", calls=calls),
                                         MODEL_28M, "llama28m_w2a8")
                self.assertFalse(result["passed"])
                self.assertFalse(result["expected_kernel_call_counts_valid"])

    def test_rejects_wrong_context_position(self):
        result = bench.parse_log(fake_log(attention_pos=126), MODEL_3M, "llama3m_w2a8")
        self.assertFalse(result["passed"])
        self.assertNotIn("derived", result)

    def test_rejects_missing_q8x2_dynamic_call(self):
        result = bench.parse_log(fake_log(calls=(1, 0)), MODEL_3M, "llama3m_w2a8")
        self.assertFalse(result["passed"])
        self.assertNotIn("derived", result)

    def test_rejects_error_even_with_success_marker(self):
        result = bench.parse_log(fake_log(add_error=True), MODEL_3M, "llama3m_w2a8")
        self.assertFalse(result["passed"])
        self.assertTrue(result["contains_error"])

    def test_gate_requires_model_shapes_counters_and_successful_exit(self):
        raw = ("VICUNA2_W2A8_SMOKE BEGIN vlenb=32 oracle=int64 kernel_accumulator=int32 cache_handoff=zicbom_fence_iorw\n"
               "VICUNA2_W2A8_SMOKE PASS vlenb=32 cases=5 q8_calls=2 q8x2_calls=3 checks=166 failures=0\n"
               "[Done] Simulation done in 1 ms\n[success] Total time: 1 s\n")
        self.assertTrue(bench.validate_gate(raw)["passed"])
        self.assertFalse(bench.validate_gate(raw.replace("q8x2_calls=3", "q8x2_calls=2"))["passed"])
        self.assertFalse(bench.validate_gate(raw, exit_code=1)["passed"])


class PlanTests(unittest.TestCase):
    def test_plan_pins_vicuna_and_fp32_context_128(self):
        args = argparse.Namespace(
            out=Path("/tmp/vicuna-plan-test"), models=["llama3m_w2a8", "llama28m_w2a8"],
            toolchain=bench.DEFAULT_TOOLCHAIN, conda=bench.DEFAULT_CONDA, conda_env="mico_env",
            timeout_cycles=2_000_000_000, wall_timeout=100,
        )
        plan = bench.make_plan(args)
        self.assertEqual(plan["benchmark"]["attention_pos"], 127)
        self.assertEqual(plan["target"]["vlen"], 256)
        for item in plan["models"]:
            build = " ".join(item["build"])
            sim = " ".join(item["simulation"])
            self.assertIn("RVV_BACKEND=vicuna2", build)
            self.assertIn("RVV_CACHE_MAINTENANCE=0", build)
            self.assertIn("MARCH=rv32imafc_zve32x_zicsr_zifencei_zicbom", build)
            self.assertNotIn("MICO_RVV_EXPLICIT_CACHE", build)
            self.assertIn("--mico-vicuna2", sim)
            self.assertIn("--vicuna2-lane-width 128", sim)
            self.assertIn("--vicuna2-mem-width 64", sim)
            self.assertIn("--vicuna2-fence-managed", sim)
            self.assertIn("--with-rvZcbm", sim)
            self.assertIn("--lsu-l1-ways 2", sim)

    def test_plan_rejects_model_alias_metadata_swap(self):
        args = argparse.Namespace(
            out=Path("/tmp/vicuna-alias-test"), models=["llama3m_w2a8"],
            toolchain=bench.DEFAULT_TOOLCHAIN, conda=bench.DEFAULT_CONDA, conda_env="mico_env",
            timeout_cycles=2_000_000_000, wall_timeout=100,
        )
        with patch.object(bench, "read_model_config", return_value=MODEL_28M):
            with self.assertRaisesRegex(ValueError, "alias llama3m_w2a8"):
                bench.make_plan(args)


if __name__ == "__main__":
    unittest.main()
