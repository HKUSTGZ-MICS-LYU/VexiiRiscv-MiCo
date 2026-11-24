#!/usr/bin/env python3
"""Run the 3.8M/27.8M LLaMa estimator on Large + Vicuna2 RVV.

This is an operator-sampled estimator, not full checkpoint inference. Each run
uses FP32 KV attention, context length 128, and the Large SoC/Vicuna2 V256/L128/
Mem64 simulation configuration. A Q8/Q8x2 int64-oracle gate runs first.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOLCHAIN = Path("/home/jzj/riscv/bin")
DEFAULT_CONDA = Path("/home/jzj/miniconda3/bin/conda")
MARCH = "rv32imafc_zve32x_zicsr_zifencei_zicbom"
MABI = "ilp32f"
CLOCK_HZ = 500_000_000
CONTEXT = 128
ATTENTION_POS = 127
MODEL_INPUTS = {
    "llama3m_w2a8": Path("sw/llama2/llama_3M_W2A8.bin"),
    "llama28m_w2a8": Path("sw/llama2/llama_28M_W2A8.bin"),
}
EXPECTED_MODEL_CONFIGS = {
    "llama3m_w2a8": {"dim": 256, "hidden_dim": 256, "n_layers": 6, "n_heads": 8,
                      "n_kv_heads": 8, "vocab_size": 4096, "seq_len": 256},
    "llama28m_w2a8": {"dim": 512, "hidden_dim": 1408, "n_layers": 8, "n_heads": 8,
                       "n_kv_heads": 8, "vocab_size": 4096, "seq_len": 256},
}
PAPER_FP32_ATTN = {
    "llama3m_w2a8": {"prefill_tok_s": 48.1961, "decode_tok_s": 38.9312},
    "llama28m_w2a8": {"prefill_tok_s": 14.5645, "decode_tok_s": 12.8374},
}
PROFILE_FIELDS = ("total", "qmatmul", "quant", "fmatmul", "attention", "softmax",
                  "rmsnorm", "rope", "kv_quant", "swiglu", "residual", "lm_head")
MODEL_FIELDS = ("dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len")
BENCHMARK_FIELDS = ("PREFILL_LEN", "DECODE_STEPS", "DECODE_CONTEXT_LEN", "PREFILL_LM_HEADS", "PROFILE_REPEATS")
EXPECTED_BENCHMARK = {"PREFILL_LEN": 128, "DECODE_STEPS": 1, "DECODE_CONTEXT_LEN": 128,
                      "PREFILL_LM_HEADS": 1, "PROFILE_REPEATS": 1}
SIM_BASE = [
    "--with-rvc", "--with-rvf", "--with-rvm", "--decoders", "2", "--lanes", "2",
    "--with-aligner-buffer", "--with-dispatcher-buffer", "--with-ras", "--with-btb",
    "--with-gshare", "--with-late-alu", "--regfile-async", "--fetch-l1",
    "--fetch-l1-ways", "2", "--lsu-l1", "--lsu-l1-ways", "2",
    "--allow-bypass-from", "0", "--div-radix", "4", "--with-rvZcbm",
    "--lsu-l1-mem-data-width-min", "64", "--ram-kbytes", "512",
    "--mico-vicuna2", "--vicuna2-vlen", "256", "--vicuna2-lane-width", "128",
    "--vicuna2-mem-width", "64", "--vicuna2-fence-managed", "--sparse-mem",
    "--sparse-mem-lat", "4", "--sparse-mem-delay", "0", "--sim-uart-baud", "1000000",
]
SOURCE_FILES = [
    "tools/run_vicuna2_llama_perf.py",
    "tools/parse_llama_perf_est.py",
    "sw/Makefile", "sw/llama2_perf_est.c", "sw/llama2_config.h",
    "sw/MiCo-Lib/targets/vexii_soc.mk",
    "sw/MiCo-Lib/targets/rvv/qmatmul.c", "sw/MiCo-Lib/targets/rvv/qmatmul_lowbit.c",
    "sw/MiCo-Lib/targets/rvv/mico_rvv_common.h",
    "src/main/scala/vexiiriscv/Param.scala",
    "src/main/scala/vexiiriscv/soc/mico/MiCoSocParam.scala",
    "src/main/scala/vexiiriscv/soc/mico/MiCoSoc.scala",
    "src/main/scala/vexiiriscv/soc/mico/MiCoSocSim.scala",
    "src/main/scala/vexiiriscv/soc/mico/TilelinkVicuna2Fiber.scala",
    "src/main/resources/vicuna2/Vicuna2CoreWrapper.sv",
    "src/main/resources/vicuna2/sources.lock.json",
    "exports/large_soc_vicuna_v256_l128_m64_ram_bb_20261026_r1/project/provenance/generate_command.json",
]
PROFILE_RE = re.compile(r"(?m)^(?P<name>PREFILL_PROFILE|PREFILL_PER_TOKEN_PROFILE|DECODE_PROFILE|DECODE_PER_TOKEN_PROFILE|TOTAL_ESTIMATE) " +
                        r" ".join(rf"{f}=(?P<{f}>\d+)" for f in PROFILE_FIELDS) + r"[ \t]*$")
RAW_RE = re.compile(r"(?m)^(?P<phase>PREFILL|DECODE)_RAW tokens=(?P<tokens>\d+) attention_pos=(?P<pos>\d+) "
                    r"lm_heads=(?P<lm_heads>\d+) layer_count=(?P<layers>\d+) kv_quant_events=(?P<kv_events>\d+)[ \t]*$")
SAMPLE_RE = re.compile(r"(?m)^MATMUL_SAMPLE n=(?P<n>\d+) d=(?P<d>\d+) wq=(?P<wq>\d+) aq=(?P<aq>\d+) "
                        r"total=(?P<total>\d+) qmatmul=(?P<qmatmul>\d+) quant=(?P<quant>\d+) fmatmul=(?P<fmatmul>\d+)[ \t]*$")
ERROR_RE = re.compile(r"\[error\]|\bFAIL(?:URE)?\b|\bSimFailure\b|Simulation failed|Exception in thread|"
                      r"Nonzero exit code returned|ELF did not reach pass/fail|UART FRAME ERROR|"
                      r"VICUNA2_PERF_KERNELS_FAIL|VICUNA2_W2A8_(?:TRAP|SMOKE FAIL)", re.I)
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_model_config(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < 36:
        raise ValueError(f"model metadata is too short: {path}")
    magic, version = int.from_bytes(data[:4], "little"), int.from_bytes(data[4:8], "little", signed=True)
    if magic != 0x616B3432 or version != 1:
        raise ValueError(f"unsupported LLaMa model metadata: {path}")
    values = [int.from_bytes(data[8 + 4 * i:12 + 4 * i], "little", signed=True) for i in range(7)]
    config = dict(zip(MODEL_FIELDS, values))
    config["vocab_size"] = abs(config["vocab_size"])
    if any(config[k] <= 0 for k in MODEL_FIELDS):
        raise ValueError(f"invalid model config in {path}: {config}")
    return config


def normalize_log(text: str) -> str:
    text = ANSI_RE.sub("", text).replace("\r", "")
    return re.sub(r"(?m)^\s*\[(?:info|warn|error|success)\]\s*", "", text)


def parse_log(raw_text: str, model_cfg: dict, model_name: str) -> dict:
    text = normalize_log(raw_text)
    profiles_found = list(PROFILE_RE.finditer(text))
    raw_found = list(RAW_RE.finditer(text))
    samples_found = list(SAMPLE_RE.finditer(text))
    model_re = re.compile(r"(?m)^MODEL_CONFIG " + " ".join(rf"{f}=(?P<{f}>-?\d+)" for f in MODEL_FIELDS) + r"[ \t]*$")
    bench_re = re.compile(r"(?m)^" + " ".join(rf"{f}=(?P<{f}>-?\d+)" for f in BENCHMARK_FIELDS) + r"[ \t]*$")
    models_found, bench_found = list(model_re.finditer(text)), list(bench_re.finditer(text))
    profiles = {m.group("name"): {f: int(m.group(f)) for f in PROFILE_FIELDS} for m in profiles_found}
    raw = {m.group("phase"): {k: int(m.group(k)) for k in ("tokens", "pos", "lm_heads", "layers", "kv_events")}
           for m in raw_found}
    samples = [{k: int(m.group(k)) for k in ("n", "d", "wq", "aq", "total", "qmatmul", "quant", "fmatmul")}
               for m in samples_found]
    model = ({f: int(models_found[0].group(f)) for f in MODEL_FIELDS} if len(models_found) == 1 else {})
    model["vocab_size"] = abs(model.get("vocab_size", 0)) if model else 0
    benchmark = ({f: int(bench_found[0].group(f)) for f in BENCHMARK_FIELDS} if len(bench_found) == 1 else {})
    expected_profiles = {"PREFILL_PROFILE", "PREFILL_PER_TOKEN_PROFILE", "DECODE_PROFILE",
                         "DECODE_PER_TOKEN_PROFILE", "TOTAL_ESTIMATE"}
    done = list(re.finditer(r"(?m)^\[Done\] Simulation done\b[^\r\n]*$", text))
    success = list(re.finditer(r"(?m)^\[success\] Total time:[^\r\n]*$", raw_text))
    records = profiles_found + raw_found + samples_found + models_found + bench_found
    all_records_before_done = (len(done) == 1 and max((m.end() for m in records), default=0) < done[0].start())
    sim_complete = (all_records_before_done and len(success) == 1 and done[0].end() < success[0].start() and
                    not raw_text[success[0].end():].strip())
    sample_keys = [(s["n"], s["d"], s["wq"], s["aq"]) for s in samples]
    expected_kernel_samples = {
        (model_cfg["dim"], model_cfg["dim"], 2, 8),
        (model_cfg["dim"], model_cfg["hidden_dim"], 2, 8),
        (model_cfg["hidden_dim"], model_cfg["dim"], 2, 8),
        (model_cfg["dim"], model_cfg["vocab_size"], 8, 8),
    }
    expected_kernel_calls = {
        "q8": sum(key[2] == 8 for key in expected_kernel_samples),
        "q8x2": sum(key[2] == 2 for key in expected_kernel_samples),
    }
    actual_bench = bool(benchmark == EXPECTED_BENCHMARK)
    metadata_consistent = bool(
        model == model_cfg and actual_bench and set(raw) == {"PREFILL", "DECODE"} and
        raw["PREFILL"]["tokens"] == CONTEXT and raw["PREFILL"]["pos"] == ATTENTION_POS and
        raw["PREFILL"]["lm_heads"] == 1 and raw["PREFILL"]["layers"] == model_cfg["n_layers"] and
        raw["PREFILL"]["kv_events"] == 0 and raw["DECODE"]["tokens"] == 1 and
        raw["DECODE"]["pos"] == ATTENTION_POS and raw["DECODE"]["lm_heads"] == 1 and
        raw["DECODE"]["layers"] == model_cfg["n_layers"] and raw["DECODE"]["kv_events"] == 0)
    profiles_complete = expected_profiles == set(profiles)
    positive = (profiles_complete and all(p["total"] > 0 for p in profiles.values()) and
                all(s["n"] > 0 and s["d"] > 0 and s["total"] > 0 for s in samples))
    extrapolation_consistent = False
    if profiles_complete and set(raw) == {"PREFILL", "DECODE"}:
        extrapolation_consistent = all(
            profiles[phase + "_PROFILE"][f] == profiles[phase + "_PER_TOKEN_PROFILE"][f] * raw[phase]["tokens"]
            for phase in ("PREFILL", "DECODE") for f in PROFILE_FIELDS)
        extrapolation_consistent = extrapolation_consistent and all(
            profiles["TOTAL_ESTIMATE"][f] == profiles["PREFILL_PROFILE"][f] + profiles["DECODE_PROFILE"][f]
            for f in PROFILE_FIELDS)
    call_match = re.findall(r"(?m)^VICUNA2_PERF_KERNELS q8=(\d+) q8x2=(\d+)$", text)
    if len(call_match) == 1:
        q8_calls, q8x2_calls = map(int, call_match[0])
    else:
        q8_calls = q8x2_calls = 0
    marker_backend = re.findall(r"(?m)^VICUNA2_PERF_CONFIG backend=vicuna2 vlen=256 lane_width=128 mem_width=64 cpu=l1x2 ram=512k$", text)
    marker_attention = re.findall(r"(?m)^VICUNA2_PERF_ATTENTION mode=fp32 kv_quant=0 use_kivi_kv=0 use_int8_kv=0$", text)
    expected_model_markers = (len(marker_backend) == 1 and len(marker_attention) == 1)
    records_unique = (len(profiles_found) == len(profiles) and len(raw_found) == len(raw) and
                      len(sample_keys) == len(set(sample_keys)) and len(models_found) == 1 and len(bench_found) == 1)
    record_names = expected_profiles | {"PREFILL_RAW", "DECODE_RAW", "MATMUL_SAMPLE", "MODEL_CONFIG", "PREFILL_LEN"}
    record_count = len(re.findall(r"(?m)^(?:" + "|".join(sorted(record_names)) + r")\b", text))
    records_well_formed = record_count == len(records)
    contains_error = bool(ERROR_RE.search(raw_text))
    result = {
        "model": model_name, "model_config": model, "benchmark_config": benchmark,
        "profiles": profiles, "raw": raw, "matmul_samples": samples,
        "sim_completed": sim_complete, "contains_error": contains_error,
        "metadata_consistent": metadata_consistent, "profiles_complete": profiles_complete,
        "positive_measurements": positive, "extrapolation_consistent": extrapolation_consistent,
        "records_unique": records_unique, "records_well_formed": records_well_formed,
        "expected_kernel_samples": sorted(expected_kernel_samples),
        "expected_kernel_samples_complete": set(sample_keys) == expected_kernel_samples,
        "expected_kernel_calls": expected_kernel_calls,
        "expected_kernel_call_counts_valid": {"q8": q8_calls, "q8x2": q8x2_calls} == expected_kernel_calls,
        "fp32_attention_markers_valid": expected_model_markers,
        "rvv_calls": {"q8": q8_calls, "q8x2": q8x2_calls},
    }
    passed = (sim_complete and not contains_error and metadata_consistent and profiles_complete and positive and
              extrapolation_consistent and records_unique and records_well_formed and
              set(sample_keys) == expected_kernel_samples and expected_model_markers and
              {"q8": q8_calls, "q8x2": q8x2_calls} == expected_kernel_calls and
              all(p["kv_quant"] == 0 for p in profiles.values()))
    result["passed"] = passed
    if passed:
        pre = profiles["PREFILL_PER_TOKEN_PROFILE"]
        dec = profiles["DECODE_PER_TOKEN_PROFILE"]
        result["derived"] = {
            "prefill_cycles_per_token": pre["total"],
            "prefill_tok_per_s_500mhz": CLOCK_HZ / pre["total"],
            "decode_cycles_per_token": dec["total"],
            "decode_tok_per_s_500mhz": CLOCK_HZ / dec["total"],
            "prefill_attention_cycles_per_token": pre["attention"],
            "prefill_attention_share_percent": 100.0 * pre["attention"] / pre["total"],
            "decode_attention_cycles_per_token": dec["attention"],
            "decode_attention_share_percent": 100.0 * dec["attention"] / dec["total"],
            "paper_prefill_tok_per_s": PAPER_FP32_ATTN[model_name]["prefill_tok_s"],
            "paper_decode_tok_per_s": PAPER_FP32_ATTN[model_name]["decode_tok_s"],
            "prefill_speedup_vs_paper": (CLOCK_HZ / pre["total"]) / PAPER_FP32_ATTN[model_name]["prefill_tok_s"],
            "decode_speedup_vs_paper": (CLOCK_HZ / dec["total"]) / PAPER_FP32_ATTN[model_name]["decode_tok_s"],
        }
    return result


RVV_CACHE_HANDOFF_C = r'''#ifndef __riscv_zicbom
#error "The Large SoC L1 handoff requires Zicbom"
#endif
extern void MiCo_Q8_MatMul(int32_t *, const Tensor2D_Q8 *, const Tensor2D_Q8 *);
extern void MiCo_Q8x2_MatMul(int32_t *, const Tensor2D_Q8 *, const Tensor2D_Q8 *);
static void vicuna2_cbo_range(const void *ptr, size_t bytes, int invalidate) {
  if (bytes == 0) return;
  uintptr_t first = (uintptr_t)ptr & ~(uintptr_t)63u;
  uintptr_t raw_end = (uintptr_t)ptr + bytes;
  if (raw_end > UINTPTR_MAX - 63u) __builtin_trap();
  uintptr_t end = (raw_end + 63u) & ~(uintptr_t)63u;
  __asm__ volatile("fence rw, rw" ::: "memory");
  for (uintptr_t line = first; line < end; line += 64u) {
    if (invalidate) __asm__ volatile("cbo.inval (%0)" :: "r"(line) : "memory");
    else __asm__ volatile("cbo.flush (%0)" :: "r"(line) : "memory");
  }
  __asm__ volatile("fence rw, rw" ::: "memory");
}
void mico_vicuna2_handoff_q8(int32_t *out, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w) {
  size_t output_bytes = x->shape[0] * w->shape[0] * sizeof(*out);
  vicuna2_cbo_range(x->data, x->shape[0] * x->shape[1], 0);
  vicuna2_cbo_range(w->data, w->shape[0] * w->shape[1], 0);
  vicuna2_cbo_range(out, output_bytes, 0);
  __asm__ volatile("fence iorw, iorw" ::: "memory");
  MiCo_Q8_MatMul(out, x, w);
  __asm__ volatile("fence iorw, iorw" ::: "memory");
}
void mico_vicuna2_handoff_q8x2(int32_t *out, const Tensor2D_Q8 *x, const Tensor2D_Q8 *w) {
  size_t output_bytes = x->shape[0] * w->shape[0] * sizeof(*out);
  size_t row_bytes = (w->shape[1] * (size_t)w->wq + 7u) / 8u;
  vicuna2_cbo_range(x->data, x->shape[0] * x->shape[1], 0);
  vicuna2_cbo_range(w->data, w->shape[0] * row_bytes, 0);
  vicuna2_cbo_range(out, output_bytes, 0);
  __asm__ volatile("fence iorw, iorw" ::: "memory");
  MiCo_Q8x2_MatMul(out, x, w);
  __asm__ volatile("fence iorw, iorw" ::: "memory");
  vicuna2_cbo_range(out, output_bytes, 0);
}
'''


def estimator_wrapper(source: Path) -> str:
    return f'''#include <stddef.h>
#include <stdint.h>
#define MiCo_Q8_MatMul mico_vicuna2_handoff_q8
#define MiCo_Q8x2_MatMul mico_vicuna2_handoff_q8x2
#define main llama_perf_est_main
#include "{source}"
#undef main
#undef MiCo_Q8_MatMul
#undef MiCo_Q8x2_MatMul
{RVV_CACHE_HANDOFF_C}
#ifndef MICO_RVV
#error "Build estimator with the RVV backend"
#endif
#ifndef MICO_RVV_BACKEND_VICUNA2
#error "Build estimator with RVV_BACKEND=vicuna2"
#endif
#ifndef QUANTIZED
#error "W2A8 MatMul path must remain enabled"
#endif
#if defined(USE_KIVI_KV) || defined(USE_INT8_KV)
#error "This run requires ordinary FP32 attention"
#endif
extern uint32_t mico_rvv_q8_calls, mico_rvv_q8x2_calls;
int main(void) {{
  printf("VICUNA2_PERF_CONFIG backend=vicuna2 vlen=256 lane_width=128 mem_width=64 cpu=l1x2 ram=512k\\n");
  printf("VICUNA2_PERF_ATTENTION mode=fp32 kv_quant=0 use_kivi_kv=0 use_int8_kv=0\\n");
  int rc = llama_perf_est_main();
  printf("VICUNA2_PERF_KERNELS q8=%u q8x2=%u\\n", (unsigned)mico_rvv_q8_calls, (unsigned)mico_rvv_q8x2_calls);
  if (rc != 0) return rc;
  return (mico_rvv_q8_calls > 0 && mico_rvv_q8x2_calls > 0) ? 0 : 2;
}}
'''


def compiler_prefix(toolchain: Path) -> str:
    return str(toolchain.resolve() / "riscv64-unknown-elf")


def build_command(main: Path, build: Path, model_file: Path, toolchain: Path, extra_cflags: str) -> list[str]:
    return ["make", "-B", "-C", str(ROOT / "sw"), "compile", f"MAIN={main}", f"BUILD={build}",
            "TARGET=vexii_soc", "OPT=rvv", "SPRAM=1", f"MARCH={MARCH}", f"MABI={MABI}",
            "RVV_BACKEND=vicuna2", "RVV_Q8_EEW_EQ_SEW=1", "RVV_CACHE_MAINTENANCE=0", "RAM_SIZE=512K",
            f"RISCV_PREFIX={compiler_prefix(toolchain)}", f"LLAMA2_BIN={model_file}", f"EXTRA_CFLAGS={extra_cflags}"]


def sim_command(elf: Path, args: argparse.Namespace, timeout_cycles: int) -> list[str]:
    sim_args = ["runMain", "vexiiriscv.soc.mico.MiCoSocSim", "--load-elf", str(elf), *SIM_BASE,
                "--timeout-cycles", str(timeout_cycles)]
    return [str(args.conda.resolve()), "run", "--no-capture-output", "-n", args.conda_env,
            "sbt", shlex.join(sim_args)]


def clean_env(args: argparse.Namespace) -> dict:
    env = dict(os.environ)
    for name in ("MAKEFLAGS", "MFLAGS", "GNUMAKEFLAGS", "MAKEOVERRIDES", "CFLAGS", "CPPFLAGS", "LDFLAGS",
                 "GCC_EXEC_PREFIX", "COMPILER_PATH", "LIBRARY_PATH", "CPATH", "C_INCLUDE_PATH"):
        env.pop(name, None)
    env["PATH"] = str(args.toolchain.resolve()) + os.pathsep + env.get("PATH", "")
    env["LC_ALL"] = "C"
    return env


def run_command(command: list[str], cwd: Path, env: dict, log: Path, timeout: int,
                *, check: bool = True) -> int:
    print(shlex.join(command), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, cwd=cwd, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        log.with_suffix(log.suffix + ".exitcode").write_text("timeout\n")
        raise RuntimeError(f"command exceeded wall timeout ({timeout}s): {log}") from exc
    log.with_suffix(log.suffix + ".exitcode").write_text(str(completed.returncode) + "\n")
    if completed.returncode and check:
        raise RuntimeError(f"command returned {completed.returncode}: {log}")
    return completed.returncode


def git_info(path: Path) -> dict:
    if not (path / ".git").exists() and not (path / ".git").is_file():
        return {"path": str(path), "available": False}
    def git(*cmd: str) -> str:
        proc = subprocess.run(["git", "-C", str(path), *cmd], cwd=ROOT, capture_output=True, text=True, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else f"ERROR({proc.returncode}): {proc.stderr.strip()}"
    return {"path": str(path), "head": git("rev-parse", "HEAD"), "status": git("status", "--short")}


def make_plan(args: argparse.Namespace) -> dict:
    out = args.out.resolve()
    if any(ch.isspace() for ch in str(ROOT) + str(out) + str(args.toolchain.resolve())):
        raise ValueError("repository, output, and toolchain paths must not contain whitespace (GNU make constraint)")
    if not args.models or any(name not in MODEL_INPUTS for name in args.models):
        raise ValueError("--models must be a comma-separated subset of: " + ",".join(MODEL_INPUTS))
    if len(args.models) != len(set(args.models)):
        raise ValueError("--models contains duplicates")
    if args.timeout_cycles <= 0 or args.wall_timeout <= 0:
        raise ValueError("timeouts must be positive")
    planned = []
    for name in args.models:
        model = (ROOT / MODEL_INPUTS[name]).resolve()
        if not model.is_file():
            raise ValueError(f"model file not found: {model}")
        config = read_model_config(model)
        if config != EXPECTED_MODEL_CONFIGS[name]:
            raise ValueError(f"model alias {name} has unexpected metadata: {config}")
        model_out = out / name
        extra = " ".join(("-DMICO_RVV_PROFILE", "-DQUANTIZED",
                          f"-DPREFILL_LEN={CONTEXT}", "-DDECODE_STEPS=1", f"-DDECODE_CONTEXT_LEN={CONTEXT}",
                          "-DPREFILL_LM_HEADS=1", "-DPROFILE_REPEATS=1", "-DMICO_LLAMA_KV_GROUP_SIZE=32",
                          "-DATTENTION_CASE_ID=3", f"-DPREFILL_ATTENTION_POS={ATTENTION_POS}",
                          f"-DDECODE_ATTENTION_POS={ATTENTION_POS}", "-UUSE_KIVI_KV", "-UUSE_INT8_KV"))
        # The prepended -U is intentionally unnecessary; exact explicit positions
        # follow all configuration defines and the default header defines none.
        main = model_out / "llama_perf_est"
        planned.append({"name": name, "model": str(model), "model_config": config,
                        "build": build_command(main, model_out / "build", model, args.toolchain, extra),
                        "simulation": sim_command(main.with_suffix(".elf"), args, args.timeout_cycles)})
    gate_main = out / "q8_q8x2_gate" / "w2a8_shape_smoke"
    gate_extra = "-DMICO_RVV_PROFILE -fno-tree-vectorize -fno-tree-slp-vectorize -fno-builtin -mstringop-strategy=scalar"
    return {"out": str(out), "models": planned,
            "gate": {"source": "generated Q8/Q8x2 exact-model-K smoke with int64 scalar oracle",
                     "build": build_command(gate_main, out / "q8_q8x2_gate/build", ROOT / "sw/llama2/llama_3M_W2A8.bin",
                                            args.toolchain, gate_extra),
                     "simulation": sim_command(gate_main.with_suffix(".elf"), args, 100_000_000)},
            "target": {"backend": "vicuna2", "vlen": 256, "lane_width": 128, "mem_width": 64,
                       "cpu": "Large SoC: RV32IMAF+C, dual decoder/lane, 2-way I/D L1",
                       "ram_kbytes": 512, "fence_managed": True, "zicbom": True,
                       "cache_handoff": "benchmark wrappers use cbo.flush in/out plus fence iorw; maintenance counted",
                       "sparse_mem_latency": 4},
            "benchmark": {**EXPECTED_BENCHMARK, "attention_pos": ATTENTION_POS,
                          "attention": "FP32 KV (no KIVI, no INT8 KV)", "clock_hz_for_reporting": CLOCK_HZ}}


def snapshot_sources(out: Path) -> dict:
    hashes = {}
    for rel in SOURCE_FILES:
        source = ROOT / rel
        if not source.is_file():
            raise FileNotFoundError(f"required source snapshot missing: {rel}")
        target = out / "source_snapshot" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[rel] = sha256(source)
    # Snapshot all small Vicuna wrapper/configuration resources, plus integration Scala.
    for base in (ROOT / "src/main/resources/vicuna2", ROOT / "src/main/scala/vexiiriscv/execute/cvxif"):
        for source in sorted(p for p in base.rglob("*") if p.is_file()):
            rel = source.relative_to(ROOT).as_posix()
            target = out / "source_snapshot" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            hashes[rel] = sha256(source)
    return hashes


def check_source_drift(hashes: dict) -> None:
    for rel, expected in hashes.items():
        if sha256(ROOT / rel) != expected:
            raise RuntimeError(f"source changed while experiment was running: {rel}")


def validate_gate(raw: str, exit_code: int = 0) -> dict:
    text = normalize_log(raw)
    begin = re.findall(r"(?m)^VICUNA2_W2A8_SMOKE BEGIN vlenb=(\d+) oracle=int64 kernel_accumulator=int32 cache_handoff=zicbom_fence_iorw$", text)
    summary = re.findall(
        r"(?m)^VICUNA2_W2A8_SMOKE (PASS|FAIL) vlenb=(\d+) cases=(\d+) q8_calls=(\d+) q8x2_calls=(\d+) checks=(\d+) failures=(\d+)$", text)
    done = list(re.finditer(r"(?m)^\[Done\] Simulation done\b[^\r\n]*$", text))
    success = list(re.finditer(r"(?m)^Total time:[^\r\n]*$", text))
    complete = (len(begin) == len(summary) == len(done) == len(success) == 1 and
                begin[0] == "32" and tuple(summary[0]) == ("PASS", "32", "5", "2", "3", "166", "0") and
                done[0].end() < success[0].start() and not text[success[0].end():].strip())
    errors_found = bool(ERROR_RE.search(text))
    passed = complete and exit_code == 0 and not errors_found
    return {"passed": passed, "cases": int(summary[0][2]) if summary else 0,
            "checks": int(summary[0][5]) if summary else 0,
            "expected_q8_calls": 2, "expected_q8x2_calls": 3,
            "q8_calls": int(summary[0][3]) if summary else 0,
            "q8x2_calls": int(summary[0][4]) if summary else 0,
            "vlenb": int(summary[0][1]) if summary else (int(begin[0]) if begin else None),
            "simulation_exit_code": exit_code,
            "simulation_completed": bool(done and success), "errors_found": errors_found}


def inspect_disassembly(elf: Path, asm: Path, toolchain: Path, env: dict) -> dict:
    objdump = Path(compiler_prefix(toolchain) + "-objdump")
    proc = subprocess.run([str(objdump), "-d", "-C", str(elf)], cwd=ROOT, env=env,
                          capture_output=True, text=True, check=True)
    asm.write_text(proc.stdout, encoding="utf-8")
    q8_symbol = "MiCo_Q8_MatMul" in proc.stdout
    q8x2_symbol = "MiCo_Q8x2_MatMul" in proc.stdout
    rvv_ops = sorted(set(re.findall(r"(?m)^\s*[0-9a-f]+:\s+[0-9a-f ]+\s+(v[a-z0-9.]+)\b", proc.stdout)))
    if not q8_symbol or not q8x2_symbol or not rvv_ops:
        raise RuntimeError(f"disassembly missing expected RVV paths: Q8={q8_symbol} Q8x2={q8x2_symbol} RVV op count={len(rvv_ops)}")
    return {"q8_symbol_present": q8_symbol, "q8x2_symbol_present": q8x2_symbol,
            "rvv_instruction_mnemonics": rvv_ops, "sha256": sha256(asm)}


def w2a8_shape_smoke_source() -> str:
    return r'''#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sim_stdlib.h"
#include "mico_qnn.h"

#if !defined(MICO_RVV) || !defined(MICO_RVV_BACKEND_VICUNA2)
#error "Build this smoke with the Vicuna2 RVV backend"
#endif
#if !defined(__riscv_zicbom)
#error "The Large SoC benchmark handoff requires Zicbom"
#endif

enum { NOUT = 32, MAX_K = 1408, Q8_MAX_K = 512, MAX_Q2_ROW_BYTES = (MAX_K + 3) / 4 };
#define ONCHIP __attribute__((section(".onchip"), aligned(64)))
static int8_t activation[MAX_K] ONCHIP;
static int8_t weights8[NOUT * Q8_MAX_K] ONCHIP;
static uint8_t weights2[NOUT * MAX_Q2_ROW_BYTES] ONCHIP;
static int32_t output[NOUT + 1] ONCHIP;
static uint32_t checks, failures;
extern uint32_t mico_rvv_q8_calls, mico_rvv_q8x2_calls;

static void cbo_range(const void *ptr, size_t bytes, int invalidate) {
    if (bytes == 0) return;
    uintptr_t first = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t raw_end = (uintptr_t)ptr + bytes;
    if (raw_end > UINTPTR_MAX - 63u) { ++failures; return; }
    uintptr_t end = (raw_end + 63u) & ~(uintptr_t)63u;
    __asm__ volatile("fence rw, rw" ::: "memory");
    for (uintptr_t line = first; line < end; line += 64u) {
        if (invalidate) __asm__ volatile("cbo.inval (%0)" :: "r"(line) : "memory");
        else __asm__ volatile("cbo.flush (%0)" :: "r"(line) : "memory");
    }
    __asm__ volatile("fence rw, rw" ::: "memory");
}
static void cbo_flush(const void *ptr, size_t bytes) { cbo_range(ptr, bytes, 0); }
static void cbo_invalidate(const void *ptr, size_t bytes) { cbo_range(ptr, bytes, 1); }

static int8_t x_value(size_t k) {
    return (int8_t)((int32_t)((k * 37u + 19u) & 255u) - 128);
}
static int8_t w8_value(size_t o, size_t k) {
    return (int8_t)((int32_t)((o * 53u + k * 91u + 7u) & 255u) - 128);
}
static int q2_value(size_t o, size_t k) {
    static const int values[4] = {-2, -1, 0, 1};
    return values[(o * 3u + k * 5u + (k >> 2)) & 3u];
}
static void report_bad(const char *kernel, size_t k, size_t o, int32_t got, int64_t ref) {
    if (failures < 8)
        printf("VICUNA2_W2A8_MISMATCH kernel=%s K=%u o=%u got=%ld ref=%lld\n",
               kernel, (unsigned)k, (unsigned)o, (long)got, (long long)ref);
    ++failures;
}
static void fill_x(size_t k) {
    for (size_t i = 0; i < k; ++i) activation[i] = x_value(i);
}
static void test_q8(size_t k) {
    fill_x(k);
    for (size_t o = 0; o < NOUT; ++o)
        for (size_t i = 0; i < k; ++i)
            weights8[o * k + i] = w8_value(o, i);
    Tensor2D_Q8 x = {.shape = {1, k}, .data = (qbyte *)activation, .scale = 1.0f, .wq = 8};
    Tensor2D_Q8 w = {.shape = {NOUT, k}, .data = (qbyte *)weights8, .scale = 1.0f, .wq = 8};
    const int32_t guard = 0x5a3cc3a5;
    for (size_t i = 0; i <= NOUT; ++i) output[i] = guard;
    cbo_flush(activation, k);
    cbo_flush(weights8, NOUT * k);
    cbo_flush(output, NOUT * sizeof(output[0]));
    __asm__ volatile("fence iorw, iorw" ::: "memory");
    MiCo_Q8_MatMul(output, &x, &w);
    __asm__ volatile("fence iorw, iorw" ::: "memory");
    for (size_t o = 0; o < NOUT; ++o) {
        int64_t ref = 0;
        for (size_t i = 0; i < k; ++i)
            ref += (int64_t)x_value(i) * (int64_t)w8_value(o, i);
        ++checks;
        if (ref < INT32_MIN || ref > INT32_MAX || output[o] != (int32_t)ref)
            report_bad("Q8", k, o, output[o], ref);
    }
    ++checks;
    if (output[NOUT] != guard) report_bad("Q8_GUARD", k, NOUT, output[NOUT], guard);
}
static void test_q8x2(size_t k) {
    fill_x(k);
    const size_t row_bytes = (k + 3u) / 4u;
    memset(weights2, 0, NOUT * row_bytes);
    for (size_t o = 0; o < NOUT; ++o)
        for (size_t i = 0; i < k; ++i) {
            const uint8_t code = (uint8_t)q2_value(o, i) & 3u;
            weights2[o * row_bytes + i / 4u] |= (uint8_t)(code << ((i & 3u) * 2u));
        }
    Tensor2D_Q8 x = {.shape = {1, k}, .data = (qbyte *)activation, .scale = 1.0f, .wq = 8};
    Tensor2D_Q8 w = {.shape = {NOUT, k}, .data = (qbyte *)weights2, .scale = 1.0f, .wq = 2};
    const int32_t guard = 0x5a3cc3a5;
    for (size_t i = 0; i <= NOUT; ++i) output[i] = guard;
    cbo_flush(activation, k);
    cbo_flush(weights2, NOUT * row_bytes);
    cbo_flush(output, NOUT * sizeof(output[0]));
    __asm__ volatile("fence iorw, iorw" ::: "memory");
    MiCo_Q8x2_MatMul(output, &x, &w);
    __asm__ volatile("fence iorw, iorw" ::: "memory");
    cbo_flush(output, NOUT * sizeof(output[0]));
    for (size_t o = 0; o < NOUT; ++o) {
        int64_t ref = 0;
        for (size_t i = 0; i < k; ++i)
            ref += (int64_t)x_value(i) * (int64_t)q2_value(o, i);
        ++checks;
        if (ref < INT32_MIN || ref > INT32_MAX || output[o] != (int32_t)ref)
            report_bad("Q8x2", k, o, output[o], ref);
    }
    ++checks;
    if (output[NOUT] != guard) report_bad("Q8x2_GUARD", k, NOUT, output[NOUT], guard);
}
static void __attribute__((interrupt("machine"), aligned(4))) trap_handler(void) {
    uintptr_t cause, pc, value;
    __asm__ volatile("csrr %0, mcause" : "=r"(cause));
    __asm__ volatile("csrr %0, mepc" : "=r"(pc));
    __asm__ volatile("csrr %0, mtval" : "=r"(value));
    printf("VICUNA2_W2A8_TRAP mcause=%u mepc=%08x mtval=%08x\n",
           (unsigned)cause, (unsigned)pc, (unsigned)value);
    exit(1);
}
int main(void) {
    __asm__ volatile("csrw mtvec, %0" :: "r"((uintptr_t)trap_handler) : "memory");
    const uintptr_t vs_mask = (uintptr_t)3u << 9, vs_initial = (uintptr_t)1u << 9;
    __asm__ volatile("csrc mstatus, %0\n\tcsrs mstatus, %1\n\tcsrw vstart, zero"
                     :: "r"(vs_mask), "r"(vs_initial) : "memory");
    uintptr_t vlenb;
    __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    printf("VICUNA2_W2A8_SMOKE BEGIN vlenb=%u oracle=int64 kernel_accumulator=int32 cache_handoff=zicbom_fence_iorw\n",
           (unsigned)vlenb);
    if (vlenb != 32u) {
        printf("VICUNA2_W2A8_SMOKE FAIL wrong_vlenb=%u\n", (unsigned)vlenb);
        return 1;
    }
    const uint32_t q8_base = mico_rvv_q8_calls, q8x2_base = mico_rvv_q8x2_calls;
    test_q8(256); test_q8(512);
    test_q8x2(256); test_q8x2(512); test_q8x2(1408);
    const uint32_t q8_calls = mico_rvv_q8_calls - q8_base;
    const uint32_t q8x2_calls = mico_rvv_q8x2_calls - q8x2_base;
    ++checks;
    if (q8_calls != 2u || q8x2_calls != 3u) ++failures;
    printf("VICUNA2_W2A8_SMOKE %s vlenb=%u cases=5 q8_calls=%u q8x2_calls=%u checks=%u failures=%u\n",
           failures ? "FAIL" : "PASS", (unsigned)vlenb, (unsigned)q8_calls,
           (unsigned)q8x2_calls, (unsigned)checks, (unsigned)failures);
    return failures ? 1 : 0;
}
'''


def write_target_gate(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".c").write_text(w2a8_shape_smoke_source(), encoding="utf-8")


def build_llama_wrapper(path: Path, source: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".c").write_text(estimator_wrapper(source), encoding="utf-8")


def compiler_info(toolchain: Path, env: dict) -> dict:
    gcc = Path(compiler_prefix(toolchain) + "-gcc")
    result = subprocess.run([str(gcc), "--version"], cwd=ROOT, env=env, capture_output=True,
                            text=True, check=True)
    target = subprocess.run([str(gcc), "-dumpmachine"], cwd=ROOT, env=env, capture_output=True,
                            text=True, check=True)
    return {"gcc": str(gcc), "version": result.stdout.splitlines()[0], "target": target.stdout.strip(),
            "march": MARCH, "mabi": MABI, "gcc_sha256": sha256(gcc)}


def write_results(out: Path, runs: list[dict]) -> None:
    rows = []
    for run in runs:
        d = run["derived"]
        rows.append({"model": run["model"], **d, "q8_calls": run["rvv_calls"]["q8"],
                     "q8x2_calls": run["rvv_calls"]["q8x2"], "passed": run["passed"]})
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    save_json(out / "results.json", runs)
    save_report(out, runs)


def save_report(out: Path, runs: list[dict]) -> None:
    lines = ["# Vicuna2 RVV LLaMa FP32-attention benchmark", "",
             "**Scope:** operator-sampled estimator using model metadata/qscheme and synthetic representative kernel inputs/weights; this is not full checkpoint forward or generation.",
             "**Target:** Large SoC + Vicuna2 VLEN=256, lane=128, memory=64; dual decoder/lane, 2-way I/D L1, 512 KiB RAM, fence-managed Vicuna memory with benchmark-wrapper Zicbom `cbo.flush` plus `fence iorw` handoff, sparse memory latency 4.",
             "**Workload:** W2A8, prefill=128 tokens, decode=1 token at context=128, attention position=127, FP32 KV/attention, repeats=1.",
             "**Clock:** cycles-to-tok/s uses the paper's assumed 500 MHz; physical Vicuna Fmax was not measured.", "",
             "## Performance and paper comparison", "",
             "| Model | Prefill cycles/token | Prefill tok/s | Paper BDot FP32 tok/s | Throughput ratio | Decode cycles/token | Decode tok/s | Paper BDot FP32 tok/s | Throughput ratio | Prefill FP32 Attn cycles/token (% total) | Decode FP32 Attn cycles/token (% total) | Q8/Q8x2 calls |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run in runs:
        d, calls = run["derived"], run["rvv_calls"]
        lines.append(f"| {run['model']} | {d['prefill_cycles_per_token']:,} | {d['prefill_tok_per_s_500mhz']:.4f} | {d['paper_prefill_tok_per_s']:.4f} | {d['prefill_speedup_vs_paper']:.4f}x | {d['decode_cycles_per_token']:,} | {d['decode_tok_per_s_500mhz']:.4f} | {d['paper_decode_tok_per_s']:.4f} | {d['decode_speedup_vs_paper']:.4f}x | {d['prefill_attention_cycles_per_token']:,} ({d['prefill_attention_share_percent']:.2f}%) | {d['decode_attention_cycles_per_token']:,} ({d['decode_attention_share_percent']:.2f}%) | {calls['q8']}/{calls['q8x2']} |")
    lines += ["", "The paper reference is the `CFU BDot FP32 Attn` series at context 128 (position 127), not the distinct `BDot+Quant TKV Attn` series. Reference values are read from the repository's [paper throughput figure](../../paper/Chart/llama_throughput_new.tex). The prefill ratio uses the same endpoint-sampled estimator convention (position 127 extrapolated across 128 tokens) as the paper workflow; it is not an average over all prompt positions or a full prefill trace. The comparison is system-level and includes different RVV/BNCFU software paths; it is not an isolated MatMul datapath comparison.",
              "", "## Correctness and measurement checks", "",
              f"- Q8/Q8x2 model-K gate: **{'PASS' if json.loads((out / 'gate_result.json').read_text()).get('passed') else 'FAIL'}**; production kernels use int32 accumulators, while the independent scalar correctness oracle uses int64; results are in `q8_q8x2_gate/simulation.log`.",
              "- Both dynamic production counters are non-zero for each estimator run; their exact call counts are in the CSV/JSON and simulator logs.",
              "- FP32 attention is verified by build/runtime markers and zero KV quant events; profile attention counters are reported per token.",
              "- All profiles, raw metadata, MatMul sample records, extrapolation identities, model metadata, simulator completion markers, and error scans must pass before rates are emitted.",
              "- This is a simulated cycle comparison only: no PPA, energy, measured frequency, or full-model accuracy claim.",
              "", "## Reproduction artifacts", "",
              "`manifest.json` records source/model/toolchain/config hashes and all commands. Per-run build logs, ELF, disassembly, simulator logs, and exit codes are stored alongside this report.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="A fresh output directory (must not already exist).")
    cli.add_argument("--models", default=",".join(MODEL_INPUTS), help="Comma-separated 3M/28M model aliases.")
    cli.add_argument("--toolchain", type=Path, default=DEFAULT_TOOLCHAIN)
    cli.add_argument("--conda", type=Path, default=DEFAULT_CONDA)
    cli.add_argument("--conda-env", default="mico_env")
    cli.add_argument("--timeout-cycles", type=int, default=2_000_000_000)
    cli.add_argument("--wall-timeout", type=int, default=43_200, help="Wall timeout per build/simulation, seconds.")
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args(argv)
    args.models = [part.strip() for part in args.models.split(",") if part.strip()]
    try:
        plan = make_plan(args)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        for item in plan["models"]:
            print("BUILD:", shlex.join(item["build"]))
            print("SIM:", shlex.join(item["simulation"]))
        print("GATE BUILD:", shlex.join(plan["gate"]["build"]))
        print("GATE SIM:", shlex.join(plan["gate"]["simulation"]))
        return 0

    out = Path(plan["out"])
    out.mkdir(parents=True, exist_ok=False)
    env = clean_env(args)
    manifest = {"schema": 1, "status": "running", "started_at": dt.datetime.now().astimezone().isoformat(),
                "plan": plan, "source_sha256": {}, "models": {}, "paper_reference": PAPER_FP32_ATTN,
                "scope": "estimator-only; representative synthetic kernels, model metadata/qscheme inputs",
                "git": {"root": git_info(ROOT), "sw": git_info(ROOT / "sw"),
                        "vicuna2_core": git_info(ROOT / "ext/vicuna2_core"),
                        "spinal": git_info(ROOT / "ext/SpinalHDL")}}
    save_json(out / "manifest.json", manifest)
    try:
        source_hashes = snapshot_sources(out)
        manifest["source_sha256"] = source_hashes
        manifest["toolchain"] = compiler_info(args.toolchain, env)
        save_json(out / "manifest.json", manifest)
        check_source_drift(source_hashes)

        gate = plan["gate"]
        gate_dir = out / "q8_q8x2_gate"
        gate_main = gate_dir / "w2a8_shape_smoke"
        write_target_gate(gate_main)
        save_json(gate_dir / "commands.json", {"build": gate["build"], "simulation": gate["simulation"],
                                                  "source": gate["source"]})
        run_command(gate["build"], ROOT, env, gate_dir / "build.log", args.wall_timeout)
        gate_elf = gate_main.with_suffix(".elf")
        if not gate_elf.is_file():
            raise RuntimeError(f"Q8/Q8x2 gate ELF was not created: {gate_elf}")
        disassembly = inspect_disassembly(gate_elf, gate_dir / "w2a8_shape_smoke.disasm", args.toolchain, env)
        sim_exit_code = run_command(gate["simulation"], ROOT, env, gate_dir / "simulation.log",
                                    args.wall_timeout, check=False)
        gate_result = validate_gate(
            (gate_dir / "simulation.log").read_text(encoding="utf-8", errors="replace"), sim_exit_code)
        gate_result.update({"elf_sha256": sha256(gate_elf), "disassembly": disassembly,
                            "build_log_sha256": sha256(gate_dir / "build.log"),
                            "simulation_log_sha256": sha256(gate_dir / "simulation.log")})
        save_json(out / "gate_result.json", gate_result)
        if not gate_result["passed"]:
            raise RuntimeError("Vicuna Q8/Q8x2 int64-oracle gate failed; benchmark was not started")
        check_source_drift(source_hashes)

        runs = []
        for item in plan["models"]:
            name, model_dir = item["name"], out / item["name"]
            model_dir.mkdir(parents=True, exist_ok=False)
            model_source = Path(item["model"])
            model_snapshot = out / "model_inputs" / model_source.name
            model_snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model_source, model_snapshot)
            if sha256(model_source) != sha256(model_snapshot):
                raise RuntimeError(f"model snapshot mismatch: {name}")
            source_copy = out / "source_snapshot/sw/llama2_perf_est.c"
            main = model_dir / "llama_perf_est"
            build_llama_wrapper(main, source_copy)
            build = list(item["build"])
            build = [arg.replace(item["model"], str(model_snapshot)) for arg in build]
            sim = list(item["simulation"])
            save_json(model_dir / "commands.json", {"build": build, "simulation": sim,
                                                     "model_config": item["model_config"],
                                                     "model_sha256": sha256(model_snapshot)})
            run_command(build, ROOT, env, model_dir / "build.log", args.wall_timeout)
            elf = main.with_suffix(".elf")
            if not elf.is_file():
                raise RuntimeError(f"estimator ELF was not created: {elf}")
            asm_info = inspect_disassembly(elf, model_dir / "llama_perf_est.disasm", args.toolchain, env)
            run_command(sim, ROOT, env, model_dir / "simulation.log", args.wall_timeout)
            raw = (model_dir / "simulation.log").read_text(encoding="utf-8", errors="replace")
            result = parse_log(raw, item["model_config"], name)
            result.update({"model_sha256": sha256(model_snapshot), "elf_sha256": sha256(elf),
                           "disassembly": asm_info, "build_log_sha256": sha256(model_dir / "build.log"),
                           "simulation_log_sha256": sha256(model_dir / "simulation.log"),
                           "relative_log": f"{name}/simulation.log"})
            save_json(model_dir / "result.json", result)
            manifest["models"][name] = {"model_config": item["model_config"],
                                        "model_sha256": result["model_sha256"], "elf_sha256": result["elf_sha256"],
                                        "simulation_log_sha256": result["simulation_log_sha256"], "passed": result["passed"]}
            save_json(out / "manifest.json", manifest)
            if not result["passed"]:
                raise RuntimeError(f"strict estimator validation failed for {name}; see {model_dir / 'result.json'}")
            runs.append(result)
            check_source_drift(source_hashes)

        write_results(out, runs)
        manifest["status"] = "passed"
        manifest["finished_at"] = dt.datetime.now().astimezone().isoformat()
        manifest["result_sha256"] = {str(p.relative_to(out)): sha256(p) for p in
                                     (out / "results.csv", out / "results.json", out / "report.md")}
        save_json(out / "manifest.json", manifest)
        print(f"PASS: Vicuna2 LLaMa performance report: {out / 'report.md'}", flush=True)
        return 0
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        manifest["status"] = "failed"
        manifest["finished_at"] = dt.datetime.now().astimezone().isoformat()
        manifest["error"] = str(exc)
        save_json(out / "manifest.json", manifest)
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
