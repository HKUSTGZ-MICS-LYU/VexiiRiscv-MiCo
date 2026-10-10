#!/usr/bin/env python3
"""Run the 3.8M estimator on matched L1/no-L2/Zicbom CPU configurations.

The RVV backend owns explicit cache maintenance inside its MatMul kernels.
A verified RTL dirty-cache gate is mandatory before starting either backend.
All builds use independent absolute MAIN paths: no shared sw ELF is overwritten.
"""
import argparse
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
COMMON_SIM = [
    "--with-rvc", "--with-rvf", "--with-rvm", "--decoders", "2", "--lanes", "2",
    "--with-aligner-buffer", "--with-dispatcher-buffer", "--with-ras", "--with-btb",
    "--with-gshare", "--with-late-alu", "--regfile-async", "--fetch-l1",
    "--fetch-l1-ways", "2", "--lsu-l1", "--lsu-l1-ways", "2",
    "--allow-bypass-from", "0", "--div-radix", "4", "--sparse-mem",
    "--sparse-mem-lat", "4", "--with-rvZcbm",
]
BENCH_FLAGS = " ".join([
    "-DQUANTIZED", "-DPREFILL_LEN=128", "-DDECODE_STEPS=1",
    "-DDECODE_CONTEXT_LEN=128", "-DPREFILL_LM_HEADS=1", "-DPROFILE_REPEATS=1",
    "-DMICO_LLAMA_KV_GROUP_SIZE=32", "-DATTENTION_CASE_ID=2",
    "-DPREFILL_ATTENTION_POS=111", "-DDECODE_ATTENTION_POS=111",
])
SOURCES = [
    "tools/run_llama_perf_est_cache.py", "tools/parse_llama_perf_est.py",
    "src/main/scala/vexiiriscv/Param.scala",
    "src/main/scala/vexiiriscv/soc/mico/MiCoSocParam.scala",
    "src/main/scala/vexiiriscv/soc/mico/MiCoSoc.scala",
    "src/main/scala/vexiiriscv/soc/mico/MiCoSocSim.scala",
    "src/main/scala/vexiiriscv/soc/mico/TilelinkCoralRvvFiber.scala",
    "src/main/scala/vexiiriscv/execute/coral/CoralRvvMemoryConfig.scala",
    "src/main/scala/vexiiriscv/execute/coral/CoralRvvPlugin.scala",
    "src/main/scala/vexiiriscv/execute/coral/CoralRvvBridge.scala",
    "src/main/scala/vexiiriscv/execute/coral/CoralRvvInstructions.scala",
    "sw/Makefile", "sw/llama2_perf_est.c", "sw/llama2_config.h",
    "sw/tests/coral_rvv_cache_maintenance.c", "sw/tests/coral_rvv_bench_trap.h",
    "sw/MiCo-Lib/targets/vexii_soc.mk", "sw/MiCo-Lib/targets/rvv/qmatmul.c",
    "sw/MiCo-Lib/targets/rvv/qmatmul_lowbit.c", "sw/MiCo-Lib/targets/rvv/mico_rvv_cache.h",
    "sw/MiCo-Lib/targets/rvv/mico_rvv_common.h",
    "sw/MiCo-Lib/targets/vexii_soc/bncfu/bitnet_cfu.h",
    "sw/MiCo-Lib/targets/vexii_soc/bncfu/bitnet_cfu_matmul.c",
    "sw/MiCo-Lib/targets/vexii_soc/bncfu/kivi_attention.c",
    "sw/MiCo-Lib/targets/vexii_soc/profile.c",
    "sw/MiCo-Lib/targets/vexii_soc/start.S", "sw/MiCo-Lib/targets/vexii_soc/soc_sp.ld",
    "sw/MiCo-Lib/src/utils.c", "sw/MiCo-Lib/src/kivi_attention.c",
    "sw/MiCo-Lib/src/multihead_attention.c",
    "sw/MiCo-Lib/src/mico/quant.c", "sw/MiCo-Lib/src/mico/bitlinear.c",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def clock_now():
    return dt.datetime.now().astimezone().isoformat()


def execute(command, log, env=None):
    print(shlex.join(command), flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    log.with_suffix(log.suffix + ".exitcode").write_text(str(result.returncode) + "\n")
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {log}")


def commands(backend, directory, args, model):
    march = ("rv32imafc_zve32x_zicsr_zifencei_zicbom" if backend == "rvv"
             else "rv32imafc_zicsr_zifencei_zicbom")
    build = ["make", "-B", "-C", "sw", "compile", f"MAIN={directory / 'llama_perf_est'}",
             "TARGET=vexii_soc", f"OPT={backend}", "SPRAM=1", f"MARCH={march}", "MABI=ilp32f",
             f"BUILD={directory / 'build'}", f"LLAMA2_BIN={model}"]
    flags = BENCH_FLAGS.split()
    flags[1:1] = (["-DUSE_KIVI_KV"] if args.kv_cache == "kivi"
                  else ["-UUSE_KIVI_KV", "-UUSE_INT8_KV"])
    flags = " ".join(flags)
    if backend == "rvv":
        build += ["RVV_CACHE_MAINTENANCE=1"]
        flags += " -DMICO_RVV_PROFILE"
        accelerator = ["--coral-rvv-software-cache-maintenance"]
    else:
        build += ["VLEN=256", "BNCFU_REG_DEPTH=3", "BNCFU_QUANT_WIDTH=64", "BNCFU_Q2T=1", "BNCFU_Q8=1"]
        accelerator = ["--mico-bitnet-cfu", "--bitnet-cfu-qtype", "1.5b", "--bitnet-cfu-len", "256",
                       "--bitnet-cfu-width", "128", "--bitnet-cfu-quant-width", "64",
                       "--bitnet-cfu-reg-depth", "3", "--bitnet-cfu-bus-width", "64",
                       "--bitnet-cfu-with-q2t", "--bitnet-cfu-with-q8", "--bitnet-cfu-rf-sync",
                       "--bitnet-cfu-pipe"]
    build += [f"EXTRA_CFLAGS={flags}"]
    sim_args = ["runMain", "vexiiriscv.soc.mico.MiCoSocSim", "--load-elf",
                str(directory / "llama_perf_est.elf"), *COMMON_SIM, *accelerator,
                "--sim-uart-baud", "1000000", "--timeout-cycles", str(args.timeout_cycles),
                "--speed-printer", "60"]
    simulation = [str(args.conda), "run", "--no-capture-output", "-n", args.conda_env, "sbt",
                  shlex.join(sim_args)]
    return build, simulation, sim_args


def verify_inputs(out, hashes, sources, artifacts):
    for rel, expected in hashes.items():
        if digest(sources[rel]) != expected or digest(out / "sources" / rel) != expected:
            raise RuntimeError("Current/frozen source drift: " + rel)
    for rel, expected in artifacts.items():
        if digest(out / rel) != expected:
            raise RuntimeError("Wrapper/ELF drift: " + rel)


def attention_marker(kv_cache):
    return (f"PERF_EST_ATTENTION mode={kv_cache} "
            f"kv_compression={'kivi' if kv_cache == 'kivi' else 'none'} weight_quantized=1 "
            f"use_kivi_kv={int(kv_cache == 'kivi')} use_int8_kv=0")


def verify_evidence(text, record, backend, kv_cache):
    done = list(re.finditer(r"(?m)^\[Done\] Simulation done\b", text))
    markers = [f"PERF_EST_BACKEND {backend} cpu_cache=noncoherent_L1 L2=none Zicbom=enabled",
               attention_marker(kv_cache)]
    if backend == "rvv":
        markers.append("RVV_KERNEL_CALLS q8=1 q8x2=1 explicit_cache=1")
    if len(done) != 1:
        raise RuntimeError("Missing/duplicate simulation completion")
    for marker in markers:
        matches = list(re.finditer(r"(?m)^" + marker.split()[0] + r"\b[^\n]*$", text))
        if len(matches) != 1 or matches[0].group() != marker or matches[0].end() >= done[0].start():
            raise RuntimeError("Wrong/duplicate/late dynamic evidence: " + marker.split()[0])
    if record["passed"] is not True:
        raise RuntimeError("Frozen parser did not pass")
    if kv_cache == "fp32" and (any(row["kv_events"] != 0 for row in record["raw"].values()) or
                               any(row["kv_quant"] != 0 for row in record["profiles"].values())):
        raise RuntimeError("FP32 KV requires zero KV events and quantization")


def wrapper(source, backend, kv_cache):
    condition = ("!defined(USE_KIVI_KV) || defined(USE_INT8_KV)" if kv_cache == "kivi"
                 else "defined(USE_KIVI_KV) || defined(USE_INT8_KV)")
    return f'''#define main llama_perf_est_main
#include "{source}"
#undef main
#ifndef QUANTIZED
#error "Linear layers must remain quantized"
#endif
#if {condition}
#error "KV feature macros disagree with the requested mode"
#endif
#ifdef MICO_RVV
#ifndef MICO_RVV_EXPLICIT_CACHE
#error "Explicit cache maintenance must remain enabled"
#endif
extern uint32_t mico_rvv_q8_calls, mico_rvv_q8x2_calls;
#endif
int main(void) {{
  printf("PERF_EST_BACKEND {backend} cpu_cache=noncoherent_L1 L2=none Zicbom=enabled\\n");
  printf("{attention_marker(kv_cache)}\\n");
  int rc = llama_perf_est_main();
#ifdef MICO_RVV
  printf("RVV_KERNEL_CALLS q8=%u q8x2=%u explicit_cache=1\\n", (unsigned)mico_rvv_q8_calls, (unsigned)mico_rvv_q8x2_calls);
  if (mico_rvv_q8_calls != 1 || mico_rvv_q8x2_calls != 1) return 1;
#endif
  return rc;
}}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("both", "rvv", "bncfu"), default="both")
    parser.add_argument("--kv-cache", choices=("kivi", "fp32"), default="kivi")
    parser.add_argument("--model", type=Path, default=Path("sw/llama2/llama_3M_W2A8.bin"),
                        help="Model metadata input; relative paths resolve from the repository root")
    parser.add_argument("--gate", type=Path, default=ROOT / "benchmark_results/coral_rvv_l1_maintenance_validation")
    parser.add_argument("--conda", type=Path, default=Path("/home/jzj/miniconda3/bin/conda"))
    parser.add_argument("--conda-env", default="mico_env")
    parser.add_argument("--toolchain", type=Path, default=Path("/home/jzj/riscv/bin"))
    parser.add_argument("--timeout-cycles", type=int, default=100000000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.timeout_cycles <= 0:
        parser.error("--timeout-cycles must be positive")
    out = args.out.resolve()
    backends = ["bncfu", "rvv"] if args.backend == "both" else [args.backend]
    model = (ROOT / args.model).resolve()
    model_relative = (model.relative_to(ROOT).as_posix() if model.is_relative_to(ROOT)
                      else "model.bin")
    frozen_model = out / "sources" / model_relative
    if args.dry_run:
        for backend in backends:
            build, simulation, _ = commands(backend, out / backend, args, frozen_model)
            print(shlex.join(build))
            print(shlex.join(simulation))
        return 0

    gate_path = args.gate.resolve() / "result_verified.json"
    gate = json.loads(gate_path.read_text())
    negative = gate.get("negative_control")
    if not gate.get("passed") or not isinstance(negative, dict) or not negative.get("passed"):
        raise RuntimeError("The dirty-cache RTL gate and expected-failure negative control must both pass")
    for rel, expected in gate["source_sha256"].items():
        if digest(ROOT / rel) != expected:
            raise RuntimeError("Source changed since gate verification: " + rel)
    out.mkdir(parents=True, exist_ok=False)  # Never reuse/overwrite an experiment directory.
    hashes, artifacts = {}, {}
    sources = {rel: ROOT / rel for rel in {*SOURCES, *gate["source_sha256"]}}
    sources[model_relative] = model
    for rel, source in sorted(sources.items()):
        target = out / "sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[rel] = gate["source_sha256"].get(rel, digest(source))
    verify_inputs(out, hashes, sources, artifacts)
    shutil.copy2(gate_path, out / "dirty_cache_gate_verified.json")
    manifest = {"started_at": clock_now(), "source_sha256": hashes, "gate": str(gate_path),
                "backends": backends, "kv_cache": args.kv_cache, "model_source": str(model),
                "model_snapshot": "sources/" + model_relative, "clock_hz_for_reporting": 500000000,
                "cpu_memory": "dual-issue RV32/FPU, two-way L1, noncoherent D-cache, no L2/Hub, local Zicbom, sparse latency4",
                "benchmark": "3.8M metadata, prefill128/decode1, pos111, KVgroup32, one prefill LM head, repeats1",
                "limitations": ["Synthetic INT2 code10 differs from BNCFU1.5b",
                                ("RVV scalar KIVI vs accelerated BNCFU TKV" if args.kv_cache == "kivi"
                                 else "FP32 KV changes attention algorithm and storage footprint"),
                                "RVV ordinary inlining vs retained BNCFU no-inline",
                                "Reporting 500MHz is not verified physical Fmax", "No PPA/energy evaluation"]}
    for label, repo in [("root", ROOT), ("sw", ROOT / "sw"), ("library", ROOT / "sw/MiCo-Lib"),
                        ("coral", ROOT / "coralnpu"), ("spinal", ROOT / "ext/SpinalHDL")]:
        manifest[label + "_git_head"] = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        manifest[label + "_git_status"] = subprocess.check_output(["git", "-C", str(repo), "status", "--short"], text=True)
        (out / (label + ".diff")).write_bytes(subprocess.check_output(["git", "-C", str(repo), "diff"]))
    save_json(out / "manifest.json", manifest)
    env = dict(os.environ)
    env["PATH"] = str(args.toolchain) + os.pathsep + env.get("PATH", "")
    plans = []
    for backend in backends:
        directory = out / backend
        directory.mkdir()
        stub = wrapper(out / "sources/sw/llama2_perf_est.c", backend, args.kv_cache)
        source = directory / "llama_perf_est.c"
        source.write_text(stub)
        artifacts[source.relative_to(out).as_posix()] = digest(source)
        build, simulation, sim_args = commands(backend, directory, args, frozen_model)
        save_json(directory / "commands.json", {"build": build, "simulation": simulation, "sim_args": sim_args})
        verify_inputs(out, hashes, sources, artifacts)
        print("BUILD_START " + backend, flush=True)
        execute(build, directory / "build.log", env)
        verify_inputs(out, hashes, sources, artifacts)
        elf = directory / "llama_perf_est.elf"
        artifacts[elf.relative_to(out).as_posix()] = digest(elf)
        save_json(directory / "elf.json", {"sha256": digest(elf), "source_sha256": hashes,
                                          "wrapper_sha256": digest(source), "kv_cache": args.kv_cache})
        plans.append((backend, directory, simulation))

    verified = []
    for backend, directory, simulation in plans:
        verify_inputs(out, hashes, sources, artifacts)
        print("SIM_START " + backend + " " + clock_now(), flush=True)
        execute(simulation, directory / "simulation.log")
        verify_inputs(out, hashes, sources, artifacts)
        parser_path = out / "sources/tools/parse_llama_perf_est.py"
        execute([sys.executable, "-B", str(parser_path), str(directory / "simulation.log"),
                 "--clock-hz", "500000000", "--out", str(directory / "results_verified.json")],
                directory / "acceptance.log")
        # Load normalization from this archive, never an already-imported live parser.
        spec = importlib.util.spec_from_file_location("frozen_est_parser", parser_path)
        frozen_parser = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(frozen_parser)
        normalized = frozen_parser.normalize((directory / "simulation.log").read_text())
        record = json.loads((directory / "results_verified.json").read_text())["runs"][0]
        verify_evidence(normalized, record, backend, args.kv_cache)
        verify_inputs(out, hashes, sources, artifacts)
        (directory / "simulation.normalized.log").write_text(normalized)
        record.update(backend=backend, kv_cache=args.kv_cache,
                      elf_sha256=artifacts[(directory / "llama_perf_est.elf").relative_to(out).as_posix()])
        verified.append(record)
        save_json(out / "results_verified.json", {"clock_hz": 500000000, "kv_cache": args.kv_cache,
                                                 "runs": verified})
        print(f"ACCEPTED {backend}: prefill={record['prefill_tok_per_s']:.6f} decode={record['decode_tok_per_s']:.6f} tok/s", flush=True)

    with (out / "comparison.csv").open("w", newline="") as stream:
        fields = ["backend", "phase", "cycles_per_token", "estimated_tok_per_s_at_500MHz", "source_log"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in verified:
            for phase in ("PREFILL", "DECODE"):
                cycles = record["profiles"][phase + "_PER_TOKEN_PROFILE"]["total"]
                writer.writerow({"backend": record["backend"], "phase": phase.lower(), "cycles_per_token": cycles,
                                 "estimated_tok_per_s_at_500MHz": 500000000 / cycles, "source_log": record["log"]})
    verify_inputs(out, hashes, sources, artifacts)
    save_json(out / "completed.json", {"completed_at": clock_now(), "passed": True, "backends": backends,
                                      "kv_cache": args.kv_cache, "source_and_elf_drift": False})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print("ERROR: " + str(error), file=sys.stderr, flush=True)
        sys.exit(1)
