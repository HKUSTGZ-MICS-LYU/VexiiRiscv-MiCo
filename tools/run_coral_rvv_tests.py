#!/usr/bin/env python3
"""Run the minimal Coral RVV correctness suite; no throughput experiments."""
import argparse
import os
from pathlib import Path
import re
import shlex
import sys

import parse_llama_perf_est as parser
import run_llama_perf_est_cache as bench

ROOT = bench.ROOT
RTL_SIMS = (
    "execute.coral.CoralRvvResponseOwnershipSim",
    "execute.coral.CoralRvvCpuSim",
    "execute.coral.CoralRvvBridgeSim",
    "execute.coral.CoralRvvInstructionSetSim",
    "execute.coral.CoralRvvMemorySim",
    "execute.coral.CoralRvvNativeMemorySim",
    "execute.coral.CoralRvvMemoryLocalSim",
    "soc.mico.CoralRvvVectorSramSim",
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suite", choices=("rtl", "software", "all"), default="all")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--conda", type=Path, default=Path("/home/jzj/miniconda3/bin/conda"))
    cli.add_argument("--conda-env", default="mico_env")
    cli.add_argument("--toolchain", type=Path, default=Path("/home/jzj/riscv/bin"))
    cli.add_argument("--timeout-cycles", type=int, default=25000000)
    args = cli.parse_args()
    if args.timeout_cycles <= 0:
        cli.error("--timeout-cycles must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    conda = [str(args.conda), "run", "--no-capture-output", "-n", args.conda_env]
    env = dict(os.environ, PATH=str(args.toolchain) + os.pathsep + os.environ.get("PATH", ""))
    results = []
    if args.suite in ("rtl", "all"):
        commands = ["testOnly vexiiriscv.execute.coral.CoralRvv*Spec"]
        commands += ["Test/runMain vexiiriscv." + name for name in RTL_SIMS]
        bench.execute(conda + ["sbt", *commands], out / "rtl.log", env)
        text = (out / "rtl.log").read_text()
        if parser.ERROR_RE.search(text) or "All tests passed" not in text:
            raise RuntimeError("Incomplete/failed RTL suite")
        # Each app fails its process on any assertion; also require its explicit PASS.
        for marker in ("RESPONSE_OWNERSHIP_SIM", "CPU_SIM", "CPU_ORDERING",
                       "BRIDGE_SMOKE", "INSTRUCTION_SET", "MEMORY_PROTOCOL",
                       "MEMORY_FORMS", "NATIVE_MEMORY", "MEMORY_LOCAL", "VRAM_SRAM"):
            if not re.search(r"CORAL_RVV_" + marker + r"(?:_SIM)? PASS", text):
                raise RuntimeError("Missing RTL PASS: " + marker)
        results.append({"suite": "rtl", "passed": True, "log": str(out / "rtl.log")})
    if args.suite in ("software", "all"):
        common = ["--with-rvc", "--with-rvf", "--with-rvm", "--with-rdtime",
                  "--decoders", "2", "--lanes", "2", "--fetch-l1", "--ram-kbytes", "512",
                  "--with-aligner-buffer", "--with-dispatcher-buffer", "--with-ras",
                  "--with-btb", "--with-gshare", "--with-late-alu", "--regfile-async",
                  "--allow-bypass-from", "0", "--div-radix", "4",
                  "--sparse-mem", "--with-coral-rvv-memory"]
        for name in ("memforms", "coherence", "lowbit_smoke"):
            directory = out / name
            directory.mkdir()
            source = ROOT / "sw/tests" / ("coral_rvv_" + name + ".c")
            main = directory / "main"
            main.with_suffix(".c").write_text(f'#include "{source}"\n')
            build = ["make", "-B", "-C", "sw", "compile", f"MAIN={main}",
                     "TARGET=vexii_soc", "SPRAM=1", "MARCH=rv32imafc_zve32x_zicsr_zifencei",
                     "MABI=ilp32f", f"BUILD={directory / 'build'}",
                     "EXTRA_CFLAGS=-fno-tree-vectorize -fno-tree-slp-vectorize -fno-builtin -mstringop-strategy=scalar -DMICO_RVV_PROFILE"]
            if name == "lowbit_smoke":
                build += ["OPT=rvv", "EXTRA_CFLAGS_LATE=-DCORAL_RVV_TRACE_CASES"]
            if name == "memforms":
                build.append("EXTRA_SOURCES=tests/coral_rvv_memforms_kernels.S")
            simulation = ["runMain", "vexiiriscv.soc.mico.MiCoSocSim", "--load-elf", str(main.with_suffix(".elf")), *common]
            # Keep the full independent oracle practical without weakening it.
            # Coherent L1/L2 needs no test-side or production cache maintenance.
            if name in ("lowbit_smoke", "coherence"):
                simulation += ["--with-coral-rvv-external", "--lsu-l1", "--lsu-l1-sets", "16", "--lsu-l1-ways", "1", "--l2-cache",
                               "--lsu-l1-store-buffer-slots", "4", "--lsu-l1-store-buffer-ops", "32"]
            simulation += ["--timeout-cycles", str(args.timeout_cycles), "--sim-uart-baud", "1000000", "--speed-printer", "60"]
            command = conda + ["sbt", shlex.join(simulation)]
            bench.save_json(directory / "commands.json", {"build": build, "simulation": command})
            bench.execute(build, directory / "build.log", env)
            bench.execute(command, directory / "simulation.log", env)
            raw = (directory / "simulation.log").read_text()
            text = parser.normalize(raw)
            result = re.findall(r"(?m)^CORAL_RVV_" + name.upper() + r" PASS[^\n]*$", text)
            if len(result) != 1 or parser.ERROR_RE.search(raw) or "CORAL_RVV_BENCH_TRAP" in raw or \
                    not re.search(r"(?m)^\[Done\] Simulation done", text) or \
                    len(re.findall(r"(?m)^\[success\] Total time:", raw)) != 1:
                raise RuntimeError("Incomplete/failed software regression: " + name)
            results.append({"suite": name, "passed": True, "summary": result[0],
                            "elf_sha256": bench.digest(main.with_suffix(".elf"))})
        gate = out / "cache_maintenance"
        bench.execute([sys.executable, str(ROOT / "tools/run_coral_rvv_cache_gate.py"),
                       "--out", str(gate), "--conda", str(args.conda),
                       "--conda-env", args.conda_env, "--toolchain", str(args.toolchain)],
                      out / "cache_gate.log", env)
        results.append({"suite": "cache_maintenance", "passed": True,
                        "verified_result": str(gate / "result_verified.json")})
    bench.save_json(out / "result.json", {"passed": True, "results": results})
    print("PASS: minimal Coral RVV " + args.suite + " correctness suite", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print("ERROR:", error, file=sys.stderr)
        sys.exit(1)
