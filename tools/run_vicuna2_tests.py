#!/usr/bin/env python3
"""Isolated production-Q8 gate for experimental Vicuna2, not Zve32x conformance.

--dry-run prints a plan without creating files or executing any tool.
--build-only compiles/checks the ELF, never launches SBT or claims RTL PASS.
--benchmark adds whole-API timings for 8x8x8, 8x256x8 and 8xLONG_Kx8.
A fresh --out is mandatory. The runner never cleans shared sw build outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("sw/tests/vicuna2_q8_smoke.c")
MARCH = "rv32im_zve32x_zicsr_zifencei"
MABI = "ilp32"
OUTPUT_WORDS = 66
REPEATS = 2
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ERROR = re.compile(
    r"\[error\]|\bFAIL(?:URE)?\b|\bSimFailure\b|\bTRAP\b|VICUNA2_Q8_(?:TRAP|FAIL|MISMATCH)|"
    r"Simulation failed|Exception in thread|Nonzero exit code returned|"
    r"ELF did not reach pass/fail|UART FRAME ERROR|simulation timeout|"
    r"timed out|timeout (?:at|after|reached)|assertion fail(?:ed|ure)", re.I)
ROW = re.compile(
    r"(?m)^VICUNA2_Q8_(CASE|BENCH) case=(\d+) epoch=(\d+) M=(\d+) K=(\d+) N=(\d+)"
    r"(?: macs=(\d+) rvv_api_cycles=(\d+) ref_api_cycles=(\d+))?"
    r" failures=(\d+) name=([A-Za-z0-9_]+)$")
SUMMARY = re.compile(
    r"(?m)^VICUNA2_Q8_SMOKE PASS cases=(\d+) repeats=(\d+) benchmark_cases=(\d+)"
    r" kernel_calls=(\d+) profile_calls=(\d+) checks=(\d+) failures=(\d+)$")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def smoke_cases(vlen: int) -> list[tuple[int, int, int, int, str]]:
    vl = vlen // 8
    return [(0, 1, 3, 5, "small"), (1, 1, 31, 5, "small_positive"),
            (2, 2, 32, 7, "batch4_tail"), (3, 3, 257, 5, "Ktail_extreme"),
            (4, 2, 0, 5, "Kzero"), (5, 3, 1, 5, "Kone"),
            (6, 2, vl - 1, 5, "VL_minus1"), (7, 2, vl, 5, "VL_exact"),
            (8, 2, vl + 1, 5, "VL_plus1"), (9, 2, 2 * vl - 1, 7, "twoVL_minus1"),
            (10, 2, 2 * vl, 7, "twoVL_exact"), (11, 2, 2 * vl + 1, 7, "twoVL_plus1")]


def benchmark_cases(long_k: int) -> list[tuple[int, int, int, int, str]]:
    return [(0, 8, 8, 8, "api_small"), (1, 8, 256, 8, "api_medium"),
            (2, 8, long_k, 8, "api_long")]


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--toolchain", type=Path, default=Path("/home/jzj/riscv/bin"))
    cli.add_argument("--conda", type=Path, default=Path("/home/jzj/miniconda3/bin/conda"))
    cli.add_argument("--conda-env", default="mico_env")
    cli.add_argument("--vlen", type=int, default=128)
    cli.add_argument("--lane-width", type=int, default=32)
    cli.add_argument("--mem-width", type=int, default=32)
    cli.add_argument("--timeout-cycles", type=int, default=100000000)
    cli.add_argument("--wall-timeout", type=int, default=7200, help="Per-command wall timeout in seconds")
    cli.add_argument("--benchmark", action="store_true")
    cli.add_argument("--long-k", type=int, default=1024)
    cli.add_argument("--build-only", action="store_true")
    cli.add_argument("--dry-run", action="store_true")
    return cli


def make_plan(args: argparse.Namespace) -> dict:
    for name, minimum, maximum in (("vlen", 64, 4096), ("lane_width", 32, 4096),
                                   ("mem_width", 32, 128)):
        value = getattr(args, name)
        if value < minimum or value > maximum or value & (value - 1):
            raise ValueError(f"{name} must be a power of two in [{minimum}, {maximum}]")
    if args.lane_width > args.vlen or args.mem_width > args.vlen:
        raise ValueError("lane/memory width cannot exceed VLEN")
    if not 257 <= args.long_k <= 4096:
        raise ValueError("long-k must be in [257, 4096]")
    if args.timeout_cycles <= 0 or args.wall_timeout <= 0:
        raise ValueError("timeouts must be positive")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.conda_env):
        raise ValueError("invalid Conda environment name")
    out = args.out.resolve()
    # GNU make object/pattern prerequisites are not whitespace-safe. Refuse
    # rather than pretending that shell quoting also fixes Makefile syntax.
    if any(c.isspace() for c in str(out) + str(ROOT) + str(args.toolchain.resolve())):
        raise ValueError("Make MAIN/BUILD/toolchain paths must not contain whitespace")
    main = out / "vicuna2_q8_smoke"
    extra = ("-DMICO_RVV_PROFILE " + f"-DVICUNA2_EXPECT_VLEN={args.vlen} " +
             f"-DVICUNA2_BENCHMARK={int(args.benchmark)} -DVICUNA2_LONG_K={args.long_k}")
    build = ["make", "-B", "-C", str(ROOT / "sw"), "compile", f"MAIN={main}",
             f"BUILD={out / 'build'}", "TARGET=vexii_soc", "OPT=rvv ref", "SPRAM=1",
             "RVV_BACKEND=vicuna2", "RVV_Q8_EEW_EQ_SEW=1", "RVV_CACHE_MAINTENANCE=0",
             f"MARCH={MARCH}", f"MABI={MABI}", "RAM_SIZE=512K",
             f"RISCV_PREFIX={args.toolchain.resolve() / 'riscv64-unknown-elf'}",
             f"EXTRA_CFLAGS={extra}"]
    sim_args = ["runMain", "vexiiriscv.soc.mico.MiCoSocSim", "--load-elf", str(main.with_suffix(".elf")),
                "--mico-vicuna2", "--vicuna2-vlen", str(args.vlen),
                "--vicuna2-lane-width", str(args.lane_width), "--vicuna2-mem-width", str(args.mem_width),
                "--with-rvm", "--with-rdtime", "--ram-kbytes", "512", "--sparse-mem",
                "--sparse-mem-lat", "4", "--sparse-mem-delay", "0",
                "--timeout-cycles", str(args.timeout_cycles), "--sim-uart-baud", "1000000"]
    # Omit --speed-printer: MiCoSocSim defaults to None (disabled). A period
    # of zero is not a disable switch and asynchronous prints can split UART.
    simulation = [str(args.conda.resolve()), "run", "--no-capture-output", "-n", args.conda_env,
                  "sbt", shlex.join(sim_args)]
    config = {"backend": "vicuna2", "march": MARCH, "mabi": MABI, "vlen": args.vlen,
              "lane_width": args.lane_width, "mem_width": args.mem_width, "eew_eq_sew": True,
              "benchmark": args.benchmark, "long_k": args.long_k, "repeats": REPEATS,
              "timeout_cycles": args.timeout_cycles, "wall_timeout": args.wall_timeout,
              "memory": "cacheless_onchip_inputs_outputs_sparse_stack", "ram_kbytes": 512,
              "sparse_mem_latency": 4, "sparse_mem_delay": 0, "speed_printer": "disabled",
              "conformance": "experimental; not complete Zve32x", "timing": "whole_api_simulated_cycles"}
    commands = {"build": build, "simulation": simulation, "sim_args": sim_args,
                "cwd": str(ROOT), "build_only": args.build_only}
    return {"schema": 1, "out": str(out), "main": str(main), "elf": str(main.with_suffix(".elf")),
            "asm": str(main.with_suffix(".asm")), "config": config, "commands": commands,
            "config_sha256": object_hash(config), "commands_sha256": object_hash(commands)}


def normalize(raw: str) -> str:
    text = ANSI.sub("", raw).replace("\r", "")
    # Strip the SBT prefix from BOTH UART fragments before removing a speed
    # line and its newline. This also repairs archived speed-enabled logs:
    #   [info] ...N=[Info] Simulation speed : ...\n[info] 5 failures=0...
    text = re.sub(r"(?m)^\[(?:info|warn|error|success)\] ?", "", text)
    return re.sub(r"\[Info\]\s*Simulation speed\s*:[^\n]*(?:\n)?", "", text)


def check_log(raw: str, plan: dict) -> dict:
    text = normalize(raw)
    if ERROR.search(ANSI.sub("", raw)) or ERROR.search(text):
        raise ValueError("trap, timeout, numerical or simulator failure in log")
    cfg = plan["config"]
    config_line = (f"VICUNA2_Q8_CONFIG vlenb={cfg['vlen'] // 8} vlmax={cfg['vlen'] // 8} "
                   f"benchmark={int(cfg['benchmark'])} long_k={cfg['long_k']} "
                   "layout=weights_NxK oracle=int64 eew_eq_sew=1 conformance=experimental")
    if re.findall(r"(?m)^VICUNA2_Q8_CONFIG[^\n]*$", text) != [config_line]:
        raise ValueError("missing, duplicate or mismatched vector configuration")
    expected = [("CASE", case) for case in smoke_cases(cfg["vlen"])]
    if cfg["benchmark"]:
        expected += [("BENCH", case) for case in benchmark_cases(cfg["long_k"])]
    matches = list(ROW.finditer(text))
    prefixes = re.findall(r"(?m)^VICUNA2_Q8_(?:CASE|BENCH)\b[^\n]*$", text)
    if len(matches) != len(expected) * REPEATS or len(prefixes) != len(matches):
        raise ValueError("incomplete, duplicate or malformed case coverage")
    expected_checks = 2
    benchmark = []
    for index, (kind, case) in enumerate(expected):
        case_id, m, k, n, name = case
        for epoch in range(REPEATS):
            match = matches[index * REPEATS + epoch]
            got_kind, got_id, got_epoch, gm, gk, gn, macs, rvv, ref, fail, got_name = match.groups()
            if ((got_kind, int(got_id), int(got_epoch), int(gm), int(gk), int(gn), got_name) !=
                    (kind, case_id, epoch, m, k, n, name) or int(fail) != 0):
                raise ValueError("reordered or mismatched case coverage")
            expected_checks += m * n + 2 * OUTPUT_WORDS + 64 + (m + n) * k
            if kind == "BENCH":
                if macs is None or int(macs) != m * k * n or int(rvv) <= 0 or int(ref) <= 0:
                    raise ValueError("invalid benchmark timing or MAC count")
                benchmark.append({"case": case_id, "epoch": epoch, "shape": [m, k, n],
                                  "macs": int(macs), "rvv_api_cycles": int(rvv), "ref_api_cycles": int(ref),
                                  "scalar_speedup": int(ref) / int(rvv),
                                  "rvv_cycles_per_mac": int(rvv) / int(macs)})
            elif macs is not None:
                raise ValueError("unexpected timing in correctness case")
    summaries = list(SUMMARY.finditer(text))
    all_summaries = re.findall(r"(?m)^VICUNA2_Q8_SMOKE\b[^\n]*$", text)
    calls = len(expected) * REPEATS
    expected_summary = (12, REPEATS, 3 if cfg["benchmark"] else 0, calls, calls, expected_checks, 0)
    if len(summaries) != 1 or len(all_summaries) != 1 or tuple(map(int, summaries[0].groups())) != expected_summary:
        raise ValueError("missing, duplicate or mismatched PASS/check counts")
    done = list(re.finditer(r"(?m)^\[Done\] Simulation done[^\n]*$", text))
    success = list(re.finditer(r"(?m)^Total time:[^\n]*$", text))
    raw_success = re.findall(r"(?m)^\[success\] Total time:[^\n]*$", ANSI.sub("", raw))
    if (len(done) != 1 or len(success) != 1 or len(raw_success) != 1 or
            not text.index(config_line) < matches[0].start() or
            not matches[-1].end() < summaries[0].start() < done[0].start() < success[0].start() or
            text[success[0].end():].strip()):
        raise ValueError("incomplete, duplicated or wrongly ordered simulator termination")
    return {"passed": True, "kernel_calls": calls, "checks": expected_checks,
            "benchmark": benchmark, "conformance": cfg["conformance"]}


def check_assembly(asm: str) -> dict:
    functions = re.findall(r"(?ms)^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=^[0-9a-f]+ <[^>]+>:\n|\Z)", asm)
    rvv = "\n".join(body for name, body in functions
                     if name.startswith(("MiCo_Q8_MatMul", "mico_rvv_q8_", "mico_rvv_reduce_"))
                     and not name.startswith("MiCo_Q8_MatMul_Ref"))
    required = ("vle8.v", "vwcvt.x.x.v", "vwmacc.vv", "vredsum.vs", "vmv.x.s")
    if any(instruction not in rvv for instruction in required):
        raise ValueError("production Q8 vector instruction chain missing from ELF disassembly")
    ref = "\n".join(body for name, body in functions if name.startswith("MiCo_Q8_MatMul_Ref"))
    if not ref or re.search(r"\b(?:vset\w*|v[a-z0-9]+\.[a-z0-9.]+)\b", ref):
        raise ValueError("scalar reference missing or unexpectedly vectorized")
    return {"required_q8_instructions": list(required), "scalar_reference_present": True}


def source_paths() -> list[Path]:
    """Record listed software/native/host sources, not a complete SBT dependency closure."""
    files = {ROOT / "sw/Makefile", ROOT / "build.sbt", ROOT / "tools/run_vicuna2_tests.py",
             ROOT / "tools/vicuna2_sources.py", ROOT / "ext/vicuna2_core/config.mk"}
    roots = ("sw/MiCo-Lib", "src/main/scala", "src/main/resources/vicuna2", "ext/vicuna2_core/rtl",
             "ext/vicuna2_core/obi", "ext/vicuna2_core/sva", "ext/vicuna2_core/pulp_common_cells/include",
             "ext/vicuna2_core/pulp_common_cells/src")
    suffixes = {".c", ".h", ".S", ".s", ".mk", ".ld", ".scala", ".sv", ".svh", ".json"}
    for directory in roots:
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and path.suffix in suffixes and not {"build", "__pycache__"}.intersection(path.parts):
                files.add(path)
    files.add(ROOT / SOURCE)
    files.add(ROOT / "ext/vicuna2_core/cvfpu/src/fpnew_pkg.sv")
    files.update((ROOT / "sw/MiCo-Lib/lib/rv32im").glob("*.a"))
    return sorted(files)


def snapshot_sources(out: Path) -> dict[str, str]:
    hashes = {}
    for source in source_paths():
        relative = source.relative_to(ROOT)
        data = source.read_bytes()
        hashes[str(relative)] = hashlib.sha256(data).hexdigest()
        target = out / "sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return hashes


def verify_sources(hashes: dict[str, str], *, software_only: bool = False) -> None:
    if not software_only and {str(p.relative_to(ROOT)) for p in source_paths()} != set(hashes):
        raise ValueError("source inventory changed during run")
    for name, expected in hashes.items():
        if software_only and not (name.startswith("sw/") or name == "tools/run_vicuna2_tests.py"):
            continue
        if not (ROOT / name).is_file() or digest(ROOT / name) != expected:
            raise ValueError("source drift during run: " + name)


def execute(command: list[str], log: Path, env: dict[str, str], timeout: int) -> None:
    print(shlex.join(command), flush=True)
    with log.open("w") as output:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=output,
                                stderr=subprocess.STDOUT, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); see {log}")


def compiler_info(toolchain: Path, env: dict[str, str]) -> dict:
    prefix = toolchain.resolve() / "riscv64-unknown-elf"
    commands = [[str(prefix) + "-gcc", "--version"], [str(prefix) + "-as", "--version"],
                [str(prefix) + "-objdump", "--version"], [str(prefix) + "-gcc", "-print-multi-lib"],
                [str(prefix) + "-gcc", "-dumpmachine"]]
    queries = []
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                                timeout=30, check=True)
        queries.append({"command": command, "stdout": result.stdout, "stderr": result.stderr})
    programs = {name: {"path": str(Path(str(prefix) + "-" + name).resolve()),
                       "sha256": digest(Path(str(prefix) + "-" + name).resolve())}
                for name in ("gcc", "as", "objdump")}
    return {"queries": queries, "programs": programs, "march": MARCH, "mabi": MABI}


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    try:
        plan = make_plan(args)
    except ValueError as error:
        cli.error(str(error))
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    out = Path(plan["out"])
    # exist_ok=False rejects old ELF/log reuse, including symlinks to old runs.
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "commands.json", plan)
    env = dict(os.environ)
    for name in ("MAKEFLAGS", "MFLAGS", "GNUMAKEFLAGS", "MAKEOVERRIDES", "CFLAGS", "CPPFLAGS", "LDFLAGS",
                 "GCC_EXEC_PREFIX", "COMPILER_PATH", "LIBRARY_PATH", "CPATH", "C_INCLUDE_PATH"):
        env.pop(name, None)
    env.update(PATH=str(args.toolchain.resolve()) + os.pathsep + env.get("PATH", ""), LC_ALL="C")
    result = {"schema": 1, "status": "preparing", "passed": False, "simulation_ran": False,
              "config_sha256": plan["config_sha256"], "commands_sha256": plan["commands_sha256"],
              "source_scope": "listed software/native/host sources; not complete SBT/toolchain closure"}
    try:
        hashes = snapshot_sources(out)
        save_json(out / "source_hashes.json", hashes)
        result["source_sha256"] = object_hash(hashes)
        toolchain = compiler_info(args.toolchain, env)
        save_json(out / "compiler.json", toolchain)
        result["compiler_sha256"] = object_hash(toolchain)
        Path(plan["main"] + ".c").write_text('#include "' + str(ROOT / SOURCE) + '"\n')
        execute(plan["commands"]["build"], out / "build.log", env, args.wall_timeout)
        verify_sources(hashes, software_only=args.build_only)
        result["assembly"] = check_assembly(Path(plan["asm"]).read_text())
        result["elf"] = plan["elf"]
        result["elf_sha256"] = digest(Path(plan["elf"]))
        result["asm_sha256"] = digest(Path(plan["asm"]))
        result["wrapper_sha256"] = digest(Path(plan["main"] + ".c"))
        if args.build_only:
            result.update(status="built_not_simulated", simulation_ran=False)
        else:
            result["simulation_ran"] = True
            execute(plan["commands"]["simulation"], out / "simulation.log", env, args.wall_timeout)
            verify_sources(hashes)
            if digest(Path(plan["elf"])) != result["elf_sha256"]:
                raise ValueError("ELF changed during simulation")
            raw = (out / "simulation.log").read_text()
            result["validation"] = check_log(raw, plan)
            (out / "simulation.normalized.log").write_text(normalize(raw))
            result["simulation_log_sha256"] = digest(out / "simulation.log")
            result.update(status="passed", passed=True)
        save_json(out / "result.json", result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        result.update(status="failed", passed=False, error=str(error))
        save_json(out / "result.json", result)
        raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print("ERROR:", error, file=sys.stderr)
        sys.exit(1)
