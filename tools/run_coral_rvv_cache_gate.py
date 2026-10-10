#!/usr/bin/env python3
"""Build/run the RVV dirty-cache regression and its expected-failure control.

Uses the same L1/no-L2/Zicbom CPU as run_llama_perf_est_cache.py. Never performs
cache maintenance in the test: the negative control disables only library handoff.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
import run_llama_perf_est_cache as bench

ROOT = bench.ROOT
TEST = "sw/tests/coral_rvv_cache_maintenance.c"


def run(command, log, expected=0, env=None):
    print(" ".join(command), flush=True)
    with log.open("x") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    log.with_suffix(log.suffix + ".exitcode").write_text(str(result.returncode) + "\n")
    if result.returncode != expected:
        raise RuntimeError(f"Unexpected exit {result.returncode}, wanted {expected}: {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--toolchain", type=Path, default=Path("/home/jzj/riscv/bin"))
    parser.add_argument("--conda", type=Path, default=Path("/home/jzj/miniconda3/bin/conda"))
    parser.add_argument("--conda-env", default="mico_env")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rtl_list = "src/main/resources/coralnpu/CoralRvvSources.f"
    rtl = [line.split("#", 1)[0].strip() for line in (ROOT / rtl_list).read_text().splitlines()]
    sources = sorted(set(bench.SOURCES + [__file__, rtl_list, *filter(None, rtl)]))
    hashes, current, artifacts = {}, {}, {}
    for item in sources:
        source = Path(item) if Path(item).is_absolute() else ROOT / item
        rel = str(source.relative_to(ROOT))
        frozen = out / "sources" / rel
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, frozen)
        hashes[rel], current[rel] = bench.digest(source), source
    bench.save_json(out / "manifest.json", {"started_at": bench.clock_now(), "source_sha256": hashes})
    env = dict(os.environ)
    env["PATH"] = str(args.toolchain) + os.pathsep + env.get("PATH", "")
    plans = []
    for negative in (False, True):
        label = "negative" if negative else "positive"
        directory = out / label
        directory.mkdir()
        wrapper = ("#define MICO_RVV_EXPLICIT_CACHE 1\n" if negative else "")
        wrapper += "#define main cache_test_main\n#include " + json.dumps(str(out / "sources" / TEST)) + "\n#undef main\n"
        wrapper += "int main(void) {\n"
        if negative:
            wrapper += 'printf("NEGATIVE_CONTROL production_library_cache_maintenance=0 expected=FAIL\\n");\n'
        wrapper += "return cache_test_main();\n}\n"
        main_path = directory / "cache_test"
        main_path.with_suffix(".c").write_text(wrapper)
        build = ["make", "-B", "-C", "sw", "compile", f"MAIN={main_path}", "TARGET=vexii_soc",
                 "OPT=rvv", "SPRAM=1", "MARCH=rv32imafc_zve32x_zicsr_zifencei_zicbom", "MABI=ilp32f",
                 f"BUILD={directory / 'build'}", f"RVV_CACHE_MAINTENANCE={int(not negative)}",
                 "EXTRA_CFLAGS=-DMICO_RVV_PROFILE"]
        elf = main_path.with_suffix(".elf")
        sim_args = ["runMain", "vexiiriscv.soc.mico.MiCoSocSim", "--load-elf", str(elf), *bench.COMMON_SIM,
                    "--coral-rvv-software-cache-maintenance", "--sim-uart-baud",
                    "3125000" if negative else "1000000", "--timeout-cycles", "10000000", "--speed-printer", "60"]
        simulation = [str(args.conda), "run", "--no-capture-output", "-n", args.conda_env, "sbt", bench.shlex.join(sim_args)]
        bench.save_json(directory / "commands.json", {"build": build, "simulation": simulation, "sim_args": sim_args})
        artifacts[str(main_path.with_suffix(".c").relative_to(out))] = bench.digest(main_path.with_suffix(".c"))
        bench.verify_inputs(out, hashes, current, artifacts)
        run(build, directory / "build.log", env=env)
        artifacts[str(elf.relative_to(out))] = bench.digest(elf)
        bench.verify_inputs(out, hashes, current, artifacts)
        plans.append((negative, directory, simulation))
    spec = importlib.util.spec_from_file_location("frozen_gate_parser", out / "sources/tools/parse_llama_perf_est.py")
    frozen_parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen_parser)
    controls = []
    for negative, directory, simulation in plans:
        bench.verify_inputs(out, hashes, current, artifacts)
        run(simulation, directory / "simulation.log", expected=int(negative))
        bench.verify_inputs(out, hashes, current, artifacts)
        text = frozen_parser.normalize((directory / "simulation.log").read_text())
        if re.search(r"UART FRAME ERROR|\bTRAP\b|ELF did not reach pass/fail|simulation timeout", text, re.I):
            raise RuntimeError("Invalid gate log, not a numerical negative control")
        matches = re.findall(r"(?m)^CORAL_RVV_CACHE_MAINTENANCE (PASS|FAIL) kernel_calls=(\d+) checks=(\d+) failures=(\d+) q8_calls=(\d+) q8x2_calls=(\d+)$", text)
        if len(matches) != 1:
            raise RuntimeError("Missing/duplicate cache result")
        status, calls, checks, failures, q8, q8x2 = matches[0]
        if (calls, checks, q8, q8x2) != ("8", "775", "2", "6") or \
                (status != ("FAIL" if negative else "PASS")) or ((int(failures) > 0) != negative):
            raise RuntimeError("Wrong gate coverage or control result")
        names = ("q8x2-dirty-K17-N3", "q8x2-reuse-K17-N3", "q8x2-Mtail-K32-N17",
                 "q8x2-ternary-Ktail-B2", "q8x2-model-K256-N32", "q8x2-ternary-Mtail-B2",
                 "q8-scalar-output-K17-N3", "q8-scalar-output-K32-N17")
        dots = (3, 3, 17, 6, 32, 34, 3, 17)
        beginnings = list(re.finditer(r"(?m)^CORAL_RVV_CACHE_CASE BEGIN name=(\S+) [^\n]+ offset_bytes=12$", text))
        rows = list(re.finditer(r"(?m)^CORAL_RVV_CACHE_CASE (PASS|FAIL) name=(\S+) array_checks=(\d+) dot_checks=(\d+) guard_checks=(\d+) mismatches=(\d+) guard_mismatches=(\d+) q8=(\d+) q8x2=(\d+)$", text))
        if len(rows) != 8 or tuple(row.group(1) for row in beginnings) != names:
            raise RuntimeError("Missing/duplicate/wrong ordered cache cases")
        numerical_failures = 0
        for i, row in enumerate(rows):
            state, name, array, dot, guard, mismatch, guard_mismatch, q8_count, q8x2_count = row.groups()
            a, d, g, mm, gm, c8, c2 = map(int, (array, dot, guard, mismatch, guard_mismatch, q8_count, q8x2_count))
            if name != names[i] or (a, d, g, gm, c8, c2) != (80, dots[i], 80-dots[i], 0, max(0, i-5), min(6, i+1)) or \
                    not (0 <= mm <= d) or state != ("FAIL" if mm else "PASS") or (not negative and mm):
                raise RuntimeError("Wrong numerical/guard/counter cache case: " + name)
            if not beginnings[i].end() < row.start() or (i < 7 and row.end() >= beginnings[i+1].start()):
                raise RuntimeError("Reordered cache case records")
            numerical_failures += mm
        if numerical_failures != int(failures) or re.search(r"\bFAILURE\b", text):
            raise RuntimeError("Unrelated failure, not the numerical control")
        diagnostics = re.findall(r"(?m)^FAIL case=(\S+) dot word=(\d+) got=(-?\d+) ref=(-?\d+)$", text)
        if len(re.findall(r"(?m)^FAIL\b[^\n]*$", text)) != len(diagnostics):
            raise RuntimeError("Non-numerical FAIL diagnostic")
        for i, name in enumerate(names):
            case_diagnostics = [(int(word), got, ref) for case, word, got, ref in diagnostics if case == name]
            if len(case_diagnostics) != min(int(rows[i].group(6)), 4) or \
                    any(not (3 <= word < 3+dots[i]) or got == ref for word, got, ref in case_diagnostics):
                raise RuntimeError("Wrong numerical mismatch diagnostics")
        completion = (r'^Exception in thread "main" spinal\.sim\.SimFailure: Software reached the fail symbol :\($'
                      if negative else r'^\[Done\] Simulation done[^\n]*$')
        endings = list(re.finditer(completion, text, re.M))
        summary = re.search(r"(?m)^CORAL_RVV_CACHE_MAINTENANCE (PASS|FAIL) kernel_calls=", text)
        if len(endings) != 1 or summary.end() >= endings[0].start():
            raise RuntimeError("Incomplete/wrong gate termination")
        checked_text = text.replace(endings[0].group(), "") if negative else text
        if re.search(r"\bException\b|\bSimFailure\b", checked_text):
            raise RuntimeError("Unexpected exception in gate log")
        success = list(re.finditer(r"(?m)^\[success\] Total time:", (directory / "simulation.log").read_text()))
        done = list(re.finditer(r"(?m)^\[Done\] Simulation done", text))
        if negative:
            marker = list(re.finditer(r"(?m)^NEGATIVE_CONTROL production_library_cache_maintenance=0 expected=FAIL$", text))
            if len(marker) != 1 or marker[0].end() >= beginnings[0].start() or done or success:
                raise RuntimeError("Wrong negative-control marker or contradictory success")
        elif len(success) != 1 or len(done) != 1 or text.rfind("Total time:") < endings[0].end() or \
                frozen_parser.ERROR_RE.search((directory / "simulation.log").read_text()):
            raise RuntimeError("Incomplete/failed positive control")
        (directory / "simulation.normalized.log").write_text(text)
        controls.append({"passed": True, "expected_failure": negative, "kernel_calls": 8, "checks": 775,
                         "failures": int(failures), "log": str(directory / "simulation.log")})
    bench.verify_inputs(out, hashes, current, artifacts)
    result = dict(controls[0], source_sha256=hashes, artifact_sha256=artifacts, negative_control=controls[1])
    bench.save_json(out / "result_verified.json", result)
    print("PASS: current-source cache gate + numerical expected-failure control", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print("ERROR:", error, file=sys.stderr, flush=True)
        sys.exit(1)
