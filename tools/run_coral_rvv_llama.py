#!/usr/bin/env python3
"""Run the real 3.804M INT2 checkpoint, scalar oracle then Coral RVV+Vexii.

No checkpoint conversion, no layer extrapolation, no replacement web/server.
The scalar host log supplies all logits; target checks them outside forward.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
SW = ROOT / "sw"


def run(cmd, log, cwd=ROOT, env=None):
    print("+", shlex.join([str(x) for x in cmd]), flush=True)
    with Path(log).open("w") as stream:
        process = subprocess.Popen([str(x) for x in cmd], cwd=cwd, env=env,
                                   stdout=stream, stderr=subprocess.STDOUT)
        code = process.wait()
    if code:
        raise RuntimeError(f"command exited {code}; see {log}")


def inspect_model(path):
    data = path.read_bytes()
    magic, version, dim, hidden, layers, heads, kvheads, vocab, seq = struct.unpack_from("<9i", data)
    if (magic, version, dim, hidden, layers, heads, kvheads, vocab, seq) != (
            0x616B3432, 1, 256, 256, 6, 8, 8, 4096, 256):
        raise ValueError("Expected the complete six-layer 3.804M shared-weight model")
    start = 256 + (2 * layers * dim + dim) * 4
    if data[start:start + 7 * 2 * layers] != bytes([2, 8]) * (7 * layers):
        raise ValueError("Expected W2A8 in every transformer projection")
    start += 7 * 2 * layers
    start += data[start]
    end = start + 7 * layers * dim * dim // 4
    counts = [0] * 4
    for value in data[start:end]:
        for shift in (0, 2, 4, 6):
            counts[(value >> shift) & 3] += 1
    if end + vocab * dim + (7 * layers + 1) * 4 != len(data):
        raise ValueError("Checkpoint size does not match its tensors/scales")
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data), "params": 3804416, "precision": "INT2 W2A8",
            "strict_ternary": counts[2] == 0, "weight_code_counts": counts,
            "config": {"dim": dim, "hidden_dim": hidden, "layers": layers,
                       "heads": heads, "kv_heads": kvheads, "vocab": vocab, "seq": seq}}


def golden(host_log, header, steps):
    text = host_log.read_text()
    if f"LLAMA_BENCH PASS steps={steps}" not in text:
        raise ValueError("Host scalar model did not pass")
    rows = [[None] * 4096 for _ in range(steps)]
    for pos, index, bits in re.findall(r"LLAMA_LOGIT pos=(\d+) index=(\d+) bits=([0-9a-f]{8})", text):
        p, i = int(pos), int(index)
        if p >= steps or i >= 4096 or rows[p][i] is not None:
            raise ValueError("Duplicate or invalid scalar logit")
        rows[p][i] = int(bits, 16)
    step_rows = re.findall(r"LLAMA_STEP pos=(\d+) token=(\d+) cycles=(\d+) top1=(\d+)", text)
    if len(step_rows) != steps or any(None in row for row in rows):
        raise ValueError("Incomplete scalar forward logits")
    lines = ["/* Generated from this run's host scalar forward. */",
             f"#define LLAMA_GOLDEN_STEPS {steps}",
             "static const uint32_t llama_golden_input[] = {" + ",".join(row[1] for row in step_rows) + "};",
             "static const uint32_t llama_golden_top1[] = {" + ",".join(row[3] for row in step_rows) + "};",
             f"static const uint32_t llama_golden_logits[{steps}][4096] = {{"]
    for row in rows:
        lines.append("{")
        for i in range(0, len(row), 8):
            lines.append(",".join(f"0x{x:08x}u" for x in row[i:i+8]) + ",")
        lines.append("},")
    lines.append("};")
    header.write_text("\n".join(lines) + "\n")


def git_info(path):
    def output(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    return {"head": output("rev-parse", "HEAD"), "status": output("status", "--short")}


def normalize_sim_text(text):
    """Remove framework-only messages that can split a UART line mid-word."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    text = re.sub(r"(?m)^\[(?:info|warn|error|success)\] ?", "", text)
    return re.sub(r"\[Info\]\s*Simulation speed\s*:[^\r\n]*(?:\r?\n)?", "", text)


def check_completed(out, steps, model):
    raw = (out / "simulation.log").read_text()
    if "[success] Total time:" not in raw or "Simulation done" not in raw:
        raise ValueError("RTL process has not finished successfully")
    text = normalize_sim_text(raw)
    (out / "simulation_normalized.log").write_text(text)
    if not re.search(r"LLAMA_KERNEL_CHECK checks=64 failures=0\b", text):
        raise ValueError("Missing real-model integer kernel gate")
    pattern = (r"LLAMA_STEP pos=(\d+) token=(\d+) cycles=(\d+) top1=(\d+) hash=([0-9a-f]+) "
               r"nonfinite=(\d+) mismatches=(\d+) max_error_bits=([0-9a-f]+) sum_bits=([0-9a-f]+) "
               r"sumsq_bits=([0-9a-f]+) rvv_q2_calls=(\d+) rvv_q8_calls=(\d+)")
    rows = []
    for row in re.findall(pattern, text):
        pos, token, cycles, top1, fp_hash, nf, mismatch, error, total, square, q2, q8 = row
        if int(nf) or int(mismatch) or int(q2) != 42 or int(q8) != 1:
            raise ValueError("Target numerical or dynamic dispatch check failed")
        rows.append({"pos": int(pos), "input_token": int(token), "cycles": int(cycles), "top1": int(top1),
                     "logit_hash": fp_hash, "max_abs_error": struct.unpack("<f", struct.pack("<I", int(error, 16)))[0],
                     "rvv_q8x2_calls": int(q2), "rvv_q8_calls": int(q8)})
    final = re.search(rf"LLAMA_BENCH PASS steps={steps} total_cycles=(\d+) failures=0\b", text)
    if len(rows) != steps or [r["pos"] for r in rows] != list(range(steps)) or not final:
        raise ValueError("Missing complete model PASS/result rows")
    if int(final.group(1)) != sum(r["cycles"] for r in rows):
        raise ValueError("Final cycle total does not match per-forward measurements")
    result = {"model": model, "steps": rows, "total_forward_cycles": sum(r["cycles"] for r in rows),
              "target_integer_checks": 64, "logits_checked": 4096 * steps,
              "checkpoint_seq_len": 256, "runtime_seq_len": steps,
              "passed": True, "logit_tolerance": "abs_error <= 0.002 + 0.0002 * abs(host_reference)",
              "note": "INT2 W2A8, not ternary; short real autoregressive forward, not 128-context prefill."}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path, default=SW / "llama2/llama_3M_W2A8.bin")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--timeout-cycles", type=int, default=500_000_000)
    parser.add_argument("--conda-env", default="mico_env")
    parser.add_argument("--host-only", action="store_true")
    parser.add_argument("--build-only", action="store_true", help="Build target and save configuration without starting RTL")
    parser.add_argument("--reuse-host", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Verify completed RTL artifacts without rebuilding or rerunning")
    args = parser.parse_args()
    if not 1 <= args.steps <= 256:
        parser.error("steps must be 1..256")
    out = (args.out or ROOT / "benchmark_results" / ("coral_rvv_llama_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = inspect_model(args.model.resolve())
    if args.check_only:
        manifest = json.loads((out / "manifest.json").read_text())
        if manifest["model"]["sha256"] != model["sha256"] or manifest["steps"] != args.steps:
            raise ValueError("Completed run's model/steps do not match requested verification")
        for filename, key in (("llama_rvv.elf", "elf_sha256"), ("llama_rvv_golden.h", "golden_sha256")):
            if hashlib.sha256((out / filename).read_bytes()).hexdigest() != manifest[key]:
                raise ValueError(f"Artifact hash mismatch: {filename}")
        result = check_completed(out, args.steps, manifest["model"])
        manifest["status"] = "pass"
        manifest["verification_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        shutil.copy2(__file__, out / "verification_runner.py")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        print("Artifacts:", out)
        return
    env = dict(os.environ)
    env["PATH"] = "/home/jzj/riscv/bin:" + env.get("PATH", "")
    manifest = {"model": model, "steps": args.steps, "attention": "FP32 scalar",
                "quantization": "FP32 scalar", "checkpoint_seq_len": 256, "runtime_seq_len": args.steps,
                "initialization": "lazy embedding rows before forward timing; KV/RoPE allocated for requested positions",
                "memory": "64-bit shared TileLink, sparse latency=4; no VRAM",
                "hardware": "RV32 single issue, scalar RVF/RVM, cacheless, Coral VLEN128 integer subset",
                "git": {"hardware": git_info(ROOT), "sw": git_info(SW), "library": git_info(SW / "MiCo-Lib")},
                "argv": sys.argv, "status": "started"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    flags = f"-DLLAMA_BENCH_STEPS={args.steps} -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize -fno-builtin"
    # MAIN itself is unique per output directory; no deletion or cached relink.
    host_main = out / "llama_host"
    rvv_main = out / "llama_rvv"
    wrapper = '#include "' + str(SW / "benchmarks/coral_rvv_llama_bench.c") + '"\n'
    (host_main.with_suffix(".c")).write_text(wrapper)
    (rvv_main.with_suffix(".c")).write_text(wrapper)
    host_log = out / "host.log"
    header = out / "llama_rvv_golden.h"
    scalar_files = [SW / "Makefile", SW / "llama2.c", SW / "llama2_config.h",
                    SW / "benchmarks/coral_rvv_llama_bench.c", SW / "tests/coral_rvv_bench_trap.h", SW / "MiCo-Lib/targets/common.mk", SW / "MiCo-Lib/targets/host.mk"]
    scalar_files += sorted((SW / "MiCo-Lib/src").rglob("*.c"))
    scalar_files += sorted((SW / "MiCo-Lib/include").rglob("*.h"))
    provenance = {"model_sha256": model["sha256"], "steps": args.steps, "flags": flags,
                  "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in scalar_files}}
    provenance_path = out / "host_provenance.json"
    if args.reuse_host:
        if not provenance_path.exists() or json.loads(provenance_path.read_text()) != provenance:
            raise ValueError("Host provenance mismatch or missing: rerun without --reuse-host")
    else:
        run(["make", "-B", "-C", SW, "compile", f"MAIN={host_main}", "TARGET=host", "OPT=", f"BUILD={out / 'build_host'}",
             f"LLAMA2_BIN={args.model.resolve()}", f"EXTRA_CFLAGS={flags} -DLLAMA_BENCH_DUMP_LOGITS"], out / "host_build.log", env=env)
        run([host_main.with_suffix(".elf")], host_log, env=env)
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    golden(host_log, header, args.steps)
    manifest["host_time_unit"] = "CPU microseconds, not cycles; host is a numerical oracle only"
    manifest["host_provenance"] = provenance
    manifest["golden_sha256"] = hashlib.sha256(header.read_bytes()).hexdigest()
    if args.host_only:
        manifest["status"] = "host_pass"
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(out)
        return
    run(["make", "-B", "-C", SW, "compile", f"MAIN={rvv_main}", "TARGET=vexii_soc", "OPT=rvv",
         f"BUILD={out / 'build_rvv'}", "MARCH=rv32imafc_zve32x_zicsr_zifencei", "SPRAM=1", "RAM_SIZE=512K",
         f"LLAMA2_BIN={args.model.resolve()}", f"EXTRA_INCLUDES={out}",
         f"EXTRA_CFLAGS={flags} -DMICO_RVV_PROFILE -DLLAMA_BENCH_VERIFY"], out / "rvv_build.log", env=env)
    manifest["elf_sha256"] = hashlib.sha256(rvv_main.with_suffix(".elf").read_bytes()).hexdigest()
    manifest["compiler"] = subprocess.check_output(["riscv64-unknown-elf-gcc", "--version"], env=env, text=True).splitlines()[0]
    artifact_sources = scalar_files + [Path(__file__).resolve(), SW / "MiCo-Lib/targets/vexii_soc.mk"]
    artifact_sources += sorted((SW / "MiCo-Lib/targets/rvv").glob("*.c"))
    artifact_sources += sorted((SW / "MiCo-Lib/targets/vexii_soc").rglob("*"))
    shutil.copy2(args.model.resolve(), out / "model_int2.bin")
    manifest["model_artifact"] = "model_int2.bin"
    manifest["host_compiler"] = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    artifact_sources += sorted((ROOT / "src/main/scala/vexiiriscv/execute/coral").glob("*.scala"))
    artifact_sources += sorted((ROOT / "src/test/scala/vexiiriscv/execute/coral").glob("*.scala"))
    artifact_sources += sorted((ROOT / "src/main/scala/vexiiriscv/soc/mico").glob("*.scala"))
    artifact_sources += [ROOT / "src/main/scala/vexiiriscv/Param.scala", ROOT / "src/main/resources/coralnpu/CoralRvvSources.f"]
    artifact_sources += sorted((ROOT / "src/main/resources/coralnpu").glob("*"))
    rtl_manifest = ROOT / "src/main/resources/coralnpu/CoralRvvSources.f"
    artifact_sources += [ROOT / line.split("#")[0].strip() for line in rtl_manifest.read_text().splitlines()
                         if line.split("#")[0].strip()]
    artifact_sources += sorted((ROOT / "ext/coralnpu/hdl/verilog/rvv/inc").glob("*"))
    manifest["source_sha256"] = {}
    for path in sorted(set(artifact_sources)):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        destination = out / "sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        manifest["source_sha256"][str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name, path in (("hardware", ROOT), ("sw", SW), ("library", SW / "MiCo-Lib")):
        with (out / f"{name}.patch").open("w") as stream:
            subprocess.run(["git", "-C", str(path), "diff", "--binary"], stdout=stream, check=True)
    simulation = ("runMain vexiiriscv.soc.mico.MiCoSocSim "
                  f"--load-elf {rvv_main.with_suffix('.elf')} --with-coral-rvv-memory --with-rvf --with-rvm --with-rvc "
                  f"--with-rdtime --ram-kbytes 512 --sparse-mem --sparse-mem-lat 4 --timeout-cycles {args.timeout_cycles} "
                  "--sim-uart-baud 1000000 --speed-printer 30")
    cmd = ["/home/jzj/miniconda3/bin/conda", "run", "--no-capture-output", "-n", args.conda_env, "sbt", simulation]
    manifest["simulation_command"] = cmd
    manifest["status"] = "built" if args.build_only else "simulating"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.build_only:
        print("Target built; RTL command:", shlex.join(cmd))
        return
    run(cmd, out / "simulation.log", env=env)
    result = check_completed(out, args.steps, model)
    manifest["status"] = "pass"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("Artifacts:", out)


if __name__ == "__main__":
    main()
