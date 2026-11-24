#!/usr/bin/env python3
"""Serial, resumable packed-INT8 Decode sweep; plan-only unless --run.

Keeps the established estimator's internal prefill sampling. Publishes Decode
only, never edits the paper, and never treats fixture verification as full FP32
or actual-model inference equivalence.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys

# Even a plain `python script.py` plan must not create local __pycache__ files.
sys.dont_write_bytecode = True
import bncfu_e2e_llama_benchmark as driver

TOOLS = Path(__file__).resolve().parent
VEXII = TOOLS.parent
REPO = VEXII.parents[1]
MODELS = ("llama3m_w2a8", "llama28m_w2a8")
CORNERS = tuple(f"l{length}_{case}" for length in (64, 128, 192) for case in ("best", "worst"))
NOTICE = ("Synthetic estimator timing only; full FP32 equivalence is NOT PROVEN. "
          "Previous aggregate PROFILE_SINK drift remains unexplained.")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def selection(text, choices):
    values = text.split(",")
    require(values and len(values) == len(set(values)) and all(v in choices for v in values),
            f"Choose distinct comma-separated values from {','.join(choices)}")
    return values


def points(models, corners):
    return [dict(model=model, software_corner=corner,
                 length=int(corner.split('_')[0][1:]), case=corner.split('_')[1],
                 actual_decode_position=driver.attention_pos_for_case(int(corner.split('_')[0][1:]), 32, corner.split('_')[1]))
            for corner in corners for model in models]


def key(point):
    return point["model"] + "/" + point["software_corner"]


def compiler_identity():
    executable = shutil.which("riscv64-unknown-elf-gcc")
    path = Path(executable).resolve() if executable else None
    return {"command": "riscv64-unknown-elf-gcc", "path": str(path) if path else None,
            "sha256": sha(path) if path else None}


def validate_point(origin, point):
    validator = importlib.import_module("llama_decode_int8_validate")
    row = validator.validate_point(Path(origin), point["model"], point["length"], point["case"])
    current = compiler_identity()
    if current["path"] is not None:
        require(row.get("compiler_identity") == current, "Accepted point uses a different compiler; do not mix toolchains")
    return row


def command(point, destination):
    return [sys.executable, "-u", "-B", str(TOOLS / "bncfu_e2e_llama_benchmark.py"),
            "--models", point["model"], "--hardware-preset", "ablation_large",
            "--only-hardware", "bncfu_256_quant64", "--variants", "kivi_bncfu",
            "--compare-mode", "ablation", "--benchmark-preset", "single",
            "--prefill-len", str(point["length"]), "--decode-context-len", str(point["length"]),
            "--case", point["case"], "--decode-steps", "1", "--prefill-lm-heads", "1",
            "--profile-repeats", "1", "--kv-group-size", "32", "--bncfu-int8-matmul", "1",
            "--verify-q8-fixtures", "--force-build", "--force-sim", "--out-dir", str(destination)]


def source_snapshot():
    extras = [Path(__file__), TOOLS / "llama_decode_int8_validate.py",
              TOOLS / "parse_llama_perf_est.py",
              VEXII / "sw/MiCo-Lib/targets/vexii_soc/bncfu/weight_recode.py"]
    shared = [VEXII / "soc.h"] + [VEXII / "sw" / name for name in
              ("model.h", "model.bin", "main.elf", "main.asm", "main.elf.bncfu_config",
               "llama2_perf_est.elf", "llama2_perf_est.asm", "llama2_perf_est.elf.bncfu_config")]
    return {"build": driver.source_fingerprints("build"), "sim": driver.source_fingerprints("sim"),
            "tools": {str(p.resolve()): sha(p) for p in extras},
            "models": {name: sha(driver.resolve_model_path(name)) for name in MODELS},
            "compiler": compiler_identity(),
            "shared_artifacts": {str(p.resolve()): sha(p) if p.is_file() else None for p in shared}}


def atomic_text(root, target, text):
    """Resolve both fixed in-output paths before an atomic replacement."""
    root, target = Path(root).resolve(), Path(target).resolve()
    require(target.is_relative_to(root) and target != root, "Output escaped sweep directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".writing")
    require(temporary.resolve().is_relative_to(root), "Temporary output escaped sweep directory")
    require(not temporary.is_symlink(), "Refuse symlink temporary output")
    with temporary.open("w") as stream:
        stream.write(text)
    # The two absolute paths were resolved and checked above; no deletion or move
    # of arbitrary workspaces/builds is used, even for failed attempts.
    os.replace(temporary, target)


def atomic_json(root, target, data):
    atomic_text(root, target, json.dumps(data, indent=2, sort_keys=True) + "\n")


def reuse_keys(origin):
    if origin is None:
        return set()
    path = Path(origin) / "results.json"
    require(path.is_file(), f"Missing reuse results: {path}")
    rows = read_json(path)
    require(isinstance(rows, list), "Reuse results.json must be a row list")
    keys = [(r.get("model"), r.get("software_corner")) for r in rows]
    require(len(keys) == len(set(keys)), "Duplicate model/corner in reuse results")
    return set(keys)


def load_completed(root, state, wanted, reuse):
    """Revalidate every completion from its original artifacts; never trust status."""
    rows = {}
    require(set(state.get("completed", {})) <= {key(p) for p in wanted}, "Unexpected checkpoint point")
    for point in wanted:
        record = state.get("completed", {}).get(key(point))
        if not record:
            continue
        origin = Path(record["source_dir"]).resolve()
        if record["origin"] == "reused":
            require(reuse is not None and origin == reuse, "Unrequested reused source in checkpoint")
        else:
            require(record["origin"] == "fresh" and origin.is_relative_to(root / "runs" / point["model"] / point["software_corner"]),
                    "Fresh checkpoint points outside their own attempt directory")
        row = validate_point(origin, point)
        row["origin"] = record["origin"]
        require(row == record, f"Completed evidence changed: {key(point)}; preserve directory and investigate")
        rows[key(point)] = row
    return rows


def next_attempt(root, point):
    base = root / "runs" / point["model"] / point["software_corner"]
    index = 1
    while ((base / f"attempt{index:03d}").exists()
           or (base / f"attempt{index:03d}.driver.log").exists()):
        index += 1
    return base / f"attempt{index:03d}"


def make_tikz(rows):
    expected = {(model, driver.attention_pos_for_case(length, 32, case))
                for model in MODELS for length in (64, 128, 192) for case in ("best", "worst")}
    identities = [(r["model"], r["actual_decode_position"]) for r in rows]
    require(len(identities) == len(set(identities)) and set(identities) == expected,
            "TikZ requires exactly 12 unique packed Decode points; never average duplicates")
    lines = ["% New packed-INT8 Decode only; historical paper curves are not modified.",
             "% Group32-amortized estimator timing at reference 500 MHz. Full FP32 equivalence NOT PROVEN.",
             "% x = actual zero-based attention position, NOT declared context length.",
             r"\begin{tikzpicture}", r"\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.2cm},",
             r"width=0.43\textwidth,height=0.25\textwidth,grid=both,",
             r"xlabel={Attention position (0-based)},ylabel={Decode throughput (tok/s)},",
             r"xtick={32,63,96,127,160,191},xmin=32,xmax=191,scaled y ticks=false]" ]
    for model, title in zip(MODELS, ("3.8M Decode", "27.8M Decode")):
        values = sorted((r["actual_decode_position"], r["decode_group32_amortized_tokens_per_second"])
                        for r in rows if r["model"] == model)
        lines += [r"\nextgroupplot[title={" + title + "}]",
                  r"\addplot+[mark=diamond*,thick] coordinates {" +
                  " ".join(f"({x},{y:.9g})" for x, y in values) + "};"]
    return "\n".join(lines + [r"\end{groupplot}", r"\end{tikzpicture}", ""])


def write_outputs(root, wanted, completed):
    rows = [completed[key(p)] for p in wanted if key(p) in completed]
    complete = len(rows) == len(wanted)
    full = complete and len(rows) == 12 and {key(p) for p in wanted} == {key(p) for p in points(MODELS, CORNERS)}
    report = {"status": "COMPLETE" if complete else "PARTIAL", "selected_points": len(wanted),
              "accepted_points": len(rows), "full_paper_decode_matrix": full,
              "scope": NOTICE, "phase_exported": "DECODE_ONLY", "bncfu_int8_matmul": 1,
              "clock_hz": 500000000, "clock_is_reference_not_measured_fmax": True,
              "historical_decode_formula": "D.total - D.kv_quant * 31/32; one step, one event, group32",
              "internal_prefill_sampling_retained": True, "rows": rows}
    atomic_json(root, root / "decode_int8.json", report)
    if rows:
        output = io.StringIO()
        fields = list(rows[0]) + sorted(set().union(*(set(r) for r in rows)) - set(rows[0]))
        writer = csv.DictWriter(output, fields)
        writer.writeheader(); writer.writerows(rows)
        atomic_text(root, root / ("decode_int8.csv" if complete else "decode_int8.partial.csv"), output.getvalue())
    if full:
        atomic_text(root, root / "llama_decode_int8.tikz", make_tikz(rows))
    return report


@contextlib.contextmanager
def simulation_lock():
    # Cooperative lock between instances of THIS wrapper. Legacy direct SBT
    # invocations do not participate; do not run other RTL jobs concurrently.
    lock = VEXII / "simWorkspace/.llama_decode_int8_sweep.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another Decode sweep owns the shared RTL workspace") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run_command(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as stream:
        stream.write("$ " + shlex.join(cmd) + "\n"); stream.flush()
        process = subprocess.Popen(cmd, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            rc = process.wait()
        except BaseException:
            # Reap the process group BEFORE releasing the cooperative RTL lock.
            for sig, timeout in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, None)):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    continue
            # The driver may exit before its Java/Verilator descendants. Stop
            # any surviving members of the owned group before unlocking.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
    require(rc == 0, f"Driver failed ({rc}); inspect {log}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--corners", default=",".join(CORNERS))
    parser.add_argument("--reuse", type=Path, help="Original packed driver's output directory; referenced, never copied")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Explicitly enable serial builds and RTL")
    mode.add_argument("--dry-run", action="store_true", help="Read-only plan (also the default)")
    mode.add_argument("--collect-only", action="store_true", help="Revalidate accepted artifacts and rewrite Decode outputs, no builds/RTL")
    parser.add_argument("--resume", action="store_true", help="Resume an owned output directory with identical frozen inputs")
    args = parser.parse_args(argv)
    ownership = contextlib.ExitStack()
    try:
        if args.run or args.collect_only:
            # Acquire BEFORE reading mutable state, not merely before writes.
            # This also prevents collect-only from rolling back a running sweep.
            ownership.enter_context(simulation_lock())
        root = args.out_dir.resolve()
        require(not any(c.isspace() or c in '\\"\'' for c in str(root)), "Use an output path without whitespace/quotes/backslashes (Make/include constraint)")
        wanted = points(selection(args.models, MODELS), selection(args.corners, CORNERS))
        reuse = args.reuse.resolve() if args.reuse else None
        spec = {"schema": 1, "points": wanted, "reuse": str(reuse) if reuse else None,
                "hardware": "ablation_large/bncfu_256_quant64", "variant": "kivi_bncfu",
                "bncfu_int8_matmul": 1, "kv_group_size": 32, "decode_steps": 1,
                "prefill_lm_heads": 1, "profile_repeats": 1, "scope": NOTICE}
        snapshot = source_snapshot()
        state = {"completed": {}}
        if args.resume or args.collect_only:
            manifest = read_json(root / "sweep_manifest.json")
            require(manifest["spec"] == spec, "Resume selection/reuse/protocol changed; use a new directory")
            require(manifest["fingerprints"] == snapshot, "Sources/models/shared artifacts changed; start a new sweep, never mix versions")
            state = read_json(root / "sweep_state.json")
        else:
            require(not root.exists(), "Output already exists; use --resume or a new directory")
        completed = load_completed(root, state, wanted, reuse)
        available = reuse_keys(reuse)
        for point in wanted:
            if key(point) not in completed and (point["model"], point["software_corner"]) in available:
                row = validate_point(reuse, point)
                row["origin"] = "reused"
                completed[key(point)] = row
        pending = [p for p in wanted if key(p) not in completed]
        print(NOTICE)
        print(f"Decode points: {len(wanted)}; accepted/reused: {len(completed)}; new RTL: {len(pending)}")
        for point in wanted:
            tag = "VERIFIED" if key(point) in completed else "RUN"
            print(f"{tag:8} {key(point):30} inputL={point['length']} pos={point['actual_decode_position']} kv_tokens={point['actual_decode_position']+1}")
            if tag == "RUN":
                print("  " + shlex.join(command(point, next_attempt(root, point))))
        if not args.run and not args.collect_only:
            print("Plan only: no output directory, build, export or RTL created. Add --run to execute.")
            return 0
        if args.run:
            for tool in ("make", "sbt", "verilator", "riscv64-unknown-elf-gcc"):
                require(shutil.which(tool), f"Required tool missing from PATH: {tool}")
        if not (args.resume or args.collect_only):
            root.mkdir(parents=True, exist_ok=False)
            atomic_json(root, root / "sweep_manifest.json", {"spec": spec, "fingerprints": snapshot})
        state["completed"] = completed
        atomic_json(root, root / "sweep_state.json", state)
        write_outputs(root, wanted, completed)
        if args.collect_only:
            require(not pending, f"Sweep incomplete: {len(pending)} missing points; partial data only")
            return 0
        for point in pending:
            require(source_snapshot() == snapshot, "Frozen inputs changed before point; stop rather than mix results")
            destination = next_attempt(root, point)
            cmd = command(point, destination)
            print(f"START {key(point)} -> {destination}", flush=True)
            run_command(cmd, destination.parent / (destination.name + ".driver.log"))
            require(source_snapshot() == snapshot, "Frozen inputs/shared artifacts changed during point")
            row = validate_point(destination, point)
            row["origin"] = "fresh"
            completed[key(point)] = row
            atomic_json(root, root / "sweep_state.json", {"completed": completed})
            write_outputs(root, wanted, completed)
            print(f"PASS {key(point)} group32={row['decode_group32_amortized_tokens_per_second']:.6f} tok/s", flush=True)
        report = write_outputs(root, wanted, completed)
        print(f"{report['status']}: {len(completed)}/{len(wanted)} Decode points; paper file unchanged")
        return 0
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        ownership.close()


if __name__ == "__main__":
    raise SystemExit(main())
