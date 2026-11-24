#!/usr/bin/env python3
"""Isolated, pinned Vicuna2 integer build boundary (no CMake or source edits).

  python tools/vicuna2_sources.py generate --out /absolute/build/vicuna2
  python tools/vicuna2_sources.py lint --out /absolute/build/vicuna2
  python tools/vicuna2_sources.py verify

The output directory is mandatory, relative to the caller if not absolute.
'snapshot --out DIR' writes a candidate lock for explicit review; normal commands
never update the checked-in lock. SHA mismatches are errors, not warnings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = Path("src/main/resources/vicuna2")
LOCK = ROOT / RESOURCES / "sources.lock.json"
WRAPPER = RESOURCES / "Vicuna2CoreWrapper.sv"
VENDOR = RESOURCES / "vendor/cv32e40x"
CV32_COMMIT = "d952cd63bc1b4eb58cd893c28ef8283c781e345e"
CV32_URL = "https://github.com/openhwgroup/cv32e40x"
# Compile order is explicit: packages, generated config, interfaces, then modules.
# fpnew_pkg is necessary even for integer-only vproc_pkg. VDIV is NOT removed.
PREFIX_SOURCES = (
    "ext/vicuna2_core/pulp_common_cells/src/cf_math_pkg.sv",
    "ext/vicuna2_core/cvfpu/src/fpnew_pkg.sv",
    str(VENDOR / "cv32e40x_pkg.sv"),
    "ext/vicuna2_core/obi/obi_pkg.sv",
    "ext/vicuna2_core/rtl/vproc_pkg.sv",
)
RTL_SOURCES = (
    "vproc_xif.sv", "cv32e40x_div.sv", "vproc_div_shift_clz.sv",
    "vproc_core.sv", "vproc_vregpack.sv", "vproc_vregunpack.sv",
    "vproc_alu.sv", "vproc_decoder.sv", "vproc_dispatcher.sv",
    "vproc_div.sv", "vproc_elem.sv", "vproc_fpu.sv", "vproc_lsu.sv",
    "vproc_lsu_extension.sv", "vproc_mul.sv", "vproc_mul_block.sv",
    "vproc_zvbb.sv", "vproc_zvbc.sv", "vproc_pending_wr.sv",
    "vproc_pipeline.sv", "vproc_pipeline_wrapper.sv", "vproc_queue.sv",
    "vproc_queue_dyn_flow.sv", "vproc_result.sv", "vproc_sld.sv",
    "vproc_unit_mux.sv", "vproc_unit_wrapper.sv", "vproc_vregfile.sv",
    "vproc_vreg_wr_mux.sv", "custom_vfu/vproc_custom_vfu.sv",
    "custom_vfu/vproc_custom_decoder.sv",
)
SUFFIX_SOURCES = (
    "ext/vicuna2_core/obi/obi_intf.sv",
    "ext/vicuna2_core/pulp_common_cells/src/fifo_v3.sv",
    str(VENDOR / "cv32e40x_ff_one.sv"),
    *("ext/vicuna2_core/rtl/" + name for name in RTL_SOURCES),
    str(WRAPPER),
)
INCLUDE_DIRS = (
    "ext/vicuna2_core/rtl", "ext/vicuna2_core/rtl/custom_vfu", "ext/vicuna2_core/sva",
    "ext/vicuna2_core/pulp_common_cells/include", "ext/vicuna2_core/pulp_common_cells/src",
    "ext/vicuna2_core/cvfpu/src", "ext/vicuna2_core/obi", str(VENDOR),
)
AUXILIARY = (
    "ext/vicuna2_core/config.mk", "ext/vicuna2_core/Bender.yml", "ext/vicuna2_core/CMakeLists.txt",
    "ext/vicuna2_core/pulp_common_cells/include/common_cells/assertions.svh",
    "ext/vicuna2_core/pulp_common_cells/include/common_cells/registers.svh",
    "ext/vicuna2_core/pulp_common_cells/LICENSE", "ext/vicuna2_core/cvfpu/LICENSE.apache",
    "ext/vicuna2_core/cvfpu/LICENSE.solderpad", str(VENDOR / "LICENSE"),
    str(VENDOR / "cv32e40x_div.reference.sv"),
    *("ext/vicuna2_core/sva/" + name for name in (
        "vproc_core_sva.svh", "vproc_lsu_sva.svh", "vproc_lsu_extension_sva.svh",
        "vproc_pipeline_sva.svh", "vproc_result_sva.svh",
        "vproc_vregpack_sva.svh", "vproc_vregunpack_sva.svh")),
)
DEFINES = ("RISCV_ZVE32X",)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_files() -> tuple[str, ...]:
    return PREFIX_SOURCES + SUFFIX_SOURCES + AUXILIARY


def git_head(path: str) -> str:
    result = subprocess.run(["git", "-C", str(ROOT / path), "rev-parse", "HEAD"],
                            text=True, capture_output=True, check=True)
    return result.stdout.strip()


def snapshot() -> dict:
    return {
        "schema": 1,
        "description": "Reviewed local source bytes, including explicit native integration fixes; not a claim of pristine upstream RTL.",
        "upstream": {
            "vicuna2_core": {"url": "https://github.com/vproc/vicuna2_core", "commit": git_head("ext/vicuna2_core")},
            "cvfpu": {"url": "https://github.com/pulp-platform/cvfpu", "commit": git_head("ext/vicuna2_core/cvfpu")},
            "common_cells": {"url": "https://github.com/pulp-platform/common_cells", "commit": git_head("ext/vicuna2_core/pulp_common_cells")},
            "cv32e40x": {"url": CV32_URL, "commit": CV32_COMMIT, "license": "SHL-0.51"},
        },
        "compile_sources_before_config": list(PREFIX_SOURCES),
        "compile_sources_after_config": list(SUFFIX_SOURCES),
        "include_dirs": list(INCLUDE_DIRS),
        "defines": list(DEFINES),
        "files": [{"path": name, "sha256": digest(ROOT / name)} for name in tracked_files()],
    }


def verify(lock_path: Path = LOCK) -> dict:
    lock = json.loads(lock_path.read_text())
    if lock.get("schema") != 1:
        raise ValueError("Unsupported lock schema")
    if lock.get("upstream", {}).get("cv32e40x") != {
            "url": CV32_URL, "commit": CV32_COMMIT, "license": "SHL-0.51"}:
        raise ValueError("Official CV32E40X provenance differs from the fixed pin")
    for key, value in (("compile_sources_before_config", PREFIX_SOURCES),
                       ("compile_sources_after_config", SUFFIX_SOURCES),
                       ("include_dirs", INCLUDE_DIRS), ("defines", DEFINES)):
        if lock.get(key) != list(value):
            raise ValueError(f"Lock build contract mismatch: {key}")
    entries = lock.get("files", [])
    if [item["path"] for item in entries] != list(tracked_files()):
        raise ValueError("Lock source inventory differs from the explicit source list")
    failures = []
    for item in entries:
        path = ROOT / item["path"]
        if not path.is_file():
            failures.append(f"missing: {item['path']}")
        elif digest(path) != item["sha256"]:
            failures.append(f"SHA-256 mismatch: {item['path']}")
    if failures:
        raise ValueError("Source lock verification failed:\n" + "\n".join(failures))
    return lock


def output_path(value: str) -> Path:
    out = Path(value).expanduser().resolve()
    # Never generate over a source directory, its descendants, or repo root.
    forbidden = [ROOT, ROOT / "ext/vicuna2_core", ROOT / "src", ROOT / "tools"]
    if out == ROOT or any(out == item or item in out.parents for item in forbidden[1:]):
        raise ValueError(f"Output must be an isolated build directory, not {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def config_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items()
            if not key.startswith(("VPROC_", "VPORT_", "VPIPE_"))
            and key not in {"VMEM_W", "VREG_W", "VLANE_W", "TIMEPRED", "MAKEFLAGS",
                            "GNUMAKEFLAGS", "MFLAGS", "MAKEFILES"}}


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def generate(out: Path, *, vreg_w: int = 128, vlane_w: int = 32,
             vmem_w: int = 32, xif_id_w: int = 3, lock_path: Path = LOCK) -> dict:
    lock = verify(lock_path)
    for name, width, minimum in (("VREG_W", vreg_w, 64), ("VLANE_W", vlane_w, 32),
                                 ("VMEM_W", vmem_w, 32)):
        if width < minimum or width & (width - 1):
            raise ValueError(f"{name} must be a power of two >= {minimum}")
    if vlane_w > vreg_w or vmem_w > vreg_w:
        raise ValueError("Pipeline widths cannot exceed VREG_W")
    if not 1 <= xif_id_w <= 8:
        raise ValueError("XIF_ID_W must be between 1 and 8")
    # config.mk's recipe doesn't quote $@. A private absolute temporary target
    # avoids that upstream issue even when the requested output contains spaces.
    with tempfile.TemporaryDirectory(prefix="vicuna2-config-", dir="/tmp") as temp:
        generated = Path(temp) / "vproc_config.sv"
        command = ["make", "--no-print-directory", "-f", str(ROOT / "ext/vicuna2_core/config.mk"),
                   f"VPROC_CONFIG_PKG={generated}", "VPROC_CONFIG=dual-zve32x",
                   f"VREG_W={vreg_w}", f"VLANE_W={vlane_w}", f"VMEM_W={vmem_w}",
                   "VPORT_POLICY=some", "TIMEPRED=0", str(generated)]
        result = subprocess.run(command, cwd=temp, env=config_env(), text=True,
                                capture_output=True)
        (out / "config.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"config.mk failed ({result.returncode}); see {out / 'config.log'}")
        text = generated.read_text()
        text = "// Generated by tools/vicuna2_sources.py using isolated config.mk\n" + text.split("\n", 1)[1]
    # Catch concurrent native edits before emitting a seemingly pinned manifest.
    verify(lock_path)
    config = out / "vproc_config.sv"
    config.write_text(text)
    sources = [ROOT / name for name in PREFIX_SOURCES] + [config] + [ROOT / name for name in SUFFIX_SOURCES]
    includes = [ROOT / name for name in INCLUDE_DIRS]
    # Quoting supports Verilator argument files and source trees with spaces.
    def quoted(path: Path | str) -> str:
        return '"' + str(path).replace('\\', '\\\\').replace('"', '\\"') + '"'
    filelist = ["-D" + define for define in DEFINES]
    filelist += [quoted("-I" + str(path)) for path in includes]
    filelist += [quoted(path) for path in sources]
    (out / "sources.f").write_text("\n".join(str(path) for path in sources) + "\n")
    (out / "includes.f").write_text("\n".join(str(path) for path in includes) + "\n")
    (out / "defines.f").write_text("\n".join(DEFINES) + "\n")
    (out / "verilator.f").write_text("\n".join(filelist) + "\n")
    manifest = {
        "schema": 1, "top": "Vicuna2CoreWrapper", "repo_root": str(ROOT),
        "generator": {"path": str(Path(__file__).resolve()), "sha256": digest(Path(__file__))},
        "configuration": {"name": "dual-zve32x", "vreg_w": vreg_w,
                          "vlane_w": vlane_w, "vmem_w": vmem_w, "xif_id_w": xif_id_w,
                          "mem_ports": 1, "port_queue_depth": 2},
        "defines": list(DEFINES), "include_dirs": [str(path) for path in includes],
        "sources": [{"path": str(path), "sha256": digest(path)} for path in sources],
        "source_lock": {"path": str(lock_path.resolve()), "sha256": digest(lock_path)},
        "upstream": lock["upstream"],
        "limitations": ["Integer build boundary only; no complete ISA validation.",
                        "Native busy requires host OBI-outstanding and result-buffer drain tracking.",
                        "Ordered single-port OBI: every granted read/write must receive one response."],
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def lint(out: Path, manifest: dict, verilator: str = "verilator") -> None:
    executable = shutil.which(verilator)
    if not executable:
        raise ValueError(f"Local Verilator not found: {verilator}")
    version = subprocess.run([executable, "--version"], text=True, capture_output=True, check=True).stdout.strip()
    cfg = manifest["configuration"]
    # Use argv directly: quoting in +incdir+ argument files is tool-version
    # dependent. A subprocess argv preserves spaces in includes and sources.
    base = [executable, "--lint-only", "--assert", "--top-module", manifest["top"], "-Wno-fatal", "-Werror-USERFATAL",
            "--Mdir", str(out / "obj_dir"),
            f"-GVREG_W={cfg['vreg_w']}", f"-GVLANE_W={cfg['vlane_w']}",
            f"-GVMEM_W={cfg['vmem_w']}", f"-GXIF_ID_W={cfg['xif_id_w']}"]
    base += ["-D" + define for define in manifest["defines"]]
    base += ["-I" + directory for directory in manifest["include_dirs"]]
    base += [item["path"] for item in manifest["sources"]]
    runs = []
    for async_reset in (0, 1):
        command = base + [f"-GASYNC_RESET={async_reset}"]
        result = subprocess.run(command, cwd=out, text=True, capture_output=True)
        logfile = out / f"lint-reset-{async_reset}.log"
        logfile.write_text(result.stdout + result.stderr)
        categories = re.findall(r"^%Warning-([^:]+):", result.stdout + result.stderr, re.MULTILINE)
        runs.append({"async_reset": async_reset, "command": command,
                     "returncode": result.returncode, "log": str(logfile),
                     "warning_counts": {name: categories.count(name) for name in sorted(set(categories))}})
    changed = [item["path"] for item in manifest["sources"]
               if not Path(item["path"]).is_file() or digest(Path(item["path"])) != item["sha256"]]
    lock_info = manifest["source_lock"]
    if digest(Path(lock_info["path"])) != lock_info["sha256"]:
        changed.append(lock_info["path"])
    try:
        verify(Path(lock_info["path"]))
    except ValueError as error:
        changed.append(str(error))
    report = {"verilator": version, "runs": runs, "changed_during_lint": changed,
              "passed": not changed and all(run["returncode"] == 0 for run in runs),
              "scope": "Actual wrapper plus pinned native RTL; both reset modes elaborate. Warnings retained, not ISA or reset-behavior proof."}
    write_json(out / "lint.json", report)
    if not report["passed"]:
        raise RuntimeError(f"Actual wrapper lint failed; see {out / 'lint.json'} and lint-reset-*.log")
    print(f"PASS actual Vicuna2CoreWrapper lint (sync+async elaboration): {out / 'lint.json'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Verify pinned source bytes without generating anything")
    snap = sub.add_parser("snapshot", help="Write a candidate source lock for review, never install it")
    snap.add_argument("--out", required=True)
    for name in ("generate", "lint"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--out", required=True)
        cmd.add_argument("--vreg-w", type=int, default=128)
        cmd.add_argument("--vlane-w", type=int, default=32)
        cmd.add_argument("--vmem-w", type=int, default=32)
        cmd.add_argument("--xif-id-w", type=int, default=3)
        if name == "lint":
            cmd.add_argument("--verilator", default="verilator")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            verify()
            print(f"PASS pinned Vicuna2 source lock: {LOCK}")
        else:
            out = output_path(args.out)
            if args.command == "snapshot":
                write_json(out / "sources.lock.json", snapshot())
                print(f"Candidate lock (not installed): {out / 'sources.lock.json'}")
            else:
                if args.command == "lint":
                    write_json(out / "lint.json", {"passed": False, "state": "generation_pending"})
                manifest = generate(out, vreg_w=args.vreg_w, vlane_w=args.vlane_w,
                                    vmem_w=args.vmem_w, xif_id_w=args.xif_id_w)
                print(f"Generated {out / 'manifest.json'}")
                if args.command == "lint":
                    lint(out, manifest, args.verilator)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
