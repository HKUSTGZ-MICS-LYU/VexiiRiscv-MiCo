#!/usr/bin/env python3
"""Generate a matched Large CPU + Coral RVV SoC with memory blackboxes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "src/main/resources/coralnpu/CoralRvvSources.f"
VRF = "rvv_backend_vrf_reg"
# gen_soc_large.sh, with otherwise implicit cache geometry pinned explicitly.
LARGE_ARGS = [
    "--with-rvc", "--with-rvf", "--with-rvm", "--decoders", "2", "--lanes", "2",
    "--with-aligner-buffer", "--with-dispatcher-buffer", "--with-ras", "--with-btb",
    "--with-gshare", "--with-late-alu", "--regfile-async", "--fetch-l1",
    "--fetch-l1-ways", "2", "--fetch-l1-sets", "64", "--lsu-l1",
    "--lsu-l1-ways", "2", "--lsu-l1-sets", "64", "--allow-bypass-from", "0",
    "--div-radix", "4",
]


def generator_args(out, name, ram_kbytes, sram_policy):
    return [
        *LARGE_ARGS, "--ram-kbytes", str(ram_kbytes), "--sparse-mem", "--with-rvZcbm",
        "--with-coral-rvv-memory", "--with-coral-rvv-external",
        "--coral-rvv-software-cache-maintenance",
        "--blackbox-all" if sram_policy == "all" else "--asic-sram",
        "--netlist-directory", str(out / "spinal"), "--netlist-name", name,
    ]


def source_paths():
    paths = [ROOT / entry for line in MANIFEST.read_text().splitlines()
             if (entry := line.split("#", 1)[0].strip())]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate Coral RTL dependencies")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing Coral dependency (initialize submodules): {path}")
    return paths


def strip_comments(text):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)


def module_names(text):
    return re.findall(r"\bmodule\s+([A-Za-z_]\w*)\b", strip_comments(text))


def blackbox_vrf(text):
    """Keep sv2v's exact flattened storage ABI; retain the parent VRF's muxes.

    Fail closed if upstream or sv2v changes this fixed 32x128 ABI. This is a
    flop-array abstraction, NOT a replacement with a synchronous SRAM.
    """
    pattern = re.compile(r"\bmodule\s+" + VRF + r"\b.*?\bendmodule\b", re.S)
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one converted {VRF} module")
    leaf = strip_comments(matches[0].group())
    header = re.match(r"module\s+" + VRF + r"\s*\([^;]*\);", leaf)
    if not header:
        raise ValueError("Unexpected converted VRF module header")
    ports = re.findall(r"\b(?:input|output)\b[^;]*;", leaf)
    expected = {"vreg": ("output", 4096), "wen": ("input", 512),
                "wdata": ("input", 4096), "clk": ("input", 1), "rst_n": ("input", 1)}
    actual = {}
    for decl in ports:
        match = re.fullmatch(
            r"(input|output)\s+(?:(?:wire|reg)\s+)?(?:\[(\d+):(\d+)\]\s+)?(\w+)\s*;", decl)
        if not match:
            raise ValueError(f"Unexpected VRF port: {decl}")
        direction, high, low, name = match.groups()
        actual[name] = (direction, abs(int(high) - int(low)) + 1 if high else 1)
    if actual != expected:
        raise ValueError(f"Coral VRF ABI changed: {actual}")
    stub = ("(* blackbox, syn_black_box = 1 *)\n" + header.group() + "\n"
            + "\n".join(ports) + "\nendmodule\n")
    replacement = "`ifndef MICO_EXTERNAL_CORAL_VRF\n" + stub + "`endif\n"
    return text[:matches[0].start()] + replacement + text[matches[0].end():], matches[0].group()


def ram_stub(kind):
    """Empty synthesis cells with the current Spinal MemBlackBox.scala ABI."""
    common = 'parameter wordCount=2, wordWidth=1, technology="auto", readUnderWrite="dontCare"'
    if kind in ("Ram_1wrs", "Ram_1wra"):
        parameters = common + ', duringWrite="dontCare", maskWidth=1, maskEnable=0'
        ports = """input clk, en, wr,
  input [$clog2(wordCount)-1:0] addr,
  input [maskWidth-1:0] mask,
  input [wordWidth-1:0] wrData,
  output [wordWidth-1:0] rdData"""
    elif kind in ("Ram_1w_1rs", "Ram_1w_1ra"):
        parameters = common + ', wrAddressWidth=1, wrDataWidth=1, wrMaskWidth=1, wrMaskEnable=0, rdAddressWidth=1, rdDataWidth=1'
        sync = kind.endswith("rs")
        if sync:
            parameters += ', clockCrossing=0, rdLatency=1'
        ports = ("input wr_clk, wr_en, rd_clk, rd_en, rd_dataEn," if sync else "input clk, wr_en,") + """
  input [wrAddressWidth-1:0] wr_addr,
  input [wrDataWidth-1:0] wr_data,
  input [wrMaskWidth-1:0] wr_mask,
  input [rdAddressWidth-1:0] rd_addr,
  output [rdDataWidth-1:0] rd_data"""
    elif kind == "Ram_2wrs":
        parameters = 'parameter wordCount=2, wordWidth=1, technology="auto", clockCrossing=0'
        for p in ("portA", "portB"):
            parameters += (f', {p}_readUnderWrite="dontCare", {p}_duringWrite="dontCare", '
                           f'{p}_addressWidth=1, {p}_dataWidth=1, {p}_maskWidth=1, {p}_maskEnable=0')
        ports = ",\n".join(f"""input {p}_clk, {p}_en, {p}_wr,
  input [{p}_addressWidth-1:0] {p}_addr,
  input [{p}_dataWidth-1:0] {p}_wrData,
  input [{p}_maskWidth-1:0] {p}_mask,
  output [{p}_dataWidth-1:0] {p}_rdData""" for p in ("portA", "portB"))
    else:
        raise ValueError(f"Unsupported Spinal RAM blackbox: {kind}; add its exact ABI first")
    return f"(* blackbox, syn_black_box = 1 *)\nmodule {kind} #(\n  {parameters}\n)(\n  {ports}\n);\nendmodule\n"


def ram_inventory(text):
    pattern = r"\b(Ram_\w+)\s*#\s*\((.*?)\)\s+(\w+)\s*\("
    return [{"module": kind, "instance": name,
             "parameters": dict(re.findall(r"\.(\w+)\s*\(\s*([^)]*?)\s*\)", params))}
            for kind, params, name in re.findall(pattern, strip_comments(text), flags=re.S)]


def bundle(spinal, coral, vector_rf):
    memories = ram_inventory(spinal)
    if not memories:
        raise ValueError("No Spinal RAM blackboxes emitted; refusing a non-blackboxed SoC")
    original_vrf = None
    if vector_rf == "blackbox":
        coral, original_vrf = blackbox_vrf(coral)
    kinds = sorted({item["module"] for item in memories})
    stubs = "`ifndef MICO_EXTERNAL_SRAM\n" + "\n".join(map(ram_stub, kinds)) + "`endif\n"
    result = ("// Large CPU + Coral RVV; synthesis-only memory abstractions.\n"
              "// Replace blackboxes with characterized macros before physical PPA.\n"
              "`timescale 1ns/1ps\n" + spinal + "\n" + coral + "\n" + stubs)
    names = module_names(result)
    duplicates = [name for name, n in Counter(names).items() if n != 1]
    if duplicates:
        raise ValueError(f"Duplicate module definitions: {duplicates}")
    for name in ("CoralNpuRvvCoreWrapper", "RvvCore", "rvv_backend", "rvv_backend_vrf", VRF):
        if name not in names:
            raise ValueError(f"Missing real Coral module: {name}")
    if re.search(r'^\s*`include\b', result, re.M):
        raise ValueError("Bundle still has external include dependencies")
    return result, memories, original_vrf


def run(command, log, stdout=None):
    print(shlex.join(map(str, command)), flush=True)
    with log.open("w") as stream:
        subprocess.run(command, cwd=ROOT, check=True,
                       stdout=stdout if stdout is not None else stream,
                       stderr=stream if stdout is not None else subprocess.STDOUT)


def provenance(converter):
    """Best-effort environment evidence, not a claim of a hermetic build."""
    def capture(command, cwd=ROOT):
        try:
            result = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=15, check=False)
            return result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    repositories = {}
    for relative in (".", "ext/coralnpu", "ext/SpinalHDL"):
        directory = ROOT / relative
        repositories[relative] = {
            "commit": capture(["git", "rev-parse", "HEAD"], directory),
            "tracked_status": capture(["git", "status", "--porcelain", "--untracked-files=no"], directory),
        }
    return {"repositories": repositories, "sv2v_version": capture([converter, "--version"]),
            "note": "Git status omits untracked inputs; source hashes are not a full dependency lock."}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out-dir", type=Path, default=ROOT / "build/large_coral_rvv",
                     help="fresh output directory (never overwrite an existing run)")
    cli.add_argument("--netlist-name", default="MiCoSoc")
    cli.add_argument("--ram-kbytes", type=int, default=512)
    cli.add_argument("--sram-policy", choices=("all", "asic"), default="all",
                     help="all: --blackbox-all; asic: selective synchronous --asic-sram")
    cli.add_argument("--vector-rf", choices=("blackbox", "rtl"), default="blackbox",
                     help="blackbox the 4096-bit storage leaf, or retain its flops")
    cli.add_argument("--sbt-command", default="sbt",
                     help="launcher, e.g. 'conda run --no-capture-output -n mico_env sbt'")
    cli.add_argument("--sv2v", default="sv2v")
    checks = cli.add_mutually_exclusive_group()
    checks.add_argument("--lint", dest="lint", action="store_true", default=True,
                        help="run Verilator hierarchy/Verilog-2005 lint (default)")
    checks.add_argument("--skip-lint", dest="lint", action="store_false",
                        help="explicitly allow an unverified bundle without Verilator")
    cli.add_argument("--dry-run", action="store_true", help="print plan without writing files")
    args = cli.parse_args(argv)
    keywords = set("""always and assign automatic begin buf bufif0 bufif1 case casex casez
        cell cmos config deassign default defparam design disable edge else end endcase
        endconfig endfunction endgenerate endmodule endprimitive endspecify endtable endtask
        event for force forever fork function generate genvar highz0 highz1 if ifnone incdir
        include initial inout input instance integer join large liblist library localparam
        macromodule medium module nand negedge nmos nor noshowcancelled not notif0 notif1
        or output parameter pmos posedge primitive pull0 pull1 pulldown pullup pulsestyle_onevent
        pulsestyle_ondetect rcmos real realtime reg release repeat rnmos rpmos rtran rtranif0
        rtranif1 scalared showcancelled signed small specify specparam strong0 strong1 supply0
        supply1 table task time tran tranif0 tranif1 tri tri0 tri1 triand trior trireg unsigned
        use vectored wait wand weak0 weak1 while wire wor xnor xor uwire""".split())
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.netlist_name) or args.netlist_name in keywords:
        cli.error("--netlist-name must be an ASCII Verilog identifier, not a keyword")
    if args.ram_kbytes <= 0 or args.ram_kbytes & (args.ram_kbytes - 1):
        cli.error("--ram-kbytes must be a positive power of two")
    out = args.out_dir.resolve()
    launch = shlex.split(args.sbt_command)
    if not launch:
        cli.error("--sbt-command cannot be empty")
    dependencies = source_paths()
    gen_args = generator_args(out, args.netlist_name, args.ram_kbytes, args.sram_policy)
    # sbt runMain parses double-quoted tokens; never use shell eval.
    sbt_main = "runMain " + " ".join(json.dumps(t) if re.search(r'\s|["\\]', t) else t
                                       for t in ["vexiiriscv.soc.mico.MiCoSocGen", *gen_args])
    generation = [*launch, sbt_main]
    conversion = [args.sv2v, "-D", "SYNTHESIS", "-D", "VLEN_128", "-I",
                  str(ROOT / "ext/coralnpu/hdl/verilog/rvv/inc"),
                  *map(str, (p for p in dependencies if p.suffix != ".svh"))]
    output = out / (args.netlist_name + ".v")
    lint = ["verilator", "--lint-only", "--language", "1364-2005", "-Wno-fatal",
            "-Werror-PINMISSING", "-Werror-MODDUP", "-Werror-IMPLICIT",
            "-DSYNTHESIS", "--top-module", args.netlist_name, str(output)]
    plan = {"generation": generation, "conversion": conversion,
            "lint": lint if args.lint else None, "output": str(output),
            "sram_policy": args.sram_policy, "vector_rf": args.vector_rf}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    for executable in [launch[0], args.sv2v, *(["verilator"] if args.lint else [])]:
        if shutil.which(executable) is None:
            cli.error(f"Executable not found: {executable}; use --sbt-command / --sv2v")
    out.mkdir(parents=True, exist_ok=False)
    (out / "commands.json").write_text(json.dumps(plan, indent=2) + "\n")
    run(generation, out / "generation.log")
    spinal_path = out / "spinal" / (args.netlist_name + ".v")
    spinal = spinal_path.read_text()
    converted = out / "coral_rvv.v"
    with converted.open("w") as stream:
        run(conversion, out / "conversion.log", stdout=stream)
    text, memories, original_vrf = bundle(spinal, converted.read_text(), args.vector_rf)
    output.write_text(text)
    if original_vrf is not None:
        (out / "coral_vrf_functional_model.v").write_text(original_vrf + "\n")
    if args.lint:
        run(lint, out / "lint.log")
    sources = [Path(__file__).resolve(), ROOT / "gen_soc_large.sh", MANIFEST, *dependencies]
    sources += sorted((ROOT / "src/main/scala").rglob("*.scala"))
    sources += [ROOT / "build.sbt", ROOT / "project/build.properties",
                ROOT / "ext/SpinalHDL/core/src/main/scala/spinal/core/MemBlackBox.scala",
                ROOT / "ext/SpinalHDL/core/src/main/scala/spinal/core/Spinal.scala"]
    metadata = {
        **plan, "lint_passed": True if args.lint else None,
        "top": args.netlist_name, "generator_args": gen_args,
        "cpu": "current gen_soc_large.sh, explicit 64 sets x 2 ways (8 KiB) I/D L1",
        "memory": "main RAM at 0x80000000; 64-bit sparse port at 0x82000000; no L2/Hub/VRAM",
        "ram_kbytes": args.ram_kbytes, "rvv_vlen": 128, "rvv_registers": 32,
        "vrf_blackboxed_bits": 4096 if original_vrf else 0,
        "spinal_ram_definitions": memories,
        "scope": "logic-only abstraction, not macro-inclusive PPA or functional simulation",
        "comparison": "Regenerate BNCFU with identical CPU/Zicbom/memory/blackbox policy; include software maintenance in RVV cycles. Historical paper netlist not recovered.",
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "intermediate_sha256": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (spinal_path, converted)},
        "environment": provenance(args.sv2v),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
    }
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {output}\nSpinal RAM definitions: {len(memories)}; vector RF: {args.vector_rf}")
    if not args.lint:
        print("WARNING: UNVERIFIED hierarchy (--skip-lint).")
    print("NOTE: SRAM/RF blackboxes have no behavior, macro area, power or boundary timing.")
    print("RVV software requires RVV_CACHE_MAINTENANCE=1 and Zicbom; include maintenance in timing.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
