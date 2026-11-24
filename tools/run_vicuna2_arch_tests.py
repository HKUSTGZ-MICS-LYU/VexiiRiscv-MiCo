#!/usr/bin/env python3
"""Strict CPU arithmetic differential runner; NOT complete Zve32x conformance.

Fresh absolute MAIN/BUILD, pinned native-source preflight, no F/C or compiler
vectorization. --dry-run has no side effects; --build-only never launches SBT
and records passed=false. Core/extended case directories are fixed versioned
profiles, not a runtime list that may silently omit unsupported instructions.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def load_module(name: str, path: Path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

BASE=load_module("vicuna2_arch_q8_util",ROOT/"tools/run_vicuna2_tests.py")
NATIVE=load_module("vicuna2_arch_native_util",ROOT/"tools/vicuna2_sources.py")
SOURCE=Path("sw/tests/vicuna2_arch_smoke.c")
EXTRA_SOURCES=(SOURCE,Path("tools/run_vicuna2_arch_tests.py"),
               Path("tools/tests/test_run_vicuna2_arch_tests.py"),Path("docs/vicuna2_arch_tests.md"))
CATALOG=[
    ("ADD","vadd.vv","binary"),("SUB","vsub.vv","binary"),
    ("AND","vand.vv","binary"),("OR","vor.vv","binary"),("XOR","vxor.vv","binary"),
    ("SLL","vsll.vv","binary"),("SRL","vsrl.vv","binary"),("SRA","vsra.vv","binary"),
    ("MIN","vmin.vv","binary"),("MINU","vminu.vv","binary"),
    ("MAX","vmax.vv","binary"),("MAXU","vmaxu.vv","binary"),
    ("MUL","vmul.vv","binary"),("MULH","vmulh.vv","binary"),
    ("MULHU","vmulhu.vv","binary"),("MULHSU","vmulhsu.vv","binary"),
    ("DIV","vdiv.vv","binary"),("DIVU","vdivu.vv","binary"),
    ("REM","vrem.vv","binary"),("REMU","vremu.vv","binary"),
    ("EQ","vmseq.vv","compare"),("NE","vmsne.vv","compare"),
    ("LT","vmslt.vv","compare"),("LTU","vmsltu.vv","compare"),
    ("LE","vmsle.vv","compare"),("LEU","vmsleu.vv","compare"),
    ("MERGE_OP","vmerge.vvm","merge"),
    ("WADD","vwadd.vv","wide"),("WADDU","vwaddu.vv","wide"),
    ("WSUB","vwsub.vv","wide"),("WSUBU","vwsubu.vv","wide"),
    ("WMUL","vwmul.vv","wide"),("WMULU","vwmulu.vv","wide"),
    ("WMULSU","vwmulsu.vv","wide"),
    ("NSRL","vnsrl.wv","narrow"),("NSRA","vnsra.wv","narrow"),
    ("REDSUM","vredsum.vs","reduce"),("REDAND","vredand.vs","reduce"),
    ("REDOR","vredor.vs","reduce"),("REDXOR","vredxor.vs","reduce"),
    ("REDMIN","vredmin.vs","reduce"),("REDMINU","vredminu.vs","reduce"),
    ("REDMAX","vredmax.vs","reduce"),("REDMAXU","vredmaxu.vs","reduce"),
    ("MOVE_OUT","vmv.x.s","scalar_out"),("MOVE_IN","vmv.s.x","scalar_in"),
    ("SPLAT","vmv.v.x","broadcast"),("MACC","vmacc.vv","mac"),
    ("NMSAC","vnmsac.vv","mac"),("MADD","vmadd.vv","mac"),("NMSUB","vnmsub.vv","mac")]
PROFILES={"core-v1":27,"extended-v1":51}
CATALOG_SHA256=BASE.object_hash(CATALOG)
CATALOG_ID=int(CATALOG_SHA256[:8],16)
ERROR=re.compile(r"VICUNA2_ARCH_(?:FAIL|MISMATCH|UNEXPECTED_TRAP)")
OP_ROW=re.compile(r"(?m)^VICUNA2_ARCH_OP op=(\d+) name=([a-z0-9.]+) kind=([a-z_]+)$")
CASE_ROW=re.compile(r"(?m)^VICUNA2_ARCH_CASE case=(\d+) op=(\d+) name=([a-z0-9.]+) "
                    r"sew=(\d+) vl=(\d+) slot=(\d+) mask=(\d+) failures=(\d+) policy=tu_mu$")


def profile_ops(profile: str) -> list[dict]:
    return [{"id":i,"symbol":symbol,"name":name,"kind":kind}
            for i,(symbol,name,kind) in enumerate(CATALOG[:PROFILES[profile]])]


def case_directory(profile: str, vlen: int) -> list[dict]:
    result=[]
    for op in profile_ops(profile):
        for sew in (8,16,32):
            if op["kind"] in ("wide","narrow") and sew==32:
                continue
            modes=1 if op["kind"] in ("scalar_out","scalar_in","broadcast") else 3
            max_vl=vlen//sew
            for slot,vl in enumerate((0,1,max_vl-1,max_vl)):
                for mask in range(modes):
                    result.append({"case":len(result),"op":op["id"],"name":op["name"],
                                   "sew":sew,"vl":vl,"slot":slot,"mask":mask})
    return result


def expected_checks(config: dict) -> int:
    buf_size=2*(config["vlen"]//8)+32
    return config["expected_cases"]*(5*buf_size+3)+1+3*int(config["negative"])


def parser() -> argparse.ArgumentParser:
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--profile",choices=PROFILES,default="core-v1")
    cli.add_argument("--negative",action="store_true",help="Separate expected e64/vill/illegal-op trap probe")
    cli.add_argument("--vlen",type=int,default=128)
    cli.add_argument("--lane-width",type=int,default=32)
    cli.add_argument("--mem-width",type=int,default=32)
    cli.add_argument("--uart-baud",type=int,choices=(1000000,6250000,12500000),default=1000000,
                     help="UART baud: legacy 1M, or exact 6.25M/12.5M at 100MHz with 8x sampling")
    cli.add_argument("--toolchain",type=Path,default=Path("/home/jzj/riscv/bin"))
    cli.add_argument("--conda",type=Path,default=Path("/home/jzj/miniconda3/bin/conda"))
    cli.add_argument("--conda-env",default="mico_env")
    cli.add_argument("--timeout-cycles",type=int,default=500000000)
    cli.add_argument("--wall-timeout",type=int,default=14400)
    cli.add_argument("--build-only",action="store_true")
    cli.add_argument("--dry-run",action="store_true")
    return cli


def make_plan(args: argparse.Namespace) -> dict:
    for name,minimum,maximum in (("vlen",64,4096),("lane_width",32,4096),("mem_width",32,128)):
        n=getattr(args,name)
        if n<minimum or n>maximum or n&(n-1):
            raise ValueError(f"{name} must be a power of two in [{minimum},{maximum}]")
    if args.lane_width>args.vlen or args.mem_width>args.vlen:
        raise ValueError("lane/memory width cannot exceed VLEN")
    if min(args.timeout_cycles,args.wall_timeout)<=0:
        raise ValueError("timeouts must be positive")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+",args.conda_env):
        raise ValueError("invalid Conda environment name")
    out=args.out.resolve()
    for path in (ROOT,out,args.toolchain.resolve()):
        if re.search(r"[\s$#%:;\\'\"`\[\]{}()]",str(path)):
            raise ValueError("Make paths must not contain whitespace or Make/shell metacharacters")
    if out==ROOT or any(out==ROOT/name or ROOT/name in out.parents
                        for name in ("sw","src","tools","docs","ext/vicuna2_core")):
        raise ValueError("output must not be inside source directories")
    main=out/"vicuna2_arch_smoke"
    profile=1 if args.profile=="extended-v1" else 0
    flags=f"-DARCH_VLEN={args.vlen} -DARCH_PROFILE={profile} -DARCH_CATALOG_ID={CATALOG_ID}u -DARCH_NEGATIVE={int(args.negative)}"
    late="-fno-tree-vectorize -fno-tree-slp-vectorize -fno-builtin -mstringop-strategy=scalar -finline"
    build=["make","-B","-C",str(ROOT/"sw"),"compile",f"MAIN={main}",f"BUILD={out/'build'}",
           "TARGET=vexii_soc","OPT=ref","SPRAM=1","RAM_SIZE=512K",f"MARCH={BASE.MARCH}",f"MABI={BASE.MABI}",
           f"RISCV_PREFIX={args.toolchain.resolve()/'riscv64-unknown-elf'}",f"EXTRA_CFLAGS={flags}",
           f"EXTRA_CFLAGS_LATE={late}","EXTRA_SOURCES=","EXTRA_INCLUDES=","LLAMA2_BIN="]
    sim_args=["runMain","vexiiriscv.soc.mico.MiCoSocSim","--load-elf",str(main.with_suffix(".elf")),
              "--mico-vicuna2","--vicuna2-vlen",str(args.vlen),"--vicuna2-lane-width",str(args.lane_width),
              "--vicuna2-mem-width",str(args.mem_width),"--with-rvm","--with-rdtime","--ram-kbytes","512",
              "--sparse-mem","--sparse-mem-lat","4","--sparse-mem-delay","0",
              "--timeout-cycles",str(args.timeout_cycles),"--sim-uart-baud",str(args.uart_baud)]
    commands={"build":build,"preflight":[sys.executable,"-B",str(ROOT/"tools/vicuna2_sources.py"),"verify"],
              "simulation":[str(args.conda.resolve()),"run","--no-capture-output","-n",args.conda_env,
                            "sbt",shlex.join(sim_args)],"sim_args":sim_args,"cwd":str(ROOT),
              "build_only":args.build_only}
    cfg={"profile":args.profile,"vlen":args.vlen,"lane_width":args.lane_width,"mem_width":args.mem_width,
         "uart_baud":args.uart_baud,"march":BASE.MARCH,"mabi":BASE.MABI,"ops":profile_ops(args.profile),
         "catalog_id":CATALOG_ID,"catalog_sha256":CATALOG_SHA256,"negative":args.negative,
         "expected_cases":len(case_directory(args.profile,args.vlen)),
         "registers":"v0_v8_v16_v24","memory":"raw_e8_eew_eq_sew","policy":"tu_mu",
         "mask_destination_tail":"agnostic_except_vl0","speed_printer":"disabled",
         "timeout_cycles":args.timeout_cycles,"wall_timeout":args.wall_timeout,
         "conformance":"experimental arithmetic differential; not complete Zve32x"}
    cfg["expected_checks"]=expected_checks(cfg)
    return {"schema":1,"out":str(out),"main":str(main),"elf":str(main.with_suffix(".elf")),
            "asm":str(main.with_suffix(".asm")),"commands":commands,"config":cfg,
            "commands_sha256":BASE.object_hash(commands),"config_sha256":BASE.object_hash(cfg)}


def check_c_catalog(text: str) -> None:
    got=re.findall(r'\bX\(([A-Z_]+), "([a-z0-9.]+)", ([A-Z_]+)\)',text)
    expected=[(symbol,name,kind.upper()) for symbol,name,kind in CATALOG]
    if got!=expected:
        raise ValueError("C opcode catalog differs from versioned runner profile")


def config_line(cfg: dict) -> str:
    return (f"VICUNA2_ARCH_CONFIG profile={cfg['profile']} vlen={cfg['vlen']} vlenb={cfg['vlen']//8} "
            f"ops={len(cfg['ops'])} catalog={cfg['catalog_id']} negative={int(cfg['negative'])} "
            "registers=v0_v8_v16_v24 memory=raw_e8_eew_eq_sew conformance=experimental")


def check_log(raw: str, plan: dict) -> dict:
    text=BASE.normalize(raw)
    if any(BASE.ERROR.search(value) or ERROR.search(value) for value in (BASE.ANSI.sub("",raw),text)):
        raise ValueError("unexpected trap, mismatch, timeout or simulator failure")
    cfg=plan["config"]
    configs=re.findall(r"(?m)^VICUNA2_ARCH_CONFIG[^\n]*$",text)
    if configs!=[config_line(cfg)]:
        raise ValueError("missing, duplicate or mismatched architecture configuration")
    catalog=list(OP_ROW.finditer(text))
    if len(re.findall(r"(?m)^VICUNA2_ARCH_OP\b[^\n]*$",text))!=len(catalog):
        raise ValueError("malformed opcode list")
    if [(int(m[1]),m[2],m[3]) for m in catalog]!=[(o["id"],o["name"],o["kind"]) for o in cfg["ops"]]:
        raise ValueError("missing, duplicate or incorrect opcode list")
    directory=case_directory(cfg["profile"],cfg["vlen"])
    rows=list(CASE_ROW.finditer(text))
    if len(rows)!=cfg["expected_cases"] or len(re.findall(r"(?m)^VICUNA2_ARCH_CASE\b[^\n]*$",text))!=len(rows):
        raise ValueError("missing, duplicate or malformed case coverage")
    for row,want in zip(rows,directory):
        got={key:int(row[index]) if key!="name" else row[index]
             for index,key in enumerate(("case","op","name","sew","vl","slot","mask"),1)}
        if got!=want or row[8]!="0":
            raise ValueError("wrong/reordered case, opcode, SEW, VL, mask, or numeric failure")
    negatives=re.findall(r"(?m)^VICUNA2_ARCH_ILLEGAL[^\n]*$",text)
    expected_negative=["VICUNA2_ARCH_ILLEGAL case=0 name=e64_vill_then_vadd expected_mcause=2 seen=1 failures=0"] if cfg["negative"] else []
    if negatives!=expected_negative:
        raise ValueError("incorrect expected-illegal trap result")
    summary=(f"VICUNA2_ARCH_SMOKE PASS profile={cfg['profile']} cases={cfg['expected_cases']} "
             f"checks={cfg['expected_checks']} failures=0 expected_illegal={int(cfg['negative'])} unexpected_traps=0")
    summaries=re.findall(r"(?m)^VICUNA2_ARCH_SMOKE[^\n]*$",text)
    if summaries!=[summary]:
        raise ValueError("missing, duplicate or mismatched PASS/check counts")
    tags=re.findall(r"(?m)^VICUNA2_ARCH_([A-Z_]+)\b",text)
    if set(tags)-{"CONFIG","OP","CASE","ILLEGAL","SMOKE"}:
        raise ValueError("unrecognized architecture result tag")
    done=list(re.finditer(r"(?m)^\[Done\] Simulation done[^\n]*$",text))
    success=list(re.finditer(r"(?m)^Total time:[^\n]*$",text))
    raw_success=re.findall(r"(?m)^\[success\] Total time:[^\n]*$",BASE.ANSI.sub("",raw))
    if (len(done)!=1 or len(success)!=1 or len(raw_success)!=1 or
            not text.index(config_line(cfg))<catalog[0].start()<catalog[-1].end()<rows[0].start() or
            not rows[-1].end()<text.index(summary)<done[0].start()<success[0].start() or
            text[success[0].end():].strip()):
        raise ValueError("missing, repeated or wrong-order full simulation termination")
    if negatives and not rows[-1].end()<text.index(negatives[0])<text.index(summary):
        raise ValueError("expected-illegal probe in wrong position")
    return {"passed":True,"cases":len(rows),"checks":cfg["expected_checks"],"ops":cfg["ops"],
            "expected_illegal":int(cfg["negative"]),"unexpected_traps":0,"conformance":cfg["conformance"]}


def check_assembly(asm: str, config: dict) -> dict:
    functions=re.findall(r"(?ms)^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=^[0-9a-f]+ <[^>]+>:\n|\Z)",asm)
    execute="\n".join(body for name,body in functions if name.startswith("execute_op"))
    for op in config["ops"]:
        if not re.search(r"\b"+re.escape(op["name"])+r"\s",execute):
            raise ValueError("ELF opcode missing: "+op["name"])
    main="\n".join(body for name,body in functions if name=="main")
    vs=re.search(r"\bcsrs\s+mstatus,",main)
    vstart=re.search(r"\bcsrw\s+vstart,",main)
    if not vs or not vstart or vs.end()>vstart.start():
        raise ValueError("main must enable VS before first vector CSR")
    for mnemonic in ("vle8.v","vse8.v"):
        if mnemonic not in asm:
            raise ValueError("raw e8 register transport missing")
    if re.search(r"\bv(?:le\d+ff|l[ms][a-z0-9]*)\.v",asm):
        raise ValueError("unexpected FOF or masked-memory transport")
    return {"required_opcodes":[o["name"] for o in config["ops"]],"vs_before_vstart":True,
            "transport":"unmasked_e8_eew_eq_sew"}


def check_elf(path: Path) -> dict:
    data=path.read_bytes()
    if len(data)<52 or data[:7]!=b"\x7fELF\x01\x01\x01" or struct.unpack_from("<H",data,18)[0]!=243:
        raise ValueError("ELF is not little-endian ELF32 RISC-V")
    flags=struct.unpack_from("<I",data,36)[0]
    if flags&15:
        raise ValueError("ELF must use integer ABI, no compressed/RVE flags")
    return {"class":"ELF32","machine":"RISC-V","abi":"ilp32","compressed":False,"flags":flags}


def source_paths() -> list[Path]:
    return sorted(set(BASE.source_paths())|{ROOT/name for name in EXTRA_SOURCES})


def snapshot_sources(out: Path) -> dict[str,str]:
    hashes={}
    for source in source_paths():
        relative=source.relative_to(ROOT)
        data=source.read_bytes(); hashes[str(relative)]=BASE.hashlib.sha256(data).hexdigest()
        target=out/"sources"/relative
        target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(data)
    return hashes


def verify_sources(hashes: dict[str,str]) -> None:
    if {str(p.relative_to(ROOT)) for p in source_paths()}!=set(hashes):
        raise ValueError("architecture source inventory changed")
    for name,expected in hashes.items():
        if not (ROOT/name).is_file() or BASE.digest(ROOT/name)!=expected:
            raise ValueError("architecture source drift: "+name)


def environment(toolchain: Path) -> dict[str,str]:
    env=dict(os.environ)
    for name in ("MAKEFLAGS","MFLAGS","GNUMAKEFLAGS","MAKEOVERRIDES","MAKEFILES","CFLAGS","CPPFLAGS","LDFLAGS",
                 "GCC_EXEC_PREFIX","COMPILER_PATH","LIBRARY_PATH","CPATH","C_INCLUDE_PATH"):
        env.pop(name,None)
    env.update(PATH=str(toolchain.resolve())+os.pathsep+env.get("PATH",""),LC_ALL="C")
    return env


def main(argv: list[str]|None=None) -> int:
    cli=parser(); args=cli.parse_args(argv)
    try: plan=make_plan(args)
    except ValueError as error: cli.error(str(error))
    if args.dry_run:
        print(json.dumps(plan,indent=2,sort_keys=True)); return 0
    out=Path(plan["out"]); out.mkdir(parents=True,exist_ok=False)
    BASE.save_json(out/"commands.json",plan)
    result={"schema":1,"status":"preparing","passed":False,"simulation_ran":False,"native_lock_verified":False,
            "config_sha256":plan["config_sha256"],"commands_sha256":plan["commands_sha256"],
            "source_scope":"base selected software/native/host closure plus all four architecture files; not full SBT/toolchain closure"}
    env=environment(args.toolchain)
    try:
        BASE.execute(plan["commands"]["preflight"],out/"preflight.log",env,30)
        result["native_lock_verified"]=True
        result["native_lock_sha256"]=BASE.digest(NATIVE.LOCK)
        check_c_catalog((ROOT/SOURCE).read_text())
        hashes=snapshot_sources(out); BASE.save_json(out/"source_hashes.json",hashes)
        result["source_sha256"]=BASE.object_hash(hashes)
        compiler=BASE.compiler_info(args.toolchain,env)
        BASE.save_json(out/"compiler.json",compiler); result["compiler_sha256"]=BASE.object_hash(compiler)
        Path(plan["main"]+".c").write_text('#include "'+str(ROOT/SOURCE)+'"\n')
        BASE.execute(plan["commands"]["build"],out/"build.log",env,args.wall_timeout)
        verify_sources(hashes)  # Full verification even for build-only; never software_only=True.
        result["assembly"]=check_assembly(Path(plan["asm"]).read_text(),plan["config"])
        result["elf_header"]=check_elf(Path(plan["elf"]))
        result.update(elf=plan["elf"],elf_sha256=BASE.digest(Path(plan["elf"])),
                      asm_sha256=BASE.digest(Path(plan["asm"])),wrapper_sha256=BASE.digest(Path(plan["main"]+".c")))
        if args.build_only:
            result["status"]="built_not_simulated"
        else:
            result["simulation_ran"]=True
            BASE.execute(plan["commands"]["simulation"],out/"simulation.log",env,args.wall_timeout)
            verify_sources(hashes)
            if BASE.digest(Path(plan["elf"]))!=result["elf_sha256"]:
                raise ValueError("ELF drift during simulation")
            raw=(out/"simulation.log").read_text()
            result["validation"]=check_log(raw,plan)
            (out/"simulation.normalized.log").write_text(BASE.normalize(raw))
            result.update(status="passed",passed=True)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        result.update(status="failed",passed=False,error=str(error))
        raise
    finally:
        result["logs_sha256"]={name:BASE.digest(out/name) for name in
                              ("preflight.log","build.log","simulation.log","simulation.normalized.log")
                              if (out/name).is_file()}
        BASE.save_json(out/"result.json",result)
    print(json.dumps(result,indent=2,sort_keys=True)); return 0


if __name__=="__main__":
    try: sys.exit(main())
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        print("ERROR:",error,file=sys.stderr); sys.exit(1)
