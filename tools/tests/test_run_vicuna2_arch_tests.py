"""Offline architecture-runner tests. Never execute Make, SBT or RTL.
The optional host-cc test executes scalar oracle code only, with UBSan.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location("run_vicuna2_arch_tests",ROOT/"tools/run_vicuna2_arch_tests.py")
RUN=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(RUN)


def plan(*extra,out="/tmp/vicuna2_arch_test_unused"):
    return RUN.make_plan(RUN.parser().parse_args(["--out",str(out),*extra]))


def elf_bytes(flags=0):
    data=bytearray(52); data[:7]=b"\x7fELF\x01\x01\x01"
    struct.pack_into("<H",data,18,243); struct.pack_into("<I",data,36,flags)
    return bytes(data)


def assembly():
    lines=["80000000 <execute_op>:"]
    for i,(_,name,_) in enumerate(RUN.CATALOG):
        lines.append(f" {0x80000000+4*i:08x}: 00000000 {name} v24,v8,v16")
    lines += ["80001000 <main>:"," 80001000: 00000000 csrs mstatus,a0",
              " 80001004: 00000000 csrw vstart,zero", "80002000 <transport>:",
              " 80002000: 00000000 vle8.v v8,(a0)"," 80002004: 00000000 vse8.v v24,(a0)"]
    return "\n".join(lines)+"\n"


def log_for(p):
    cfg=p["config"]
    lines=[RUN.config_line(cfg)]
    lines += [f"VICUNA2_ARCH_OP op={o['id']} name={o['name']} kind={o['kind']}" for o in cfg["ops"]]
    for c in RUN.case_directory(cfg["profile"],cfg["vlen"]):
        lines.append(f"VICUNA2_ARCH_CASE case={c['case']} op={c['op']} name={c['name']} "
                     f"sew={c['sew']} vl={c['vl']} slot={c['slot']} mask={c['mask']} failures=0 policy=tu_mu")
    if cfg["negative"]:
        lines.append("VICUNA2_ARCH_ILLEGAL case=0 name=e64_vill_then_vadd expected_mcause=2 seen=1 failures=0")
    lines += [f"VICUNA2_ARCH_SMOKE PASS profile={cfg['profile']} cases={cfg['expected_cases']} "
              f"checks={cfg['expected_checks']} failures=0 expected_illegal={int(cfg['negative'])} unexpected_traps=0",
              "[Done] Simulation done in 1 ms","[success] Total time: 1 s"]
    return "\n".join(lines)+"\n"


class CatalogPlanTests(unittest.TestCase):
    def test_c_catalog_matches_fixed_profiles(self):
        text=(ROOT/RUN.SOURCE).read_text()
        RUN.check_c_catalog(text)
        with self.assertRaisesRegex(ValueError,"catalog"):
            RUN.check_c_catalog(text.replace('X(ADD, "vadd.vv", BINARY)','X(ADD, "vsub.vv", BINARY)',1))
        self.assertEqual(len(RUN.CATALOG),51)
        self.assertEqual(len(RUN.profile_ops("core-v1")),27)

    def test_case_directory_counts_and_legal_elen(self):
        core=plan(); extended=plan("--profile","extended-v1")
        self.assertEqual(core["config"]["expected_cases"],972)
        self.assertEqual(extended["config"]["expected_cases"],1656)
        self.assertEqual(core["config"]["expected_checks"],313957)
        self.assertEqual(extended["config"]["expected_checks"],534889)
        self.assertEqual(plan("--negative")["config"]["expected_checks"],313960)
        directory=RUN.case_directory("extended-v1",128)
        kinds={o["id"]:o["kind"] for o in extended["config"]["ops"]}
        self.assertTrue(all(c["sew"] in (8,16) for c in directory if kinds[c["op"]] in ("wide","narrow")))
        self.assertTrue(all(c["mask"]==0 for c in directory if kinds[c["op"]] in ("scalar_in","scalar_out","broadcast")))
        self.assertEqual({c["vl"] for c in directory if c["sew"]==32},{0,1,3,4})
        self.assertEqual(len(RUN.case_directory("core-v1",64)),972)

    def test_integer_isolated_build_and_no_speed_printer(self):
        p=plan(); command=p["commands"]["build"]
        self.assertEqual(command[:2],["make","-B"])
        for flag in ("OPT=ref","SPRAM=1","TARGET=vexii_soc","RAM_SIZE=512K",
                     "MARCH=rv32im_zve32x_zicsr_zifencei","MABI=ilp32"):
            self.assertIn(flag,command)
        self.assertNotIn("clean",command)
        for prefix in ("MAIN=","BUILD="):
            value=next(c[len(prefix):] for c in command if c.startswith(prefix))
            self.assertTrue(Path(value).is_absolute())
            self.assertTrue(Path(value).is_relative_to(Path(p["out"])))
        flags=next(c for c in command if c.startswith("EXTRA_CFLAGS_LATE="))
        for flag in ("-fno-tree-vectorize","-fno-tree-slp-vectorize","-fno-builtin","-mstringop-strategy=scalar"):
            self.assertIn(flag,flags)
        for bad in ("--speed-printer","--with-rvf","--with-rvc","--lsu-l1"):
            self.assertNotIn(bad,p["commands"]["sim_args"])
        self.assertEqual(p["commands_sha256"],RUN.BASE.object_hash(p["commands"]))
        self.assertEqual(p["config_sha256"],RUN.BASE.object_hash(p["config"]))

    def test_uart_default_and_exact_supported_high_bauds(self):
        for flags,want in (((),1000000),(("--uart-baud","6250000"),6250000),
                           (("--uart-baud","12500000"),12500000)):
            with self.subTest(flags=flags):
                p=plan(*flags)
                self.assertEqual(p["config"]["uart_baud"],want)
                sim=p["commands"]["sim_args"]
                self.assertEqual(sim[sim.index("--sim-uart-baud")+1],str(want))
                self.assertIn("--sim-uart-baud "+str(want),p["commands"]["simulation"][-1])
                self.assertEqual(p["config"]["expected_cases"],972)
                self.assertEqual(p["config"]["expected_checks"],313957)

    def test_uart_rejects_invalid_or_inexact_high_bauds(self):
        for baud in ("0","-1","10000000","12500001","20000000","garbled"):
            with self.subTest(baud=baud),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                plan("--uart-baud",baud)

    def test_uart_changes_config_and_command_hash_not_case_contract(self):
        default=plan()
        for baud in ("6250000","12500000"):
            p=plan("--uart-baud",baud)
            self.assertNotEqual(p["config_sha256"],default["config_sha256"])
            self.assertNotEqual(p["commands_sha256"],default["commands_sha256"])
            self.assertEqual(p["commands"]["build"],default["commands"]["build"])
            self.assertEqual(p["config"]["ops"],default["config"]["ops"])
            self.assertEqual(RUN.check_log(log_for(p),p)["checks"],313957)

    def test_new_arch_files_do_not_expand_q8_inventory(self):
        base=set(RUN.BASE.source_paths()); arch=set(RUN.source_paths())
        for file in RUN.EXTRA_SOURCES:
            self.assertNotIn(ROOT/file,base)
            self.assertIn(ROOT/file,arch)
        self.assertTrue(base<arch)

    def test_invalid_dimensions_paths_and_timeouts(self):
        for flags in (("--vlen","96"),("--vlen","32"),("--lane-width","256"),
                      ("--mem-width","256"),("--timeout-cycles","0"),("--wall-timeout","0"),
                      ("--conda-env","bad name")):
            with self.subTest(flags=flags),self.assertRaises(ValueError): plan(*flags)
        for out in ("/tmp/arch test","/tmp/arch$test",str(ROOT/"sw/tests/build"),str(ROOT)):
            with self.subTest(out=out),self.assertRaises(ValueError): plan(out=out)

    def test_dry_run_has_no_files_or_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"unused"
            with mock.patch.object(RUN.BASE,"execute") as execute, \
                 mock.patch.object(RUN,"snapshot_sources") as snapshot,contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(RUN.main(["--out",str(out),"--dry-run"]),0)
            self.assertFalse(out.exists()); execute.assert_not_called(); snapshot.assert_not_called()
            self.assertEqual(json.loads(stdout.getvalue())["out"],str(out))


class LogTests(unittest.TestCase):
    def test_complete_core_extended_and_negative(self):
        for flags in ((),("--profile","extended-v1"),("--negative",),("--vlen","256",)):
            p=plan(*flags)
            with self.subTest(flags=flags):
                got=RUN.check_log(log_for(p),p)
                self.assertTrue(got["passed"])
                self.assertEqual(got["cases"],p["config"]["expected_cases"])
                self.assertEqual(got["checks"],p["config"]["expected_checks"])

    def test_missing_duplicate_and_reordered_rows(self):
        p=plan(); text=log_for(p)
        first=next(l for l in text.splitlines() if l.startswith("VICUNA2_ARCH_CASE"))
        second=next(l for l in text.splitlines() if l.startswith("VICUNA2_ARCH_CASE case=1 "))
        bads=(text.replace(first+"\n","",1),text.replace(first,first+"\n"+first,1),
              text.replace(first+"\n"+second,second+"\n"+first,1),text.replace("policy=tu_mu","policy=ta_ma",1),
              text.replace("name=vadd.vv sew=8 vl=0","name=vsub.vv sew=8 vl=0",1))
        for bad in bads:
            with self.assertRaises(ValueError): RUN.check_log(bad,p)

    def test_exact_opcode_list_required(self):
        p=plan(); text=log_for(p)
        first="VICUNA2_ARCH_OP op=0 name=vadd.vv kind=binary"
        for bad in (text.replace(first+"\n","",1),text.replace(first,first+"\n"+first,1),
                    text.replace(first,first.replace("vadd.vv","vsub.vv"),1),
                    text.replace(first,first.replace("kind=binary","kind=compare"),1)):
            with self.assertRaises(ValueError): RUN.check_log(bad,p)

    def test_fail_trap_mismatch_timeout_and_split_diagnostic_rejected(self):
        p=plan(); text=log_for(p)
        for diagnostic in ("VICUNA2_ARCH_UNEXPECTED_TRAP case=0 mcause=2",
                           "VICUNA2_ARCH_MISMATCH case=0 op=0 byte=0","VICUNA2_ARCH_FAIL dispatch",
                           "simulation timeout","[error] compiler failed","UART FRAME ERROR",
                           "VICUNA2_ARCH_MIS[Info] Simulation speed : 1 kHz\n[info] MATCH case=0"):
            with self.subTest(diagnostic=diagnostic),self.assertRaises(ValueError):
                RUN.check_log(diagnostic+"\n"+text,p)
        with self.assertRaises(ValueError): RUN.check_log(text.replace("failures=0 policy=","failures=1 policy=",1),p)

    def test_wrong_config_summary_counts_and_non_simulation_pass_fail(self):
        p=plan(); text=log_for(p)
        for bad in (text.replace("vlenb=16","vlenb=32",1),text.replace("catalog=","catalog=9",1),
                    text.replace("checks=313957","checks=313956",1),text.replace("cases=972","cases=971",1),
                    "VICUNA2_ARCH_SMOKE PASS\n",text.replace("[Done] Simulation done in 1 ms\n",""),
                    text.replace("[success] Total time: 1 s\n",""),text+"[success] Total time: 1 s\n",
                    text+"tail output\n"):
            with self.assertRaises(ValueError): RUN.check_log(bad,p)
        summary=next(l for l in text.splitlines() if l.startswith("VICUNA2_ARCH_SMOKE"))
        with self.assertRaises(ValueError): RUN.check_log(text.replace(summary,summary+"\n"+summary),p)

    def test_expected_illegal_is_not_unexpected_trap(self):
        p=plan("--negative"); text=log_for(p)
        self.assertTrue(RUN.check_log(text,p)["passed"])
        for bad in (text.replace("seen=1","seen=0"),text.replace("expected_mcause=2","expected_mcause=5"),
                    text.replace("expected_illegal=1","expected_illegal=0")):
            with self.assertRaises(ValueError): RUN.check_log(bad,p)
        with self.assertRaises(ValueError): RUN.check_log(text,plan())

    def test_archived_speed_fragment_reassembly_does_not_relax_counts(self):
        p=plan(); text=log_for(p)
        text="\n".join(l if l.startswith("[success]") else "[info] "+l for l in text.splitlines())+"\n"
        text=text.replace("vl=0 slot=0", "vl=[Info] Simulation speed : 19 kcycles/s\n[info] 0 slot=0",1)
        self.assertTrue(RUN.check_log(text,p)["passed"])
        with self.assertRaises(ValueError): RUN.check_log(text.replace("checks=313957","checks=313958"),p)


class BuildAndOracleTests(unittest.TestCase):
    def test_opcode_asm_and_vs_order(self):
        p=plan(); asm=assembly()
        self.assertTrue(RUN.check_assembly(asm,p["config"])["vs_before_vstart"])
        for bad in (asm.replace("vdiv.vv","not_vdiv"),asm.replace("csrs mstatus,a0","nop"),asm+" vle8ff.v v0,(a0)\n"):
            with self.assertRaises(ValueError): RUN.check_assembly(bad,p["config"])

    def test_elf32_integer_abi_no_compressed(self):
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"fake.elf"
            file.write_bytes(elf_bytes()); self.assertEqual(RUN.check_elf(file)["abi"],"ilp32")
            for flags in (1,2,4,8):
                file.write_bytes(elf_bytes(flags))
                with self.assertRaises(ValueError): RUN.check_elf(file)
            file.write_bytes(b"not ELF")
            with self.assertRaises(ValueError): RUN.check_elf(file)

    def test_build_only_keeps_false_pass_and_has_no_sbt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"; lock=Path(tmp)/"lock.json"; lock.write_text("{}")
            commands=[]
            def fake_execute(command,log,env,timeout):
                commands.append(command); log.write_text("mock successful command\n")
                if command[0]=="make":
                    main=Path(next(c[5:] for c in command if c.startswith("MAIN=")))
                    main.with_suffix(".elf").write_bytes(elf_bytes()); main.with_suffix(".asm").write_text(assembly())
                else: self.assertEqual(command[-1],"verify")
            with mock.patch.object(RUN.BASE,"execute",side_effect=fake_execute), \
                 mock.patch.object(RUN.BASE,"compiler_info",return_value={}), \
                 mock.patch.object(RUN.NATIVE,"LOCK",lock),mock.patch.object(RUN,"snapshot_sources",return_value={}), \
                 mock.patch.object(RUN,"verify_sources") as verify,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(RUN.main(["--out",str(out),"--build-only"]),0)
            verify.assert_called_once_with({}); self.assertEqual(len(commands),2)
            result=json.loads((out/"result.json").read_text())
            self.assertEqual(result["status"],"built_not_simulated"); self.assertFalse(result["passed"])
            self.assertFalse(result["simulation_ran"]); self.assertTrue(result["native_lock_verified"])
            self.assertIn("preflight.log",result["logs_sha256"])
            with self.assertRaises(FileExistsError): RUN.main(["--out",str(out),"--build-only"])

    def test_source_lock_failure_is_not_bypassed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"blocked"
            with mock.patch.object(RUN.BASE,"execute",side_effect=RuntimeError("native lock mismatch")), \
                 mock.patch.object(RUN,"snapshot_sources") as snapshot,self.assertRaises(RuntimeError):
                RUN.main(["--out",str(out),"--build-only"])
            snapshot.assert_not_called()
            result=json.loads((out/"result.json").read_text())
            self.assertFalse(result["native_lock_verified"]); self.assertFalse(result["passed"])
            self.assertFalse(result["simulation_ran"]); self.assertEqual(result["status"],"failed")

    def test_full_source_drift_not_software_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/"native.sv"; source.write_text("first")
            hashes={"native.sv":RUN.BASE.digest(source)}
            with mock.patch.object(RUN,"ROOT",root),mock.patch.object(RUN,"source_paths",return_value=[source]):
                RUN.verify_sources(hashes); source.write_text("changed")
                with self.assertRaisesRegex(ValueError,"source drift"): RUN.verify_sources(hashes)
                with mock.patch.object(RUN,"source_paths",return_value=[]),self.assertRaisesRegex(ValueError,"inventory"):
                    RUN.verify_sources(hashes)

    @unittest.skipUnless(shutil.which("cc"),"host C compiler unavailable")
    def test_same_c_scalar_oracle_extremes_under_ubsan(self):
        source=(ROOT/RUN.SOURCE).read_text()
        enums=source[source.index("enum Kind"):source.index("struct OpInfo")]
        conversions=source[source.index("static uint32_t bits"):source.index("static uint32_t raw")]
        oracle=source[source.index("static int64_t arithmetic_shift"):source.index("static unsigned mask_bit")]
        harness=r'''
int main(void) {
 for(unsigned s=8;s<=32;s*=2) {
  uint32_t m=bits(s), min=1u<<(s-1);
  if(oracle(OP_DIV,min,m,0,s)!=min || oracle(OP_REM,min,m,0,s)!=0) return 1;
  if(oracle(OP_DIV,min,0,0,s)!=m || oracle(OP_DIVU,7,0,0,s)!=m) return 2;
  if(oracle(OP_REM,min,0,0,s)!=min || oracle(OP_REMU,7,0,0,s)!=7) return 3;
  if(oracle(OP_SRA,min,m,0,s)!=m || oracle(OP_SRL,min,m,0,s)!=1) return 4;
  if(oracle(OP_SLL,1,m,0,s)!=min || oracle(OP_MULHU,m,m,0,s)!=m-1) return 5;
  if(oracle(OP_MULH,m,m,0,s)!=0 || oracle(OP_MULHSU,min,m,0,s)!=min) return 6;
  if(oracle(OP_MADD,3,5,7,s)!=26 || oracle(OP_NMSUB,3,5,7,s)!=((uint32_t)-16&m)) return 7;
  if(s<32) {
   if(oracle(OP_WADD,min,m,0,s)!=((uint32_t)(-(int64_t)min-1)&bits(2*s))) return 8;
   if(oracle(OP_NSRA,m,1u<<(2*s-1),0,s)!=m) return 9;
  }
 }
 return 0;
}
'''
        program="#include <stdint.h>\n#include <stdlib.h>\nstatic void text(const char *p){(void)p;}\n"+enums+conversions+oracle+harness
        with tempfile.TemporaryDirectory() as tmp:
            c=Path(tmp)/"oracle.c"; binary=Path(tmp)/"oracle"; c.write_text(program)
            subprocess.run([shutil.which("cc"),"-std=c11","-O2","-fsanitize=undefined","-fno-sanitize-recover=undefined",
                            str(c),"-o",str(binary)],capture_output=True,text=True,timeout=30,check=True)
            subprocess.run([str(binary)],capture_output=True,text=True,timeout=10,check=True)


if __name__=="__main__": unittest.main()
