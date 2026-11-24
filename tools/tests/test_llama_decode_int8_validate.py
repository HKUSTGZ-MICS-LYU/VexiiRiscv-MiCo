"""Pure stdlib decode validation tests: no compiler, simulator, or RTL process."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llama_decode_int8_validate as v


def synthetic_log(model="llama3m_w2a8", length=64, case="best"):
    cfg = v.REAL_MODELS[model]["config"]
    pos = v.driver().attention_pos_for_case(length, 32, case)
    def pairs(values):
        return " ".join(f"{key}={value}" for key, value in values.items())
    lines = ["MiCo LLaMa Performance Estimate", "LLAMA2_BIN=/model.bin",
             f"PREFILL_LEN={length} DECODE_STEPS=1 DECODE_CONTEXT_LEN={length} PREFILL_LM_HEADS=1 PROFILE_REPEATS=1",
             "MODEL_CONFIG " + pairs(cfg),
             "LLAMA_Q8_FIXTURE_FORMAT format=bncfu-ternary3-v1 vlen=256 count=1 blob_sha256=" + "a"*64 + " model_sha256=" + "b"*64,
             f"LLAMA_Q8_FIXTURE_VERIFY n={cfg['dim']} d=4096 elements=4096 status=PASS format=bncfu-ternary3-v1"]
    counts = v.body_counts(cfg)
    samples = {}
    for key in sorted(set(counts) | {(cfg["dim"], 4096, 8, 8)}):
        n, d, wq, aq = key
        sample = dict(n=n, d=d, wq=wq, aq=aq, total=1000, qmatmul=700, quant=100, fmatmul=0)
        samples[key] = sample
        lines.append("MATMUL_SAMPLE " + pairs(sample))
    for phase, tokens in (("PREFILL", length), ("DECODE", 1)):
        events = length // 32 - 1 if phase == "PREFILL" else 1
        lines.append(f"{phase}_RAW tokens={tokens} attention_pos={pos} lm_heads=1 layer_count={cfg['n_layers']} kv_quant_events={events}")
    profiles = {}
    for phase, tokens in (("PREFILL", length), ("DECODE", 1)):
        p = dict.fromkeys(v.FIELDS, 0)
        p.update(total=sum(counts.values())*1000 + 1000//tokens + 10000,
                 qmatmul=sum(counts.values())*700 + 700//tokens,
                 lm_head=1000//tokens, kv_quant=3200, attention=100)
        profiles[phase + "_PROFILE"] = {key: value*tokens for key, value in p.items()}
        profiles[phase + "_PER_TOKEN_PROFILE"] = p
    profiles["TOTAL_ESTIMATE"] = {key: profiles["PREFILL_PROFILE"][key]+profiles["DECODE_PROFILE"][key] for key in v.FIELDS}
    lines += [name + " " + pairs(profiles[name]) for name in v.PROFILES]
    lines += ["PROFILE_SINK=-1.234500", "[Done] Simulation done in 10 ms", "[success] Total time: 1 s"]
    return "\n".join("[info] " + line if not line.startswith("[success]") else line for line in lines) + "\n"


def validate(text, model="llama3m_w2a8", length=64, case="best"):
    return v.validate_log(text, v.REAL_MODELS[model]["config"], 1, "/model.bin", "b"*64, "a"*64,
                          length=length, case=case)


class LogTests(unittest.TestCase):
    def test_all_models_and_corners(self):
        for model in v.MODEL_NAMES:
            for length in (64, 128, 192):
                for case in ("best", "worst"):
                    with self.subTest(model=model, length=length, case=case):
                        result = validate(synthetic_log(model, length, case), model, length, case)
                        self.assertEqual(result["profile_sink"], -1.2345)
                        self.assertEqual(result["actual_decode_position"], v.driver().attention_pos_for_case(length, 32, case))
                        self.assertGreater(result["metrics"]["decode_raw_cycles_per_token"], result["metrics"]["decode_group32_amortized_cycles_per_token"])

    def test_invalid_records_and_completion(self):
        text = synthetic_log()
        mutations = [text[:-1], text + "partial", text + "[info] MODEL_CONFIG partial\n",
                     text.replace("[Done] Simulation done", "[Done] incomplete"),
                     text.replace("[success]", "[info]"), text + text,
                     text.replace("status=PASS", "status=FAIL"),
                     text.replace("elements=4096", "elements=4095"),
                     text.replace("vlen=256", "vlen=128"),
                     text.replace("count=1", "count=2"),
                     text.replace("blob_sha256=" + "a"*64, "blob_sha256=" + "c"*64),
                     text.replace("model_sha256=" + "b"*64, "model_sha256=" + "c"*64),
                     text.replace("attention_pos=32", "attention_pos=63"),
                     text.replace("kv_quant_events=1", "kv_quant_events=2"),
                     text.replace("n_layers=6", "n_layers=7"),
                     text.replace("PREFILL_LEN=64", "PREFILL_LEN=128"),
                     text.replace("PROFILE_SINK=-1.234500", "PROFILE_SINK=nan"),
                     text.replace("wq=2", "wq=4"),
                     text.replace("total=1000 qmatmul=700", "total=100 qmatmul=700"),
                     text.replace("fmatmul=0", "fmatmul=1"),
                     text.replace("quant=100", "quant=100 extra=1"),
                     text.replace("[info] MODEL_CONFIG", "[error] MODEL_CONFIG"),
                     text.replace("[info] PROFILE_SINK", "[info] unknown partial\n[info] PROFILE_SINK")]
        sample = next(line for line in text.splitlines() if "MATMUL_SAMPLE" in line)
        mutations.append(text.replace(sample, sample + "\n" + sample))
        for index, bad in enumerate(mutations):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    validate(bad)

    def test_profile_arithmetic_and_head_averaging(self):
        text = synthetic_log("llama28m_w2a8", 192, "worst")
        for name in v.PROFILES:
            line = next(line for line in text.splitlines() if line.startswith("[info] " + name + " "))
            for field in ("total", "qmatmul", "lm_head", "kv_quant"):
                import re
                bad_line = re.sub(rf"\b{field}=(\d+)", lambda m: f"{field}={int(m[1])+1}", line)
                with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                    validate(text.replace(line, bad_line), "llama28m_w2a8", 192, "worst")

    def test_speed_interruption_is_token_preserving(self):
        text = synthetic_log().replace("elements=4096", "elements=40[Info] Simulation speed : 10\n96")
        validate(text)


class ApiTests(unittest.TestCase):
    def test_point_args_no_discovery_or_process(self):
        with mock.patch("subprocess.run", side_effect=AssertionError("external process")), mock.patch("shutil.which", side_effect=AssertionError("PATH discovery")):
            args = v.point_args("llama28m_w2a8", 128, "worst")
        self.assertEqual(args.corner_name, "l128_worst")
        self.assertEqual((args.bncfu_packed_vlen, args.bncfu_packed_qtype), (256, "1.5b"))
        self.assertTrue(args.verify_q8_fixtures)
        self.assertTrue(args.force_build and args.force_sim)
        self.assertIsNone(args.extra_cflag)

    def test_unsupported_points(self):
        for point in (("other",64,"best"),(v.MODEL_NAMES[0],32,"best"),(v.MODEL_NAMES[0],64,"mid"),(v.MODEL_NAMES[0],True,"best")):
            with self.subTest(point=point), self.assertRaises(ValueError):
                v.point_args(*point)

    def test_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"record.json"
            path.write_text('{"key": 1, "key": 2}')
            with self.assertRaises(ValueError):
                v.read_json(path)

    def test_row_selection_allows_two_models_rejects_duplicates(self):
        args = v.point_args(v.MODEL_NAMES[0],64,"best")
        hw = v.driver().select_hardware(args)[0]
        variant = v.driver().VARIANTS[args.variants]
        rows = [dict(model=name, software_corner="l64_best", hardware=hw.name, variant=variant.name,bncfu_int8_matmul=1) for name in v.MODEL_NAMES]
        with mock.patch.object(v,"read_json", side_effect=[{},rows]), mock.patch.object(v,"_manifest",return_value=(hw,variant,list(v.MODEL_NAMES))), mock.patch.object(v,"raw_model_metadata",side_effect=ValueError("selected raw model")):
            with self.assertRaisesRegex(ValueError,"selected raw model"):
                v.validate_point(Path("/original"),v.MODEL_NAMES[0],64,"best")
        with mock.patch.object(v,"read_json",side_effect=[{},[rows[0],rows[0]]]), mock.patch.object(v,"_manifest",return_value=(hw,variant,list(v.MODEL_NAMES))):
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                v.validate_point(Path("/original"),v.MODEL_NAMES[0],64,"best")

    def test_compiler_and_simulator_hash_guards(self):
        args = v.point_args(v.MODEL_NAMES[0],64,"best")
        d = v.driver()
        hw = d.select_hardware(args)[0]
        variant = d.VARIANTS[args.variants]
        origin = Path("/original")
        model = d.LlamaCase(v.MODEL_NAMES[0],Path("/model"))
        artifact = d.artifact_variant_name(variant,args)
        row = dict(log=f"logs/{model.name}/{hw.name}/{artifact}/sim.log")
        values = dict(MAIN="/original/workspaces/isolated/llama2_perf_est")
        signature = dict(source_sha256={"frozen":"actual"}, model_sha256=v.REAL_MODELS[model.name]["sha256"],
                         make_vars=values, compiler=dict(command="riscv64-unknown-elf-gcc",path="/compiler",sha256="wrong"))
        build = dict(elf_sha256="actual",signature=signature)
        with mock.patch.object(v,"read_json",return_value=build), mock.patch.object(v,"sha",return_value="actual"), mock.patch.object(d,"source_fingerprints",return_value={"frozen":"actual"}), mock.patch.object(d,"execution_make_vars",return_value=values):
            with self.assertRaisesRegex(ValueError,"compiler binary"):
                v._artifacts(origin,model,hw,variant,args,row,d)
        signature["compiler"]["sha256"] = "actual"
        with mock.patch.object(v,"read_json",side_effect=[build,dict(log_sha256="wrong")]), mock.patch.object(v,"sha",return_value="actual"), mock.patch.object(d,"source_fingerprints",return_value={"frozen":"actual"}), mock.patch.object(d,"execution_make_vars",return_value=values):
            with self.assertRaisesRegex(ValueError,"log SHA"):
                v._artifacts(origin,model,hw,variant,args,row,d)
        with mock.patch.object(v,"read_json",side_effect=[build,dict(log_sha256="actual",signature={})]), mock.patch.object(v,"sha",return_value="actual"), mock.patch.object(d,"source_fingerprints",return_value={"frozen":"actual"}), mock.patch.object(d,"execution_make_vars",return_value=values):
            with self.assertRaisesRegex(ValueError,"Simulator command"):
                v._artifacts(origin,model,hw,variant,args,row,d)

    def test_missing_artifacts_fail_as_valueerror(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            v.validate_point(Path(tmp),v.MODEL_NAMES[0],64,"best")

    def test_artifact_hash_guard_precedes_later_layers(self):
        args = v.point_args(v.MODEL_NAMES[0],64,"best")
        d = v.driver()
        hw = d.select_hardware(args)[0]
        variant = d.VARIANTS[args.variants]
        origin = Path("/original")
        model = d.LlamaCase(v.MODEL_NAMES[0],Path("/model"))
        artifact = d.artifact_variant_name(variant,args)
        row = dict(log=f"logs/{model.name}/{hw.name}/{artifact}/sim.log")
        with mock.patch.object(v,"read_json",return_value=dict(elf_sha256="wrong",signature={})), mock.patch.object(v,"sha",return_value="actual"):
            with self.assertRaisesRegex(ValueError,"ELF SHA"):
                v._artifacts(origin,model,hw,variant,args,row,d)
        with mock.patch.object(v,"read_json",return_value=dict(elf_sha256="actual",signature=dict(source_sha256={"frozen":"old"}))), mock.patch.object(v,"sha",return_value="actual"), mock.patch.object(d,"source_fingerprints",return_value={"frozen":"new"}):
            with self.assertRaisesRegex(ValueError,"source fingerprints"):
                v._artifacts(origin,model,hw,variant,args,row,d)

    def test_elf_rejects_non_elf_and_truncated_tables(self):
        for data in (b"", b"not elf", b"\x7fELF\x01\x01\x01"+bytes(100)):
            with self.assertRaises(ValueError):
                v.elf_symbols(data)

    def test_pure_elf_symbol_binding_and_load_span(self):
        data = bytearray(512)
        data[:7] = b"\x7fELF\x01\x01\x01"
        struct.pack_into("<HH",data,16,2,243)
        struct.pack_into("<I",data,28,52)
        struct.pack_into("<I",data,32,128)
        struct.pack_into("<HHHH",data,42,32,1,40,4)
        struct.pack_into("<8I",data,52,1,480,0x1000,0x1000,6,6,5,4)
        names = b"\0MiCo_Q8_MatMul\0start\0end\0"
        data[300:300+len(names)] = names
        struct.pack_into("<10I",data,168,0,1,6,0x1000,480,6,0,0,4,0)
        struct.pack_into("<10I",data,208,0,3,0,0,300,len(names),0,0,1,0)
        struct.pack_into("<10I",data,248,0,2,0,0,400,64,2,0,4,16)
        for i,(name,address,info) in enumerate(((b"MiCo_Q8_MatMul",0x1000,0x12),(b"start",0x1000,0x10),(b"end",0x1006,0x10)),1):
            struct.pack_into("<IIIBBH",data,400+i*16,names.index(name),address,1,info,0,1)
        data[480:486] = b"actual"
        symbols = v.elf_symbols(bytes(data))
        self.assertEqual(symbols["MiCo_Q8_MatMul"],(0x1000,"T"))
        self.assertEqual(v.elf_span(bytes(data),symbols,"start","end"),b"actual")
        data[428] = 0x22
        self.assertEqual(v.elf_symbols(bytes(data))["MiCo_Q8_MatMul"][1],"W")
        with self.assertRaises(ValueError):
            v.elf_span(bytes(data),dict(start=(0x1000,"local"),end=(0x2000,"local")),"start","end")

    def test_independent_coefficients_and_illegal_code(self):
        from bncfu_llama_fixtures import generate_fixtures
        raw = bytearray(256)
        struct.pack_into("<II7i",raw,0,0x616B3432,1,32,32,1,1,1,4096,256)
        raw += bytes(3*32*4) + bytes([2,8])*7
        _,blob,packing = generate_fixtures(bytes(raw),vlen=256,qtype="1.5b",binary_path="/synthetic/fixture.bin")
        result = v.verify_ternary3_blob(blob,packing)
        self.assertEqual(result["coefficients_checked"],32*4096)
        bad = bytearray(blob)
        bad[0] = (bad[0] & ~3) | 2
        mutated = copy.deepcopy(packing)
        mutated["blob_sha256"] = v.digest_bytes(bad)
        mutated["fixtures"][0]["packed_sha256"] = v.digest_bytes(bad)
        with self.assertRaisesRegex(ValueError,"invalid ternary code"):
            v.verify_ternary3_blob(bytes(bad),mutated)

    def test_raw_model_hash_guard(self):
        with self.assertRaisesRegex(ValueError,"raw model identity"):
            v.raw_model_metadata(bytes(256),v.REAL_MODELS[v.MODEL_NAMES[0]])


if __name__ == "__main__":
    unittest.main()
