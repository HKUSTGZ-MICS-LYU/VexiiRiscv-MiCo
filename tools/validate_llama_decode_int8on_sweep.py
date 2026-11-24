#!/usr/bin/env python3
"""Strictly validate one packed-INT8 3.8M six-corner run and compare its flag-0 peer.

Reads frozen estimator evidence only; it does not run builds/simulators. If every
check passes, --report-out creates a new Markdown comparison and refuses overwrite.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import bncfu_e2e_llama_benchmark as driver
import bncfu_llama_fixtures as fixture_source
import llama_decode_int8_validate as strict
import validate_llama_decode_int8off_sweep as off_validation

MODEL = "llama3m_w2a8"
FORMAT = "bncfu-ternary3-v1"
POSITIONS = (32, 63, 96, 127, 160, 191)
CORNERS = tuple(f"l{n}_{c}" for n in (64, 128, 192) for c in ("best", "worst"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return strict.read_json(path)


def paper_curve():
    path, text, values = off_validation.paper_curve()
    return path, text, values


def expected_args(root):
    return dict(models=MODEL, no_quantized_weights=False, prefill_len=128, decode_steps=1,
        decode_context_len=128, prefill_lm_heads=1, profile_repeats=1, kv_group_size=32,
        case="legacy", benchmark_preset="standard_ablation", hardware_preset="ablation_large",
        only_hardware=["bncfu_256_quant64"], variants="kivi_bncfu", compare_mode="ablation",
        out_dir=str(Path(root).resolve()), extra_cflag=None, bncfu_int8_matmul=1,
        verify_q8_fixtures=True, force_build=True, force_sim=True, dry_run=False, keep_going=True,
        bncfu_packed_vlen=256, bncfu_packed_qtype="1.5b")


def compare_rows(off_rows, on_rows):
    require(len(off_rows) == len(on_rows) == 6, "Expected six off and six on rows")
    off_map = {r["attention_position"]: r for r in off_rows}
    on_map = {r["attention_position"]: r for r in on_rows}
    require(set(off_map) == set(on_map) == set(POSITIONS), "Flag comparison point coverage mismatch")
    result = []
    for position in POSITIONS:
        old, new = off_map[position], on_map[position]
        require(old["length"] == new["length"] and old["case"] == new["case"],
                f"Off/on corner identity mismatch at position {position}")
        old_rate = old["decode_group32_tokens_per_second"]
        new_rate = new["decode_group32_tokens_per_second"]
        result.append(dict(position=position, length=new["length"], case=new["case"],
            paper_tok_s=new["paper_decode_group32_tokens_per_second"],
            off_tok_s=old_rate, on_tok_s=new_rate, on_vs_off_delta_percent=(new_rate / old_rate - 1) * 100,
            on_vs_paper_delta_percent=new["delta_vs_paper_percent"],
            off_profile_sink=old["profile_sink"], on_profile_sink=new["profile_sink"],
            raw_decode_cycles= new["raw_decode_cycles"],
            kv_quant_cycles= new["kv_quant_cycles_per_token"],
            group32_cycles=new["group32_cycles"], log_sha256=new["log_sha256"], elf_sha256=new["elf_sha256"]))
    return result


def validate_run(root, off_root):
    root, off_root = Path(root).resolve(), Path(off_root).resolve()
    manifest = read_json(root / "manifest.json")
    args = manifest.get("args")
    require(type(args) is dict and args == expected_args(root), "Manifest differs from the requested flag=1 six-point run")
    ns = argparse.Namespace(**args)
    cases, hws, variants = driver.make_cases(ns), driver.select_hardware(ns), driver.select_variants(ns.variants)
    driver.configure_int8_matmul(ns, hws, variants)
    require(ns.bncfu_int8_matmul == 1 and ns.verify_q8_fixtures is True
            and ns.bncfu_packed_vlen == 256 and ns.bncfu_packed_qtype == "1.5b",
            "Packed run configuration mismatch")
    require([c.name for c in cases] == [MODEL] and len(hws) == len(variants) == 1,
            "Expected only the 3.8M model and one BNCFU path")
    case, hw, variant = cases[0], hws[0], variants[0]
    canon = lambda x: json.loads(json.dumps(x))
    corners = driver.benchmark_corners(ns)
    require([c.name for c in corners] == list(CORNERS), "Six-corner selection/order mismatch")
    require(manifest.get("models") == [dict(name=MODEL, bin_path=str(driver.resolve_model_path(MODEL)), quantized_weights=True)],
            "Raw metadata model identity mismatch")
    require(manifest.get("hardware") == [canon(asdict(hw))]
            and manifest.get("variants") == [canon(asdict(variant))], "Hardware/software identity mismatch")
    require(manifest.get("software_corners") == [canon(asdict(c)) for c in corners], "Corner manifest mismatch")
    paths = driver.fixture_paths(case, root, ns)
    require(manifest.get("fixture_exports") == [dict(model=MODEL, paths=[str(p) for p in paths])],
            "Fixture export paths mismatch")
    require(manifest.get("q8_weight_format") == FORMAT and manifest.get("benchmark_scope") == "estimator-only"
            and manifest.get("model_file_format") == "raw-metadata", "Wrong packed format or estimator scope")
    require(manifest.get("commands") == dict(script=str((TOOLS / "bncfu_e2e_llama_benchmark.py").resolve()),
            cwd=str(driver.REPO_ROOT)), "Driver identity mismatch")

    metadata = strict.REAL_MODELS[MODEL]
    raw = case.bin_path.read_bytes()
    model_info = strict.raw_model_metadata(raw, metadata)
    generated_model = fixture_source.parse_model_metadata(raw)
    header, blob_path, packing_path, request_path = paths
    require(driver.fixture_export_valid(case, root, ns), "Driver's strict packed-fixture export check failed")
    packing = read_json(packing_path)
    marker = read_json(request_path)
    blob, header_bytes = blob_path.read_bytes(), header.read_bytes()
    proof = strict.verify_ternary3_blob(blob, packing)
    expected_keys = fixture_source.fixture_keys(generated_model)
    actual_keys = [(f["n"], f["d"], f["wq"], f["aq"]) for f in packing["fixtures"]]
    require(actual_keys == expected_keys, "Fixture coverage does not match independent raw qscheme parsing")
    require(packing["model_sha256"] == metadata["sha256"] == generated_model["model_sha256"]
            and packing["qscheme_sha256"] == model_info["qscheme_sha256"] == generated_model["qscheme_sha256"],
            "Packed fixture is not bound to the exact raw W2A8 metadata/qscheme")
    require(proof["fixture_count"] == 1 and proof["coefficients_checked"] == 4096 * 256
            and proof["format"] == FORMAT and proof["validation_passed"] is True,
            "Independent packed-coefficient proof did not cover the complete synthetic head")
    require(marker["blob_sha256"] == packing["blob_sha256"] == sha(blob_path)
            and marker["header_sha256"] == sha(header) == packing["header_sha256"]
            and marker["metadata_sha256"] == sha(packing_path), "Fixture header/blob/metadata marker hash mismatch")

    rows = read_json(root / "results.json")
    keys = [(r.get("model"), r.get("software_corner"), r.get("hardware"), r.get("variant"), r.get("bncfu_int8_matmul")) for r in rows]
    wanted = {(MODEL, name, hw.name, variant.name, 1) for name in CORNERS}
    require(len(rows) == len(CORNERS) and len(keys) == len(set(keys)) and set(keys) == wanted,
            "Expected exactly six unique successful flag=1 result rows")
    accepted = []
    for corner in corners:
        point = driver.args_for_corner(ns, corner)
        artifact = driver.artifact_variant_name(variant, point)
        elf = root / "elfs" / f"{MODEL}__{hw.name}__{artifact}.elf"
        log = root / "logs" / MODEL / hw.name / artifact / "sim.log"
        require(elf.is_file() and log.is_file() and elf.resolve().is_relative_to(root)
                and log.resolve().is_relative_to(root), f"Missing/out-of-root point artifacts: {corner.name}")
        row = rows[keys.index((MODEL, corner.name, hw.name, variant.name, 1))]
        require(row.get("build_rc") == row.get("sim_rc") == 0 and row.get("mismatch_or_assert") is False,
                f"Build/simulation/integer fixture failure: {corner.name}")
        require(row.get("bncfu_int8_matmul") == 1 and row.get("q8_weight_format") == FORMAT
                and row.get("verify_q8_fixtures") is True and row.get("q8_fixture_verified") is True
                and row.get("q8_fixture_verify_samples") == 1 and row.get("q8_fixture_verify_elements") == 4096,
                f"Packed integer preflight missing/failed: {corner.name}")
        require(row.get("fixture_blob_sha256") == packing["blob_sha256"]
                and row.get("fixture_header_sha256") == packing["header_sha256"],
                f"Run row uses a different packed fixture: {corner.name}")

        build = read_json(elf.with_suffix(".elf.fixture.json"))
        signature = driver.build_signature(case, hw, variant, root, point)
        require(build.get("signature") == signature and build.get("elf_sha256") == sha(elf),
                f"Build signature/ELF hash mismatch: {corner.name}")
        make = signature["make_vars"]
        require(signature["model_sha256"] == metadata["sha256"]
                and make["BNCFU_INT8_MATMUL"] == "1" and make["BNCFU_WITH_Q2"] == "0"
                and "-DLLAMA_BNCFU_PACKED_FIXTURES=1" in make["EXTRA_CFLAGS"]
                and "-DLLAMA_Q8_FIXTURE_VERIFY=1" in make["EXTRA_CFLAGS"],
                f"Flag, model, or mandatory packed preflight mismatch: {corner.name}")
        compiler = signature["compiler"]
        require(Path(compiler["path"]).is_absolute() and sha(compiler["path"]) == compiler["sha256"],
                f"Toolchain binary identity mismatch: {corner.name}")
        copied = Path(make["MAIN"] + ".c")
        require(copied.resolve().is_relative_to(root / "workspaces")
                and sha(copied) == sha(driver.SW / "llama2_perf_est.c"), f"Non-isolated estimator source: {corner.name}")
        require(signature.get("fixture_sha256") == {p.name: sha(p) for p in paths},
                f"Fixture hash not bound to ELF: {corner.name}")
        data = elf.read_bytes()
        symbols = strict.elf_symbols(data)
        require(symbols.get("MiCo_Q8_MatMul", (None, None))[1] == "T"
                and any("bncfu_ternary3_gemm" in name for name in symbols)
                and not any("bncfu_radix4_gemm" in name for name in symbols),
                f"Missing strong ternary3 Q8 override or wrong backend: {corner.name}")
        require(strict.elf_span(data, symbols, "llama_model_data", "llama_model_end") == raw
                and strict.elf_span(data, symbols, "llama_q8_fixture_blob_data", "llama_q8_fixture_blob_end") == blob,
                f"Embedded original metadata/packed fixture mismatch: {corner.name}")

        sim = read_json(log.with_suffix(".log.fixture.json"))
        require(sim.get("log_sha256") == sha(log)
                and sim.get("signature") == dict(elf_sha256=sha(elf), command=driver.sim_command(hw, elf),
                    source_sha256=driver.source_fingerprints("sim")), f"RTL command/source/log hash mismatch: {corner.name}")
        parsed = strict.validate_log(log.read_text(), metadata["config"], 1, str(case.bin_path),
            metadata["sha256"], packing["blob_sha256"], length=corner.decode_context_len, case=corner.case)
        expected = driver.parse_log(case, hw, variant, point, log, 0, 0)
        for field, value in expected.items():
            require(row.get(field) == value, f"Result row/log mismatch ({field}): {corner.name}")
        require(parsed["actual_decode_position"] == row["decode_attention_pos"]
                and row["decode_kv_quant_events"] == 1
                and "-DMICO_LLAMA_KV_GROUP_SIZE=32" in make["EXTRA_CFLAGS"],
                f"Sampling position, one-event, or group32 contract mismatch: {corner.name}")
        metrics = parsed["metrics"]
        accepted.append(dict(length=corner.decode_context_len, case=corner.case,
            attention_position=parsed["actual_decode_position"], effective_attention_tokens=parsed["actual_decode_position"] + 1,
            decode_float_tokens=parsed["actual_decode_position"] % 32 + 1, kv_events=1,
            raw_decode_cycles=metrics["decode_raw_cycles_per_token"],
            kv_quant_cycles_per_token=row["decode_per_token_kv_quant_cycles"],
            group32_cycles=metrics["decode_group32_amortized_cycles_per_token"],
            decode_group32_tokens_per_second=metrics["decode_group32_amortized_tokens_per_second"],
            decode_raw_tokens_per_second=metrics["decode_raw_tokens_per_second"],
            profile_sink=parsed["profile_sink"], log_sha256=sha(log), elf_sha256=sha(elf), compiler=compiler))
    require(tuple(row["attention_position"] for row in accepted) == POSITIONS,
            "Actual Decode position order/coverage mismatch")

    off = off_validation.validate_run(off_root)
    require(off["status"] == "PASS" and off["packed_int8_matmul"] == 0,
            "Flag=0 companion failed independent strict validation")
    chart, chart_text, paper = paper_curve()
    for r, expected_paper in zip(accepted, paper):
        r["paper_decode_group32_tokens_per_second"] = expected_paper
        r["delta_vs_paper_percent"] = (r["decode_group32_tokens_per_second"] / expected_paper - 1) * 100
    comparison = compare_rows(off["rows"], accepted)
    return dict(status="PASS", scope="3.8M W2A8 synthetic estimator; packed INT8 Q8 head fixtures; KIVI BNCFU Q2T/Q8 attention",
        packed_int8_matmul=1, q8_weight_format=FORMAT, head_integer_preflight="PASS 4096/4096 every point",
        packed_fixture=dict(format=FORMAT, vlen=256, count=proof["fixture_count"],
            coefficients_independently_decoded=proof["coefficients_checked"],
            ternary_digit_codes_checked=proof["ternary_digit_codes_checked"], bytes=proof["packed_bytes_checked"],
            blob_sha256=proof["blob_sha256"]),
        model_sha256=metadata["sha256"], model_config=model_info["config"], group_size=32,
        clock_hz=500_000_000, reference_is_measured_fmax=False,
        decode_amortization="D.total - D.kv_quant*31/32; arithmetic group32 estimate, not a measured 32-step average",
        full_fp32_equivalence="NOT_PROVEN", off_companion=str(off_root), off_companion_rows=off["rows"],
        paper_chart=str(chart), paper_chart_sha256=hashlib.sha256(chart_text.encode()).hexdigest(),
        rows=accepted, comparison=comparison)


def report_text(result):
    lines=["# 3.8M LLaMa Decode：开启 packed INT8 MatMul 的六点对比", "",
      "## 结果范围", "",
      "- `BNCFU_INT8_MATMUL=1`：4096×256 W8A8 LM-head 使用 Python 预打包的 `bncfu-ternary3-v1`；KIVI Attention 的 BNCFU/Q2T/Q8 设置与 flag=0 对照相同。",
      "- 仿真前每点都进行 4096 项整数 head 校验；另独立解码 packed fixture 的全部系数并核验 ELF 中嵌入的原始模型元数据与 packed bytes。",
      "- 这是 synthetic-kernel estimator，不是完整模型权重自回归推理或精度评测；完整 FP32 等价为 `NOT_PROVEN`。", "",
      "## Decode 对比", "",
      "x 是 0-based 实际 attention position。吞吐从 500MHz 参考时钟换算。",
      "`group32 cycles = D.total - D.kv_quant*31/32`；是算术摊销，不是实测 32 步平均，也不是测得的 Fmax。", "",
      "|Length|Case|Position|paper tok/s|INT8-off tok/s|INT8-on tok/s|on/off Δ|on/paper Δ|raw cycles/token|KV-quant cycles/token|",
      "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in result["comparison"]:
        lines.append(f"|{r['length']}|{r['case']}|{r['position']}|{r['paper_tok_s']:.4f}|{r['off_tok_s']:.4f}|{r['on_tok_s']:.4f}|{r['on_vs_off_delta_percent']:+.2f}%|{r['on_vs_paper_delta_percent']:+.2f}%|{r['raw_decode_cycles']}|{r['kv_quant_cycles']}|")
    deltas=[x["on_vs_off_delta_percent"] for x in result["comparison"]]
    paper_deltas=[x["on_vs_paper_delta_percent"] for x in result["comparison"]]
    lines += ["", f"**相对 flag=0 的逐点吞吐变化：{min(deltas):+.2f}% 到 {max(deltas):+.2f}%。相对当前论文图值：{min(paper_deltas):+.2f}% 到 {max(paper_deltas):+.2f}%。**", "",
      "## 证据与限制", "",
      f"packed fixture 独立覆盖 {result['packed_fixture']['coefficients_independently_decoded']:,} 个合成 W8 系数、{result['packed_fixture']['ternary_digit_codes_checked']:,} 个 ternary plane code；六个 ELF 均含 strong Q8 override，且内嵌的原始 model metadata 和 fixture blob 分别与归档输入逐字节一致。模型 SHA256 `{result['model_sha256']}`。", "",
      f"flag=0 对照目录：`{result['off_companion']}`；该目录在比较前再次通过 raw Q8 六点严格验收。", "",
      "论文图从当前仓库 [3.8M Decode 面板](<../paper/Chart/llama_throughput.tex>) 读取并绑定 SHA256；仓库没有论文原始 merged CSV，也不能证明本次 RTL 与论文历史修订完全相同。", "",
      "整数量化 fixture 通过不证明实际模型权重已完整打包推理，也不证明 FP32 数值等价或准确率不变。", ""]
    return "\n".join(lines)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("off_run_dir", type=Path)
    p.add_argument("--report-out", type=Path, required=True)
    a=p.parse_args(argv)
    try:
        report=a.report_out.resolve()
        require(report.suffix==".md" and not report.exists(), "Report path must be a new, non-existing .md file")
        result=validate_run(a.run_dir, a.off_run_dir)
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("x") as f:f.write(report_text(result))
        print(f"PASS: {len(result['rows'])}/6 packed flag=1 points; integer fixture/ELF/log/source evidence strict")
        print(f"Report: {report}\nFixture: {result['packed_fixture']['format']}; {result['packed_fixture']['coefficients_independently_decoded']} coefficients independently decoded")
        for r in result["comparison"]:
            print(f"{r['position']:>3}: off {r['off_tok_s']:.4f}; on {r['on_tok_s']:.4f}; on/off {r['on_vs_off_delta_percent']:+.2f}%; paper {r['paper_tok_s']:.4f}; on/paper {r['on_vs_paper_delta_percent']:+.2f}%")
        print("WARNING: full FP32 equivalence NOT_PROVEN")
        return 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, IndexError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
