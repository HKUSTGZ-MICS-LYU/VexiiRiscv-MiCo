#!/usr/bin/env python3
"""Strictly validate one fresh six-corner, raw-Q8 3.8M Decode driver run.

This reads completed evidence only, then optionally creates ONE new report via
--report-out (exclusive-create); it never launches builds/simulators or edits
paper/source files. Q8 is hardware-enabled for KIVI attention; this verifies
BNCFU_INT8_MATMUL=0 specifically.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import bncfu_e2e_llama_benchmark as driver
import llama_decode_int8_validate as strict

MODEL = "llama3m_w2a8"
EXPECTED_PAPER = (47.5776, 40.6454, 42.0337, 36.5297, 37.6519, 33.1733)
CORNERS = tuple(f"l{n}_{case}" for n in (64, 128, 192) for case in ("best", "worst"))
POSITIONS = (32, 63, 96, 127, 160, 191)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return strict.read_json(path)


def paper_curve():
    path = TOOLS.parent / "paper/Chart/llama_throughput.tex"
    text = path.read_text()
    blocks = re.split(r"(?=\\nextgroupplot\[)", text)
    selected = [b for b in blocks if "title={3.8M Decode}" in b]
    require(len(selected) == 1, "Expected exactly one original 3.8M Decode chart panel")
    candidates = re.findall(r"\\addplot\+\[bdot_q_tkv,.*?coordinates\s*\{(.*?)\};", selected[0], re.S)
    require(len(candidates) == 1, "Expected exactly one original BNCFU+Quant+TKV curve")
    coordinates = re.findall(r"\((\d+),([-+0-9.eE]+)\)\s*\[", candidates[0])
    require(tuple(int(x) for x, _ in coordinates) == POSITIONS, "Paper Decode positions changed or are incomplete")
    values = tuple(float(y) for _, y in coordinates)
    require(values == EXPECTED_PAPER, "Hardcoded reference must be reviewed against the checked-in chart")
    return path, text, values


def expected_args(root):
    return dict(models=MODEL, no_quantized_weights=False, prefill_len=128, decode_steps=1,
        decode_context_len=128, prefill_lm_heads=1, profile_repeats=1, kv_group_size=32,
        case="legacy", benchmark_preset="standard_ablation", hardware_preset="ablation_large",
        only_hardware=["bncfu_256_quant64"], variants="kivi_bncfu", compare_mode="ablation",
        out_dir=str(root), extra_cflag=None, bncfu_int8_matmul=0, verify_q8_fixtures=True,
        force_build=True, force_sim=True, dry_run=False, keep_going=True)


def validate_run(root):
    root = Path(root).resolve()
    d = driver
    manifest = read_json(root / "manifest.json")
    args = manifest.get("args")
    require(type(args) is dict and args == expected_args(root), "Manifest command/config differs from requested raw-Q8 sweep")
    ns = argparse.Namespace(**args)
    cases = d.make_cases(ns)
    hws, variants = d.select_hardware(ns), d.select_variants(ns.variants)
    d.configure_int8_matmul(ns, hws, variants)
    require(ns.bncfu_int8_matmul == 0 and ns.verify_q8_fixtures, "Must keep packed INT8 off and scalar Q8 verification on")
    require([c.name for c in cases] == [MODEL], "Unexpected/missing model")
    require(len(hws) == len(variants) == 1, "Expected exactly one hardware and software path")
    hw, variant = hws[0], variants[0]
    canon = lambda x: json.loads(json.dumps(x))
    require(manifest.get("hardware") == [canon(asdict(hw))], "Manifest hardware identity mismatch")
    require(manifest.get("variants") == [canon(asdict(variant))], "Manifest software path mismatch")
    require(manifest.get("software_corners") == [canon(asdict(c)) for c in d.benchmark_corners(ns)],
            "Manifest six-corner sweep mismatch")
    require(manifest.get("models") == [dict(name=MODEL, bin_path=str(d.resolve_model_path(MODEL)), quantized_weights=True)],
            "Manifest raw W2A8 model identity mismatch")
    require(manifest.get("q8_weight_format") == "raw-int8" and manifest.get("fixture_exports") == [],
            "Packed W8 artifacts must not be used when INT8 MatMul is disabled")
    require(manifest.get("benchmark_scope") == "estimator-only" and manifest.get("model_file_format") == "raw-metadata",
            "Unexpected benchmark scope/model format")
    require(manifest.get("commands") == dict(script=str((TOOLS / "bncfu_e2e_llama_benchmark.py").resolve()), cwd=str(driver.REPO_ROOT)),
            "Unexpected benchmark driver identity")

    rows = read_json(root / "results.json")
    expected_keys = {(MODEL, corner, hw.name, variant.name, 0) for corner in CORNERS}
    actual_keys = [(r.get("model"), r.get("software_corner"), r.get("hardware"), r.get("variant"), r.get("bncfu_int8_matmul")) for r in rows]
    require(len(rows) == 6 and len(actual_keys) == len(set(actual_keys)) and set(actual_keys) == expected_keys,
            "Expected six unique, successful raw-INT8-MatMul result rows")
    model_case = cases[0]
    meta = strict.raw_model_metadata(model_case.bin_path.read_bytes(), strict.REAL_MODELS[MODEL])
    accepted = []
    for corner in d.benchmark_corners(ns):
        point = d.args_for_corner(ns, corner)
        name = d.artifact_variant_name(variant, point)
        elf = root / "elfs" / f"{MODEL}__{hw.name}__{name}.elf"
        log = root / "logs" / MODEL / hw.name / name / "sim.log"
        require(elf.is_file() and log.is_file() and log.resolve().is_relative_to(root) and elf.resolve().is_relative_to(root),
                f"Missing/out-of-run artifacts at {corner.name}")
        row = rows[actual_keys.index((MODEL, corner.name, hw.name, variant.name, 0))]
        require(row.get("build_rc") == row.get("sim_rc") == 0 and row.get("mismatch_or_assert") is False,
                f"Build/simulator/integer verification failed at {corner.name}")
        require(row.get("verify_q8_fixtures") is True and row.get("q8_fixture_verified") is True
                and row.get("q8_fixture_verify_samples") == 1 and row.get("q8_fixture_verify_elements") == 4096,
                f"Raw-head integer preflight not proved at {corner.name}")
        require(row.get("model_sha256") == strict.REAL_MODELS[MODEL]["sha256"]
                and row.get("q8_weight_format") == "raw-int8", f"Raw W8/model format mismatch at {corner.name}")

        build = read_json(elf.with_suffix(".elf.fixture.json"))
        signature = d.build_signature(model_case, hw, variant, root, point)
        require(build.get("signature") == signature and build.get("elf_sha256") == sha(elf),
                f"Build signature/ELF hash mismatch at {corner.name}")
        compiler = signature["compiler"]
        require(compiler.get("path") and Path(compiler["path"]).is_absolute()
                and sha(compiler["path"]) == compiler["sha256"], f"Build compiler identity mismatch at {corner.name}")
        require(signature["model_sha256"] == strict.REAL_MODELS[MODEL]["sha256"]
                and signature["make_vars"].get("BNCFU_INT8_MATMUL") == "0",
                f"Raw head flag/model make-input mismatch at {corner.name}")
        copied = Path(signature["make_vars"]["MAIN"] + ".c")
        require(copied.resolve().is_relative_to(root / "workspaces")
                and sha(copied) == sha(driver.SW / "llama2_perf_est.c"), f"Non-isolated/different source main at {corner.name}")
        symbols = strict.elf_symbols(elf.read_bytes())
        q8_symbol = symbols.get("MiCo_Q8_MatMul")
        require(q8_symbol is not None and q8_symbol[1] != "T", f"Packed strong Q8 override unexpectedly linked at {corner.name}")
        require(not any(n.startswith("llama_q8_fixture_blob") for n in symbols), f"Packed Q8 blob unexpectedly linked at {corner.name}")
        require(strict.elf_span(elf.read_bytes(), symbols, "llama_model_data", "llama_model_end")
                == model_case.bin_path.read_bytes(), f"Raw model bytes absent/mismatched in ELF at {corner.name}")

        sim = read_json(log.with_suffix(".log.fixture.json"))
        log_hash, elf_hash = sha(log), sha(elf)
        require(sim.get("log_sha256") == log_hash
                and sim.get("signature") == dict(elf_sha256=elf_hash, command=d.sim_command(hw, elf),
                                                  source_sha256=d.source_fingerprints("sim")),
                f"Simulator command/source/ELF/log binding mismatch at {corner.name}")
        point_json = strict.validate_log(log.read_text(), strict.REAL_MODELS[MODEL]["config"], 0,
            str(model_case.bin_path), strict.REAL_MODELS[MODEL]["sha256"], length=corner.decode_context_len,
            case=corner.case)
        expected_row = d.parse_log(model_case, hw, variant, point, log, 0, 0)
        for field, value in expected_row.items():
            require(row.get(field) == value, f"Driver result/log mismatch at {corner.name}: {field}")
        require(point_json["actual_decode_position"] == row["decode_attention_pos"], f"Attention position mismatch at {corner.name}")
        require(row["decode_kv_quant_events"] == 1
                and "-DMICO_LLAMA_KV_GROUP_SIZE=32" in signature["make_vars"]["EXTRA_CFLAGS"],
                f"Decode group/event mismatch at {corner.name}")
        metrics = point_json["metrics"]
        reference = EXPECTED_PAPER[POSITIONS.index(point_json["actual_decode_position"])]
        measured = metrics["decode_group32_amortized_tokens_per_second"]
        accepted.append(dict(length=corner.decode_context_len, case=corner.case,
            attention_position=point_json["actual_decode_position"], effective_kv_tokens=point_json["actual_decode_position"]+1,
            kv_events=1, raw_decode_cycles=metrics["decode_raw_cycles_per_token"],
            kv_quant_cycles_per_token=row["decode_per_token_kv_quant_cycles"],
            group32_cycles=metrics["decode_group32_amortized_cycles_per_token"],
            decode_group32_tokens_per_second=measured, decode_raw_tokens_per_second=metrics["decode_raw_tokens_per_second"],
            paper_decode_group32_tokens_per_second=reference, delta_percent=(measured/reference-1)*100,
            profile_sink=point_json["profile_sink"], fp32_equivalence="NOT_PROVEN",
            log_sha256=log_hash, elf_sha256=elf_hash, compiler=compiler))
    require([p["attention_position"] for p in accepted] == list(POSITIONS), "Position ordering mismatch")
    chart, chart_text, chart_values = paper_curve()
    return dict(status="PASS", scope="3.8M, raw INT8 weights/software MatMul; KIVI Q2T+Q8 hardware; estimator-only",
        packed_int8_matmul=0, q8_fixture_integer_preflight="PASS: head 4096/4096 exact scalar check for every point",
        full_fp32_equivalence="NOT_PROVEN; prior aggregate PROFILE_SINK drift unresolved",
        model_sha256=strict.REAL_MODELS[MODEL]["sha256"], model_bytes=strict.REAL_MODELS[MODEL]["bytes"],
        model_config=meta["config"], unique_tied_parameters=meta["unique_tied_parameters"],
        hardware=canon(asdict(hw)), software=canon(asdict(variant)), group_size=32,
        clock_hz=500_000_000, reference_is_measured_fmax=False, decode_amortization="D.total - D.kv_quant*31/32; arithmetic group32 estimate, not a measured 32-step average",
        paper_chart=str(chart), paper_chart_sha256=hashlib.sha256(chart_text.encode()).hexdigest(),
        paper_points=[dict(position=x, tok_s=y) for x,y in zip(POSITIONS,chart_values)],
        frozen_build_source_sha256=signature["source_sha256"], frozen_rtl_source_sha256=sim["signature"]["source_sha256"],
        rows=accepted)


def report_text(result):
    lines=["# 3.8M LLaMa Decode：关闭 packed INT8 MatMul 的六点复现检查", "",
      "## 结果范围", "",
      "- `BNCFU_INT8_MATMUL=0`：输出层 W8 使用原始权重/软件 Q8 MatMul；没有 Python packed W8 artifact 或强 packed Q8 符号。",
      "- KIVI Attention 的硬件仍启用 BNCFU、Q2T、Q8；这不是关闭 Q8 Attention 或关闭整颗 BNCFU。",
      "- synthetic-kernel estimator；不是完整模型权重自回归推理或准确率测试。INT8 head 整数检查逐元素通过，但完整 FP32 等价未证明。", "",
      "## Decode 对比", "",
      "x 是 0-based 实际 attention position，不是 length；吞吐均由 500MHz 参考频率换算。",
      "`group32 cycles = D.total - D.kv_quant*31/32`；是算术摊销，不是实测 32 步平均值。", "",
      "|Length|Case|Position|paper tok/s|measured group32 tok/s|Δ|raw tok/s|raw cycles/token|KV-quant cycles/token|",
      "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in result["rows"]:
        lines.append(f"|{r['length']}|{r['case']}|{r['attention_position']}|{r['paper_decode_group32_tokens_per_second']:.4f}|{r['decode_group32_tokens_per_second']:.4f}|{r['delta_percent']:+.2f}%|{r['decode_raw_tokens_per_second']:.4f}|{r['raw_decode_cycles']}|{r['kv_quant_cycles_per_token']}|")
    deltas=[r["delta_percent"] for r in result["rows"]]
    lines += ["", f"**相对论文图的绝对差异范围：{min(abs(x) for x in deltas):.2f}%–{max(abs(x) for x in deltas):.2f}%。** 这是对当前仓库图上数字的重新计时对照，不证明已恢复历史论文 RTL/source revision。", "",
      "## 位置级吞吐点", "", "```text", "position  paper       this run", ""]
    for r in result["rows"]:
        lines.append(f"{r['attention_position']:>8}  {r['paper_decode_group32_tokens_per_second']:>9.4f}  {r['decode_group32_tokens_per_second']:>9.4f}")
    lines += ["```", "", "## 证据与限制", "",
      f"六点日志/ELF 分别绑定原始模型、构建变量/flag、工具链、RTL 命令、仿真源指纹；模型 SHA256 `{result['model_sha256']}`。", "",
      "硬件估算设置的数值对齐不代表历史 RTL 完全相同。仓库中没有论文原始 merged CSV，比较目标从 [当前论文图](<../paper/Chart/llama_throughput.tex>) 逐点读取并绑定了 SHA256；图上四舍五入值会带来少量比较误差。", "",
      "**浮点 `PROFILE_SINK` 的 off/on 差异仍未解释，故完整 FP32 数值等价为 NOT_PROVEN。** 本报告只支持当前 flag0 路径的计时与整数 fixture 核验。", ""]
    return "\n".join(lines)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--report-out", type=Path, required=True, help="Create one new Markdown report; existing file is refused")
    a=p.parse_args(argv)
    try:
        root=a.run_dir.resolve(); report=a.report_out.resolve()
        require(report.suffix==".md" and not report.exists(), "Report path must be a new, non-existing .md file")
        result=validate_run(root)
        text=report_text(result)
        report.parent.mkdir(parents=True,exist_ok=True)
        with report.open("x") as f:f.write(text)
        print(f"PASS: {len(result['rows'])}/6 points; no failed/duplicate corner; source/model/ELF/log/flag/integer evidence strict")
        print(f"Report: {report}")
        print(f"Paper-chart SHA256: {result['paper_chart_sha256']}")
        for r in result["rows"]:
            print(f"{r['attention_position']:>3}: paper {r['paper_decode_group32_tokens_per_second']:.4f}; raw 500MHz {r['decode_group32_tokens_per_second']:.4f} tok/s; {r['delta_percent']:+.2f}%")
        print(f"WARNING: {result['full_fp32_equivalence']}")
        return 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, IndexError) as e:
        print(f"ERROR: {e}",file=sys.stderr)
        return 1

if __name__=="__main__":
    raise SystemExit(main())
