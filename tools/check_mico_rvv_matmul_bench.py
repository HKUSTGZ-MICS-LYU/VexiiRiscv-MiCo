#!/usr/bin/env python3
"""Validate the standalone MiCo-Lib RVV matmul benchmark."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

EXPECTED = {(8, 8, 8), (8, 256, 8)}
CASE_RE = re.compile(
    r"MICO_RVV_MM case=(?P<case>\d+) M=(?P<m>\d+) K=(?P<k>\d+) N=(?P<n>\d+) "
    r"macs=(?P<macs>\d+) "
    r"reference_first_api_cycles=(?P<reference_first>\d+) "
    r"rvv_first_api_cycles=(?P<rvv_first>\d+) "
    r"reference_repeat_api_cycles=(?P<reference_repeat>\d+) "
    r"rvv_repeat_api_cycles=(?P<rvv_repeat>\d+) "
    r"speedup_num=(?P<speedup_num>\d+) speedup_den=(?P<speedup_den>\d+) "
    r"failures=(?P<failures>\d+)"
)


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(
            f"usage: {sys.argv[0]} SIMULATION_LOG MATMUL_ASM RESULTS_JSON"
        )

    log_path, asm_path, result_path = map(Path, sys.argv[1:])
    log = log_path.read_text(encoding="utf-8")
    asm = asm_path.read_text(encoding="utf-8")
    rows = []
    for match in CASE_RE.finditer(log):
        row = {key: int(value) for key, value in match.groupdict().items()}
        row["shape"] = [row.pop("m"), row.pop("k"), row.pop("n")]
        row["first_speedup"] = row["reference_first"] / row["rvv_first"]
        row["repeat_speedup"] = row["reference_repeat"] / row["rvv_repeat"]
        rows.append(row)

    if set(map(tuple, (row["shape"] for row in rows))) != EXPECTED:
        raise AssertionError(f"expected shapes {sorted(EXPECTED)}, got {rows}")
    if len(rows) != len(EXPECTED):
        raise AssertionError(f"expected {len(EXPECTED)} rows, got {len(rows)}")
    if any(row["failures"] != 0 for row in rows):
        raise AssertionError(f"functional failures: {rows}")
    if "MICO_RVV_MATMUL PASS" not in log:
        raise AssertionError("benchmark did not report MICO_RVV_MATMUL PASS")

    functions = re.findall(r"(?ms)^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=^[0-9a-f]+ <[^>]+>:\n|\Z)", asm)
    kernel_asm = "\n".join(body for name, body in functions
                           if name.startswith(("MiCo_Q8_MatMul", "mico_rvv_q8_", "mico_rvv_reduce_"))
                           and not name.startswith("MiCo_Q8_MatMul_Ref"))
    required = ("vle8.v", "vwcvt.x.x.v", "vwmacc.vv", "vredsum.vs")
    missing = [instruction for instruction in required if instruction not in kernel_asm]
    if missing:
        raise AssertionError(f"missing MiCo RVV instructions in assembly: {missing}")

    onchip = os.environ.get("MICO_BENCH_ONCHIP", "0") == "1"
    vram = os.environ.get("MICO_BENCH_VRAM", "0") == "1"
    with_l2 = os.environ.get("MICO_WITH_L2", "0") == "1"
    payload = {
        "mode": "mico_rvv_target",
        "kernel": "MiCo_Q8_MatMul",
        "reference": "MiCo_Q8_MatMul_Ref",
        "layout": "weights_NxK",
        "memory": "vram_128b" if vram else ("onchip_sram" if onchip else "sparse_ram"),
        "l2": with_l2,
        "rows": rows,
    }
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
