#!/usr/bin/env python3
"""Strictly validate a single 3.8M sw/llama2_perf_est.c run and derive tok/s.

The default acceptance contract requires the 3.8M model shape and unique model,
benchmark, sample, raw and profile records; failed/incomplete runs have no
published derived timing. Other model shapes require a different contract.

The estimator measures representative kernel samples and extrapolates, so the
throughput is `500 MHz / PREFILL_PER_TOKEN_PROFILE.total`. Decode uses the same
convention. TOTAL_ESTIMATE additionally contains decode work and must not be
used for the prefill throughput in the paper's efficiency table.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

FIELDS = ("total", "qmatmul", "quant", "fmatmul", "attention", "softmax",
          "rmsnorm", "rope", "kv_quant", "swiglu", "residual", "lm_head")
EXPECTED_3M_MODEL = {"dim": 256, "hidden_dim": 256, "n_layers": 6, "n_heads": 8,
                     "n_kv_heads": 8, "vocab_size": 4096, "seq_len": 256}
BENCHMARK_FIELDS = ("PREFILL_LEN", "DECODE_STEPS", "DECODE_CONTEXT_LEN",
                    "PREFILL_LM_HEADS", "PROFILE_REPEATS")
MODEL_RE = re.compile(r"(?m)^MODEL_CONFIG " +
                      r" ".join(rf"{f}=(?P<{f}>\d+)" for f in EXPECTED_3M_MODEL) + r"[ \t]*$")
BENCHMARK_RE = re.compile(r"(?m)^" +
                          r" ".join(rf"{f}=(?P<{f}>-?\d+)" for f in BENCHMARK_FIELDS) + r"[ \t]*$")
PROFILE_RE = re.compile(
    r"(?m)^(?P<name>PREFILL_PROFILE|PREFILL_PER_TOKEN_PROFILE|DECODE_PROFILE|"
    r"DECODE_PER_TOKEN_PROFILE|TOTAL_ESTIMATE) " +
    r" ".join(rf"{f}=(?P<{f}>\d+)" for f in FIELDS) + r"[ \t]*$")
RAW_RE = re.compile(
    r"(?m)^(?P<phase>PREFILL|DECODE)_RAW tokens=(?P<tokens>\d+) attention_pos=(?P<pos>\d+) "
    r"lm_heads=(?P<lm_heads>\d+) layer_count=(?P<layers>\d+) kv_quant_events=(?P<kv_events>\d+)[ \t]*$")
SAMPLE_RE = re.compile(
    r"(?m)^MATMUL_SAMPLE n=(?P<n>-?\d+) d=(?P<d>-?\d+) wq=(?P<wq>\d+) aq=(?P<aq>\d+) "
    r"total=(?P<total>\d+) qmatmul=(?P<qmatmul>\d+) quant=(?P<quant>\d+) fmatmul=(?P<fmatmul>\d+)[ \t]*$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ERROR_RE = re.compile(
    r"\[error\]|\bFAILURE\b|\bSimFailure\b|Simulation failed|Exception in thread|"
    r"Nonzero exit code returned|ELF did not reach pass/fail|UART FRAME ERROR", re.IGNORECASE)


def normalize(text):
    text = ANSI_RE.sub("", text)
    text = re.sub(r"(?m)^\[(?:info|warn|error|success)\] ?", "", text)
    # Remove the injected newline too: speed reports may split names or numbers.
    return re.sub(r"\[Info\]\s*Simulation speed\s*:[^\r\n]*(?:\r?\n)?", "", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--clock-hz", type=float, default=500e6,
                        help="Clock used for the paper's tok/s conversion (default 500 MHz)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.clock_hz) or args.clock_hz <= 0:
        parser.error("--clock-hz must be positive and finite")
    report = {"clock_hz": args.clock_hz, "runs": []}
    for log in args.logs:
        raw_text = ANSI_RE.sub("", log.read_text())
        text = normalize(raw_text)
        run = {"log": str(log), "profiles": {}, "raw": {}, "matmul_samples": []}
        profile_matches = list(PROFILE_RE.finditer(text))
        raw_matches = list(RAW_RE.finditer(text))
        sample_matches = list(SAMPLE_RE.finditer(text))
        model_matches = list(MODEL_RE.finditer(text))
        benchmark_matches = list(BENCHMARK_RE.finditer(text))
        run["model_config"] = ({f: int(model_matches[0].group(f)) for f in EXPECTED_3M_MODEL}
                               if len(model_matches) == 1 else {})
        run["benchmark_config"] = ({f: int(benchmark_matches[0].group(f)) for f in BENCHMARK_FIELDS}
                                   if len(benchmark_matches) == 1 else {})
        run["3m_model_metadata_valid"] = run["model_config"] == EXPECTED_3M_MODEL
        for match in profile_matches:
            run["profiles"][match.group("name")] = {f: int(match.group(f)) for f in FIELDS}
        for match in raw_matches:
            run["raw"][match.group("phase")] = {k: int(match.group(k)) for k in
                                                ("tokens", "pos", "lm_heads", "layers", "kv_events")}
        for match in sample_matches:
            run["matmul_samples"].append({k: int(match.group(k)) for k in
                                          ("n", "d", "wq", "aq", "total", "qmatmul", "quant", "fmatmul")})
        records = profile_matches + raw_matches + sample_matches + model_matches + benchmark_matches
        done = list(re.finditer(r"(?m)^\[Done\] Simulation done\b[^\r\n]*$", text))
        success = list(re.finditer(r"(?m)^Total time:[^\r\n]*$", text))
        # A previous completed run must not certify a later truncated run.
        ok = (len(done) == len(success) == 1 and
              len(re.findall(r"(?m)^\[success\] Total time:", raw_text)) == 1 and
              max((m.end() for m in records), default=0) < done[0].start() < success[0].start() and
              not text[success[0].end():].strip())
        run["simulation_completed_marker"] = ok
        run["contains_error"] = bool(ERROR_RE.search(raw_text))
        expected_profiles = {"PREFILL_PROFILE", "PREFILL_PER_TOKEN_PROFILE", "DECODE_PROFILE",
                             "DECODE_PER_TOKEN_PROFILE", "TOTAL_ESTIMATE"}
        complete = expected_profiles.issubset(run["profiles"]) and {"PREFILL", "DECODE"}.issubset(run["raw"])
        expected_samples = {(256, 256, 2, 8), (256, 4096, 8, 8)}
        samples = {(s["n"], s["d"], s["wq"], s["aq"]) for s in run["matmul_samples"]}
        run["profiles_complete"] = complete
        run["expected_3m_samples_present"] = expected_samples.issubset(samples)
        run["records_unique"] = (len(profile_matches) == len(run["profiles"]) and
                                 len(raw_matches) == len(run["raw"]) and len(samples) == len(sample_matches) and
                                 len(model_matches) <= 1 and len(benchmark_matches) <= 1)
        record_names = expected_profiles | {"PREFILL_RAW", "DECODE_RAW", "MATMUL_SAMPLE",
                                            "MODEL_CONFIG", "PREFILL_LEN"}
        record_count = len(re.findall(r"(?m)^(?:" + "|".join(sorted(record_names)) + r")\b", text))
        run["records_well_formed"] = record_count == len(records)
        positive = (complete and all(p["total"] > 0 for p in run["profiles"].values()) and
                    all(r["tokens"] > 0 and r["layers"] > 0 for r in run["raw"].values()) and
                    all(s["n"] > 0 and s["d"] > 0 and s["total"] > 0 for s in run["matmul_samples"]))
        run["positive_measurements"] = positive
        benchmark = run["benchmark_config"]
        metadata_consistent = bool(complete and run["3m_model_metadata_valid"] and benchmark and
            benchmark["PROFILE_REPEATS"] > 0 and
            run["raw"]["PREFILL"]["tokens"] == max(1, min(benchmark["PREFILL_LEN"], run["model_config"]["seq_len"])) and
            run["raw"]["DECODE"]["tokens"] == max(1, benchmark["DECODE_STEPS"]) and
            run["raw"]["PREFILL"]["lm_heads"] == max(0, benchmark["PREFILL_LM_HEADS"]) and
            run["raw"]["DECODE"]["lm_heads"] == run["raw"]["DECODE"]["tokens"] and
            all(r["layers"] == run["model_config"]["n_layers"] and r["pos"] < run["model_config"]["seq_len"]
                for r in run["raw"].values()))
        run["benchmark_metadata_consistent"] = metadata_consistent
        consistent = False
        if complete:
            profiles = run["profiles"]
            consistent = all(
                profiles[phase + "_PROFILE"][f] ==
                profiles[phase + "_PER_TOKEN_PROFILE"][f] * run["raw"][phase]["tokens"]
                for phase in ("PREFILL", "DECODE") for f in FIELDS)
            consistent = consistent and all(
                profiles["TOTAL_ESTIMATE"][f] == profiles["PREFILL_PROFILE"][f] + profiles["DECODE_PROFILE"][f]
                for f in FIELDS)
        run["extrapolation_consistent"] = consistent
        run["passed"] = (ok and not run["contains_error"] and complete and consistent and positive and
                         metadata_consistent and run["3m_model_metadata_valid"] and
                         run["expected_3m_samples_present"] and run["records_unique"] and run["records_well_formed"])
        # Publish derived timing only after all validation gates pass.
        if run["passed"]:
            per_token = run["profiles"]["PREFILL_PER_TOKEN_PROFILE"]["total"]
            run["prefill_tok_per_s"] = args.clock_hz / per_token
            run["prefill_seconds_per_token"] = per_token / args.clock_hz
            run["decode_tok_per_s"] = args.clock_hz / run["profiles"]["DECODE_PER_TOKEN_PROFILE"]["total"]
            run["prefill_total_cycles"] = run["profiles"]["PREFILL_PROFILE"]["total"]
        report["runs"].append(run)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text)
    return 0 if all(r["passed"] for r in report["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
