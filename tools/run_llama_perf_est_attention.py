#!/usr/bin/env python3
"""Compatibility entry for fresh RVV FP32-KV estimator experiments.

Uses run_llama_perf_est_cache.py --backend rvv --kv-cache fp32, with no old
baseline-directory dependency. Legacy experiment replay/resume must use that
experiment's archived runner; --resume and --attempt are not supported here.
"""
import os
from pathlib import Path
import sys


def main():
    runner = Path(__file__).with_name("run_llama_perf_est_cache.py")
    # Append fixed mode last so forwarded options cannot change this alias.
    os.execv(sys.executable, [sys.executable, "-B", str(runner), *sys.argv[1:],
                             "--backend", "rvv", "--kv-cache", "fp32"])


if __name__ == "__main__":
    main()
