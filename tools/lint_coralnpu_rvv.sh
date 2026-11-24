#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if ! command -v verilator >/dev/null 2>&1; then
  echo "error: verilator is required" >&2
  exit 1
fi

# Shared with CoralRvvCore.scala; paths are repository-root relative.
sources=()
while IFS= read -r source || [[ -n "$source" ]]; do
  [[ -z "$source" || "$source" == \#* ]] && continue
  sources+=("$repo_root/$source")
done < "$repo_root/src/main/resources/coralnpu/CoralRvvSources.f"

exec verilator \
  --lint-only \
  --language 1800-2017 \
  -Wno-fatal \
  --top-module CoralNpuRvvCoreWrapper \
  -DVLEN_128 \
  -I"$repo_root/ext/coralnpu/hdl/verilog/rvv/inc" \
  "${sources[@]}"
