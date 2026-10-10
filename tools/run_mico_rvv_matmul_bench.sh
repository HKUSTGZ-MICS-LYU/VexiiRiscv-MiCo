#!/usr/bin/env bash
set -euo pipefail

# Standalone MiCo-Lib RVV target benchmark on the Vexii SoC.
# It calls MiCo_Q8_MatMul directly and compares it with MiCo_Q8_MatMul_Ref.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

out="${1:-benchmark_results/mico_rvv_matmul_$(date +%Y%m%d_%H%M%S)}"
out="$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$out")"
build_dir="${MICO_RVV_BUILD:-$out/build}"
bench_onchip="${MICO_BENCH_ONCHIP:-0}"
bench_vram="${MICO_BENCH_VRAM:-0}"
with_l2="${MICO_WITH_L2:-0}"
mkdir -p "$(dirname "$out")"
mkdir "$out"  # Fresh experiment: never overwrite an old ELF or log.

if [[ "$bench_onchip" != 0 && "$bench_onchip" != 1 ]]; then
  echo "MICO_BENCH_ONCHIP must be 0 or 1" >&2
  exit 2
fi
if [[ "$bench_vram" != 0 && "$bench_vram" != 1 ]]; then
  echo "MICO_BENCH_VRAM must be 0 or 1" >&2
  exit 2
fi
if [[ "$bench_vram" == 1 && "$bench_onchip" == 1 ]]; then
  echo "MICO_BENCH_VRAM and MICO_BENCH_ONCHIP are mutually exclusive" >&2
  exit 2
fi
if [[ "$with_l2" != 0 && "$with_l2" != 1 ]]; then
  echo "MICO_WITH_L2 must be 0 or 1" >&2
  exit 2
fi

extra_cflags=''  # OPT='rvv ref' supplies reference and scalar-support flags.
if [[ "$bench_onchip" == 1 ]]; then
  extra_cflags+=' -DMICO_BENCH_ONCHIP'
fi
sim_l2_args=()
if [[ "$with_l2" == 1 ]]; then
  sim_l2_args+=(--l2-cache)
fi
sim_vram_args=()
if [[ "$bench_vram" == 1 ]]; then
  extra_cflags+=' -DMICO_BENCH_VRAM'
  sim_vram_args+=(--coral-rvv-vram)
fi

# The toolchain is installed outside the repository in the standard workspace
# setup; leave an existing toolchain earlier in PATH untouched.
if [[ -d /home/jzj/riscv/bin ]]; then
  export PATH="/home/jzj/riscv/bin:$PATH"
fi

# Use an absolute wrapper MAIN and independent BUILD; no shared sw ELF.
printf '#include "%s/sw/benchmarks/mico_rvv_matmul_bench.c"\n' "$repo_root" > "$out/mico_rvv_matmul_bench.c"
make -B -C sw compile \
  MAIN="$out/mico_rvv_matmul_bench" \
  TARGET=vexii_soc \
  MARCH=rv32im_zve32x_zicsr_zifencei \
  MABI=ilp32 \
  SPRAM=1 \
  BUILD="$build_dir" \
  OPT='rvv ref' \
  EXTRA_CFLAGS="$extra_cflags" \
  2>&1 | tee "$out/build.log"

sbt "runMain vexiiriscv.soc.mico.MiCoSocSim --load-elf $out/mico_rvv_matmul_bench.elf --with-coral-rvv-memory --with-rvm --with-rdtime --ram-kbytes 512 --sparse-mem --timeout-cycles 20000000 --sim-uart-baud 1000000 ${sim_l2_args[*]} ${sim_vram_args[*]}" \
  2>&1 | tee "$out/simulation.log"

python3 tools/check_mico_rvv_matmul_bench.py \
  "$out/simulation.log" \
  "$out/mico_rvv_matmul_bench.asm" \
  "$out/results.json"
