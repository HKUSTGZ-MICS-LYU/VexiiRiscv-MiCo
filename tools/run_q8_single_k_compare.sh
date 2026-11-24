#!/usr/bin/env bash
# Single-K INT8 MatMul comparison driver: Vicuna2 RVV vs BNCFU at one shape.
#
# What it wires
#   Both runs build and simulate sw/tests/q8_single_k_compare.c, one call to
#   MiCo_Q8_MatMul with M=8, N=8 and K=1024, raw signed INT8 W[N,K] semantics,
#   and one rdtime-delimited whole-API cycle count. Only the kernel behind
#   MiCo_Q8_MatMul differs:
#     Vicuna2  -> sw/MiCo-Lib/targets/rvv/qmatmul.c           (RVV kernel)
#     BNCFU    -> .../vexii_soc/bncfu/bitnet_cfu_q8_matmul.c  (packed W8 override,
#                 selected by BNCFU_INT8_MATMUL=1 + MICO_BNCFU_Q8_OVERRIDE)
#
# Paper SoC configuration: V256W128Q64
#   paper/Main.txt:296 defines the notation VaWbQc as "vector length = a bits,
#   dot-product width = b bits, quantization width = c bits", so
#     VLEN=256, BDOT_WIDTH(maclen)=128, QUANT_WIDTH=64,
#   plus reg-depth 5, qtype 1.5b, --bitnet-cfu-pipe, --bitnet-cfu-with-q2t,
#   --bitnet-cfu-with-q8, --bitnet-cfu-q8-compare-pipe, default sync RF.
#
#   Q is NOT the bus width: the CFU bus stays 64-bit because sim_soc_bncfu.sh
#   hardcodes --bitnet-cfu-bus-width 64. Two different 64s, kept separate here:
#     --bitnet-cfu-quant-width 64   (Q64: QUANT_WIDTH, 2 FP32/INT8 lanes per
#                                    32-bit Q8 response)
#     --bitnet-cfu-bus-width   64   (CFU TileLink data width)
#   docs/bncfu_quant_normalized_ppa.md:15 lists QUANT_WIDTH=128 for the separate
#   normalized-quant-lane PPA snapshot; that is a different design point. This
#   harness pins the paper end-to-end point, QUANT_WIDTH=64.
#   The Vicuna2 side is run with --vicuna2-vlen 256 and --vicuna2-mem-width 64
#   so its vector memory matches that 64-bit bus. This differs from the earlier
#   Vicuna2 baseline (VLEN=128, mem-width=32), so those older RVV cycle counts
#   are not directly comparable to this run.
#
# Weight format
#   BNCFU cannot consume raw INT8 W in its accelerated path: the override calls
#   bncfu_ternary3_packed_size/gemm (BNCFU_WITH_Q2=0, qtype 1.5b) with bits=8.
#   Six balanced ternary planes encode every signed INT8 value exactly
#   (w = sum(d[p]*3^p), d[p] in {-1,0,+1}, range +-364), and the official
#   packer is sw/MiCo-Lib/targets/vexii_soc/bncfu/weight_recode.py --qtype 1.5b.
#   The test carries a setup-only C implementation of that byte layout so the
#   harness needs no data files or generated header; --verify-packing proves it
#   is byte-identical to weight_recode.py (both qtypes, K=1024 and K=33).
#   No raw-INT8 scalar fallback exists in the override; BNCFU_INT8_MATMUL=0
#   silently selects MiCo-Lib/src/mico/qmatmul.c (plain scalar CPU), which the
#   optional third block measures for reference only.
#
# Timer
#   rdtime reads CLINT mtime, exactly one tick per clock. Both CSR counters need
#   Zicntr, i.e. MiCoSocSim --with-rdtime (PrivilegedPlugin withRdTime =
#   check("zicntr"), and the cycle counter is gated the same way). The Vicuna2
#   block passes --with-rdtime as its earlier baseline did. sim_soc_bncfu.sh
#   does NOT pass it, so the BNCFU block below adds --with-rdtime explicitly and
#   reproduces every other sim_soc_bncfu.sh flag. Without that flag the first
#   rdtime traps and nothing is measured.
#
# Safety
#   Nothing is executed unless --run is given. With no arguments this script
#   only prints the commands, each block marked NOT RUN, and exits 0.
#
# Usage
#   tools/run_q8_single_k_compare.sh                 # print both commands
#   tools/run_q8_single_k_compare.sh --run           # build + simulate both
#   tools/run_q8_single_k_compare.sh --verify-packing
#   tools/run_q8_single_k_compare.sh --help
#
# Environment
#   SBT            sbt command, default "sbt"
#                  e.g. SBT="conda run --no-capture-output -n mico_env sbt"
#   RISCV_PREFIX   cross prefix, default riscv64-unknown-elf
#   Q8_K           K, default 1024 (also passed as -DQ8_K)
#   Q8_OUT         output dir, default benchmark_results/q8_single_k_compare_<ts>
#   BNCFU_PIPE     default 1 (paper --bitnet-cfu-pipe)
#   BNCFU_RF_SYNC  default 1 (--bitnet-cfu-rf-sync); 0 selects rf-async, the
#                  PPA snapshot point in docs/bncfu_quant_normalized_ppa.md
#   BNCFU_CACHELESS default 0 keeps sim_soc_bncfu.sh's --fetch-l1/--lsu-l1;
#                  1 drops both to match the cacheless Vicuna2 run
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAIN="tests/q8_single_k_compare"
K="${Q8_K:-1024}"
RISCV_PREFIX="${RISCV_PREFIX:-riscv64-unknown-elf}"
SBT_CMD="${SBT:-sbt}"
BNCFU_PIPE="${BNCFU_PIPE:-1}"
BNCFU_RF_SYNC="${BNCFU_RF_SYNC:-1}"
BNCFU_CACHELESS="${BNCFU_CACHELESS:-0}"
OUT="${Q8_OUT:-$REPO_ROOT/benchmark_results/q8_single_k_compare_$(date +%Y%m%d_%H%M%S)}"

MODE=print
case "${1:-}" in
    --run) MODE=run ;;
    --verify-packing) MODE=verify-packing; shift ;;
    -h|--help) MODE=help ;;
    "") ;;
    *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
esac

usage() {
    awk 'NR > 1 && /^set -euo pipefail/ { exit }
         NR > 1 { sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
}

# ---------------------------------------------------------------- commands
VIC_BUILD=(make -C sw compile "MAIN=$MAIN" BUILD=build/q8_single_k_vicuna2
    TARGET=vexii_soc "OPT=rvv ref" SPRAM=1 RAM_SIZE=512K
    RVV_BACKEND=vicuna2 RVV_Q8_EEW_EQ_SEW=1
    MARCH=rv32im_zve32x_zicsr_zifencei MABI=ilp32
    "RISCV_PREFIX=$RISCV_PREFIX" "C_DEFINES=-DQ8_K=$K")
read -r -a SBT_ARGS <<<"$SBT_CMD"
VIC_ELF="$OUT/q8_single_k_compare_vicuna2.elf"
VIC_SIM=("${SBT_ARGS[@]}" "runMain vexiiriscv.soc.mico.MiCoSocSim --load-elf $VIC_ELF --mico-vicuna2 --vicuna2-vlen 256 --vicuna2-lane-width 32 --vicuna2-mem-width 64 --with-rvm --with-rdtime --ram-kbytes 512 --sparse-mem --sparse-mem-lat 4 --sparse-mem-delay 0 --timeout-cycles 200000000")

BNC_BUILD=(make -C sw compile "MAIN=$MAIN" BUILD=build/q8_single_k_bncfu
    TARGET=vexii_soc OPT=bncfu SPRAM=1 RAM_SIZE=512K
    MARCH=rv32imafc_zifencei "RISCV_PREFIX=$RISCV_PREFIX"
    VLEN=256 BNCFU_REG_DEPTH=5 BNCFU_QUANT_WIDTH=64 BNCFU_WITH_Q2=0
    BNCFU_INT8_MATMUL=1 BNCFU_Q8=1 "C_DEFINES=-DQ8_K=$K")
BNC_ELF="$OUT/q8_single_k_compare_bncfu.elf"

# Same flag set as sim_soc_bncfu.sh (bitnet section, then the CPU section),
# with --with-rdtime added because that script does not enable Zicntr.
BNC_SIM_ARGS=(--mico-bitnet-cfu --bitnet-cfu-qtype 1.5b
    --bitnet-cfu-len 256 --bitnet-cfu-width 128 --bitnet-cfu-quant-width 64
    --bitnet-cfu-reg-depth 5 --bitnet-cfu-bus-width 64
    --bitnet-cfu-with-q2t --bitnet-cfu-with-q8 --bitnet-cfu-q8-compare-pipe)
if [[ "$BNCFU_PIPE" == 1 ]]; then
    BNC_SIM_ARGS+=(--bitnet-cfu-pipe)
fi
if [[ "$BNCFU_RF_SYNC" == 1 ]]; then
    BNC_SIM_ARGS+=(--bitnet-cfu-rf-sync)
else
    BNC_SIM_ARGS+=(--bitnet-cfu-rf-async)
fi
BNC_SIM_ARGS+=(--with-rdtime --sparse-mem --sparse-mem-lat 4
    --with-rvc --with-rvf --with-rvm --decoders 2 --lanes 2
    --with-aligner-buffer --with-dispatcher-buffer --with-ras --with-btb
    --with-gshare --with-late-alu --regfile-async)
if [[ "$BNCFU_CACHELESS" != 1 ]]; then
    # sim_soc_bncfu.sh default: I-cache and D-cache on. BNCFU_CACHELESS=1
    # drops both so the pair is cacheless on both sides, like the Vicuna2 run.
    BNC_SIM_ARGS+=(--fetch-l1 --fetch-l1-ways 2 --lsu-l1 --lsu-l1-ways 2)
fi
BNC_SIM_ARGS+=(--allow-bypass-from 0 --div-radix 4 --timeout-cycles 200000000)
BNC_SIM=("${SBT_ARGS[@]}" "runMain vexiiriscv.soc.mico.MiCoSocSim --load-elf $BNC_ELF ${BNC_SIM_ARGS[*]}")

FB_BUILD=(make -C sw compile "MAIN=$MAIN" BUILD=build/q8_single_k_bncfu_raw
    TARGET=vexii_soc OPT=bncfu SPRAM=1 RAM_SIZE=512K
    MARCH=rv32imafc_zifencei "RISCV_PREFIX=$RISCV_PREFIX"
    VLEN=256 BNCFU_REG_DEPTH=5 BNCFU_QUANT_WIDTH=64 BNCFU_WITH_Q2=0
    BNCFU_INT8_MATMUL=0 BNCFU_Q8=1 "C_DEFINES=-DQ8_K=$K")
FB_ELF="$OUT/q8_single_k_compare_bncfu_raw.elf"
FB_SIM=("${SBT_ARGS[@]}" "runMain vexiiriscv.soc.mico.MiCoSocSim --load-elf $FB_ELF ${BNC_SIM_ARGS[*]}")

# ---------------------------------------------------------------- printing
# One shell word, quoted only when it contains a space. Every command is a
# real word array, so --run executes exactly what is printed.
print_word() {
    if [[ "$1" == *" "* ]]; then printf '%s' "\"$1\""; else printf '%s' "$1"; fi
}
print_cmd() {   # print_cmd <array-name>, wrapped with backslash continuations
    local -n words=$1
    local i n=${#words[@]}
    printf '  '; print_word "${words[0]}"
    for ((i = 1; i < n; i++)); do
        if (( i % 5 == 0 )); then
            printf ' \\\n      '; print_word "${words[i]}"
        else
            printf ' '; print_word "${words[i]}"
        fi
    done
    printf '\n'
}

print_blocks() {
    cat <<EOF
# Run from the repo root: $REPO_ROOT
# K=$K  M=8  N=8  output dir: $OUT

# ============================================================================
# 1/2  Vicuna2 RVV/Vicuna: whole-API MiCo_Q8_MatMul from targets/rvv/qmatmul.c
#      VLEN=256, lane=32, 64-bit vector memory, cacheless, sparse mem lat 4
#      (NOT RUN)
# ============================================================================
EOF
    printf '  mkdir -p %q\n' "$OUT"
    print_cmd VIC_BUILD
    printf '  cp sw/%s.elf %q\n' "$MAIN" "$VIC_ELF"
    print_cmd VIC_SIM
    printf '  # expect exactly: Q8_SINGLE_K M=8 K=%s N=8 cycles=<n> checksum=<hex> failures=0\n' "$K"
    printf '  #                 Q8_SINGLE_K PASS\n\n'

    cat <<EOF
# ============================================================================
# 2/2  BNCFU packed W8A8, paper qtype 1.5b (BNCFU_WITH_Q2=0 -> ternary3)
#      VLEN=256 maclen=128 quant-width=64 reg-depth=5 bus=64 pipe + q2t + q8
#      + q8-compare-pipe, sync RF. Flags = sim_soc_bncfu.sh plus --with-rdtime
#      (required for rdtime; the existing script does not pass it).
#      (NOT RUN)
# ============================================================================
EOF
    print_cmd BNC_BUILD
    printf '  cp sw/%s.elf %q\n' "$MAIN" "$BNC_ELF"
    print_cmd BNC_SIM
    printf '  # expect exactly: Q8_SINGLE_K M=8 K=%s N=8 cycles=<n> checksum=<hex> failures=0\n' "$K"
    printf '  #                 Q8_SINGLE_K PASS\n\n'

    cat <<EOF
# ============================================================================
# optional diagnostic  BNCFU_INT8_MATMUL=0: raw INT8 W, but MiCo_Q8_MatMul is
#      then the weak plain-scalar kernel in MiCo-Lib/src/mico/qmatmul.c (no
#      BNCFU acceleration). Use only to show the scalar reference time.
#      (NOT RUN)
# ============================================================================
EOF
    print_cmd FB_BUILD
    printf '  cp sw/%s.elf %q\n' "$MAIN" "$FB_ELF"
    print_cmd FB_SIM
    printf '\n# NOTHING ABOVE WAS RUN. Re-run with --run to execute 1/2 and 2/2.\n'
}

# ------------------------------------------------------------- packing check
verify_packing() {
    command -v gcc >/dev/null || { echo "gcc required" >&2; exit 2; }
    command -v python3 >/dev/null || { echo "python3 required" >&2; exit 2; }
    local tmp
    tmp="$(mktemp -d)"
    (
    trap 'rm -rf "$tmp"' EXIT
    cat >"$tmp/verify.c" <<'EOF'
#define main q8_single_k_compare_main
#include "tests/q8_single_k_compare.c"
#undef main
#include <stdio.h>
int main(void) {
    fill_inputs();
    q8_pack_weights();
    printf("W");
    for (unsigned i = 0; i < Q8_WEIGHTS; ++i) printf(" %d", (int)W[i]);
    printf("\nPACKED ");
    for (unsigned i = 0; i < Q8_PACKED_BYTES; ++i) printf("%02x", (unsigned)packed_W[i]);
    printf("\n");
    return 0;
}
EOF
    echo "Verifying the in-test BNCFU packer against weight_recode.py ..."
    for q2 in 0 1; do
        for k in 1024 33; do
            ( cd "$REPO_ROOT/sw" &&
              gcc -O1 -std=c11 -ffunction-sections -fdata-sections \
                  -Wl,--gc-sections -DBNCFU_INT8_MATMUL=1 \
                  -DMICO_BNCFU_Q8_OVERRIDE -DVLEN=256 "-DQ8_K=$k" \
                  "-DBNCFU_WITH_Q2=$q2" -I. -IMiCo-Lib/include \
                  "$tmp/verify.c" -o "$tmp/v_${q2}_${k}" ) || return 1
            "$tmp/v_${q2}_${k}" >"$tmp/o_${q2}_${k}.txt"
        done
    done
    python3 -B - "$tmp" "$REPO_ROOT" <<'PY'
import importlib.util, re, sys
from pathlib import Path
tmp, repo = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location(
    "weight_recode", repo / "sw/MiCo-Lib/targets/vexii_soc/bncfu/weight_recode.py")
wr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wr)
ok_all = True
for q2, qtype in ((0, "1.5b"), (1, "2b")):
    for k in (1024, 33):
        text = (tmp / f"o_{q2}_{k}.txt").read_text()
        w = list(map(int, re.search(r"^W((?: -?\d+)+)$", text, re.M).group(1).split()))
        packed = bytes.fromhex(re.search(r"^PACKED ([0-9a-f]+)$", text, re.M).group(1))
        weights = [w[r * k:(r + 1) * k] for r in range(8)]
        ref = wr.pack_weights(weights, 8, 256, qtype=qtype)
        dec = wr.unpack_weights(packed, 8, k, 8, 256, qtype=qtype)
        ok = ref == packed and dec == weights
        ok_all &= ok
        print(f"  qtype={qtype:4s} K={k:4d} bytes={len(packed):5d} "
              f"byte_identical={ref == packed} roundtrip_exact={dec == weights}")
print("  PACKING PASS" if ok_all else "  PACKING FAIL")
sys.exit(0 if ok_all else 1)
PY
    )
}

# ------------------------------------------------------------------- driver
case "$MODE" in
    help) usage ;;
    verify-packing) cd "$REPO_ROOT"; verify_packing ;;
    print) print_blocks ;;
    run)
        cd "$REPO_ROOT"
        mkdir -p "$OUT"
        echo "=== 1/2 Vicuna2 build ==="
        "${VIC_BUILD[@]}"
        cp "sw/$MAIN.elf" "$VIC_ELF"
        echo "=== 1/2 Vicuna2 simulate ==="
        "${VIC_SIM[@]}" 2>&1 | tee "$OUT/vicuna2.log"
        echo "=== 2/2 BNCFU build ==="
        "${BNC_BUILD[@]}"
        cp "sw/$MAIN.elf" "$BNC_ELF"
        echo "=== 2/2 BNCFU simulate ==="
        "${BNC_SIM[@]}" 2>&1 | tee "$OUT/bncfu.log"
        echo "=== results ==="
        grep -h '^Q8_SINGLE_K' "$OUT/vicuna2.log" "$OUT/bncfu.log" || true
        ;;
esac
