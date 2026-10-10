# Coral RVV on Vexii MiCo

## Scope

The pinned `coralnpu` submodule supplies the native integer RVV backend.
Integration is RV32, one hart, M-mode, VLEN=128; it is a supported integer
subset, not full Zve32x conformance or floating-point vector support.

`TARGET=vexii_soc OPT=rvv` selects the production Q8 and packed low-bit MatMul
kernels while retaining the Vexii CRT and scalar floating-point operations.
Hardware reductions are selected with `MICO_RVV_HAS_REDUCTION=1`; do not
undefine compiler ISA feature macros. The Q8 output batch supports 1..4 dots.

Cacheless vector memory and coherent L1 with a real L2 home remain supported.
Noncoherent L1 is rejected unless explicit software maintenance is enabled:

- Hardware CLI: `--coral-rvv-software-cache-maintenance --lsu-l1 --with-rvZcbm`.
- Library build: `RVV_CACHE_MAINTENANCE=1` with Zicbom in `MARCH`.
- No MMU, coherent L1, LLC CBO, L2, Hub or private VRAM in this mode.
- This opt-in is a software ownership contract, not automatic hardware coherence.

Input handoff uses the Vexii-specific whole-L1 clean plus fences. Vector output
uses exclusively owned, aligned **and padded** 64-byte bounce storage: flush,
terminal native-store completion, invalidate, exact volatile scalar copy, free.
Never invalidate the user's output range: dirty neighbors may share its lines.
Maintenance, allocation and copying remain inside MatMul timing.

The terminal-store engine/native-idle drain and CPU response `sent` ownership
checks must remain intact. A host response or CPU fence alone is insufficient.

## Setup and correctness gates

Initialize pinned dependencies with `git submodule update --init --recursive`.
New commits made during local development must be pushed to each child repository
before publishing a parent gitlink; this checkout does not auto-push them.

Tools default to `/home/jzj/riscv/bin` and Conda environment `mico_env`; Python
entry points expose `--toolchain`, `--conda` and `--conda-env` overrides.
With that environment active:

```sh
python3 -B tools/run_coral_rvv_tests.py --suite all --out benchmark_results/rvv_correctness_new
python3 -B -m unittest tools.tests.test_parse_llama_perf_est
```

The runner uses fresh outputs and independent software MAIN/BUILD paths; select
`--suite rtl` or `--suite software` to run either half. Scala `App` simulations
are explicitly run: plain `sbt test` alone does not execute them.

The minimal RTL suite retains distinct boundaries, not sixteen standalone apps:

- Three specs: configuration gates, instruction masks/opcode table, exact native
  port/manifest ABI. DecodeCoverageSpec is merged into InstructionsSpec.
- ResponseOwnershipSim: exact unsent-uop windows and both ordinal-counter wraps.
- CpuSim: VS/CSR/precise traps, plus an independent dual-lane delayed scalar-ack
  scenario (formerly CachelessOrderingSim).
- BridgeSim: held response, reduction/scalar shapes, saturation and queue order.
- InstructionSetSim: integer operations/negative forms and seeded whole-register
  moves at VL=0/nonzero (formerly separate, value-unchecked WholeMoveSim).
- MemorySim: one compilation, separate protocol/forms simulations and resets;
  poison context, reverse responses, backpressure, masks/tails/fatal errors and
  exact strided/indexed/segmented request plans (formerly MemoryFormsSim).
- NativeMemorySim: actual backend memory, guards and terminal store completion.
  Sequential transfer/vset cases do **not** prove an in-flight context change.
- MemoryLocalSim: local-vs-word routing and window-edge/fallback behavior.
- VectorSramSim: physical CPU/vector ports, lane masks, metadata and held replies.

Software tests are four non-interchangeable gates: the single 26-call lowbit
matrix with independent INT64 oracle and all output guards on coherent L1/L2;
actual assembler/CPU memforms (including scalar stride register t1); coherent L1/L2 dirty neighbors and
eviction; and the noncoherent production maintenance positive/negative test below.
`--suite software` runs the first three, then the dedicated maintenance gate;
`--suite all` adds the RTL suite. The gate can also be invoked independently.
The matrix exposed a GCC-reordered Q8 byte load under e32/m4. The Vexii-only
software load helper now pins e8 adjacent to the load and restores entry VL/VTYPE;
math, cache/ordering hardware and BNCFU/ASIC tests are unchanged. Whole-register
nr8 seed also exposed `nf+1` overflow; the Coral-only bridge now widens nf before
adding (one line), covered by full nr8 memory and move readback. Extra CSR/config
instructions mean old benchmark cycles must not be claimed for this new binary.

Old custom-matmul smoke, native threshold/timing probes, instruction-latency
probes and aliases are not correctness regressions and have been removed. Their
original sources are locally archived under the test-cleanup experiment, not
maintained as alternative test entry points. Historical documents/measurements
are not the current command list. A useful optional native RTL lint remains:

```sh
bash tools/lint_coralnpu_rvv.sh
```

Standalone matmul and real-model application experiments live in `sw/benchmarks`,
not `sw/tests`, and do not replace these gates. Optional matmul commands:

```sh
bash tools/run_mico_rvv_matmul_bench.sh benchmark_results/matmul_new
MICO_BENCH_ONCHIP=1 bash tools/run_mico_rvv_matmul_bench.sh benchmark_results/matmul_onchip_new
MICO_BENCH_VRAM=1 MICO_WITH_L2=0 bash tools/run_mico_rvv_matmul_bench.sh benchmark_results/matmul_vram_new
```

Optional real-model application material is preserved separately as uncommitted
benchmark WIP, not part of the default regression or this test-only commit. No
checkpoint is deleted, converted, or newly claimed as RTL-validated here.

Create a fresh production-library dirty-cache gate:

```sh
python3 -B tools/run_coral_rvv_cache_gate.py --out benchmark_results/cache_gate_new
```

The positive control requires 8 calls, 775 checks, zero failures. The negative
control runs the same test with library maintenance disabled and must produce
numerical mismatches before the expected software-fail exit; UART faults,
traps, missing coverage and unrelated exceptions are rejected. The test itself
performs no cache maintenance. Sources, wrapper, ELF, commands and logs are
archived, and manifest-listed current/frozen source drift prevents publishing
acceptance. The manifest covers listed sources and native RTL, not the complete
Scala/SpinalHDL code-generation closure.

## Synthetic estimator

```sh
python3 -B tools/run_llama_perf_est_cache.py --out benchmark_results/perf_kivi_new --gate benchmark_results/cache_gate_new --backend rvv --kv-cache kivi --model sw/llama2/llama_3M_W2A8.bin
python3 -B tools/run_llama_perf_est_cache.py --out benchmark_results/perf_fp32_new --gate benchmark_results/cache_gate_new --backend rvv --kv-cache fp32 --model sw/llama2/llama_3M_W2A8.bin
```

`--backend both` also measures BNCFU on the matched CPU configuration.
`python3 -B tools/run_llama_perf_est_attention.py` is only an RVV/FP32 alias;
legacy `--resume`/`--attempt` replay requires that experiment's archived runner.
Output directories must be fresh. A source change requires a matching new gate.

The model is an external input, not added by these commits. The established
3M W2 artifact is 1,750,572 bytes, SHA256
`c5e0b8e7bb27685e40637df4953cdb33bde098daeecbf88aff06878392ff65ab`.
Use an available, appropriately licensed copy with `--model`; no model download
or accuracy claim is implied. The estimator checks the 256-dim/6-layer/4096-vocab
shape and synthesizes kernel data. This is not full-model token generation.

Integer MatMul is vectorized; activation quantization, dequantization, attention,
softmax, RMSNorm, RoPE, SwiGLU and residual work remain scalar. FP32 KV removes
KIVI compression, not weight quantization. Runtime markers/counters and zero
FP32 KV events are checked. 500 MHz is a hypothetical throughput conversion,
not demonstrated Fmax. Decode context 128 is a KV packing boundary, not an
average decode token. Attention includes softmax; profile counters overlap.

Existing accepted archives remain immutable. After source cleanup, validate
historical results with their independent checker's `--archives-only` option;
source drift does not invalidate frozen history. Do not reuse their cycle counts
as measurements of freshly refactored code without rerunning it.
