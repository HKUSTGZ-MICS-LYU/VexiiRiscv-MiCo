# Native Vicuna2 directed RTL regression

Run from the repository root:

```sh
python3 -m unittest discover -s tools/tests -p test_vicuna2_native.py -v
```

Requires local Verilator, make and a C++ compiler. The runner imports the S0
source boundary in `tools/vicuna2_sources.py`, snapshots the current working
sources into a temporary candidate lock, generates the actual dual-pipeline
configuration, and compiles the real RTL. It does not update the reviewed S0
source lock. Run the S0 lock verification separately for integration acceptance.
Verilator FIFO assertions and USERFATAL errors are enabled; unrelated upstream
lint warnings are retained but are not fatal. Build products are temporary unless
`VICUNA2_NATIVE_OUT=/absolute/new/output-directory` is set. Retained output includes
the isolated candidate lock/manifest, compile logs, binaries, and one run log per
seed. Use a new output directory for each run; the reviewed lock is never updated.
Every binary runs once with zero initialization and with randomized initialization
at seeds 1, 2 and 42 (`--x-initial unique --x-assign unique` and
`+verilator+rand+reset+2`). The testbench supplies clock edges during synchronous
reset; reset without a clock is not a valid synchronous-reset stimulus.

## Coverage

- Both synchronous and asynchronous reset modes.
- Full core: CSR sideband writes/readback; vsetvli VL result and vstart clear;
  accepted-ID ownership; unknown/duplicate commits; killed empty-result ID
  reuse; result payload stability under backpressure; vector immediate move,
  scalar extraction after RF drain; SEW32 unsigned divide; buffered result and
  in-flight divider reset.
- Optional RF output buffer plus timing-predictable write retries: explicitly
  observes a final RF write with no active ID or pending-register map and
  requires busy/rf_pending to remain asserted.
- Full-core memory: real vle32/vse32 through the native LSU/ELEM pipeline;
  RF scalar extraction and store-data checks; delayed ordered responses for
  every grant; single-beat load/store access faults followed by clean loads;
  scalar completion only after all memory responses have drained.
- Q8 data chain at VL=1,3,4,15,16: load8, signed widen16, widening MAC32,
  full-VLMAX reduction and scalar extraction. Architectural stores verify every
  element after load/widen/MAC, including zero tail lanes. Both explicit AVL
  and the compiler's original vector registers, vmv4r, temporary load-helper
  vsetvl restore, and keep-VL e8m1->e16m2 path run under both reset modes.
  Width transitions deliberately check both the first and final microchunk:
  extraction EEW must travel in the same packet/stage as operand data and flags.
  The prior unconditional input-EEW delay and adjacent-stage extraction selector
  partly compensated each other: changing only the selector restored the last
  chunk but corrupted the first. Both packet capture and extraction alignment
  are covered, including an input-handshake packet EEW consistency assertion.
  The VL3 fixture checks `[-128,1,127] dot [-127,1,-64] == 8129`, not the
  incorrectly truncated two-element sum 16257.
  Pass `+trace` to a built Q8 binary to inspect OBI, ALU, unpack and pack probes.
- Result unit: source completion before commit cannot be popped or exposed;
  LSU exception payload remains visible and stable while ready is low; occupied
  commit/source queues reset cleanly.
- LSU extension: single/last load response error reaches data and completion;
  clean following instruction clears sticky error; all write responses are
  required before store completion; final store error is retained; completion
  FIFO full holds the next completion; grant may stay high without request;
  killed suppressed loads/stores do not generate requests or source results.

## Architectural saturation feedback (S2)

- `vsadd[u]`/`vssub[u]` at SEW8/16/32 distinguish exact endpoints from actual
  clamps. `vsmul` uses all four VXRM modes, including positive/negative ties,
  near-minimum products and the unique `min * min` saturation case.
- `vnclip[u]` checks legal 16->8 and 32->16 results, all rounding modes, rounded
  endpoints with/without clamping, active masks, undisturbed tails, VL0/1/3,
  fractional destinations, source/destination register boundaries and m2 groups.
  Operands arrive through real loads; architectural stores verify destination
  RF values, including inactive sentinel lanes. Ordinary overflowing add/mul/
  shift and comparisons must not set vxsat.
- A distinct actual-event flag travels with existing FU result data/control/
  masks. The packer accumulates only consumed chunks and emits one event on
  committed instruction completion, including an early saturated chunk followed
  by a non-saturating final chunk. A saturated speculative no-store final chunk
  waits for commit/kill; non-saturating no-store completions do not wait.
- Tests cover delayed commit, kill, RF backpressure, output stability, duplicate
  events, invalid result metadata, both reset modes and randomized initial state.
  RF-buffer/TIMEPRED variants run the complete saturation core fixture. Unit tests
  cover all eight ALU and sixteen MUL buffer settings with mixed stalled streams,
  including alternating VMACC add/subtract polarity alongside VMUL/VSMUL.
- Actual-DUT `vsmul` testing exhausts all signed SEW8 operand pairs in every VXRM
  mode and adds SEW16/32 boundary/random operands: 279,496 comparisons per run.
- Directed checks exposed pre-existing data issues: fixed-RNU `vsmul` bias
  ignored VXRM; multiplier control could advance while physical registers
  stalled; narrow assembly lost half-chunks and early termination could suppress
  the final write; the generic multiplier used a following packet's accumulate
  polarity instead of its existing registered flag. Corrections reuse existing
  products, enables, flags and chunk indices; no tag mirror, new polarity register
  or second multiplier was added. Vendor DSP branches are unchanged.
- Generic SEW32 sizing operations that need a 64-bit intermediate reject without
  RF/CSR/OBI effects. Legal 32-bit single-width operations, vf2/vf4 extensions and
  VDIV remain enabled. No 64-bit datapath is claimed.

Host CSR sideband writes remain highest priority. Sticky vxsat survives vset and
VXRM-only updates and clears explicitly or on reset. Actual VCSR alias CSR
instructions are tested by the separate serialized host/CPU smoke; the native
wrapper intentionally does not accept host CSR instruction opcodes.

## Integration contract and limitations

The initial native host must send nonkill commit **after** accepted issue, not
in the same cycle. Host CsrService remains the only native CSR instruction
entry point. Serialize CSR changes against native activity as required by the
host. Native busy/active_ids/rf_pending do not replace host tracking of OBI
outstanding requests or buffered scalar results. The memory port is ordered,
single-port OBI; every grant, including stores, requires one response.

This is a directed regression, **not complete Zve32x compliance**. In particular:

- vstart is writable/readable state and vset clears it, but the execution start
  index, fault/restart element tracking, and ordinary vector-success clearing
  are not implemented by this patch.
- Fault-only-first VL adjustment and precise restart/trap semantics are not
  implemented. The LSU request-exception hooks remain unfinished; these tests
  check bus errors translated to load/store access-fault completion codes only.
- vxsat arithmetic feedback is implemented for the directed integer saturation
  operations above; this is not exhaustive coverage of every fixed-point opcode.
- Exhaustive general integer arithmetic, SEW8/16 divide, general mask/tail and
  segment/indexed/misaligned memory behavior, multiple ports, speculative scalar-
  result kill, and system-level host exception recovery are not established by
  these tests.
