# MiCo VPU: posted loads and slice dependencies

This is `--mico-vpu`, not the BitNet CFU. The default remains two registers,
blocking LOAD, one active vector, no chaining. The ordinary VDOT and LOAD
encodings have not changed. `--mico-vpu-regs` selects 2/4/8/16/32 banks;
software must not use a bank outside that range or a mismatched VLEN. The
hardware uses the low bits of the raw register IDs, not an illegal-op trap.

| Option | Effect |
| --- | --- |
| `--mico-vpu-async-load` | Acknowledge LOAD when accepted. Only one pending load; serialize later commands until complete. |
| `--mico-vpu-scoreboard` | Posted loads, two tagged slots. WAW waits; VDOT may read registers not being fetched. |
| `--mico-vpu-chaining` | Posted loads, per-beat RAW readiness. A dependent VDOT can use a complete MAC slice before the whole register arrives. One slot unless combined with scoreboard. |
| `--mico-vpu-pipe` | Register extract-to-MAC operands. A bubble preserves the running sum. |

Example: `--mico-vpu --mico-vpu-bus-width 64 --mico-vpu-len 512
--mico-vpu-width 128 --mico-vpu-regs 4 --mico-vpu-scoreboard --mico-vpu-chaining`.
Use `--mico-vpu-pipe` independently when comparing timing with the same ELF.

Each GET is one beat. A single requester advances its address only on A.fire.
The source ID is `slot * (VLEN / dataWidth) + beat`; the TileLink fiber reserves
all IDs via `pendingSize`. The response tag selects both the destination and
the beat. Each slot clears its received bitmap on allocation and is released
only after all its D beats. There is no same-cycle D-to-MAC bypass. Slice
readiness accounts for both operands and the packed RHS cursor. With a MAC as
wide as VLEN a symmetric dot needs all beats: no partial consumption is possible.

The CPU still sees in-order replies on the Vexii `CfuPlugin` Flow. A computing
DOT holds its sources until the response, blocking newer writes; already issued
loads continue. CONFIG drains the requester before changing precision. Use it
as a drain if manually issuing posted loads that will not be fully consumed.
No load fault recovery, speculation, CPU cache snooping or new memory fence is
added. Use accessible, beat-aligned stable memory and the existing software
cache maintenance before publishing CPU data. Scalar return values and precision
cursor semantics are independent of load latency and D response order.

The corresponding MiCo-python `deploy/vexii/rtl` directory supplies a direct
out-of-order responder, an instrumented MiCoSoc harness and an OOC generator.
