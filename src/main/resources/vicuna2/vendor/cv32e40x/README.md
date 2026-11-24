# Official CV32E40X support files

Repository: https://github.com/openhwgroup/cv32e40x

Pinned commit: `d952cd63bc1b4eb58cd893c28ef8283c781e345e`

All files here are byte-for-byte official source files, not reduced type stubs:

| Local file | Upstream path |
| --- | --- |
| [cv32e40x_pkg.sv](<cv32e40x_pkg.sv>) | `rtl/include/cv32e40x_pkg.sv` |
| [cv32e40x_ff_one.sv](<cv32e40x_ff_one.sv>) | `rtl/cv32e40x_ff_one.sv` |
| [cv32e40x_div.reference.sv](<cv32e40x_div.reference.sv>) | `rtl/cv32e40x_div.sv` |
| [LICENSE](<LICENSE>) | `LICENSE` (Solderpad Hardware License 0.51) |

The reference divider is retained only for provenance/comparison and is **not**
compiled. The existing Vicuna divider is an adapted older CV32E40X divider and
remains the implementation. Its required package members are compatible:
`DIV_DIVU=00`, `DIV_DIV=01`, `DIV_REMU=10`, `DIV_REM=11` and the two-bit states
`DIV_IDLE`, `DIV_DIVIDE`, `DIV_DUMMY`, `DIV_FINISH`. The original `ff_one` module
has the matching 32-bit input, five-bit index and no-ones flag used by Vicuna's
CLZ adapter. Different package enum types require an explicit native cast.

All source hashes, including the noncompiled reference and license, are pinned
in [the source lock](<../../sources.lock.json>). No network is needed to build.
