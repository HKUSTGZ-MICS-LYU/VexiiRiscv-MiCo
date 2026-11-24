#!/usr/bin/env bash
set -euo pipefail

EXTRA_ARGS="${GEN_SOC_EXTRA_ARGS:-} $*"

sbt "runMain vexiiriscv.soc.mico.MiCoSocGen \
    --with-rvc \
    --with-rvf \
    --with-rvm \
    --decoders 2 \
    --lanes 2 \
    --with-aligner-buffer \
    --with-dispatcher-buffer \
    --with-ras \
    --with-btb \
    --with-gshare \
    --with-late-alu \
    --regfile-async \
    --fetch-l1 \
    --fetch-l1-ways 2 \
    --lsu-l1 \
    --lsu-l1-ways 2 \
    --allow-bypass-from 0 \
    --div-radix 4 \
    ${EXTRA_ARGS}"
