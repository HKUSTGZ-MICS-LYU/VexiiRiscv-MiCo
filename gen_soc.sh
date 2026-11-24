#!/usr/bin/env bash
set -euo pipefail

EXTRA_ARGS="${GEN_SOC_EXTRA_ARGS:-} $*"

sbt "runMain vexiiriscv.soc.mico.MiCoSocGen \
    --with-rvc \
    --with-rvm \
    --with-late-alu \
    --allow-bypass-from 0 \
    --div-radix 4 \
    --lsu-l1 \
    --fetch-l1 \
    --with-btb \
    ${EXTRA_ARGS}"
