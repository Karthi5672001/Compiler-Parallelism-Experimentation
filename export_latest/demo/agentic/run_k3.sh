#!/usr/bin/env bash
# Plan P K3 re-test in the enlarged (Phase 3b) proposal space.
set -u
cd "$(dirname "$0")/../.." || exit 99
export ROOT=$PWD
source scripts/llvm_env.sh
OUT=/tmp/agentic
mkdir -p "$OUT"
if [[ ! -x "$OUT/agentic_harness" || ! -f "$OUT/fp_indirect_add.json" ]]; then
  bash demo/agentic/run_phase0.sh > "$OUT/phase0_rerun.log" 2>&1
  echo "PHASE0_RERUN_RC=$?"
fi
python3 demo/agentic/run_k3.py "$OUT"
