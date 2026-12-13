#!/usr/bin/env bash
# Plan P Phase 4: confirmation-holdout acceptance, split A/B
# generalisation, K3 re-measure in the enlarged space.
set -u
cd "$(dirname "$0")/../.." || exit 99
export ROOT=$PWD
source scripts/llvm_env.sh
OUT=/tmp/agentic
mkdir -p "$OUT"
# Always rebuild (harness timing changed to median-of-3).
bash demo/agentic/run_phase0.sh > "$OUT/phase0_rerun.log" 2>&1
echo "PHASE0_RERUN_RC=$?"
python3 demo/agentic/run_phase4.py "$OUT"
