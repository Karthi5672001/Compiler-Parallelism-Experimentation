#!/usr/bin/env bash
# Plan P Phase 2 smoke: one-shot LLM (session agent) proposals
# through the same harness/verifier. Compare against Phase 0
# grids and Phase 1 policy chains.
set -u
cd "$(dirname "$0")/../.." || exit 99
export ROOT=$PWD
source scripts/llvm_env.sh
OUT=/tmp/agentic
mkdir -p "$OUT"
[[ -x "$OUT/agentic_harness" ]] || bash demo/agentic/run_phase0.sh >/dev/null 2>&1

python3 demo/agentic/llm_proposals.py "$OUT"
run_wl() {
  local wl=$1 contract=$2 n=$3 span=$4
  "$OUT/agentic_harness" --contract "$contract" \
      --proposals "$OUT/llm_$wl.json" --out "$OUT/llm_$wl.verdicts.jsonl" \
      --workload "$wl" --n "$n" --span "$span" --seed 424242
  echo "harness $wl rc=$?"
}
run_wl fp_zipf "$OUT/fp_indirect_add.json" 200000 8192
run_wl fp_cancel "$OUT/fp_indirect_add.json" 262144 64
run_wl int_dup "$OUT/indirect_add.json" 200000 8192
run_wl int_cf "$OUT/indirect_add.json" 200000 8192

echo "=== LLM SUMMARY ==="
python3 demo/agentic/summarize.py "$OUT"/llm_*.verdicts.jsonl
echo "SUMMARY_RC=$?"
