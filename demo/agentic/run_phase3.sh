#!/usr/bin/env bash
# Plan P Phase 3: fused vs unfused dual-output execution under
# the verifier (one shared pipeline vs two). Gate: fused total
# (pipeline+execute) < unfused total at equal tolerances, with
# 0 oracle violations.
set -u
cd "$(dirname "$0")/../.." || exit 99
export ROOT=$PWD
source scripts/llvm_env.sh
OUT=/tmp/agentic
mkdir -p "$OUT"

bash scripts/build_llvm_plugin.sh > "$OUT/plugin_build.log" 2>&1
# $PLUGIN is only discovered once the plugin file exists; re-source.
source scripts/llvm_env.sh
clang++ -O0 -fno-discard-value-names -Xclang -disable-O0-optnone \
    -emit-llvm -S "compiler/tests/positive/fp_indirect_add.cpp" \
    -o "$OUT/fp_indirect_add.ll" 2>/dev/null
INDIRECT_UPDATE_REQUIREMENTS_OUT="$OUT/fp_indirect_add.json" \
  opt -load-pass-plugin="$PLUGIN" -passes=indirect-update \
  "$OUT/fp_indirect_add.ll" -disable-output 2>/dev/null

bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
    --semantic-leases-out="$OUT/agentic_contract.json" \
    -I semantic-leases-v5_16/include -O2 -fopenmp \
    -o "$OUT/agentic_harness" demo/agentic/agentic_harness.cpp \
    > "$OUT/harness_build.log" 2>&1
echo "HARNESS_BUILD_RC=$?"
tail -2 "$OUT/harness_build.log"

python3 demo/agentic/mutator.py "$OUT"
"$OUT/agentic_harness" --contract "$OUT/fp_indirect_add.json" \
    --proposals "$OUT/dual_fp.json" --out "$OUT/dual_fp.verdicts.jsonl" \
    --workload dual_fp --n 200000 --span 8192 --seed 424242
echo "HARNESS_RC=$?"

python3 demo/agentic/summarize.py "$OUT/dual_fp.verdicts.jsonl"
echo "SUMMARY_RC=$?"
python3 - "$OUT/dual_fp.verdicts.jsonl" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
acc = {r["proposal_index"]: r for r in rows if r["verdict"] == "ACCEPTED"}
def ms(i):
    r = acc.get(i)
    return r["ms"] if r else float("inf")
print(f"unfused cpu total_ms={ms(1):.2f} fused cpu total_ms={ms(2):.2f} "
      f"ratio={ms(2)/ms(1) if ms(1) != float('inf') else 0:.3f}")
print(f"unfused nvptx total_ms={ms(4):.2f} fused nvptx total_ms={ms(5):.2f} "
      f"ratio={ms(5)/ms(4) if ms(4) != float('inf') else 0:.3f}")
PYEOF
