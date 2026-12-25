#!/usr/bin/env bash
# Plan P Phase 0: build harness, generate contracts, run the
# scripted-mutator proposal grids through the real pipeline/
# executors, and summarise verdicts. Oracle violations gate.
set -u
cd "$(dirname "$0")/../.." || exit 99
export ROOT=$PWD
source scripts/llvm_env.sh
OUT=/tmp/agentic
mkdir -p "$OUT"

bash scripts/build_llvm_plugin.sh > "$OUT/plugin_build.log" 2>&1
echo "PLUGIN_RC=$?"
# $PLUGIN is only discovered by llvm_env.sh once the plugin file
# exists (fresh checkouts: it does not yet); re-source after build.
source scripts/llvm_env.sh

for f in indirect_add fp_indirect_add; do
  clang++ -O0 -fno-discard-value-names -Xclang -disable-O0-optnone \
      -emit-llvm -S "compiler/tests/positive/$f.cpp" -o "$OUT/$f.ll" 2>/dev/null
  INDIRECT_UPDATE_REQUIREMENTS_OUT="$OUT/$f.json" \
    opt -load-pass-plugin="$PLUGIN" -passes=indirect-update \
    "$OUT/$f.ll" -disable-output 2>/dev/null
  echo "contract $f rc=$? -> $OUT/$f.json"
done

bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
    --semantic-leases-out="$OUT/agentic_contract.json" \
    -I semantic-leases-v5_16/include -O2 -fopenmp \
    -o "$OUT/agentic_harness" demo/agentic/agentic_harness.cpp \
    > "$OUT/harness_build.log" 2>&1
echo "HARNESS_BUILD_RC=$?"
tail -2 "$OUT/harness_build.log"

python3 demo/agentic/mutator.py "$OUT"

run_wl() {
  local wl=$1 contract=$2 n=$3 span=$4
  "$OUT/agentic_harness" --contract "$contract" \
      --proposals "$OUT/$wl.json" --out "$OUT/$wl.verdicts.jsonl" \
      --workload "$wl" --n "$n" --span "$span" --seed 424242
  echo "harness $wl rc=$?"
}

run_wl fp_uniform "$OUT/fp_indirect_add.json" 200000 8192
run_wl fp_zipf    "$OUT/fp_indirect_add.json" 200000 8192
run_wl fp_cancel  "$OUT/fp_indirect_add.json" 262144 64
run_wl int_cf     "$OUT/indirect_add.json"    200000 8192
run_wl int_dup    "$OUT/indirect_add.json"    200000 8192

echo "=== SUMMARY ==="
python3 demo/agentic/summarize.py "$OUT"/*.verdicts.jsonl
echo "SUMMARY_RC=$?"
