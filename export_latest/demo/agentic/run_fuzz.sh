#!/usr/bin/env bash
# Plan P proposal fuzz tier (local gate; nightly workflow runs
# the same with --count 20000).
set -u
cd "$(dirname "$0")/../.." || exit 99
export ROOT=$PWD
source scripts/llvm_env.sh
OUT=/tmp/agentic
mkdir -p "$OUT"

bash scripts/build_llvm_plugin.sh > "$OUT/plugin_build.log" 2>&1
echo "PLUGIN_RC=$?"
for f in indirect_add fp_indirect_add; do
  clang++ -O0 -fno-discard-value-names -Xclang -disable-O0-optnone \
      -emit-llvm -S "compiler/tests/positive/$f.cpp" -o "$OUT/$f.ll" 2>/dev/null
  INDIRECT_UPDATE_REQUIREMENTS_OUT="$OUT/$f.json" \
    opt -load-pass-plugin="$PLUGIN" -passes=indirect-update \
    "$OUT/$f.ll" -disable-output 2>/dev/null
done

bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
    --semantic-leases-out="$OUT/agentic_contract.json" \
    -I semantic-leases-v5_16/include -O2 -fopenmp \
    -o "$OUT/agentic_harness" demo/agentic/agentic_harness.cpp \
    > "$OUT/harness_build.log" 2>&1
echo "HARNESS_BUILD_RC=$?"

python3 demo/agentic/fuzz_proposals.py "$OUT/agentic_harness" \
    "$OUT/fp_indirect_add.json" "$OUT/indirect_add.json" "$@"
