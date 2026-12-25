#!/usr/bin/env bash
# Plan P Phase 1: feedback-policy chains vs random-search
# baseline (K3 gate). Reuses Phase 0 contracts/harness build.
set -u
cd "$(dirname "$0")/../.." || exit 99
export ROOT=$PWD
source scripts/llvm_env.sh
OUT=/tmp/agentic
mkdir -p "$OUT"

if [[ ! -x "$OUT/agentic_harness" ]]; then
  bash scripts/build_llvm_plugin.sh > "$OUT/plugin_build.log" 2>&1
  # $PLUGIN is only discovered once the plugin file exists; re-source.
  source scripts/llvm_env.sh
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
fi

python3 demo/agentic/run_policy.py "$OUT"
