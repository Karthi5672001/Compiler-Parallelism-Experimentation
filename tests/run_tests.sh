#!/usr/bin/env bash
# Full regression suite for both frontends plus cross-frontend
# equivalence (FIX_PLAN stage 3/4 wiring).
#
# Requires:
#   - LLVM pass plugin built (scripts/build_llvm_plugin.sh)
#   - mlir/build/bin/semantic-leases-opt built
#
# Exit code 0 iff every suite passes.

set -u

HERE=$(dirname "$0")
ROOT=$(cd "$HERE/.." && pwd)
failed=0

if [[ -d "$ROOT/compiler/tests" ]]; then
  LLVM_TESTS="$ROOT/compiler/tests"
else
  LLVM_TESTS="$ROOT/llvm/tests"
fi

echo "== LLVM pass tests =="
bash "$LLVM_TESTS/run_tests.sh" || failed=1

echo "== MLIR pass tests =="
bash "$ROOT/mlir/tests/run_tests.sh" || failed=1

echo "== Cross-frontend equivalence =="
bash "$HERE/equivalence/run_tests.sh" || failed=1

echo "== End-to-end runtime (contracts -> leases) =="
bash "$HERE/end_to_end/run_tests.sh" || failed=1

exit $failed
