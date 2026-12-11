#!/usr/bin/env bash
# Stage 3 equivalence suite: each .cpp/.mlir pair must produce the same
# semantic contract after normalization (see normalize.py).
#
# Requires the LLVM plugin and the MLIR driver to be built.

set -u

HERE=$(dirname "$0")
ROOT=$(cd "$HERE/../.." && pwd)
source "$ROOT/scripts/llvm_env.sh"
MLIR_OPT="${SEMANTIC_LEASES_MLIR_OPT:-$ROOT/mlir/build/bin/semantic-leases-opt}"
NORMALIZE="$HERE/normalize.py"

if [[ -z "${PLUGIN:-}" || ! -f "$PLUGIN" ]]; then
  echo "FAIL: LLVM plugin not found (looked in ${LLVM_DIR:-compiler/ or llvm/})"
  echo "      build it with scripts/build_llvm_plugin.sh"
  exit 1
fi
if [[ ! -x "$MLIR_OPT" ]]; then
  echo "FAIL: semantic-leases-opt not found at $MLIR_OPT (build it first)"
  exit 1
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

failures=0

for name in direct scaled affine nested aliased unknown_call multi_function; do
  llvm_json="$TMP/$name.llvm.json"
  mlir_json="$TMP/$name.mlir.json"
  ll="$TMP/$name.ll"

  if ! "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fno-discard-value-names \
      -Xclang -disable-O0-optnone \
      -emit-llvm -S "$HERE/$name.cpp" -o "$ll" 2>/dev/null; then
    echo "FAIL: $name (LLVM IR generation failed)"
    failures=$((failures + 1))
    continue
  fi
  INDIRECT_UPDATE_REQUIREMENTS_OUT="$llvm_json" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
    -passes=indirect-update "$ll" -disable-output 2>/dev/null

  if ! env SEMANTIC_LEASES_MLIR_OUT="$mlir_json" "$MLIR_OPT" \
      "$HERE/$name.mlir" \
      -pass-pipeline='builtin.module(semantic-leases)' \
      -o /dev/null 2>/dev/null; then
    echo "FAIL: $name (MLIR pass failed)"
    failures=$((failures + 1))
    continue
  fi

  python3 "$NORMALIZE" "$llvm_json" "${llvm_json}_region*" \
    > "$TMP/$name.llvm.canon" || {
    echo "FAIL: $name (LLVM JSON normalization failed)"
    failures=$((failures + 1))
    continue
  }
  python3 "$NORMALIZE" "$mlir_json" > "$TMP/$name.mlir.canon" || {
    echo "FAIL: $name (MLIR JSON normalization failed)"
    failures=$((failures + 1))
    continue
  }

  if diff -u "$TMP/$name.llvm.canon" "$TMP/$name.mlir.canon" \
      > "$TMP/$name.diff"; then
    echo "PASS: $name"
  else
    echo "FAIL: $name (contracts differ)"
    cat "$TMP/$name.diff"
    failures=$((failures + 1))
  fi
done

# Randomized affine subscripts / trip counts (FIX_PLAN stage 3.3).
FUZZ_CASES=${EQUIVALENCE_FUZZ_CASES:-12}
echo "== Differential fuzz ($FUZZ_CASES cases) =="
if ! python3 "$HERE/fuzz_equivalence.py" \
    --llvm-bin "$LLVM_BIN" \
    --clangxx "${CLANGXX:-$LLVM_BIN/clang++}" \
    --opt "${OPT:-$LLVM_BIN/opt}" \
    --plugin "$PLUGIN" \
    --mlir-opt "$MLIR_OPT" \
    --cases "$FUZZ_CASES"; then
  failures=$((failures + 1))
fi

if [[ $failures -eq 0 ]]; then
  echo "ALL EQUIVALENCE TESTS PASSED"
  exit 0
fi
echo "$failures EQUIVALENCE TEST(S) FAILED"
exit 1
