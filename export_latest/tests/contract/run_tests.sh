#!/bin/bash
# Contract-shape gate (Stage 5.1): both frontends must emit documents
# accepted by validate_contracts.py, including the empty-region case.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
source "$ROOT/scripts/llvm_env.sh"
MLIR_OPT="${SEMANTIC_LEASES_MLIR_OPT:-$ROOT/mlir/build/bin/semantic-leases-opt}"
VALIDATE="$ROOT/tests/validate_contracts.py"

if [[ -z "${LLVM_DIR:-}" || -z "${PLUGIN:-}" || ! -f "$PLUGIN" ]]; then
  echo "FAIL: LLVM plugin not found (looked in ${LLVM_DIR:-compiler/ or llvm/})"
  echo "      build it with scripts/build_llvm_plugin.sh"
  exit 1
fi
if [[ ! -x "$MLIR_OPT" ]]; then
  echo "FAIL: semantic-leases-opt not found at $MLIR_OPT"
  exit 1
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
failure=0

make_llvm() {
  local name="$1" source="$2" out="$3"
  local ll="$TMP/$name.ll"
  if ! "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fno-discard-value-names \
      -Xclang -disable-O0-optnone -emit-llvm -S "$source" -o "$ll" \
      2>/dev/null; then
    echo "FAIL: $name (LLVM IR generation)"
    return 1
  fi
  if ! INDIRECT_UPDATE_REQUIREMENTS_OUT="$out" \
      "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
      -passes=indirect-update "$ll" -disable-output 2>/dev/null; then
    echo "FAIL: $name (LLVM pass)"
    return 1
  fi
}

make_mlir() {
  local name="$1" source="$2" out="$3"
  if ! env SEMANTIC_LEASES_MLIR_OUT="$out" "$MLIR_OPT" "$source" \
      -pass-pipeline='builtin.module(semantic-leases)' \
      -o /dev/null 2>/dev/null; then
    echo "FAIL: $name (MLIR pass)"
    return 1
  fi
}

make_llvm direct "$LLVM_DIR/tests/positive/indirect_add.cpp" \
  "$TMP/llvm_direct.json" || failure=1
make_llvm empty "$LLVM_DIR/tests/negative/direct_index.cpp" \
  "$TMP/llvm_empty.json" || failure=1
make_llvm multi "$LLVM_DIR/tests/positive/multi_region.cpp" \
  "$TMP/llvm_multi.json" || failure=1
make_llvm ranked "$LLVM_DIR/tests/positive/ranked_indirect.cpp" \
  "$TMP/llvm_ranked.json" || failure=1
make_mlir direct "$ROOT/mlir/tests/indirect_update.mlir" \
  "$TMP/mlir_direct.json" || failure=1
make_mlir empty "$ROOT/mlir/tests/direct_index.mlir" \
  "$TMP/mlir_empty.json" || failure=1
make_mlir multi "$ROOT/mlir/tests/multi_function.mlir" \
  "$TMP/mlir_multi.json" || failure=1

if [[ $failure -eq 0 ]]; then
  python3 "$VALIDATE" \
    "$TMP/llvm_direct.json" "$TMP/llvm_empty.json" "$TMP/llvm_multi.json" \
    "$TMP/llvm_ranked.json" \
    "$TMP/mlir_direct.json" "$TMP/mlir_empty.json" "$TMP/mlir_multi.json" \
    || failure=1
fi

# Empty documents must be explicit, not absent.
for doc in "$TMP/llvm_empty.json" "$TMP/mlir_empty.json"; do
  if [[ ! -f "$doc" ]] || ! python3 - "$doc" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schemaVersion") == 2
assert doc.get("regions") == []
PY
  then
    echo "FAIL: empty contract shape ($doc)"
    failure=1
  fi
done

# Region identity must be deterministic across runs of the same module.
if [[ $failure -eq 0 ]]; then
  make_llvm direct2 "$LLVM_DIR/tests/positive/indirect_add.cpp" \
    "$TMP/llvm_direct2.json" || failure=1
  python3 - "$TMP/llvm_direct.json" "$TMP/llvm_direct2.json" <<'PY' || failure=1
import json, sys
a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
ha = [r["requirements_hash"] for r in a["regions"]]
hb = [r["requirements_hash"] for r in b["regions"]]
assert ha == hb, (ha, hb)
PY
fi

if [[ $failure -eq 0 ]]; then
  echo "ALL CONTRACT-SHAPE TESTS PASSED"
  exit 0
fi
echo "CONTRACT-SHAPE TESTS FAILED"
exit 1
