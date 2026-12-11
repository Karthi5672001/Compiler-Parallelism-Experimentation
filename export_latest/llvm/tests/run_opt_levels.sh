#!/usr/bin/env bash
# V5.4 Stage 2: optimisation robustness.
#
# Runs the pass on -O0/-O2/-O3 IR for the positive demo. Emission at
# every level is NOT required; the requirement is that any emitted
# contract never claims more than justified (fields checked).
# Prints a table; exits non-zero only on an unjustified contract.

set -u

HERE=$(dirname "$0")
COMPILER_DIR=$(dirname "$HERE")
ROOT=$(cd "$HERE/../.." && pwd)
source "$ROOT/scripts/llvm_env.sh"
if [[ -z "${PLUGIN:-}" ]]; then
  for ext in dylib so; do
    if [[ -f "$COMPILER_DIR/IndirectUpdatePass.$ext" ]]; then
      PLUGIN="$COMPILER_DIR/IndirectUpdatePass.$ext"
      break
    fi
  done
fi
SRC="$HERE/positive/indirect_add.cpp"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

if [[ ! -f "$PLUGIN" ]]; then
  echo "FAIL: plugin not found in $COMPILER_DIR (build it with scripts/build_llvm_plugin.sh)"
  exit 1
fi

echo "level,contract_emitted,requirements_correct,notes"
failures=0

for level in O0 O2 O3; do
  ll="$TMP/indirect_${level}.ll"
  out="$TMP/contract_${level}.json"
  rm -f "$out"
  "${CLANGXX:-$LLVM_BIN/clang++}" "-$level" -fno-discard-value-names \
    -Xclang -disable-O0-optnone \
    -emit-llvm -S "$SRC" -o "$ll" 2>/dev/null
  remark=$(INDIRECT_UPDATE_REQUIREMENTS_OUT="$out" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
    -passes=indirect-update "$ll" -disable-output 2>&1)
  if [[ -f "$out" ]]; then
    emitted=yes
    if grep -q '"bounds": "required"' "$out" \
       && grep -q '"reduction": "addition"' "$out" \
       && grep -q '"semantics": "integer_modular"' "$out" \
       && grep -q '"unknown_calls": false' "$out"; then
      correct=yes
    else
      correct=no
      failures=$((failures+1))
    fi
    echo "${level},${emitted},${correct},emitted contract checked"
  else
    echo "${level},no,${correct:-n/a},pass did not recognise optimised IR shape"
  fi
  unset correct
done

exit $failures
