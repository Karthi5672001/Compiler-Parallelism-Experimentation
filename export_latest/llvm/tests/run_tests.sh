#!/usr/bin/env bash
# V5.4 LLVM pass correctness suite.
#
# Positive tests must emit a contract with the expected fields.
# Negative tests must emit nothing, or (unknown-call / conditional
# cases) only a contract that is not stronger than justified:
#   - unknown_calls=true cases must carry "unknown_calls": true
#   - conditional case must carry identical obligations if emitted
#
# Exit code 0 iff all checks pass.

set -u

HERE=$(dirname "$0")
COMPILER_DIR=$(dirname "$HERE")
ROOT=$(cd "$HERE/../.." && pwd)
source "$ROOT/scripts/llvm_env.sh"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

if [[ -z "${PLUGIN:-}" || ! -f "$PLUGIN" ]]; then
  echo "FAIL: plugin not found in $COMPILER_DIR (build it with scripts/build_llvm_plugin.sh)"
  exit 1
fi

failures=0

run_pass() {
  # $1 = cpp file, $2 = output json path
  local src="$1" out="$2"
  local ll="$TMP/$(basename "$src" .cpp).ll"
  "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fno-discard-value-names \
    -Xclang -disable-O0-optnone \
    -emit-llvm -S "$src" -o "$ll" 2>/dev/null || return 1
  INDIRECT_UPDATE_REQUIREMENTS_OUT="$out" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
    -passes=indirect-update "$ll" -disable-output 2>/dev/null
}

check_positive() {
  local name="$1" expect_index="$2"
  local extra="${3:-}" extra2="${4:-}"
  local out="$TMP/$name.json"
  rm -f "$out"
  if ! run_pass "$HERE/positive/$(basename $name).cpp" "$out"; then
    echo "FAIL: $name (IR generation/pass run failed)"; failures=$((failures+1)); return
  fi
  if [[ ! -f "$out" ]]; then
    echo "FAIL: $name (expected contract, none emitted)"; failures=$((failures+1)); return
  fi
  local ok=1
  grep -q '"kind": "indirect_update"' "$out" || ok=0
  grep -q '"reduction": "addition"' "$out" || ok=0
  grep -q '"semantics": "integer_modular"' "$out" || ok=0
  grep -q '"bounds": "required"' "$out" || ok=0
  grep -q '"conflict_free": "preferred"' "$out" || ok=0
  grep -q '"unknown_calls": false' "$out" || ok=0
  grep -q '"no_signed_wrap": false' "$out" || ok=0
  grep -q '"no_unsigned_wrap": false' "$out" || ok=0
  grep -q "\"$expect_index\"" "$out" || ok=0
  if [[ -n "$extra" ]]; then
    grep -q "$extra" "$out" || ok=0
  fi
  if [[ -n "$extra2" ]]; then
    grep -q "$extra2" "$out" || ok=0
  fi
  if [[ $ok -eq 1 ]]; then
    echo "PASS: $name"
  else
    echo "FAIL: $name (contract fields incorrect)"
    cat "$out"
    failures=$((failures+1))
  fi
}

check_negative_none() {
  local name="$1"
  local out="$TMP/$name.json"
  rm -f "$out"
  if ! run_pass "$HERE/negative/$name.cpp" "$out"; then
    echo "FAIL: $name (IR generation/pass run failed)"; failures=$((failures+1)); return
  fi
  # V5.17: the pass always emits one schema-valid document; refusal
  # is represented by an empty `regions` array.
  if [[ ! -f "$out" ]]; then
    echo "FAIL: $name (no contract document emitted)"
    failures=$((failures+1))
  elif grep -q '"regions": \[\]' "$out"; then
    echo "PASS: $name (empty regions document)"
  else
    echo "FAIL: $name (region emitted despite refusal)"
    cat "$out"
    failures=$((failures+1))
  fi
}

check_unknown_calls() {
  local name="$1"
  local out="$TMP/$name.json"
  rm -f "$out"
  if ! run_pass "$HERE/negative/$name.cpp" "$out"; then
    echo "FAIL: $name (IR generation/pass run failed)"; failures=$((failures+1)); return
  fi
  if [[ ! -f "$out" ]]; then
    echo "PASS: $name (no contract emitted)"
  elif grep -q '"unknown_calls": true' "$out"; then
    echo "PASS: $name (emitted only with unknown_calls=true)"
  else
    echo "FAIL: $name (emitted without unknown_calls=true)"
    cat "$out"
    failures=$((failures+1))
  fi
}

check_multi_region() {
  local name="$1"
  local out="$TMP/$name.json"
  rm -f "$out" "${out}"_region*
  if ! run_pass "$HERE/positive/$name.cpp" "$out"; then
    echo "FAIL: $name (IR generation/pass run failed)"; failures=$((failures+1)); return
  fi
  local ok=1
  [[ -f "$out" ]] || ok=0
  if [[ $ok -eq 1 ]]; then
    grep -q '"schemaVersion": 2' "$out" || ok=0
    grep -q '"producer": "llvm"' "$out" || ok=0
    grep -q '"regions": \[' "$out" || ok=0
    grep -q '"region_id": 1,' "$out" || ok=0
    grep -q '"outputs": \["A"\]' "$out" || ok=0
    grep -q '"region_id": 2,' "$out" || ok=0
    grep -q '"outputs": \["B"\]' "$out" || ok=0
    # Exactly one document; no per-region side files.
    local sidecar
    sidecar=$(find "$TMP" -maxdepth 1 \
      -name "$(basename "$out")_region*.json" -print -quit)
    [[ -z "$sidecar" ]] || ok=0
  fi
  if [[ $ok -eq 1 ]]; then
    echo "PASS: $name (2 regions, unified document)"
  else
    echo "FAIL: $name (multi-region emission incorrect)"
    [[ -f "$out" ]] && cat "$out"
    failures=$((failures+1))
  fi
}

check_multi_function() {
  local name="$1"
  local out="$TMP/$name.json"
  rm -f "$out"
  if ! run_pass "$HERE/positive/$name.cpp" "$out"; then
    echo "FAIL: $name (IR generation/pass run failed)"; failures=$((failures+1)); return
  fi
  local ok=1
  [[ -f "$out" ]] || ok=0
  if [[ $ok -eq 1 ]]; then
    grep -q '"schemaVersion": 2' "$out" || ok=0
    grep -q '"producer": "llvm"' "$out" || ok=0
    grep -q '"function": "fn_a"' "$out" || ok=0
    grep -q '"function": "fn_b"' "$out" || ok=0
    grep -q '"outputs": \["A"\]' "$out" || ok=0
    grep -q '"outputs": \["B"\]' "$out" || ok=0
    python3 - "$out" <<'PY' || ok=0
import json, sys
doc = json.load(open(sys.argv[1]))
regions = doc["regions"]
assert len(regions) == 2, regions
assert [r["region"]["function"] for r in regions] == ["fn_a", "fn_b"]
assert [r["region_id"] for r in regions] == [1, 2]
PY
  fi
  if [[ $ok -eq 1 ]]; then
    echo "PASS: $name (2 regions across functions, unified document)"
  else
    echo "FAIL: $name (multi-function emission incorrect)"
    [[ -f "$out" ]] && cat "$out"
    failures=$((failures+1))
  fi
}

check_conditional() {
  local name="$1"
  local out="$TMP/$name.json"
  rm -f "$out"
  if ! run_pass "$HERE/negative/$name.cpp" "$out"; then
    echo "FAIL: $name (IR generation/pass run failed)"; failures=$((failures+1)); return
  fi
  if [[ ! -f "$out" ]]; then
    echo "PASS: $name (no contract emitted)"
    return
  fi
  local ok=1
  grep -q '"bounds": "required"' "$out" || ok=0
  grep -q '"conflict_free": "preferred"' "$out" || ok=0
  grep -q '"reduction": "addition"' "$out" || ok=0
  grep -q '"semantics": "integer_modular"' "$out" || ok=0
  if [[ $ok -eq 1 ]]; then
    echo "PASS: $name (emitted with unchanged obligations)"
  else
    echo "FAIL: $name (emitted stronger/incorrect obligations)"
    cat "$out"
    failures=$((failures+1))
  fi
}

echo "== Positive tests =="
check_positive indirect_add index
check_positive indirect_add_cast index
check_positive indirect_add_variable_names idx
check_positive indirect_add_scaled_index index
check_positive sparse_axpy col
check_positive indirect_add_affine_index index '"kind": "affine"' '"scale": 2'
check_positive indirect_add_constant_trip index '"trip_count": 1024' '"window_size": 1024'
check_multi_region multi_region
check_multi_function multi_function

echo "== Disjoint alias test (restrict parameters, -O2 IR) =="
# -O2 is required here: at -O0 the parameters are copied through
# alloca slots and AA cannot see the noalias proof.
NOALIAS_LL="$TMP/noalias.ll"
NOALIAS_JSON="$TMP/noalias.json"
if "${CLANGXX:-$LLVM_BIN/clang++}" -O2 -fno-discard-value-names \
    -Xclang -disable-O0-optnone -emit-llvm -S \
    "$HERE/positive/indirect_add_noalias.cpp" -o "$NOALIAS_LL" 2>/dev/null \
  && INDIRECT_UPDATE_REQUIREMENTS_OUT="$NOALIAS_JSON" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
    -passes=indirect-update "$NOALIAS_LL" -disable-output 2>/dev/null \
  && grep -q '"index_output_alias": "proved_disjoint"' "$NOALIAS_JSON"; then
  echo "PASS: indirect_add_noalias (proved_disjoint via AA)"
else
  echo "FAIL: indirect_add_noalias (expected proved_disjoint alias)"
  cat "$NOALIAS_JSON" 2>/dev/null
  failures=$((failures+1))
fi

echo "== Negative tests =="
check_negative_none direct_index
check_negative_none straight_line_update
check_unknown_calls unknown_call
check_unknown_calls unknown_call_elsewhere
check_negative_none unsupported_reduction
check_conditional conditional_update
check_negative_none potentially_aliased
check_negative_none gep_aliased
check_negative_none overflow_nsw

# V7.0 embedded-metadata parity (LLVM side): the pass output module
# (not -disable-output) must carry the __semantic_leases_region_1
# global in the platform section, and the assembled object's SEML
# payload hash must match the sidecar region hash.
echo "== Embedded metadata test =="
EMB_SRC="$HERE/positive/indirect_add.cpp"
EMB_LL="$TMP/embedded.ll"
EMB_OPT_LL="$TMP/embedded_opt.ll"
EMB_OBJ="$TMP/embedded.o"
EMB_JSON="$TMP/embedded.json"
if "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fno-discard-value-names \
    -Xclang -disable-O0-optnone -emit-llvm -S "$EMB_SRC" -o "$EMB_LL" 2>/dev/null \
  && INDIRECT_UPDATE_REQUIREMENTS_OUT="$EMB_JSON" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
    -passes=indirect-update "$EMB_LL" -o "$EMB_OPT_LL" 2>/dev/null \
  && grep -q '__semantic_leases_region_1' "$EMB_OPT_LL" \
  && "${CLANGXX:-$LLVM_BIN/clang++}" -c "$EMB_OPT_LL" -o "$EMB_OBJ" 2>/dev/null \
  && python3 - "$EMB_JSON" "$EMB_OBJ" <<'PYEOF'
import json, struct, sys
sidecar = json.load(open(sys.argv[1]))
want = sidecar["regions"][0]["requirements_hash"]
data = open(sys.argv[2], "rb").read()
at = data.find(b"SEML")
if at < 0:
    sys.exit(1)
version, length = struct.unpack_from("<II", data, at + 4)
payload = json.loads(data[at + 12:at + 12 + length])
ok = (version == 1
      and payload["requirements_hash"] == want
      and payload["region_id"] == 1
      and payload["region"]["kind"] == "indirect_update")
sys.exit(0 if ok else 1)
PYEOF
then
  echo "PASS: embedded LLVM metadata (section record matches sidecar)"
else
  echo "FAIL: embedded LLVM metadata"
  failures=$((failures+1))
fi

if [[ $failures -eq 0 ]]; then
  echo "ALL LLVM PASS TESTS PASSED"
  exit 0
else
  echo "$failures LLVM PASS TEST(S) FAILED"
  exit 1
fi
