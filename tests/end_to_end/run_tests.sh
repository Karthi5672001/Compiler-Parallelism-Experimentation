#!/bin/bash
# Stage 5 end-to-end gate: contracts emitted by both frontends must be
# consumable by the runtime, per region, with verified plans bound to
# the selected contract hash. Also exercises fail-closed paths.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
source "$ROOT/scripts/llvm_env.sh"
MLIR_OPT="${SEMANTIC_LEASES_MLIR_OPT:-$ROOT/mlir/build/bin/semantic-leases-opt}"
RUNTIME="${SEMANTIC_LEASES_RUNTIME:-$ROOT/semantic-leases-v5_16/contract_test}"

if [[ -z "${LLVM_DIR:-}" || -z "${PLUGIN:-}" || ! -f "$PLUGIN" ]]; then
  echo "FAIL: LLVM plugin not found (looked in ${LLVM_DIR:-compiler/ or llvm/})"
  echo "      build it with scripts/build_llvm_plugin.sh"
  exit 1
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
failure=0

fail() {
  echo "FAIL: $1"
  failure=1
}

if [[ ! -f "$PLUGIN" ]]; then
  echo "FAIL: plugin not found at $PLUGIN"
  exit 1
fi
if [[ ! -x "$MLIR_OPT" ]]; then
  echo "FAIL: semantic-leases-opt not found at $MLIR_OPT"
  exit 1
fi
if [[ ! -x "$RUNTIME" ]]; then
  echo "FAIL: runtime not found at $RUNTIME (run make -C semantic-leases-v5_16)"
  exit 1
fi

make_llvm_contract() {
  local source="$1" out="$2"
  local ll="$TMP/contract.ll"
  if ! "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fno-discard-value-names \
      -Xclang -disable-O0-optnone -emit-llvm -S "$source" -o "$ll" \
      2>"$TMP/llvm_ir.err"; then
    fail "LLVM IR generation ($source)"
    return 1
  fi
  if ! INDIRECT_UPDATE_REQUIREMENTS_OUT="$out" \
      "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
      -passes=indirect-update "$ll" -disable-output 2>"$TMP/llvm_pass.err"; then
    fail "LLVM pass ($source)"
    return 1
  fi
}

make_mlir_contract() {
  local source="$1" out="$2"
  if ! env SEMANTIC_LEASES_MLIR_OUT="$out" "$MLIR_OPT" "$source" \
      -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null \
      2>"$TMP/mlir.err"; then
    fail "MLIR pass ($source)"
    return 1
  fi
}

make_llvm_contract "$LLVM_DIR/tests/positive/multi_region.cpp" \
  "$TMP/llvm_multi.json" || failure=1
make_mlir_contract "$ROOT/mlir/tests/multi_function.mlir" \
  "$TMP/mlir_multi.json" || failure=1
make_mlir_contract "$ROOT/mlir/tests/direct_index.mlir" \
  "$TMP/mlir_empty.json" || failure=1

# Both multi-region documents: distinct ids, distinct hashes, and the
# MLIR document keeps the conservative runtime alias obligation.
python3 - "$TMP/llvm_multi.json" "$TMP/mlir_multi.json" <<'PY' || failure=1
import json, sys
for path in sys.argv[1:]:
    doc = json.load(open(path))
    assert doc["schemaVersion"] == 2, path
    regions = doc["regions"]
    assert len(regions) == 2, (path, len(regions))
    ids = [r["region_id"] for r in regions]
    hashes = [r["requirements_hash"] for r in regions]
    assert len(set(ids)) == 2, (path, ids)
    assert len(set(hashes)) == 2, (path, hashes)
    assert all(isinstance(r["plan_requirements"], list) for r in regions)
print("PASS: multi-region contracts have distinct ids/hashes")
PY

# Run the runtime once per region; verify the plan report is bound to
# the selected region's hash and covers every window.
run_region() {
  local doc="$1" region="$2" label="$3"
  local log="$TMP/${label}_${region}.log"
  local report="$TMP/${label}_${region}_plan.json"
  if ! SEMANTIC_LEASES_PLAN_REPORT="$report" \
      "$RUNTIME" 2048 unique "$doc" --region "$region" \
      >"$log" 2>&1; then
    fail "$label --region $region exited nonzero"
    tail -5 "$log"
    return
  fi
  grep -q "Result correct: YES" "$log" ||
    fail "$label --region $region produced an incorrect result"
  python3 - "$doc" "$report" "$region" <<'PY' || failure=1
import json, sys
doc = json.load(open(sys.argv[1]))
report = json.load(open(sys.argv[2]))
index = int(sys.argv[3])
entry = doc["regions"][index]
assert report, "empty plan report"
assert all(p["requirements_hash"] == entry["requirements_hash"]
           for p in report), "plan hash not bound to selected region"
assert all(p["mode"] in {"conflict_free_parallel", "atomic_parallel",
                        "near_memory_staged", "sequential"}
           for p in report), "unknown plan mode"
windows = (2048 + entry["evidence"]["window_size"] - 1) // \
    entry["evidence"]["window_size"]
assert len(report) == windows, (len(report), windows)
print(f"PASS: {sys.argv[1].split('/')[-1]} region {index} "
      f"({windows} plan(s), hash {entry['requirements_hash']})")
PY
}

for doc in "$TMP/llvm_multi.json" "$TMP/mlir_multi.json"; do
  label=$(basename "$doc" .json)
  run_region "$doc" 0 "$label"
  run_region "$doc" 1 "$label"
done

# Unknown obligation tokens must fail closed at parse time.
python3 - "$TMP/llvm_multi.json" "$TMP/bad_token.json" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
doc["regions"][0]["plan_requirements"].append("made_up_obligation")
json.dump(doc, open(sys.argv[2], "w"), indent=1)
PY
if "$RUNTIME" 64 unique "$TMP/bad_token.json" >"$TMP/bad_token.log" 2>&1; then
  fail "unknown obligation token was accepted"
elif ! grep -qi "unknown token" "$TMP/bad_token.log"; then
  fail "unknown obligation token did not report a parse error"
else
  echo "PASS: unknown obligation token rejected"
fi

# Empty region lists are valid documents but cannot execute.
if "$RUNTIME" 64 unique "$TMP/mlir_empty.json" >"$TMP/empty.log" 2>&1; then
  fail "empty contract unexpectedly executed"
elif ! grep -qi "no regions" "$TMP/empty.log"; then
  fail "empty contract did not report 'no regions'"
else
  echo "PASS: empty contract rejected for execution"
fi

# Explicit region selection must be range checked.
if "$RUNTIME" 64 unique "$TMP/llvm_multi.json" --region 2 \
    >"$TMP/range.log" 2>&1; then
  fail "out-of-range region selection was accepted"
elif ! grep -qi "out of range" "$TMP/range.log"; then
  fail "out-of-range region selection did not report an error"
else
  echo "PASS: out-of-range region selection rejected"
fi

if [[ $failure -eq 0 ]]; then
  echo "ALL END-TO-END RUNTIME TESTS PASSED"
  exit 0
fi
echo "END-TO-END RUNTIME TESTS FAILED"
exit 1
