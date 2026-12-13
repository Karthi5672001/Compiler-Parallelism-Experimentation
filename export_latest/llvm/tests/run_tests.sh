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
check_wavefront() {
  local name="$1" expect_wave="$2"
  local out="$TMP/$name.json"
  rm -f "$out"
  if ! run_pass "$HERE/positive/$(basename $name).cpp" "$out"; then
    echo "FAIL: $name (IR generation/pass run failed)"; failures=$((failures+1)); return
  fi
  if [[ ! -f "$out" ]]; then
    echo "FAIL: $name (expected wavefront contract, none emitted)"; failures=$((failures+1)); return
  fi
  local ok=1
  grep -q '"kind": "wavefront_direct"' "$out" || ok=0
  grep -q "$expect_wave" "$out" || ok=0
  if [[ $ok -eq 1 ]]; then echo "PASS: $name"; else
    echo "FAIL: $name (wavefront fields incorrect)"; cat "$out"; failures=$((failures+1)); fi
}

check_wavefront_negative() {
  local name="$1"
  local out="$TMP/$name.json"
  rm -f "$out"
  if ! run_pass "$HERE/negative/$name.cpp" "$out"; then
    echo "FAIL: $name (IR generation/pass run failed)"; failures=$((failures+1)); return
  fi
  if [[ -f "$out" ]] && grep -q 'wavefront_direct' "$out"; then
    echo "FAIL: $name (wavefront region emitted despite level-0 dependence)"; cat "$out"; failures=$((failures+1))
  else echo "PASS: $name (no wavefront region)"; fi
}

check_fp_positive() {
  local name="$1" expect_index="$2" expect_bits="${3:-32}" expect_extra="${4:-}"
  local out="$TMP/$name.json"
  rm -f "$out"
  if ! run_pass "$HERE/positive/$(basename $name).cpp" "$out"; then
    echo "FAIL: $name (IR generation/pass run failed)"; failures=$((failures+1)); return
  fi
  local ok=1
  grep -q '"kind": "indirect_update"' "$out" || ok=0
  grep -q '"semantics": "floating_point_relaxed"' "$out" || ok=0
  grep -q '"mode": "relaxed"' "$out" || ok=0
  grep -q "\"value_width_bits\": $expect_bits" "$out" || ok=0
  if [[ -n "$expect_extra" ]]; then grep -q "$expect_extra" "$out" || ok=0; fi
  grep -q "\"$expect_index\"" "$out" || ok=0
  if [[ $ok -eq 1 ]]; then echo "PASS: $name"; else
    echo "FAIL: $name (FP contract fields incorrect)"; cat "$out"; failures=$((failures+1)); fi
}

check_positive indirect_add index
check_fp_positive fp_indirect_add idx
check_fp_positive fp_gather_double idx 64
check_fp_positive fp_const idx 64 '"constant": 4609434218613702656'
check_wavefront wavefront_gs2 '"width": 64'
check_wavefront wavefront_gs '"width": 64'
check_wavefront wavefront_dynflat '"width": "dynamic"'
check_wavefront wavefront_dyn '"width": "dynamic"'
check_wavefront wavefront_1d '"min_distance": 4'
check_wavefront wavefront_strided1d '"min_distance": 2'
check_wavefront wavefront_strided2d '"width": 32'
check_wavefront wavefront_wide2d '"width": 64'
check_wavefront wavefront_huge2d '"width": 64'
check_wavefront wavefront_dyn_huge '"width": "dynamic"'
check_wavefront wavefront_dyn_wide '"width": "dynamic"'
check_wavefront wavefront_dyn_widepos '"width": "dynamic"'
check_wavefront_negative wavefront_dyn_widepos_nomargin
check_wavefront_negative wavefront_dyn_widepos_dep
check_wavefront_negative wavefront_dyn_nomargin
check_wavefront_negative wavefront_huge_nomargin
check_wavefront_negative wavefront_bad

# Scaling S0: -O2 pipeline spot checks (EP-registered pass).
check_o2() {
  local name="$1" expect="$2"
  local out="$TMP/o2_$name.json"
  rm -f "$out"
  local ll="$TMP/o2_$name.ll"
  "${CLANGXX:-$LLVM_BIN/clang++}" -O2 -fno-discard-value-names -Xclang -disable-O0-optnone -emit-llvm -S "$HERE/positive/$(basename $name).cpp" -o "$ll" 2>/dev/null
  INDIRECT_UPDATE_REQUIREMENTS_OUT="$out" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" -passes='default<O2>' "$ll" -o /dev/null 2>/dev/null
  if [[ -f "$out" ]] && grep -q "$expect" "$out"; then echo "PASS: $name (O2 pipeline)"; else
    echo "FAIL: $name (O2 pipeline)"; cat "$out" 2>/dev/null; failures=$((failures+1)); fi
}
check_o2 indirect_add '"kind": "indirect_update"'
check_o2 sparse_axpy '"kind": "indirect_update"'

# Wavefront at -O2 (P2 remainder, closed 2026-12-13): recognizers
# handle promoted PHI/GEP-chain/shl/or-disjoint IR; in-pipeline
# emission runs at PipelineStartEP. Standalone pass on scalar
# -O2 IR (-fno-vectorize) is locked too. Fully vectorized -O2 IR
# has no scalar nest left to match (by construction, not a miss).
check_wavefront_o2() {
  local name="$1" expect_wave="$2"
  local out="$TMP/wfo2_$name.json"
  rm -f "$out"
  local ll="$TMP/wfo2_$name.ll"
  "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fno-discard-value-names -Xclang -disable-O0-optnone -emit-llvm -S "$HERE/positive/$(basename $name).cpp" -o "$ll" 2>/dev/null
  INDIRECT_UPDATE_REQUIREMENTS_OUT="$out" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" -passes='default<O2>' "$ll" -o /dev/null 2>/dev/null
  local ok=1
  grep -q '"kind": "wavefront_direct"' "$out" 2>/dev/null || ok=0
  grep -q "$expect_wave" "$out" 2>/dev/null || ok=0
  if [[ $ok -eq 1 ]]; then echo "PASS: $name (wavefront O2 pipeline)"; else
    echo "FAIL: $name (wavefront O2 pipeline)"; cat "$out" 2>/dev/null; failures=$((failures+1)); fi
}
check_wavefront_o2 wavefront_gs2 '"width": 64'
check_wavefront_o2 wavefront_dynflat '"width": "dynamic"'

check_wavefront_o2_scalar() {
  local name="$1" expect_wave="$2"
  local out="$TMP/wfo2s_$name.json"
  rm -f "$out"
  local ll="$TMP/wfo2s_$name.ll"
  "${CLANGXX:-$LLVM_BIN/clang++}" -O2 -fno-vectorize -fno-slp-vectorize -fno-unroll-loops -fno-discard-value-names -emit-llvm -S "$HERE/positive/$(basename $name).cpp" -o "$ll" 2>/dev/null
  INDIRECT_UPDATE_REQUIREMENTS_OUT="$out" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" -passes=indirect-update "$ll" -disable-output 2>/dev/null
  local ok=1
  grep -q '"kind": "wavefront_direct"' "$out" 2>/dev/null || ok=0
  grep -q "$expect_wave" "$out" 2>/dev/null || ok=0
  if [[ $ok -eq 1 ]]; then echo "PASS: $name (wavefront scalar -O2 IR)"; else
    echo "FAIL: $name (wavefront scalar -O2 IR)"; cat "$out" 2>/dev/null; failures=$((failures+1)); fi
}
check_wavefront_o2_scalar wavefront_gs2 '"width": 64'
check_wavefront_o2_scalar wavefront_dyn_wide '"width": "dynamic"'
check_wavefront_o2_scalar wavefront_dyn_widepos '"width": "dynamic"'
check_wavefront_o2_scalar wavefront_1d '"min_distance": 4'
check_positive indirect_add_cast index
check_positive indirect_add_variable_names idx
check_positive indirect_add_scaled_index index
check_positive sparse_axpy col '"density"'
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

echo "== Broadened pattern tests (Stage 15) =="
check_broadened() {
  local name="$1" expect_reduction="$2" expect_delta="$3"
  local out="$TMP/$name.json"
  rm -f "$out"
  if run_pass "$HERE/positive/$name.cpp" "$out" \
    && grep -q "\"reduction\": \"$expect_reduction\"" "$out" \
    && grep -q "\"kind\": \"$expect_delta\"" "$out"; then
    echo "PASS: $name (reduction=$expect_reduction delta=$expect_delta)"
  else
    echo "FAIL: $name (expected reduction=$expect_reduction delta=$expect_delta)"
    cat "$out" 2>/dev/null
    failures=$((failures+1))
  fi
}
check_broadened indirect_sub_constant subtraction constant
check_broadened indirect_xor_work xor work
check_broadened indirect_add_gather addition array
check_broadened indirect_overwrite overwrite array
check_broadened while_loop addition work
if run_pass "$HERE/positive/indirect_masked.cpp" "$TMP/indirect_masked.json" \
  && grep -q '"masked": true' "$TMP/indirect_masked.json"; then
  echo "PASS: indirect_masked (masked=true)"
else
  echo "FAIL: indirect_masked (expected masked=true)"
  failures=$((failures+1))
fi
MIN_LL="$TMP/min_o2.ll"; MIN_JSON="$TMP/min_o2.json"
if "${CLANGXX:-$LLVM_BIN/clang++}" -O2 -fno-discard-value-names \
    -Xclang -disable-O0-optnone -emit-llvm -S \
    "$HERE/positive/indirect_min.cpp" -o "$MIN_LL" 2>/dev/null \
  && INDIRECT_UPDATE_REQUIREMENTS_OUT="$MIN_JSON" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
    -passes=indirect-update "$MIN_LL" -disable-output 2>/dev/null \
  && grep -q '"reduction": "min"' "$MIN_JSON"; then
  echo "PASS: indirect_min (reduction=min at -O2)"
else
  echo "FAIL: indirect_min (expected reduction=min at -O2)"
  failures=$((failures+1))
fi
OMP_LL="$TMP/omp.ll"; OMP_JSON="$TMP/omp.json"
if "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fopenmp -fno-discard-value-names \
    -Xclang -disable-O0-optnone -emit-llvm -S \
    "$HERE/positive/omp_parallel_for.cpp" -o "$OMP_LL" 2>/dev/null \
  && INDIRECT_UPDATE_REQUIREMENTS_OUT="$OMP_JSON" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
    -passes=indirect-update "$OMP_LL" -disable-output 2>/dev/null \
  && grep -q '"index_output_alias"' "$OMP_JSON"; then
  echo "PASS: omp_parallel_for (outlined loop recognised)"
else
  echo "FAIL: omp_parallel_for (outlined loop not recognised)"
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
check_negative_none container_field_ptr
check_positive container_member_array c '"proved_disjoint"' '"index_base_offset_elems": 2048'
check_positive container_two_fields in '"output_base_offset_elems": 0' '"index_base_offset_elems": 2'
check_negative_none container_vector_op
check_positive ranked_indirect A '"row_stride_elems": 64' '"trip_count": 64'
check_negative_none ranked_dynamic_trip
check_negative_none ranked_bad_inner

# Ranked emission on scalar -O2 IR (chained-GEP form, unrolled
# inner loop): row_stride must be present with logical trip 64.
RANKED_O2_LL="$TMP/ranked_o2.ll"
RANKED_O2_JSON="$TMP/ranked_o2.json"
if "${CLANGXX:-$LLVM_BIN/clang++}" -O2 -fno-vectorize -fno-slp-vectorize \
      -emit-llvm -S "$HERE/positive/ranked_indirect.cpp" \
      -o "$RANKED_O2_LL" 2>/dev/null \
   && INDIRECT_UPDATE_REQUIREMENTS_OUT="$RANKED_O2_JSON" \
      "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
      -passes=indirect-update "$RANKED_O2_LL" -disable-output 2>/dev/null \
   && grep -q '"row_stride_elems": 64' "$RANKED_O2_JSON" \
   && grep -q '"trip_count": 64' "$RANKED_O2_JSON"; then
  echo "PASS: ranked_indirect scalar-O2 emission (row_stride=64 trip=64)"
else
  echo "FAIL: ranked_indirect scalar-O2 emission"
  cat "$RANKED_O2_JSON" 2>/dev/null
  failures=$((failures+1))
fi

# Plan P Phase 3b: adjacent dual-scatter loop fusion on promoted
# IR (mem2reg first). Positive fuses; negatives must refuse.
fuse_try() {
  local dir="$1" name="$2" expect="$3"
  local ll="$TMP/fuse_$name.ll" out="$TMP/fuse_$name.out.ll" log="$TMP/fuse_$name.log"
  local ok=1
  "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fno-discard-value-names \
      -Xclang -disable-O0-optnone -emit-llvm -S "$HERE/$dir/$name.cpp" \
      -o "$ll" 2>/dev/null || ok=0
  if [[ $ok -eq 1 ]]; then
    SL_FUSE_DEBUG=1 "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
        -passes='mem2reg,simplifycfg,indirect-update-fuse' "$ll" -S \
        -o "$out" 2>"$log" || ok=0
  fi
  if [[ $ok -eq 1 ]]; then
    if [[ "$expect" == fused ]]; then
      grep -q "fused loops" "$log" || ok=0
    else
      grep -q "fused loops" "$log" && ok=0
    fi
  fi
  if [[ $ok -eq 1 ]]; then
    echo "PASS: fuse $name ($expect)"
  else
    echo "FAIL: fuse $name (expected $expect)"; cat "$log"; failures=$((failures+1))
  fi
}
fuse_try positive dual_scatter fused
fuse_try negative dual_alias refused
fuse_try negative dual_diff_trip refused
fuse_try negative dual_cross refused
fuse_try positive dual_scatter_fp fused
fuse_try negative dual_fp_cross refused
fuse_try positive dual_scatter_cond fused

# Runtime equivalence: fused vs unfused dual_scatter outputs.
cat > "$TMP/fuse_driver.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <vector>
extern "C" void dual_scatter(const int *, const std::uint64_t *,
                             const std::uint64_t *, std::uint64_t *,
                             std::uint64_t *, long long);
int main() {
  const long long n = 100000;
  const int span = 1024;
  std::uint64_t rs = 88172645463325252ULL;
  auto nx = [&]() {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return rs;
  };
  std::vector<int> idx(n);
  std::vector<std::uint64_t> w1(n), w2(n);
  for (long long i = 0; i < n; ++i) {
    idx[i] = static_cast<int>(nx() % span);
    w1[i] = nx() % 1000;
    w2[i] = nx() % 1000;
  }
  std::vector<std::uint64_t> A(span), B(span), A0(span), B0(span);
  for (int d = 0; d < span; ++d) { A[d] = A0[d] = d * 3; B[d] = B0[d] = d * 5; }
  dual_scatter(idx.data(), w1.data(), w2.data(), A.data(), B.data(), n);
  // Reference: sequential unfused loops on the saved initials.
  for (long long i = 0; i < n; ++i) A0[idx[i]] += w1[i];
  for (long long i = 0; i < n; ++i) B0[idx[i]] += w2[i];
  std::uint64_t sum = 0;
  for (int d = 0; d < span; ++d) sum += A[d] * 1000003ULL + B[d];
  std::printf("%s checksum=%llu\n", (A == A0 && B == B0) ? "PASS" : "FAIL",
              static_cast<unsigned long long>(sum));
  return (A == A0 && B == B0) ? 0 : 1;
}
EOF
FUSE_LL="$TMP/fuse_dual_scatter.ll"
FUSE_OUT="$TMP/fuse_dual_scatter.out.ll"
if "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -c "$TMP/fuse_driver.cpp" -o "$TMP/fuse_driver.o" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -c "$HERE/positive/dual_scatter.cpp" -o "$TMP/dual_unfused.o" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" "$TMP/fuse_driver.o" "$TMP/dual_unfused.o" -o "$TMP/dual_unfused" 2>/dev/null \
   && SL_FUSE_DEBUG=1 "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
        -passes='mem2reg,simplifycfg,indirect-update-fuse' "$FUSE_LL" -S -o "$FUSE_OUT" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" -c "$FUSE_OUT" -o "$TMP/dual_fused.o" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" "$TMP/fuse_driver.o" "$TMP/dual_fused.o" -o "$TMP/dual_fused" 2>/dev/null; then
  UNFUSED_OUT=$("$TMP/dual_unfused") || true
  FUSED_OUT=$("$TMP/dual_fused") || true
  if [[ "$UNFUSED_OUT" == PASS* && "$UNFUSED_OUT" == "$FUSED_OUT" ]]; then
    echo "PASS: fusion runtime equivalence ($FUSED_OUT)"
  else
    echo "FAIL: fusion runtime equivalence unfused=[$UNFUSED_OUT] fused=[$FUSED_OUT]"
    failures=$((failures+1))
  fi
else
  echo "FAIL: fusion runtime equivalence (build failed)"
  failures=$((failures+1))
fi

# FP fusion runtime equivalence (bitwise: fusion preserves
# per-output iteration order).
cat > "$TMP/fuse_driver_fp.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
extern "C" void dual_scatter_fp(const int *, const float *,
                                const float *, float *, float *,
                                long long);
int main() {
  const long long n = 100000;
  const int span = 1024;
  std::uint64_t rs = 1442695040888963407ULL;
  auto nx = [&]() {
    rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
    return rs >> 32;
  };
  std::vector<int> idx(n);
  std::vector<float> w1(n), w2(n);
  for (long long i = 0; i < n; ++i) {
    idx[i] = static_cast<int>(nx() % span);
    w1[i] = static_cast<float>(nx() % 1000) * 0.001f;
    w2[i] = static_cast<float>(nx() % 1000) * 0.002f;
  }
  std::vector<float> A(span), B(span), A0(span), B0(span);
  for (int d = 0; d < span; ++d) { A[d] = A0[d] = d * 0.5f; B[d] = B0[d] = d * 0.25f; }
  dual_scatter_fp(idx.data(), w1.data(), w2.data(), A.data(), B.data(), n);
  for (long long i = 0; i < n; ++i) A0[idx[i]] += w1[i];
  for (long long i = 0; i < n; ++i) B0[idx[i]] += w2[i];
  const bool ok = std::memcmp(A.data(), A0.data(), span * sizeof(float)) == 0 &&
                  std::memcmp(B.data(), B0.data(), span * sizeof(float)) == 0;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
EOF
FP_LL="$TMP/fuse_dual_scatter_fp.ll"
FP_OUT="$TMP/fuse_dual_scatter_fp.out.ll"
if "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -c "$TMP/fuse_driver_fp.cpp" -o "$TMP/fuse_driver_fp.o" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -c "$HERE/positive/dual_scatter_fp.cpp" -o "$TMP/dual_fp_unfused.o" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" "$TMP/fuse_driver_fp.o" "$TMP/dual_fp_unfused.o" -o "$TMP/dual_fp_unfused" 2>/dev/null \
   && SL_FUSE_DEBUG=1 "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
        -passes='mem2reg,simplifycfg,indirect-update-fuse' "$FP_LL" -S -o "$FP_OUT" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" -c "$FP_OUT" -o "$TMP/dual_fp_fused.o" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" "$TMP/fuse_driver_fp.o" "$TMP/dual_fp_fused.o" -o "$TMP/dual_fp_fused" 2>/dev/null; then
  FP_UNFUSED_OUT=$("$TMP/dual_fp_unfused") || true
  FP_FUSED_OUT=$("$TMP/dual_fp_fused") || true
  if [[ "$FP_UNFUSED_OUT" == PASS && "$FP_FUSED_OUT" == PASS ]]; then
    echo "PASS: FP fusion runtime equivalence (bitwise)"
  else
    echo "FAIL: FP fusion runtime equivalence unfused=[$FP_UNFUSED_OUT] fused=[$FP_FUSED_OUT]"
    failures=$((failures+1))
  fi
else
  echo "FAIL: FP fusion runtime equivalence (build failed)"
  failures=$((failures+1))
fi

# Multi-block fusion runtime equivalence (conditional body).
cat > "$TMP/fuse_driver_cond.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <vector>
extern "C" void dual_scatter_cond(const int *, const std::uint64_t *,
                                  const std::uint64_t *, std::uint64_t *,
                                  std::uint64_t *, long long);
int main() {
  const long long n = 100000;
  const int span = 1024;
  std::uint64_t rs = 88172645463325252ULL;
  auto nx = [&]() {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return rs;
  };
  std::vector<int> idx(n);
  std::vector<std::uint64_t> w1(n), w2(n);
  for (long long i = 0; i < n; ++i) {
    idx[i] = static_cast<int>(nx() % span);
    w1[i] = nx() % 1000;
    w2[i] = nx() % 1000;
  }
  std::vector<std::uint64_t> A(span), B(span), A0(span), B0(span);
  for (int d = 0; d < span; ++d) { A[d] = A0[d] = d * 3; B[d] = B0[d] = d * 5; }
  dual_scatter_cond(idx.data(), w1.data(), w2.data(), A.data(), B.data(), n);
  for (long long i = 0; i < n; ++i) A0[idx[i]] += w1[i];
  for (long long i = 0; i < n; ++i) {
    if (w2[i] & 1) B0[idx[i]] += w2[i];
  }
  std::uint64_t sum = 0;
  for (int d = 0; d < span; ++d) sum += A[d] * 1000003ULL + B[d];
  std::printf("%s checksum=%llu\n", (A == A0 && B == B0) ? "PASS" : "FAIL",
              static_cast<unsigned long long>(sum));
  return (A == A0 && B == B0) ? 0 : 1;
}
EOF
COND_LL="$TMP/fuse_dual_scatter_cond.ll"
COND_OUT="$TMP/fuse_dual_scatter_cond.out.ll"
if "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -c "$TMP/fuse_driver_cond.cpp" -o "$TMP/fuse_driver_cond.o" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -c "$HERE/positive/dual_scatter_cond.cpp" -o "$TMP/dual_cond_unfused.o" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" "$TMP/fuse_driver_cond.o" "$TMP/dual_cond_unfused.o" -o "$TMP/dual_cond_unfused" 2>/dev/null \
   && SL_FUSE_DEBUG=1 "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" \
        -passes='mem2reg,simplifycfg,indirect-update-fuse' "$COND_LL" -S -o "$COND_OUT" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" -c "$COND_OUT" -o "$TMP/dual_cond_fused.o" 2>/dev/null \
   && "${CLANGXX:-$LLVM_BIN/clang++}" "$TMP/fuse_driver_cond.o" "$TMP/dual_cond_fused.o" -o "$TMP/dual_cond_fused" 2>/dev/null; then
  COND_UNFUSED_OUT=$("$TMP/dual_cond_unfused") || true
  COND_FUSED_OUT=$("$TMP/dual_cond_fused") || true
  if [[ "$COND_UNFUSED_OUT" == PASS* && "$COND_UNFUSED_OUT" == "$COND_FUSED_OUT" ]]; then
    echo "PASS: multi-block fusion runtime equivalence ($COND_FUSED_OUT)"
  else
    echo "FAIL: multi-block fusion runtime equivalence unfused=[$COND_UNFUSED_OUT] fused=[$COND_FUSED_OUT]"
    failures=$((failures+1))
  fi
else
  echo "FAIL: multi-block fusion runtime equivalence (build failed)"
  failures=$((failures+1))
fi
check_negative_none fp_work
check_negative_none fp_mixed_in
check_negative_none fp_mixed_out
check_negative_none fp_sub
check_negative_none fp_mul
check_negative_none fp_overwrite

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

echo "== PIC CIC-4 multi-store probe =="
if run_pass "$HERE/positive/pic_cic4.cpp" "$TMP/pic_cic4.json"; then
  nreg=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['regions']))" "$TMP/pic_cic4.json")
  if [[ "$nreg" == "4" ]]; then
    echo "PASS: pic_cic4 (4 regions)"
  else
    echo "FAIL: pic_cic4 regions=$nreg want 4"; failures=$((failures+1))
  fi
else
  echo "FAIL: pic_cic4 (pass run failed)"; failures=$((failures+1))
fi

echo "== Automation transform (A1) =="
check_automate() {  # $1=corpus $2=expect present|absent $3=on|off
  local name="$1" expect="$2" mode="$3"
  local ll="$TMP/${name}_auto.ll" out="$TMP/${name}_auto_out.ll"
  "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fno-discard-value-names -Xclang \
    -disable-O0-optnone -emit-llvm -S "$HERE/positive/$name.cpp" -o "$ll" 2>/dev/null
  if [[ "$mode" == "on" ]]; then
    INDIRECT_UPDATE_AUTOMATE=1 INDIRECT_UPDATE_REQUIREMENTS_OUT="$TMP/${name}_auto.json" \
      "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" -passes=indirect-update "$ll" -o "$out" 2>/dev/null
  else
    INDIRECT_UPDATE_REQUIREMENTS_OUT="$TMP/${name}_auto.json" \
      "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" -passes=indirect-update "$ll" -o "$out" 2>/dev/null
  fi
  local got=absent
  if grep -q "sl_dispatch_region_.*_by_hash" "$out"; then got=present; fi
  if [[ "$got" == "$expect" ]]; then
    echo "PASS: automate $name ($mode -> $got)"
  else
    echo "FAIL: automate $name ($mode -> $got, want $expect)"; failures=$((failures+1))
  fi
}
check_automate indirect_add present on
check_automate indirect_add absent off
check_automate indirect_masked absent on
check_automate fp_indirect_add present on

if [[ $failures -eq 0 ]]; then
  echo "ALL LLVM PASS TESTS PASSED"
  exit 0
else
  echo "$failures LLVM PASS TEST(S) FAILED"
  exit 1
fi
