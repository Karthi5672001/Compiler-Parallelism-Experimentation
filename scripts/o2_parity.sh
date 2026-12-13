#!/usr/bin/env bash
# Scaling S0: -O2 recognition-parity measurement.
# For every compiler/tests/positive/*.cpp: emit IR at -O0 (standalone
# pass) and at -O2 (default<O2> pipeline with EP-registered pass),
# compare whether regions were emitted. Prints per-case verdicts
# and a parity percentage. Exit 0 always (measurement tool);
# run_tests.sh gates specific cases.
set -u
HERE=$(dirname "$0")
ROOT=$(cd "$HERE/.." && pwd)
source "$ROOT/scripts/llvm_env.sh"
if [[ -z "${PLUGIN:-}" || ! -f "$PLUGIN" ]]; then
  for cand in "$ROOT/compiler/IndirectUpdatePass.so" \
              "$ROOT/compiler/IndirectUpdatePass.dylib" \
              "$ROOT/compiler/IndirectUpdatePass.dll" \
              "$ROOT/llvm/IndirectUpdatePass.so" \
              "$ROOT/llvm/IndirectUpdatePass.dylib" \
              "$ROOT/llvm/IndirectUpdatePass.dll"; do
    if [[ -f "$cand" ]]; then PLUGIN="$cand"; break; fi
  done
fi
if [[ -z "${PLUGIN:-}" || ! -f "$PLUGIN" ]]; then
  echo "FAIL: IndirectUpdatePass plugin not found (build it with scripts/build_llvm_plugin.sh)"
  exit 1
fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

emit_count() {  # $1=json -> regions count (0 if empty array)
  python3 -c "
import json,sys
try:
    d=json.load(open(sys.argv[1])); print(len(d.get('regions',[])))
except Exception: print(0)
" "$1"
}

both=0; o0only=0; o2only=0; neither=0; total=0
itotal=0; iemitted=0
# Repo layout is compiler/tests/positive; the export bundle renames
# compiler/ to llvm/ (llvm/tests/positive). Support both so the
# script also works inside a MacTestBundle-style export tree.
POS_DIR=""
for cand in "$ROOT/compiler/tests/positive" "$ROOT/llvm/tests/positive"; do
  if [[ -d "$cand" ]]; then POS_DIR="$cand"; break; fi
done
if [[ -z "$POS_DIR" ]]; then
  echo "FAIL: positive corpus not found (looked in compiler/tests/positive and llvm/tests/positive)"
  exit 1
fi
for src in "$POS_DIR"/*.cpp; do
  name=$(basename "$src" .cpp)
  total=$((total+1))
  # Families excluded from the flat-indirect denominator: wavefront
  # (own parity story) and ranked_* (schema-v2 ranked recognizer
  # supports the alloca/PipelineStartEP form; scalar -O2 IR base
  # chasing not yet covered -- tracked like wavefront_dyn_*).
  case "$name" in wavefront_*|ranked_*) ;; *) itotal=$((itotal+1));; esac
  # -O0 standalone
  "${CLANGXX:-$LLVM_BIN/clang++}" -O0 -fno-discard-value-names -Xclang -disable-O0-optnone -emit-llvm -S "$src" -o "$TMP/o0.ll" 2>/dev/null
  INDIRECT_UPDATE_REQUIREMENTS_OUT="$TMP/o0.json" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" -passes=indirect-update "$TMP/o0.ll" -disable-output 2>/dev/null
  n0=$(emit_count "$TMP/o0.json")
  # -O2 default pipeline (EP callback fires)
  "${CLANGXX:-$LLVM_BIN/clang++}" -O2 -fno-discard-value-names -Xclang -disable-O0-optnone -emit-llvm -S "$src" -o "$TMP/o2.ll" 2>/dev/null
  INDIRECT_UPDATE_REQUIREMENTS_OUT="$TMP/o2.json" \
    "${OPT:-$LLVM_BIN/opt}" -load-pass-plugin="$PLUGIN" -passes='default<O2>' "$TMP/o2.ll" -o /dev/null 2>/dev/null
  n2=$(emit_count "$TMP/o2.json")
  if [[ "$n0" -gt 0 && "$n2" -gt 0 ]]; then verdict=BOTH; both=$((both+1));
  elif [[ "$n0" -gt 0 ]]; then verdict=O0_ONLY; o0only=$((o0only+1));
  elif [[ "$n2" -gt 0 ]]; then verdict=O2_ONLY; o2only=$((o2only+1));
  else verdict=NEITHER; neither=$((neither+1)); fi
  case "$name" in
    wavefront_*|ranked_*) ;;
    *) if [[ "$verdict" == "BOTH" || "$verdict" == "O2_ONLY" ]]; then
         iemitted=$((iemitted+1))
       fi ;;
  esac
  echo "$name,o0=$n0,o2=$n2,$verdict"
done
parity=0
if [[ $total -gt 0 ]]; then parity=$(( (both + o2only) * 100 / total )); fi
iparity=0
if [[ $itotal -gt 0 ]]; then iparity=$(( iemitted * 100 / itotal )); fi
echo "parity(total=$total,both=$both,o0_only=$o0only,o2_only=$o2only,neither=$neither,o2_emission_pct=$parity,indirect_total=$itotal,indirect_emission_pct=$iparity)"
