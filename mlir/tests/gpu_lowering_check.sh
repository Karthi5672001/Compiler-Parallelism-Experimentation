#!/usr/bin/env bash
# MLIR -> NVPTX lowering spike (Tier-3 feasibility check).
#
# Pipeline: semantic-leases pass -> stock MLIR lowering to the LLVM
# dialect (scf/index/arith/func/memref conversions) -> mlir-translate
# to LLVM IR -> llc -march=nvptx64. This verifies the pass output
# (including the embedded SEML record) survives the stock lowering
# stack and reaches PTX.
#
# Known limitation this check documents rather than hides: the
# lowered function is a host .func containing the sequential loop,
# not a GPU .entry kernel. Turning the recognized scf.for region
# into a launched kernel (GPU-dialect outlining with an explicit
# thread mapping) is future work; the executor's embedded-PTX NVPTX
# backend remains the execution path today.
#
# Prints SKIP and exits 0 when any tool is unavailable.

set -u

HERE=$(dirname "$0")
ROOT=$(cd "$HERE/../.." && pwd)
BIN=${SEMANTIC_LEASES_OPT:-$HERE/../build/bin/semantic-leases-opt}
if [[ ! -x "$BIN" ]]; then
  BIN="$HERE/../build/tools/semantic-leases-opt/semantic-leases-opt"
fi

source "$ROOT/scripts/llvm_env.sh"

pick_tool() {
  # $1 = env override name, $2 = tool basename
  local override="${!1:-}"
  if [[ -n "$override" && -x "$override" ]]; then
    echo "$override"
    return 0
  fi
  if [[ -n "${LLVM_BIN:-}" && -x "$LLVM_BIN/$2" ]]; then
    echo "$LLVM_BIN/$2"
    return 0
  fi
  command -v "$2" 2>/dev/null || true
}

MLIR_OPT=$(pick_tool MLIR_OPT mlir-opt)
MLIR_TRANSLATE=$(pick_tool MLIR_TRANSLATE mlir-translate)
LLC=$(pick_tool LLC llc)

if [[ ! -x "$BIN" || -z "$MLIR_OPT" || -z "$MLIR_TRANSLATE" || -z "$LLC" ]]; then
  echo "SKIP: MLIR->NVPTX lowering spike (missing semantic-leases-opt, mlir-opt, mlir-translate, or llc)"
  exit 0
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

SEMANTIC_LEASES_MLIR_OUT="$TMP/sidecar.json" "$BIN" \
  "$HERE/indirect_update.mlir" \
  -pass-pipeline='builtin.module(semantic-leases)' \
  -o "$TMP/passed.mlir" 2>/dev/null || {
    echo "FAIL: semantic-leases pass run for lowering spike"
    exit 1
  }

# Stock lowering to the LLVM dialect (pass names as registered in
# MLIR 18; finalize-memref-to-llvm performs the memref conversion).
"$MLIR_OPT" "$TMP/passed.mlir" \
  --pass-pipeline='builtin.module(convert-scf-to-cf,convert-index-to-llvm,convert-arith-to-llvm,convert-func-to-llvm,finalize-memref-to-llvm,reconcile-unrealized-casts)' \
  -o "$TMP/lowered.mlir" 2>"$TMP/lower.log" || {
    echo "FAIL: MLIR->LLVM lowering failed"
    sed -n '1,5p' "$TMP/lower.log"
    exit 1
  }

"$MLIR_TRANSLATE" --mlir-to-llvmir "$TMP/lowered.mlir" \
  -o "$TMP/lowered.ll" 2>"$TMP/translate.log" || {
    echo "FAIL: mlir-translate to LLVM IR failed"
    sed -n '1,5p' "$TMP/translate.log"
    exit 1
  }

"$LLC" -march=nvptx64 -mcpu=sm_90 "$TMP/lowered.ll" \
  -o "$TMP/lowered.ptx" 2>"$TMP/llc.log" || {
    echo "FAIL: llc NVPTX codegen failed"
    sed -n '1,5p' "$TMP/llc.log"
    exit 1
  }

ok=1
grep -q '__semantic_leases_region_1' "$TMP/lowered.ptx" || ok=0
grep -q 'indirect_update' "$TMP/lowered.ptx" || ok=0
if [[ $ok -eq 1 ]]; then
  echo "PASS: MLIR->NVPTX lowering spike (pass output reaches PTX with SEML record; host-loop .func, GPU outlining future work)"
  exit 0
fi
echo "FAIL: lowered PTX missing SEML record or function"
exit 1
