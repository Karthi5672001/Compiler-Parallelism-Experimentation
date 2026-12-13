#!/usr/bin/env bash
# MLIR -> NVPTX lowering spike (Tier-3 feasibility check).
#
# Pipeline: semantic-leases pass -> stock MLIR lowering to the LLVM
# dialect (scf/index/arith/func/memref conversions) -> mlir-translate
# to LLVM IR -> llc -march=nvptx64. This verifies the pass output
# (including the embedded SEML record) survives the stock lowering
# stack and reaches PTX.
#
# Two lowering proofs:
#   1. Host-loop form: the semantic-leases pass output lowers to a
#      host .func PTX function carrying the SEML record.
#   2. Kernel-only outlined form: a hand-written gpu.launch of the
#      same loop is outlined by gpu-kernel-outlining into a gpu.func
#      kernel, lowered through the NVVM dialect (gpu.module-scoped
#      conversions), extracted kernel-only (mlir-translate skips
#      gpu.module contents), and reaches a PTX .visible .entry.
#
# Remaining limitation: gpu.module -> cubin via gpu-module-to-binary
# needs ptxas/a CUDA toolkit and is NOT proven here; the executor's
# embedded-PTX NVPTX backend remains the execution path today.
# Proof 3 (below) covers the pass-emitted host-launch plumbing:
# with SEMANTIC_LEASES_MLIR_GPU_LAUNCH=1 the pass outlines a
# recognised memref loop into gpu.launch form itself.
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
  --pass-pipeline='builtin.module(convert-scf-to-cf,convert-cf-to-llvm,convert-index-to-llvm,convert-arith-to-llvm,convert-func-to-llvm,finalize-memref-to-llvm,reconcile-unrealized-casts)' \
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
if [[ $ok -ne 1 ]]; then
  echo "FAIL: lowered PTX missing SEML record or function"
  exit 1
fi
echo "PASS: MLIR->NVPTX host-loop lowering (pass output reaches PTX with SEML record)"

# --- Kernel-only outlined lowering (.entry proof) ---------------------------
# gpu.launch (gpu_kernel_launch.mlir) -> gpu-kernel-outlining ->
# gpu.module-scoped NVVM lowering -> kernel-only extraction ->
# mlir-translate -> llc. The extraction is needed because
# mlir-translate silently drops llvm.func ops nested in gpu.module;
# the host launch_func plumbing (cubin via ptxas) stays future work.
if ! command -v python3 >/dev/null 2>&1; then
  echo "SKIP: kernel-only outlined lowering (no python3 for extraction)"
  exit 0
fi

"$MLIR_OPT" "$HERE/gpu_kernel_launch.mlir" -gpu-kernel-outlining \
  -o "$TMP/outlined.mlir" 2>"$TMP/outline.log" || {
    echo "FAIL: gpu-kernel-outlining failed"
    sed -n '1,5p' "$TMP/outline.log"
    exit 1
  }
grep -q 'gpu.func @launch_indirect_update_kernel' "$TMP/outlined.mlir" || {
  echo "FAIL: outlining did not produce the kernel gpu.func"
  exit 1
}

"$MLIR_OPT" "$TMP/outlined.mlir" \
  --pass-pipeline='builtin.module(gpu.module(convert-scf-to-cf,convert-gpu-to-nvvm,convert-nvvm-to-llvm,convert-index-to-llvm,convert-arith-to-llvm),convert-cf-to-llvm,finalize-memref-to-llvm,reconcile-unrealized-casts)' \
  -o "$TMP/kernel_lowered.mlir" 2>"$TMP/kernel_lower.log" || {
    echo "FAIL: GPU kernel NVVM lowering failed"
    sed -n '1,5p' "$TMP/kernel_lower.log"
    exit 1
  }

cat > "$TMP/extract_kernel.py" <<'PYEOF'
import pathlib
import sys

lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
start = next(
    i for i, ln in enumerate(lines)
    if ln.strip().startswith("gpu.module ") and ln.rstrip().endswith("{")
)
depth = 0
block = []
for ln in lines[start:]:
    depth += ln.count("{") - ln.count("}")
    block.append(ln)
    if depth == 0:
        break
out = ["module {"] + block[1:-1] + ["}"]
pathlib.Path(sys.argv[2]).write_text("\n".join(out) + "\n")
PYEOF

python3 "$TMP/extract_kernel.py" "$TMP/kernel_lowered.mlir" \
  "$TMP/kernel_only.mlir" || {
    echo "FAIL: kernel-only extraction failed"
    exit 1
  }

"$MLIR_TRANSLATE" --mlir-to-llvmir "$TMP/kernel_only.mlir" \
  -o "$TMP/kernel.ll" 2>"$TMP/kernel_translate.log" || {
    echo "FAIL: kernel mlir-translate failed"
    sed -n '1,5p' "$TMP/kernel_translate.log"
    exit 1
  }

"$LLC" -march=nvptx64 -mcpu=sm_90 "$TMP/kernel.ll" \
  -o "$TMP/kernel.ptx" 2>"$TMP/kernel_llc.log" || {
    echo "FAIL: kernel llc NVPTX codegen failed"
    sed -n '1,5p' "$TMP/kernel_llc.log"
    exit 1
  }

if grep -q '.visible .entry launch_indirect_update_kernel(' "$TMP/kernel.ptx"; then
  echo "PASS: MLIR->NVPTX kernel-only outlined lowering (.visible .entry via gpu-kernel-outlining + NVVM)"
else
  echo "FAIL: kernel PTX missing .visible .entry launch_indirect_update_kernel"
  exit 1
fi

# --- Pass-emitted gpu.launch (host-launch plumbing proof) ------------------
# With SEMANTIC_LEASES_MLIR_GPU_LAUNCH=1 the semantic-leases pass
# itself outlines recognised memref loops into gpu.launch form;
# gpu-kernel-outlining + NVVM lowering then produce the kernel.
SEMANTIC_LEASES_MLIR_GPU_LAUNCH=1 SEMANTIC_LEASES_MLIR_OUT="$TMP/glaunch.json" "$BIN" \
  "$HERE/indirect_update.mlir" \
  -pass-pipeline='builtin.module(semantic-leases)' \
  -o "$TMP/glaunch.mlir" 2>/dev/null || {
    echo "FAIL: pass run with GPU launch emission failed"
    exit 1
  }
grep -q 'gpu.launch' "$TMP/glaunch.mlir" || {
  echo "FAIL: pass did not emit gpu.launch under SEMANTIC_LEASES_MLIR_GPU_LAUNCH=1"
  exit 1
}

"$MLIR_OPT" "$TMP/glaunch.mlir" -gpu-kernel-outlining \
  -o "$TMP/glaunch_outlined.mlir" 2>"$TMP/glaunch_outline.log" || {
    echo "FAIL: outlining pass-emitted gpu.launch failed"
    sed -n '1,5p' "$TMP/glaunch_outline.log"
    exit 1
  }
KERNEL_NAME=$(grep -o 'gpu.func @[A-Za-z0-9_]*' "$TMP/glaunch_outlined.mlir" | head -1 | sed 's/gpu.func @//')
if [[ -z "$KERNEL_NAME" ]]; then
  echo "FAIL: pass-emitted launch did not outline to a gpu.func kernel"
  exit 1
fi

"$MLIR_OPT" "$TMP/glaunch_outlined.mlir" \
  --pass-pipeline='builtin.module(gpu.module(convert-scf-to-cf,convert-gpu-to-nvvm,convert-nvvm-to-llvm,convert-index-to-llvm,convert-arith-to-llvm),convert-cf-to-llvm,finalize-memref-to-llvm,reconcile-unrealized-casts)' \
  -o "$TMP/glaunch_lowered.mlir" 2>"$TMP/glaunch_lower.log" || {
    echo "FAIL: pass-emitted kernel NVVM lowering failed"
    sed -n '1,5p' "$TMP/glaunch_lower.log"
    exit 1
  }

python3 "$TMP/extract_kernel.py" "$TMP/glaunch_lowered.mlir" \
  "$TMP/glaunch_kernel_only.mlir" || {
    echo "FAIL: pass-emitted kernel extraction failed"
    exit 1
  }

"$MLIR_TRANSLATE" --mlir-to-llvmir "$TMP/glaunch_kernel_only.mlir" \
  -o "$TMP/glaunch_kernel.ll" 2>"$TMP/glaunch_translate.log" || {
    echo "FAIL: pass-emitted kernel mlir-translate failed"
    sed -n '1,5p' "$TMP/glaunch_translate.log"
    exit 1
  }

"$LLC" -march=nvptx64 -mcpu=sm_90 "$TMP/glaunch_kernel.ll" \
  -o "$TMP/glaunch_kernel.ptx" 2>"$TMP/glaunch_llc.log" || {
    echo "FAIL: pass-emitted kernel llc NVPTX codegen failed"
    sed -n '1,5p' "$TMP/glaunch_llc.log"
    exit 1
  }

if grep -q ".visible .entry $KERNEL_NAME(" "$TMP/glaunch_kernel.ptx"; then
  echo "PASS: MLIR pass-emitted gpu.launch outlines and lowers to PTX .entry $KERNEL_NAME (host-launch plumbing)"
  exit 0
fi
echo "FAIL: pass-emitted kernel PTX missing .visible .entry $KERNEL_NAME"
exit 1
