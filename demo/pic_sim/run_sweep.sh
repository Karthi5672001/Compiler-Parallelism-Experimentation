#!/usr/bin/env bash
# PIC sweep: lambda x cluster x weights, all methods.
# Usage: run_sweep.sh <pic_sim binary> <contract.json>
set -u
BIN="${1:-./pic_sim}"
CTR="${2:-pic_contract.json}"
for LAM in 0.1 1 10 100; do
  for CL in 0 0.9; do
    echo "===== int lambda=$LAM cluster=$CL ====="
    "$BIN" "$CTR" --grid 256 --lambda $LAM --cluster $CL \
        --steps 5 --weights int --mode all
    echo "rc=$?"
  done
done
for LAM in 1 10; do
  for CL in 0 0.9; do
    echo "===== float lambda=$LAM cluster=$CL ====="
    "$BIN" "$CTR" --grid 256 --lambda $LAM --cluster $CL \
        --steps 5 --weights float --mode all
    echo "rc=$?"
  done
done
for LAM in 0.1 1 10 100; do
  for CL in 0 0.9; do
    echo "===== int cic4 lambda=$LAM cluster=$CL ====="
    "$BIN" "$CTR" --grid 256 --lambda $LAM --cluster $CL \
        --steps 5 --weights int --scheme cic4 --mode all
    echo "rc=$?"
  done
done
echo SWEEP_DONE
