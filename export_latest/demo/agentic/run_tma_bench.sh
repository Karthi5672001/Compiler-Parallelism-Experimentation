#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.." || exit 99
export ROOT=$PWD
source scripts/llvm_env.sh
OUT=/tmp/agentic
bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
    --semantic-leases-out="$OUT/tma_bench_contract.json" \
    -I semantic-leases-v5_16/include -I semantic-leases-v5_16/src \
    -O2 -fopenmp -o "$OUT/tma_bench" demo/agentic/tma_bench.cpp \
    > "$OUT/tma_bench_build.log" 2>&1
echo "BUILD_RC=$?"
tail -2 "$OUT/tma_bench_build.log"
echo "--- count=span=1M (dense vs tma) ---"
"$OUT/tma_bench" 1048576 1000000
echo "--- count=100k span=1M (sparse vs tma) ---"
"$OUT/tma_bench" 1048576 100000
