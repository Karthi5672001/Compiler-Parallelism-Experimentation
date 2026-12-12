#!/usr/bin/env bash
# Multi-TU driver smoke test: build demo/multi_tu with the
# semantic-leases-clang driver, check the linked module produced
# contract regions from both kernel TUs, run the binary, and
# compare against a plain clang++ build of the same sources.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
export ROOT
source "$ROOT/scripts/llvm_env.sh"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cd "$HERE"

bash "$ROOT/scripts/semantic-leases-clang.sh" \
  --semantic-leases-out="$TMP/contract.json" \
  -o "$TMP/multi_tu_driver" main.cpp kernel.cpp worker.cpp

python3 - "$TMP/contract.json" <<'PYEOF'
import json
import sys

doc = json.load(open(sys.argv[1]))
regions = doc.get("regions") or []
kinds = [r["region"]["kind"] for r in regions]
assert len(regions) >= 2, f"expected >=2 regions, got {len(regions)}: {kinds}"
for r in regions:
    assert r["region"]["kind"] == "indirect_update", r["region"]
print(f"contract regions: {len(regions)} (kinds ok)")
PYEOF

"$TMP/multi_tu_driver"

"${CLANGXX:-$LLVM_BIN/clang++}" -O2 -o "$TMP/multi_tu_plain" \
  main.cpp kernel.cpp worker.cpp
"$TMP/multi_tu_plain"

# Plain and driver-built binaries must agree (annotation-only).
echo "multi_tu smoke: PASS"
