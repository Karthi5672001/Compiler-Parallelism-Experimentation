#!/usr/bin/env bash
# Interleaved A/B: alternate prefetch off/auto per rep so host
# drift affects both arms equally; report medians.
set -u
cd "$(dirname "$0")/../.." || exit 99
export ROOT=$PWD
source scripts/llvm_env.sh
OUT=/tmp/agentic

bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
    --semantic-leases-out="$OUT/agentic_contract.json" \
    -I semantic-leases-v5_16/include -O2 -fopenmp \
    -o "$OUT/agentic_harness" demo/agentic/agentic_harness.cpp \
    > "$OUT/harness_build.log" 2>&1
echo "HARNESS_BUILD_RC=$?"

run_one() {
  local wl=$1 dist=$2 tag=$3
  if [[ "$dist" == "auto" ]]; then unset SL_PREFETCH_DIST; else export SL_PREFETCH_DIST=$dist; fi
  "$OUT/agentic_harness" --contract "$OUT/indirect_add.json" \
      --proposals "$OUT/pf_auto.json" --out "$OUT/pf2_${wl}_$tag.jsonl" \
      --workload "$wl" --n 4000000 --span 1048576 --seed 424242 >/dev/null 2>&1
  python3 -c "import json; r=json.loads(open('$OUT/pf2_${wl}_$tag.jsonl').readline()); print(f\"$wl $tag ms={r.get('ms',0):.2f} verdict={r['verdict']}\")"
}

for wl in int_cf int_dup; do
  for rep in 1 2 3; do
    run_one $wl 0 off$rep
    run_one $wl auto auto$rep
  done
done
python3 - "$OUT" <<'PYEOF'
import glob, json, statistics, sys
out = sys.argv[1]
for wl in ("int_cf", "int_dup"):
    for arm in ("off", "auto"):
        vals = []
        for p in sorted(glob.glob(f"{out}/pf2_{wl}_{arm}*.jsonl")):
            vals.append(json.loads(open(p).readline())["ms"])
        print(f"{wl} {arm}: median={statistics.median(vals):.2f}ms runs={[round(v,1) for v in vals]}")
PYEOF
