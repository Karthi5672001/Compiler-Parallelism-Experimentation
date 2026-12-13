#!/usr/bin/env bash
# Criterion-7 regime sweep extension (2026-12-13): axes beyond the
# original lambda table -- grid scale, freeze/reuse amortisation
# over many steps, CIC-4 (4 deposits/particle), FP stream budget.
# Prints one TSV line per run: config..., method dispatch lines
# are emitted verbatim by pic_sim between markers.
set -u
BIN=${PIC_SIM:-/tmp/pic_sim2}
CONTRACT=${PIC_CONTRACT:-/tmp/pic_contract2.json}
export OMP_WAIT_POLICY=PASSIVE

run() {
  echo "### $*"
  "$BIN" "$CONTRACT" "$@" 2>&1 | grep -E '^config|^method='
}

echo "== A: grid scale-out (int, steps=3, mode=all) =="
run --grid 1024 --lambda 10 --cluster 0 --steps 3 --weights int --mode all
run --grid 1024 --lambda 10 --cluster 0.5 --steps 3 --weights int --mode all
run --grid 256 --lambda 1000 --cluster 0 --steps 2 --weights int --mode all

echo "== B: freeze amortisation (int, grid256 lambda16, steps=20) =="
run --grid 256 --lambda 16 --cluster 0 --steps 20 --weights int --freeze --mode seq
run --grid 256 --lambda 16 --cluster 0 --steps 20 --weights int --freeze --mode leased
run --grid 256 --lambda 16 --cluster 0 --steps 20 --weights int --freeze --reuse --mode leased

echo "== C: CIC-4 (int, grid256, steps=3, mode=all) =="
run --grid 256 --lambda 10 --cluster 0 --steps 3 --weights int --scheme cic4 --mode all
run --grid 256 --lambda 100 --cluster 0 --steps 3 --weights int --scheme cic4 --mode all

echo "== D: FP freeze amortisation + stream budget (grid256 lambda16 steps=10) =="
run --grid 256 --lambda 16 --cluster 0 --steps 10 --weights double --freeze --mode seq
run --grid 256 --lambda 16 --cluster 0 --steps 10 --weights double --freeze --mode leased
run --grid 256 --lambda 16 --cluster 0 --steps 10 --weights double --freeze --reuse --mode leased
run --grid 256 --lambda 16 --cluster 0 --steps 10 --weights double --freeze --reuse --stream-budget --mode leased
