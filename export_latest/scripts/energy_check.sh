#!/usr/bin/env bash
# V7.0 Tier-2 energy validation: correlate the runtime's activity
# accounting (staged/merged/atomic bytes from --activity-report,
# a proxy) with measured package power from powermetrics on macOS.
#
# Usage: scripts/energy_check.sh [contract_test] [N] [contract.json]
# Env: ENERGY_ROUNDS (default 3) idle/loaded sample rounds; the
# median implied mJ/MB over positive-delta rounds is printed last.
#
# Requires passwordless sudo for powermetrics; without it this
# prints SKIP and exits 0 (run it interactively with sudo access to
# get numbers). Output: idle vs loaded average CPU+GPU power while
# the mixed workload runs, and the implied milliJoules per MB of
# accounted activity bytes. This validates the proxy's scale; it does
# not attribute energy to individual windows.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
BIN=${1:-"$ROOT/semantic-leases-v5_16/contract_test"}
N=${2:-200000}
CONTRACT=${3:-"$ROOT/contract_from_llvm.json"}

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "SKIP: energy validation requires macOS powermetrics"
  exit 0
fi
if [[ ! -x "$BIN" ]]; then
  echo "SKIP: runtime not found at $BIN (run make -C semantic-leases-v5_16)"
  exit 0
fi
if ! sudo -n true 2>/dev/null; then
  echo "SKIP: powermetrics needs passwordless sudo; re-run interactively:"
  echo "  sudo -n true   # or adjust this script for your sudo setup"
  exit 0
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# Accounted activity bytes for the mixed pattern (the workload the
# loaded window runs): staged + merged + atomic updates at 8 B each.
ACTIVITY_BYTES=$("$BIN" --activity-report "$N" "$CONTRACT" 2>/dev/null | awk -F, '
  $1 == "mixed" { total = $7 + $8 + $6 * 8 }
  END { print total + 0 }')
if [[ -z "$ACTIVITY_BYTES" || "$ACTIVITY_BYTES" == "0" ]]; then
  echo "FAIL: could not obtain mixed-pattern activity bytes from $BIN --activity-report"
  exit 1
fi
PER_PATTERN_BYTES=$ACTIVITY_BYTES

# Average CPU+GPU power (mW) over one powermetrics capture.
sample_power() {
  local samples=$1 out=$2
  sudo powermetrics --samplers cpu_power,gpu_power \
    -i 1000 -n "$samples" > "$out" 2>/dev/null || return 1
  awk '
    tolower($0) ~ /cpu power/ { for (i = 1; i <= NF; ++i) if ($i ~ /^[0-9]+(\.[0-9]+)?$/) { cpu += $i; nc++ } }
    tolower($0) ~ /gpu power/ { for (i = 1; i <= NF; ++i) if ($i ~ /^[0-9]+(\.[0-9]+)?$/) { gpu += $i; ng++ } }
    END {
      if (nc == 0 && ng == 0) exit 1
      printf "%.1f\n", (nc ? cpu / nc : 0) + (ng ? gpu / ng : 0)
    }' "$out"
}

ROUNDS=${ENERGY_ROUNDS:-3}
RESULTS="$TMP/results.txt"
: > "$RESULTS"

for ((round = 1; round <= ROUNDS; round++)); do
  IDLE_MW=$(sample_power 5 "$TMP/idle.$round.txt") || {
    echo "SKIP: powermetrics produced no CPU/GPU power readings"
    exit 0
  }

  # Loaded capture: run the mixed workload in a loop while sampling.
  RUNS_FILE="$TMP/runs.txt"
  echo 0 > "$RUNS_FILE"
  (
    while :; do
      "$BIN" "$N" mixed "$CONTRACT" >/dev/null 2>&1 || exit 0
      runs=$(cat "$RUNS_FILE")
      echo $((runs + 1)) > "$RUNS_FILE"
    done
  ) &
  WORKLOAD_PID=$!
  LOADED_MW=$(sample_power 10 "$TMP/loaded.$round.txt") || LOADED_MW=""
  kill "$WORKLOAD_PID" 2>/dev/null
  wait "$WORKLOAD_PID" 2>/dev/null
  RUNS=$(cat "$RUNS_FILE")

  if [[ -z "$LOADED_MW" ]]; then
    echo "round=$round loaded capture failed (skipped)"
    continue
  fi

  # Convert with awk (mW -> W, x10 s window, bytes -> MB). The
  # IMPLIED= line (mJ/MB, or -1 when the delta is non-positive:
  # noise) is collected for the cross-round median.
  ROUND_OUT=$(awk -v round="$round" -v idle="$IDLE_MW" -v loaded="$LOADED_MW" \
      -v bytes="$PER_PATTERN_BYTES" -v runs="$RUNS" '
    BEGIN {
      delta_mw = loaded - idle
      joules = delta_mw / 1000.0 * 10.0
      total_mb = bytes * runs / 1048576.0
      printf "round=%d idle_mw=%.1f loaded_mw=%.1f delta_mw=%.1f\n", round, idle, loaded, delta_mw
      printf "round=%d workload_runs=%d activity_bytes_per_run=%d\n", round, runs, bytes
      implied = -1
      if (total_mb > 0 && joules > 0) {
        implied = joules * 1000.0 / total_mb
        printf "round=%d implied_mj_per_mb=%.3f\n", round, implied
      } else {
        printf "round=%d implied_mj_per_mb=nonpositive-delta\n", round
      }
      printf "IMPLIED=%.3f\n", implied
    }')
  echo "$ROUND_OUT"
  echo "$ROUND_OUT" | sed -n 's/^IMPLIED=//p' >> "$RESULTS"
done

awk '
  $1 > 0 { vals[++n] = $1 }
  END {
    if (n == 0) {
      print "median_of_rounds=none (all rounds non-positive delta; inconclusive)"
      exit 0
    }
    for (i = 1; i <= n; ++i) for (j = i + 1; j <= n; ++j)
      if (vals[j] < vals[i]) { t = vals[i]; vals[i] = vals[j]; vals[j] = t }
    median = (n % 2) ? vals[(n + 1) / 2] : (vals[n / 2] + vals[n / 2 + 1]) / 2
    printf "median_of_rounds=%d positive_rounds=%d mj_per_mb=%.3f\n", n, n, median
  }' "$RESULTS"
echo "energy_check complete (median over $ROUNDS rounds of 10 s loaded windows; ENERGY_ROUNDS=1 for a single round)"
