#!/usr/bin/env bash
# WP4 check: compile the delta-equivalence development and assert
# the main theorems are axiom-free.
set -eu
cd "$(dirname "$0")"
coqc DeltaEquivalence.v
coqc CheckAssumptions.v > /tmp/coq_assumptions.log 2>&1 || true
# Print Assumptions may go to stdout captured by coqc; re-run via coqtop
# for a stable log if needed.
cat /tmp/coq_assumptions.log
count=$(grep -c "Closed under the global context" /tmp/coq_assumptions.log || true)
if [ "$count" -lt 3 ]; then
  echo "FAIL: expected 3 axiom-free theorems, found $count"
  exit 1
fi
echo "COQ CHECK PASSED: delta-equivalence theorems are axiom-free"
