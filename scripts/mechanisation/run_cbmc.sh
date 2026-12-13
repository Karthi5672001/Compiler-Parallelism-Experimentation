#!/usr/bin/env bash
# WP2 CBMC check for the lease lifecycle model.
#   1. Regenerate lifecycle_fsm.{c,h} from lifecycle_spec.py and
#      assert the Python BFS counts match formal_model.cpp
#      (drift gate between spec, C model, and C++ models).
#   2. CBMC verifies the real model (expect VERIFICATION SUCCESSFUL).
#   3. CBMC refutes the weakened model (expect counterexample).
# Exit 0 iff (1) counts match, (2) passes, (3) fails as expected.
set -u
cd "$(dirname "$0")"

echo "== spec counts + codegen =="
python3 lifecycle_spec.py . || { echo "FAIL: spec counts drifted from formal_model.cpp"; exit 1; }

echo "== CBMC real model (expect pass) =="
cbmc --unwind 33 --unwinding-assertions lifecycle_harness.c lifecycle_fsm.c > /tmp/cbmc_real.log 2>&1
rc_real=$?
grep -E "VERIFICATION" /tmp/cbmc_real.log | tail -1
if [ $rc_real -ne 0 ]; then
  echo "FAIL: real model did not verify (rc=$rc_real)"
  tail -20 /tmp/cbmc_real.log
  exit 1
fi

echo "== CBMC weakened model (expect counterexample) =="
cbmc -DWEAKENED --unwind 33 --unwinding-assertions lifecycle_harness.c lifecycle_fsm.c > /tmp/cbmc_weak.log 2>&1
rc_weak=$?
grep -E "VERIFICATION|assertion" /tmp/cbmc_weak.log | tail -3
if [ $rc_weak -eq 0 ]; then
  echo "FAIL: weakened model unexpectedly verified (checker vacuous?)"
  exit 1
fi
if ! grep -q "VERIFICATION FAILED" /tmp/cbmc_weak.log; then
  echo "FAIL: weakened run failed for the wrong reason (see log)"
  tail -20 /tmp/cbmc_weak.log
  exit 1
fi

echo "CBMC CHECK PASSED: real lifecycle model verifies; weakened model refuted"
