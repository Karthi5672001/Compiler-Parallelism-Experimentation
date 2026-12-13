#!/usr/bin/env python3
"""Plan P proposal fuzz tier: mutated proposals must never crash
the harness, never produce an oracle violation, and always
produce a verdict (INVALID / REFUTED_RUNTIME / ACCEPTED).

Mutations are structural (the batch file stays valid JSON):
key deletion/insertion, wrong-type values, numeric extremes,
kind typos, shuffled/duplicated transforms. Truncated-file
handling is checked separately (harness must exit nonzero
gracefully, not crash).

Usage: fuzz_proposals.py HARNESS_BIN CONTRACT_FP CONTRACT_INT
                          [--count N] [--seed S] [--batch B]
Exit nonzero on any crash, missing verdicts, or oracle
violation. Local default count is small; the nightly workflow
uses 20000.
"""

import json
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mutator import dual_proposals, fp_proposals, int_proposals

WRONG_VALUES = [None, True, False, 0, -1, 1, 1e300, 1e-12, 2**63 - 1,
                "", "bogus", "cf", [], {}, [1, 2], {"x": 1}, 4096, -4096]


def mutate(rng, prop):
    p = json.loads(json.dumps(prop))
    action = rng.randrange(9)
    transforms = p.get("transforms")
    if action == 0 and isinstance(transforms, list) and transforms:
        t = rng.choice(transforms)
        if isinstance(t, dict) and t:
            t.pop(rng.choice(list(t.keys())), None)
    elif action == 1 and isinstance(transforms, list) and transforms:
        t = rng.choice(transforms)
        if isinstance(t, dict) and t:
            t[rng.choice(list(t.keys()))] = rng.choice(WRONG_VALUES)
    elif action == 2:
        p[rng.choice(["bogus", "extra", "zzz"])] = rng.choice(WRONG_VALUES)
    elif action == 3 and isinstance(transforms, list):
        p["transforms"] = rng.choice(WRONG_VALUES)
    elif action == 4 and isinstance(transforms, list) and transforms:
        t = rng.choice(transforms)
        if isinstance(t, dict):
            t["kind"] = rng.choice(["", "FP_PLAN", "parallelize",
                                    "fusee", "window ", 3, None])
    elif action == 5:
        p["proposal_version"] = rng.choice([0, 2, "1", None, 1.5])
    elif action == 6 and isinstance(transforms, list) and len(transforms) > 1:
        rng.shuffle(transforms)
    elif action == 7 and isinstance(transforms, list) and transforms:
        transforms.append(dict(rng.choice(transforms)))
    elif isinstance(transforms, list) and transforms:
        t = rng.choice(transforms)
        if isinstance(t, dict):
            t["unknown_key_xyz"] = rng.choice(WRONG_VALUES)
    return p


def run_batch(harness, contract, workload, batch, tmpdir, tag):
    ppath = os.path.join(tmpdir, f"fz_{tag}.json")
    opath = os.path.join(tmpdir, f"fz_{tag}.jsonl")
    with open(ppath, "w") as fh:
        json.dump(batch, fh)
    cmd = [harness, "--contract", contract, "--proposals", ppath,
           "--out", opath, "--workload", workload, "--n", "2000",
           "--span", "256", "--seed", "424242"]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=600)
    if proc.returncode != 0:
        return None, f"harness rc={proc.returncode} stderr={proc.stderr[-400:]}"
    with open(opath) as fh:
        lines = [l for l in fh.read().splitlines() if l.strip()]
    if len(lines) != len(batch):
        return None, f"verdict count {len(lines)} != batch {len(batch)}"
    verdicts = []
    for line in lines:
        try:
            verdicts.append(json.loads(line))
        except Exception as e:
            return None, f"bad verdict json: {e}"
    return verdicts, ""


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    harness, contract_fp, contract_int = sys.argv[1:4]
    count, seed, batch_size = 3000, 1234, 250
    args = sys.argv[4:]
    i = 0
    while i < len(args):
        if args[i] == "--count" and i + 1 < len(args):
            count = int(args[i + 1]); i += 2
        elif args[i] == "--seed" and i + 1 < len(args):
            seed = int(args[i + 1]); i += 2
        elif args[i] == "--batch" and i + 1 < len(args):
            batch_size = int(args[i + 1]); i += 2
        else:
            i += 1
    rng = random.Random(seed)
    seeds = fp_proposals() + int_proposals() + dual_proposals()
    workloads = [("fp_zipf", contract_fp), ("dual_fp", contract_fp),
                 ("int_dup", contract_int)]
    from collections import Counter
    distribution = Counter()
    violations = 0
    with tempfile.TemporaryDirectory() as td:
        done = 0
        batch_no = 0
        while done < count:
            wl, contract = workloads[batch_no % len(workloads)]
            batch = [mutate(rng, rng.choice(seeds))
                     for _ in range(min(batch_size, count - done))]
            verdicts, err = run_batch(harness, contract, wl, batch, td,
                                      str(batch_no))
            if verdicts is None:
                print(f"FAIL batch {batch_no} ({wl}): {err}")
                return 1
            for v in verdicts:
                distribution[v["verdict"]] += 1
                if v["verdict"] == "ORACLE_VIOLATION":
                    violations += 1
            done += len(batch)
            batch_no += 1
            if batch_no % 10 == 0:
                print(f"... {done}/{count} proposals, violations={violations}")
        # Truncated-file handling: graceful nonzero, no crash signal.
        bad = os.path.join(td, "trunc.json")
        with open(bad, "w") as fh:
            fh.write('[{"proposal_version": 1, "transforms": [{"kind": "para')
        proc = subprocess.run(
            [harness, "--contract", contract_fp, "--proposals", bad,
             "--out", os.path.join(td, "trunc.jsonl"), "--workload",
             "fp_zipf", "--n", "100", "--span", "64"],
            capture_output=True, text=True, timeout=120)
        if proc.returncode == 0 or proc.returncode < 0:
            print(f"FAIL truncated file rc={proc.returncode}")
            return 1
    print(f"distribution={dict(distribution)} oracle_violations={violations}")
    if violations:
        print("FAIL: oracle violations present")
        return 1
    print(f"PASS: {count} mutated proposals, 0 crashes, 0 violations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
