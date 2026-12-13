#!/usr/bin/env python3
"""Aggregate agentic_harness verdict JSONL files into a table."""

import json
import sys
from collections import Counter, defaultdict


def main():
    rows = []
    for path in sys.argv[1:]:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    by_workload = defaultdict(list)
    for r in rows:
        by_workload[r["workload"]].append(r)
    total_violations = 0
    for wl in sorted(by_workload):
        verdicts = Counter(r["verdict"] for r in by_workload[wl])
        accepted = [r for r in by_workload[wl] if r["verdict"] == "ACCEPTED"]
        profitable = [r for r in accepted if r.get("profitable")]
        best = max((r.get("speedup", 0.0) for r in accepted), default=0.0)
        viol = sum(1 for r in by_workload[wl]
                   if r["verdict"] == "ORACLE_VIOLATION")
        total_violations += viol
        print(f"{wl}: n={len(by_workload[wl])} verdicts={dict(verdicts)} "
              f"accepted={len(accepted)} profitable={len(profitable)} "
              f"best_speedup={best:.2f}x oracle_violations={viol}")
        for r in by_workload[wl]:
            print(f"  [{r['proposal_index']}] {r['verdict']:<18} "
                  f"{r.get('reason', ''):<45} "
                  f"speedup={r.get('speedup', 0.0):.2f}x "
                  f"backend={r.get('backend', '-')} "
                  f"mode={r.get('mode_hint', '-')}")
    print(f"TOTAL oracle_violations={total_violations} "
          f"(gate: must be 0)")
    return 1 if total_violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
