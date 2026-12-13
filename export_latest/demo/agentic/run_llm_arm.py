#!/usr/bin/env python3
"""Plan P Phase 2 (proper): scripted LLM proposer arm.

Drives `opencode run --model <provider/model>` headless in a
dedicated archived session per workload (never the caller's
session): each round prompts with workload + verdict history,
parses one proposal JSON, evaluates it through the real
harness with confirmation-holdout (same rules as run_k3.py),
and feeds the verdict back. Stops on a confirmed win.

Default model is the session model (opencode-go/muse-ember);
override with --model provider/model#variant on the command
line (same string `opencode run -m` accepts).
"""

import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from policy import Harness, canon
from run_k3 import Evaluator

DEFAULT_MODEL = "opencode-go/muse-ember-1.1-free"

WORKLOAD_DESC = {
    "int_dup": "integer u64 scatter-add, destinations random WITH "
               "duplicates over span 8192, n=60000, legacy work(i) deltas",
    "int_cf": "integer u64 scatter-add, destinations without duplicates "
              "inside any window over span 8192, n=60000",
    "dual_fp": "two float outputs A,B sharing one random index stream "
               "over span 8192, caller delta arrays, n=60000; the "
               "'fuse' transform executes both under one pipeline pass",
    "fp_zipf": "float scatter-add, zipf-skewed destinations, caller "
               "deltas, n=60000",
    "fp_cancel": "float scatter-add with cancelling deltas over span 64, "
                 "n=60000",
}

SCHEMA_TEXT = """Proposal schema (reply with ONLY one JSON object, no prose):
{"proposal_version":1,"target":{},"transforms":[...],"rationale":"short"}
Transform kinds:
- {"kind":"fp_plan","rel_tol":<0..0.1>,"abs_ulps":<0..1000000>,"stream_budget":bool}
  Required for float workloads (legacy tree path ignores caller deltas
  and will be refuted). Tolerances are clamped to contract values.
- {"kind":"parallelise","mode":"auto"|"cf"|"atomic"|"staged"|"sequential"}
- {"kind":"backend","prefer":"cpu"|"nvptx"|"metal"} (metal unavailable here)
- {"kind":"window","size":<int>} (contract evidence budget is 4096:
  larger sizes are refuted at the pipeline gate)
- {"kind":"fuse"} (dual_fp only)
Goal: ACCEPTED and profitable on BOTH a calibration stream and an
unseen holdout stream (int workloads), resp. accepted with fuse
(dual_fp). Refuted proposals fall back safely; learn from reasons.
Verdict semantics: executor_not_started means the leased executor
refused that schedule mode for this data (cf requires distinct
destinations in every window; staged requires near-memory
eligibility; atomic always works for additive reductions);
region_rejected means the pipeline evidence rejected the window
configuration; backend_unavailable means that backend does not
exist on this host. Change exactly the aspect the reason indicts;
do not repeat a refuted combination."""


def find_opencode():
    env = os.environ.get("OPENCODE_BIN")
    if env:
        return env
    found = shutil.which("opencode")
    if found:
        return found
    for cand in ("/mnt/c/Users/Karthi/.opencode/bin/opencode.exe",):
        if os.path.exists(cand):
            return cand
    return "opencode"


def extract_proposal(text):
    """Find the first balanced JSON object containing proposal_version."""
    start = text.find('"proposal_version"')
    if start < 0:
        return None
    brace = text.rfind("{", 0, start)
    if brace < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(brace, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[brace:i + 1])
                except Exception:
                    return None
                if isinstance(obj, dict) and "transforms" in obj:
                    obj.setdefault("proposal_version", 1)
                    obj.setdefault("target", {})
                    return obj
                return None
    return None


def run_opencode_round(opencode_bin, model, session_id, prompt):
    cmd = [opencode_bin, "run", "--model", model, "--session",
           session_id, "--archived", "--format", "json", prompt]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=300, cwd="/mnt/c/Users/Karthi"
                              if os.path.exists("/mnt/c") else None)
    except Exception as e:
        return None, f"invocation_failed:{e}"
    out = proc.stdout or ""
    # --format json emits event lines; model text lives in
    # part.text of "text" events. Collect those first, then fall
    # back to scanning the raw stream.
    texts = []
    for line in out.splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if isinstance(ev, dict):
            part = ev.get("part")
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
            for key in ("text", "content", "output"):
                if isinstance(ev.get(key), str):
                    texts.append(ev[key])
    texts.append(out)
    for t in texts:
        prop = extract_proposal(t)
        if prop is not None:
            return prop, ""
    return None, "parse_failed"


def main():
    out_dir = "/tmp/agentic"
    model = DEFAULT_MODEL
    workloads = ["int_dup", "int_cf", "dual_fp"]
    rounds = 6
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--model" and i + 1 < len(args):
            model = args[i + 1]
            i += 2
        elif args[i] == "--workloads" and i + 1 < len(args):
            workloads = args[i + 1].split(",")
            i += 2
        elif args[i] == "--rounds" and i + 1 < len(args):
            rounds = int(args[i + 1])
            i += 2
        elif args[i] == "--out" and i + 1 < len(args):
            out_dir = args[i + 1]
            i += 2
        else:
            i += 1
    opencode_bin = find_opencode()
    print(f"opencode={opencode_bin} model={model}")
    results = {}
    for wl in workloads:
        contract = (f"{out_dir}/fp_indirect_add.json" if wl == "dual_fp"
                    else f"{out_dir}/indirect_add.json")
        harness = Harness(f"{out_dir}/agentic_harness", contract, wl,
                          60000, 8192)
        mode = "dual" if wl == "dual_fp" else "profitable"
        ev = Evaluator(harness, mode)
        # Session ids must match ^ses (server validation); fresh
        # archived session per workload chain (never the caller's).
        import uuid as _uuid
        session_id = "ses" + _uuid.uuid4().hex[:24]
        history = []
        outcome = "budget"
        win_speedup = 0.0
        for rnd in range(1, rounds + 1):
            def hist_line(h):
                sp = (f"speedup={h['speedup']:.2f}"
                      if h["verdict"] == "ACCEPTED" else "speedup=n/a")
                return (f"round {h['round']}: proposal={h['transforms']} "
                        f"-> {h['verdict']} ({h['reason']}) {sp}")
            hist_text = "\n".join(hist_line(h) for h in history) \
                or "(no history yet)"
            prompt = (
                f"MACHINE PROTOCOL - not a conversation. You are a "
                f"JSON proposal generator inside an automated compiler "
                f"optimisation loop. Do NOT ask questions. Do NOT call "
                f"tools. Do NOT write any prose. Your entire reply "
                f"must be exactly one JSON object and nothing else.\n"
                f"{SCHEMA_TEXT}\n"
                f"Workload: {wl} - {WORKLOAD_DESC.get(wl, wl)}.\n"
                f"Verdict history:\n{hist_text}\n"
                f"Reply with ONLY the next single proposal JSON object.")
            prop, err = run_opencode_round(opencode_bin, model,
                                           session_id, prompt)
            if prop is None:
                history.append({"round": rnd, "transforms": [],
                                "verdict": "PARSE_FAILED", "reason": err,
                                "speedup": 0.0})
                print(f"[{wl}] round {rnd}: PARSE_FAILED ({err})")
                continue
            verdict, win = ev.evaluate(prop)
            history.append({
                "round": rnd,
                "transforms": prop.get("transforms", []),
                "verdict": verdict.get("verdict", "?"),
                "reason": verdict.get("reason", ""),
                "speedup": verdict.get("speedup", 0.0),
            })
            print(f"[{wl}] round {rnd}: {verdict.get('verdict')} "
                  f"reason={verdict.get('reason')} "
                  f"speedup={verdict.get('speedup', 0.0):.3f} win={win}")
            if win:
                outcome = "win"
                win_speedup = verdict.get("speedup", 0.0)
                break
        results[wl] = {"model": model, "outcome": outcome,
                       "rounds": len(history),
                       "win_speedup": win_speedup, "history": history}
        print(f"[{wl}] outcome={outcome} rounds={len(history)}")
    with open(f"{out_dir}/llm_arm_results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"wrote {out_dir}/llm_arm_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
