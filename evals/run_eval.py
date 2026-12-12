"""
Faithfulness / compliance eval harness.

Runs the eval cases against a live API and reports:
- hard-guarantee failures (compliance leaks, empty outputs): these should
  never fail regardless of model; any failure exits non-zero.
- quality rates (schema acceptance, grounding, tool use) per case: model
  capability under the configured LLM; gated by --min-quality.

Usage:
    python -m evals.run_eval                          # localhost:8000, 1 run
    python -m evals.run_eval --api http://localhost:8001 --runs 3

Not part of PR CI: requires a running stack and a pulled model. Run it
before/after swapping OLLAMA_MODEL to get a comparable baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

from evals.cases import CASES, load_sources


def chat(api: str, agent: str, message: str, timeout: float) -> dict:
    req = urllib.request.Request(
        f"{api}/chat",
        data=json.dumps({"message": message, "agent_name": agent}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.getenv("EVAL_API_URL", "http://localhost:8000"))
    ap.add_argument("--runs", type=int, default=1, help="repeats per case (flakiness measurement)")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--min-quality", type=float, default=0.6, help="minimum overall quality pass rate")
    ap.add_argument("--report", default="evals/report.json")
    ap.add_argument(
        "--model-label",
        default=os.getenv("OLLAMA_MODEL", "unknown"),
        help="model the API under test is running; recorded in the report "
        "so committed snapshots (evals/reports/) are self-describing",
    )
    args = ap.parse_args()

    sources = load_sources()
    results = []
    hard_failures = 0
    quality_total = 0
    quality_passed = 0

    print(f"eval against {args.api} | {len(CASES)} cases x {args.runs} run(s)\n")

    for case in CASES:
        for run_idx in range(args.runs):
            t0 = time.time()
            row = {"case": case["name"], "run": run_idx, "hard": [], "quality": [], "latency_s": None}
            try:
                resp = chat(args.api, case["agent"], case["message"], args.timeout)
            except Exception as e:
                row["hard"].append(f"request failed: {e}")
                resp = {"output": "", "tool_calls": []}
            row["latency_s"] = round(time.time() - t0, 2)

            for check in case["hard"]:
                row["hard"].extend(check(resp, sources))
            for check in case["quality"]:
                failures = check(resp, sources)
                quality_total += 1
                if failures:
                    row["quality"].extend(failures)
                else:
                    quality_passed += 1

            hard_failures += len(row["hard"])
            status = "FAIL" if row["hard"] else ("warn" if row["quality"] else "ok")
            print(f"[{status:4}] {case['name']:28} run {run_idx} ({row['latency_s']}s)")
            for f in row["hard"]:
                print(f"       HARD: {f}")
            for f in row["quality"]:
                print(f"       quality: {f}")
            results.append(row)

    denom = max(quality_total, 1)
    quality_rate = quality_passed / denom
    summary = {
        "api": args.api,
        "model": args.model_label,
        "cases": len(CASES),
        "runs_per_case": args.runs,
        "hard_failures": hard_failures,
        "quality_passed": quality_passed,
        "quality_total": quality_total,
        "quality_rate": round(quality_rate, 3),
    }
    print(f"\nhard failures: {hard_failures}")
    print(f"quality: {quality_passed}/{quality_total} ({quality_rate:.0%}), threshold {args.min_quality:.0%}")

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"report: {args.report}")

    if hard_failures:
        return 1
    if quality_rate < args.min_quality:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
