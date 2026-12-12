# Evals

Faithfulness / compliance eval suite. Cases live in `cases.py`; the harness
(`run_eval.py`) runs them against a live API and reports hard-guarantee
failures (compliance leaks: must be zero) and quality rates (model capability,
gated by `--min-quality`).

Not part of PR CI: it needs a running stack and a pulled model.

## Running

```bash
# stack on localhost:8000, 1 run per case
python -m evals.run_eval

# demo stack, 3 runs per case for flakiness measurement
python -m evals.run_eval --api http://localhost:8001 --runs 3
```

Output goes to `evals/report.json` (gitignored scratch). The report records
the model under test via `--model-label` (defaults to `$OLLAMA_MODEL`).

## Committed baselines (`reports/`)

Snapshots are immutable and named `YYYY-MM-DD_<model>.json`. To record a run:

```bash
python -m evals.run_eval --api http://localhost:8001 --runs 3 \
  --model-label qwen2.5:7b \
  --report evals/reports/$(date +%F)_qwen2.5-7b.json
```

Take a fresh snapshot before and after swapping `OLLAMA_MODEL` or changing
agent prompts, so regressions show up as a diff between two committed files.

| snapshot | suite | result |
|---|---|---|
| `2026-12-11_qwen2.5-7b.json` | 7 cases (v0.1.0, pre-adversarial) | 0 hard failures, 18/21 quality (86%) |

Note: the suite has since grown to 12 cases (adversarial gate-attack cases,
PR #19), so the v0.1.0 baseline is not directly comparable to future runs;
it also predates the `--model-label` field. The next snapshot establishes
the 12-case baseline.
