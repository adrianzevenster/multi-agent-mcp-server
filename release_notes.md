First tagged release of the local-first multi-agent RAG stack.

## Highlights

- **Local-first**: Ollama inference, Qdrant retrieval, local sentence-transformers embeddings, Postgres/SQLite audit log. No managed AI APIs in the request path. One `docker compose up`.
- **Defensive agent loop**: strict JSON tool protocol with at most one tool call per request, forced finalisation, and a named fallback path for every observed failure mode, all logged per run.
- **Compliance gate**: generated ad copy is validated against the brand rules in code. Forbidden claims and invented figures are rejected; blocked generations retry once with violation feedback before failing closed.
- **Per-agent policies**: system prompt, tool access, and compliance gating declared as data (`app/agents/policies.py`).
- **Eval harness**: `python -m evals.run_eval` measures hard guarantees (no compliance leaks, no empty outputs) and quality rates against a live stack. Baseline vs qwen2.5:7b: 0 hard failures across 21 runs, 86% quality.
- **Tests + CI**: 38 tests pin every guard path without ML dependencies; CI compiles all modules and runs the suite on every push.

## Demo

The attached `release-demo.mp4` (52s) shows the real stack: a live tool call through the registry, grounded compliance-constrained ad generation, the coaching agent, and the audit trail.
