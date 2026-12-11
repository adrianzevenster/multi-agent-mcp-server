# Multi Agent RAG MCP

A **local-first agent + RAG stack**: Ollama for inference, Qdrant for retrieval, FastAPI for the agent runtime and tool registry, Streamlit for the UI, and an audit log of every step every agent takes. No managed AI APIs anywhere in the request path.

```
User/UI
  |
  v
API (/chat)
  |
  +--> ToolCallingAgent (strict JSON protocol)
  |       |
  |       +--> ToolRegistry --> rag_search --> Qdrant (top-k chunks)
  |       |
  |       +--> LLM runtime (Ollama or any OpenAI-compatible server)
  |
  +--> Event log (every message, raw LLM output, tool call, tool result)
```

## What's in the box

| Piece | Where | What it does |
|---|---|---|
| Agent loop | `app/agents/tool_calling_agent.py` | Strict JSON tool protocol, max one tool call per request, forced finalisation, guards against fabricated retrieval evidence and empty finals |
| Agent personas | `app/agents/system_prompts.py` | `default` (tool calling), `fastfinance_ads` (compliance-constrained ad copy), `school_of_hard_knocks` (coaching) |
| Tool registry | `app/mcp/` | HTTP tool registry: `GET /mcp/tools`, `POST /mcp/call` |
| RAG | `app/rag/` | Paragraph chunking, `all-mpnet-base-v2` embeddings with a content-hash SQLite cache, raw-HTTP Qdrant client |
| Audit log | `app/core/logging_db.py` | Every event with `run_id`; replay via `GET /events` |
| UI | `app/ui/streamlit_app.py` | Drive agents, inspect tool calls and events |

> Naming note: the `/mcp/*` endpoints are an MCP-*style* HTTP tool registry, not an implementation of the Model Context Protocol. MCP clients cannot connect to them.

## Quickstart

Requires Docker + Docker Compose. First start pulls the LLM (via `ollama-init`) and the embedding model, so give it a few minutes.

```bash
cp .env.example .env
docker compose up -d --build

# seed the Fast Finance demo documents into Qdrant
docker compose --profile seed run --rm rag-seed
```

Then:

- UI: http://localhost:8501
- API: http://localhost:8001 (container port 8000) with docs at `/docs`
- Qdrant: http://localhost:6333

Smoke test:

```bash
curl -s -X POST http://localhost:8001/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Call the ping tool and report the timestamp.","agent_name":"default"}'
```

## Agents

`POST /chat` takes `message`, optional `run_id`, and `agent_name`:

- **default**: tool-calling agent. May call exactly one tool (`ping`, `add`, `rag_search`, ...) then must finalise.
- **fastfinance_ads**: generates ad copy for a fictional lender as a fixed JSON schema. Grounded in brand/product documents retrieved from Qdrant; the schema is validated (three ads, mandatory disclaimer) before the response is accepted.
- **school_of_hard_knocks**: blunt coaching persona, fixed section format, tools disabled.

Capabilities are declared per agent in `app/agents/policies.py` (system prompt, tool access, compliance gating) and enforced by the loop, not just requested in the prompt. If a tools-disabled agent emits a tool call, the agent re-prompts once with tools stripped. Adding an agent is a new `AgentPolicy` entry.

## Observability

Every run writes an event trail: `user_message`, `llm_raw` (verbatim model output), `tool_call`, `tool_result`, `tool_error`, and a named `final_*` event for every exit path (`final`, `final_fallback`, `final_forced`, `final_typeless_json`, `final_empty_coerced`, ...).

```bash
curl 'http://localhost:8001/events?limit=50&run_id=<id>'
```

The guards in the agent loop exist because this log made specific misbehaviours visible; the tests in `tests/` pin each one.

## Configuration

All settings come from env vars (see `app/core/config.py` for defaults):

```bash
LLM_PROVIDER=ollama              # or openai_compat (llama.cpp server, vLLM, LM Studio)
OLLAMA_BASE_URL=http://ollama:11434
OLLAMA_MODEL=llama3.1:8b         # any pulled Ollama model works

QDRANT_URL=http://qdrant:6333
QDRANT_COLLECTION=monc_rag
EMBED_MODEL=sentence-transformers/all-mpnet-base-v2
EMBED_DIM=768
RAG_TOP_K=8
RAG_MIN_SCORE=0.25

DATABASE_URL=postgresql+psycopg2://postgres:postgres@postgres:5432/mcp
REQUIRE_DB=true                  # fail fast if the event DB is down
```

Swapping the model is a config change: set `OLLAMA_MODEL` and restart the API container. The smaller the model, the more the defensive loop earns its keep.

## Ingestion

Drop `.md`/`.txt` files into `data/rag_resources/` and run:

```bash
docker compose exec api python scripts/ingest_folder.py
```

Chunks are split on paragraphs, embedded locally, cached by content hash (re-ingesting only embeds what changed), and upserted into Qdrant with `brand` / `country` / `source_type` metadata for filtered retrieval.

## Compliance gate

Generated ad copy is validated before it leaves the agent (`app/agents/compliance.py`):

- **Forbidden claims** from the brand guidelines are rejected: "instant", "guaranteed approval", timelines ("same day", "24 hours", "within N days"), "risk-free", "no credit checks".
- **Invented figures** are rejected: any monetary amount, rate, or "up to X" claim that does not appear in the retrieved context is treated as fabricated.
- The mandatory disclaimer and three-ad schema are enforced.

On a violation, the agent retries generation once with the violation list fed back as explicit instructions (`compliance_retry` event); if the retry is still non-compliant, the caller gets an explanation ("Ad copy blocked by compliance checks: ...") and a `final_blocked_compliance` event records the details. The rules live in data as documents *and* in code as the gate; the prompt asks, the gate enforces.

## Development

```bash
pip install -r requirements.txt   # API deps + streamlit + pytest
python -m pytest tests/ -q
```

CI (`.github/workflows/ci.yml`) compiles every module and runs the agent guard tests on each push and PR.

### Eval harness

`evals/` measures model behavior against a running stack; it is not part of PR CI because it needs a pulled model:

```bash
python -m evals.run_eval --api http://localhost:8001 --runs 3
```

Two severities:

- **Hard guarantees** (any failure exits non-zero): no compliance violation ever reaches the caller, no empty outputs.
- **Quality rates** (threshold via `--min-quality`): ad copy accepted by the gate first try, correct tool selection, figures grounded in sources, coaching responses of usable length.

Run it before and after changing `OLLAMA_MODEL` to compare models on your actual workload; the JSON report lands in `evals/report.json`.

## Troubleshooting

- **404 from Ollama on `/api/chat`**: the model isn't pulled. `docker compose exec ollama ollama pull <model>`.
- **Qdrant unreachable**: `curl http://localhost:6333/collections`. The API degrades gracefully (retrieval returns no hits) unless `REQUIRE_QDRANT=true`.
- **Empty or odd agent outputs**: `GET /events?run_id=...` and read the `llm_raw` events; the exit-path event name tells you which guard fired.

## Roadmap

- Chunk-level reranking and inline citations (chunk IDs are already returned)
- Streaming responses
- Multi-collection routing per domain
