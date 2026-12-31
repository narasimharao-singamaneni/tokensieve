# TokenSieve

**LLM token optimizer — reduce input and output tokens without losing meaning.**

> **Status: archived learning project (2026).** This repo is published as a reference for
> exploring LLM token-cost optimization (input dedup, output budgeting, cost tracking).
> The core optimizations below are implemented; `PRODUCTION_PATH.md` and the slide decks
> describe aspirational features that were never built. Not maintained — no support.

TokenSieve sits between your app and your LLM API. It intercepts requests, optimizes the content, and forwards the reduced version — saving you tokens on both input and output side. Output tokens are 2-3x more expensive than input, and TokenSieve tackles both.

## What it does

**Before the LLM sees your request:**
- Removes repeated words: `"hello hello how are are you"` → `"hello how are you"`
- Merges overlapping messages: if you send `"What is Python?"` + `"Can you explain Python?"`, it keeps one, not both
- Normalizes whitespace

**After input is optimized, before LLM generates:**
- Applies a minimal conciseness directive (`". Be succinct."`) so the model naturally produces shorter output
- Estimates an appropriate `max_tokens` cap based on what the user asked (summarize → 200 tokens, explain → 500, design → 1000)

**Every response includes** `optimization` metadata so you can measure the token savings.

## Quick start

```bash
# Install
uv sync

# Configure (copy .env.example → .env, edit upstream URL + key)
cp .env.example .env

# Start server on port 8000
uv run main.py

# Test
curl http://localhost:8000/health
```

## Test it

**Without optimization (baseline):**
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"your-model","messages":[
    {"role":"user","content":"hello hello how are are you"}
  ]}'
```

**With optimization (same request + `?optimization=true`):**
```bash
curl "http://localhost:8000/v1/chat/completions?optimization=true" \
  -H "Content-Type: application/json" \
  -d '{"model":"your-model","messages":[
    {"role":"user","content":"hello hello how are are you"}
  ]}'
```

Compare the `optimization` field in both responses to see tokens saved.

## Response format

TokenSieve returns standard OpenAI-compatible responses with an added `optimization` block:

```json
{
  "choices": [...],
  "usage": {
    "prompt_tokens": 19,
    "completion_tokens": 85,
    "total_tokens": 104
  },
  "optimization": {
    "enabled": true,
    "input_tokens_original": 29,
    "input_tokens_optimized": 19,
    "input_tokens_saved": 10,
    "output_tokens": 85,
    "directive_applied": "inserted",
    "max_tokens_capped": 500
  }
}
```

**No money amounts** — each LLM provider charges differently. Compare token counts to prove ROI.

## Configuration (.env)

| Variable | Default | Description |
|---|---|---|
| `UPSTREAM_API_URL` | `http://localhost:11439/api` | Your LLM server base URL (Ollama-style) |
| `UPSTREAM_API_KEY` | *(optional)* | API key forwarded to your LLM provider |
| `TOKENSIEVE_PORT` | `8000` | TokenSieve listen port |
| `COST_THRESHOLD_USD` | `0.50` | Reject requests estimated above this |
| `CONTEXT_OPTIMIZATION_ENABLED` | `false` | Default optimization state (override via `?optimization=true`) |
| `PROXY_TIMEOUT` | `60` | Seconds before upstream timeout |

## Benchmarking

```bash
uv run bench.py --requests 15
```

Runs 15 requests per context size (short, medium, long) with and without optimization. Outputs benchmarks/latest.json.

## Project structure

```
tokensieve/
├── app/
│   ├── main.py              # FastAPI app + lifespan
│   ├── api/
│   │   └── router.py        # /v1/chat/completions endpoint
│   ├── core/
│   │   ├── config.py        # Settings (pydantic-settings)
│   │   └── errors.py        # Custom exceptions
│   ├── models/
│   │   └── schemas.py       # Pydantic request/response models
│   └── services/
│       ├── input_optimizer.py    # Word dedup + sentence merge
│       ├── output_budget.py      # Concise directive + dynamic max_tokens
│       ├── proxy.py              # Persistent HTTP client for upstream
│       ├── token_counter.py      # tiktoken input/output counting
│       └── cost_tracker.py       # Pricing tiers
├── main.py                 # CLI entry point
├── bench.py                # Benchmark runner
├── pyproject.toml          # Project config + uv
└── tests/                  # Test suite
```

## Testing

```bash
uv run pytest tests/ -v
uv run pytest tests/ --cov=app --cov-report=term-missing
```

## Docker

```bash
docker-compose up --build
```

## License

MIT
