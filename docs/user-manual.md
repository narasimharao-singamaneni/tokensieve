# User Manual

## How to use TokenSieve

### Setup

1. Install dependencies: `uv sync`
2. Copy `.env.example` to `.env` and configure:
   - `UPSTREAM_API_URL` → your LLM server (e.g., `http://localhost:8000/v1/chat/completions` for Ollama/MLX)
   - `UPSTREAM_API_KEY` → your API key
   - `TOKENSIEVE_PORT` → change if 8000 conflicts (default stays 8000)
3. Start: `uv run main.py`

### Basic usage

Point your app at `http://localhost:8000` instead of your LLM directly. All requests go through TokenSieve.

**Without optimization** (passes through, adds metadata):
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"your-model","messages":[{"role":"user","content":"Hello"}]}'
```

**With optimization** (same + `?optimization=true`):
```bash
curl "http://localhost:8000/v1/chat/completions?optimization=true" \
  -H "Content-Type: application/json" \
  -d '{"model":"your-model","messages":[{"role":"user","content":"Hello"}]}'
```

### What gets optimized

**Word dedup** — your input:
- `"hello hello how are are you"`
- forwarded as: `"hello how are you"`

**Sentence merge** — if you send multiple similar messages:
- `"Tell me about Python"` + `"Can you explain Python"`
- forwarded as one: keeps the more detailed version

**Output budget** — before LLM generates:
- Concise hint added to system prompt (`". Be succinct."`)
- `max_tokens` auto-capped based on request intent:
  - `summarize this` → 200 tokens
  - `explain Python` → 500 tokens
  - `design an architecture` → 1000 tokens
  - explicit `max_tokens` in request → respected (not overridden)

### Response format

Every response includes an `optimization` block:

```json
{
  "id": "chatcmpl-abc123",
  "choices": [{"message":{"content":"..."}}],
  "usage": {
    "prompt_tokens": 19,
    "completion_tokens": 85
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

**`input_tokens_saved`** = tokens removed by word dedup + sentence merge.<br>
**`directive_applied`** = `"inserted"` (added system), `"appended"` (added to existing system), or `"none"`.<br>
**`max_tokens_capped`** = the cap sent to upstream LLM.

### Proving ROI

Compare requests sent twice — once with and once without `?optimization=true`:

```
Baseline:   input=29  output=200  total=229
Optimized:  input=19  output=85   total=104
                      ───────────────
Saved:                10 input + 115 output = 125 total tokens (55%)
```

TokenSieve doesn't report money because each provider charges differently. Compare token counts to prove savings, then calculate cost against your provider's pricing.

### Configuration overrides

All setting defaults from `.env`. Override per-request:

| Parameter | .env variable | Per-request override |
|---|---|---|
| Enable optimization | `CONTEXT_OPTIMIZATION_ENABLED` | `?optimization=true` or `false` |
| Model | `DEFAULT_MODEL` | `body.model` |
| Output cap | *(capped by intent keywords)* | `body.max_tokens` (respected if explicit) |

### Tips

**When optimization is most effective:**
- Long conversations with repeated questions
- Chat apps where users rephrase the same question
- Open-ended prompts without explicit `max_tokens` (auto-capping helps)

**When optimization does minimal work:**
- Clean, well-structured prompts
- Single message requests
- Already-capped requests (high `max_tokens` → less room to save)

**Conciseness directive:**
The hint (`". Be succinct."`) is subtle — the model keeps answering fully but trims rambling. For models that already respond concisely, the directive has minimal effect. For verbose models, expect 20-40% output reduction.
