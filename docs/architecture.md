# Architecture

## System design

```
┌──────────┐    ┌───────────────┐    ┌──────────┐
│ Your App │ ──▶│   TokenSieve  │ ──▶│    LLM   │
│          │    │   :8000       │    │ :11439   │
└──────────┘    └───────┬───────┘    └──────────┘
                        │
                    Token flow:
                    ┌─────▼──────────────┐
                    │ 1. Incoming request │
                    │    (user messages)  │
                    │                     │
                    │ 2. InputOptimizer   │ ← Dedupe words, merge
                    │    - Word dedup     │   overlapping sentences
                    │    - Sentence merge │
                    │                     │
                    │ 3. OutputBudget     │ ← Control output size
                    │    - Concise hint   │   before generation
                    │    - Max tokens cap │
                    │                     │
                    │ 4. Forward to LLM   │
                    │                     │
                    │ 5. Return enriched  │
                    │    response +       │
                    │    optimization     │
                    │    metadata         │
                    └────────────────────┘
```

## Request flow

When a request hits `/v1/chat/completions`:

1. **Token count (original)** → Count input tokens via tiktoken on raw messages
2. **Input optimization** (if `?optimization=true`):
   - _Word dedup_: scan each message, remove consecutive repeated words
   - _Sentence merge_: for 2+ consecutive user messages, check word overlap (>60% = redundant). Keep the longer one.
   - _Whitespace cleanup_: collapse spaces, trim
   - Re-count tokens after optimization
3. **Output budget** (if `?optimization=true`):
   - _Concise directive_: append `". Be succinct."` to system prompt (or insert as system if absent)
   - _Max tokens estimate_: scan the last user message for intent keywords. If user explicitly set `max_tokens`, respect it. If not, estimate:
     - `summarize`, `TL;DR`, `brief` → 200 tokens
     - `explain`, `describe`, `define` → 500 tokens
     - `design`, `architect` → 1000 tokens
     - default → 500 tokens (capped, prevents runaway generation)
4. **Cost gate**: if estimated cost exceeds `COST_THRESHOLD_USD`, reject with 429
5. **Forward**: proxy to upstream LLM via persistent httpx client (connection pooling)
6. **Response**: return OpenAI-compatible format + `optimization` metadata block

## Component details

### InputOptimizer (`app/services/input_optimizer.py`)
- **Word dedup**: regex-style scan. Compares each word (case-insensitive, stripped of punctuation). If it matches the previous word, skip it. Threshold: 1+ character words.
- **Sentence merge**: pairwise comparison of consecutive user messages. Calculates word set overlap (intersection ÷ smaller set). If overlap ≥ 60%, keeps the longer message (more detail), drops the shorter one.
- **Non-blocking**: all token counting uses the shared `TokenProfilingService` (async).

### OutputBudget (`app/services/output_budget.py`)
- **Concise directive**: minimal 2-word addition (`". Be succinct."`). Appended to existing system prompt if present. Inserted as new system message if absent. Designed to be subtle enough not to confuse the model.
- **Dynamic max_tokens**: keyword-based estimation. Scans the last user message for intent keywords. Falls back to 500 token default cap if no keyword match. Only applies if user didn't explicitly set `max_tokens`.

### ProxyService (`app/services/proxy.py`)
- **Persistent client**: single `httpx.AsyncClient` per service instance. Connection pooling across requests (was creating new client per request → O(n) TCP overhead).
- **Retry**: exponential backoff on 429/5xx errors. Configurable max retries.
- **Circuit breaker**: supported via `CircuitBreaker` class but disabled by default.

### TokenProfilingService (`app/services/token_counter.py`)
- **tiktoken encoders**: loads cl100k_base (OpenAI standard) + o200k_base (GPT-4o) at startup
- **Context-aware counting**: uses `tokens_per_message` framing (4 tokens overhead per message, +2 closure tokens)
- **Lazy fallback**: if local encoder fails, gracefully falls back to cl100k_base

### Router (`app/api/router.py`)
- **Single endpoint**: `POST /v1/chat/completions`
- **Query param**: `?optimization=true|false` overrides .env default
- **Response**: OpenAI-compatible format + `optimization` metadata block

## Why this works

**Output tokens are 2-3x more expensive than input.** A request that spends 40 tokens on input but generates 2000 on output costs ~6x more on output alone.

By preventing verbose generation upfront (directives + max_tokens cap) and trimming redundant input before the LLM sees it, we save on both sides without modifying the LLM's actual response content.

**The key insight:** once the LLM generates tokens, you're billed. Post-processing saves nothing. All optimization must happen **before generation**.
