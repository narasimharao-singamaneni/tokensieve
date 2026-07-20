# TokenSieve – Proxy Gateway Architecture

## 1. System Components

### Ingestion Gateway (FastAPI ASGI)
- **Responsibility:** Owns the edge network interface.
- **Behavior:** Intercepts incoming standard JSON payloads, validates structure using Pydantic contracts, and coordinates execution phases without blocking the primary ASGI event loop.

### Token Profiler Engine (Tiktoken Core)
- **Responsibility:** Owns prompt analytics and volume verification.
- **Behavior:** Calculates real-time input/output token counts using model-specific Byte Pair Encoding (BPE) matrices without mutating payload state. Supports Qwen35B local tokenizer + fallback to cl100k_base.

### Cost Tracker
- **Responsibility:** Maps token counts to USD cost per model tier.
- **Behavior:** Deterministic pricing matrix (mock rates). Returns `cost_usd` in every response envelope.

### Context Compactor (State-Aware Pruner)
- **Responsibility:** Owns historical context optimization.
- **Behavior:** Strips redundant system prompt restatements, flattens tool execution frames, and drops old conversational turns according to strict mathematical thresholds.

### Semantic Routing Engine (ChromaDB Cache)
- **Responsibility:** Owns operational execution placement.
- **Behavior:** Performs low-latency semantic lookup on previous prompt hashes to execute high-speed local hits or routes queries to appropriate infrastructure tiers (Cheap vs. Premium pools).

### Circuit Breaker
- **Responsibility:** Protects against upstream cascading failures.
- **Behavior:** Sliding-window failure-rate monitor. Opens circuit at 5% error rate over 60s window. After 30s timeout, transitions to half-open and allows a probe request.

---

## 2. Ingestion Execution Flow

```markdown
Client Request → Gateway Validation → Token Profiling → Cost Calculation → Circuit Breaker Check → Context Compaction → Semantic Cache Check → Upstream Dispatch (Proxy)
```

1. **Ingest & Validate:** Client targets `TokenSieve` via an OpenAI/Groq compatible HTTP route (`/v1/chat/completions`). The gateway checks payload integrity via Pydantic.
2. **Profile Volume:** The raw payload message array is passed to the Profiler to establish baseline input/output token scale.
3. **Calculate Cost:** Token counts are mapped to USD cost using the deterministic pricing matrix.
4. **Circuit Breaker Check:** Before proxy dispatch, the circuit breaker evaluates failure rate. If open, returns fallback response immediately.
5. **Compact State (Phase 2+):** If total volume exceeds threshold boundaries, the Context Compactor prunes the message frame.
6. **Evaluate Route:** The system looks up intent against local semantic cache metrics to choose the target model tier.
7. **Dispatch Upstream:** The unified payload is forwarded to the external provider using non-blocking asynchronous HTTPX clients with retry logic (exponential backoff, max 2 retries).

---

## 3. Response Envelope

Every response follows this deterministic structure:

```json
{
  "status": "ok",
  "model": "Qwen/Qwen35B-A3B",
  "cost_usd": 0.0012,
  "latency_ms": 42,
  "tokens": {
    "in": 128,
    "out": 64
  },
  "error": null
}
```

When circuit breaker is open:
```json
{
  "status": "fallback",
  "model": "local",
  "cost_usd": 0.0,
  "latency_ms": 1,
  "tokens": { "in": 0, "out": 0 },
  "error": "CircuitOpen"
}
```

---

## 4. Guarantees & Operational Constraints

- **Schema Invariance:** The output payload structure returned to the client must perfectly match standard provider response interfaces, ensuring zero downstream pipeline breakage.
- **Strict Latency Bound:** Internal processing overhead (token tracking + compilation) must stay under 15ms per request.
- **Isolated State:** The compaction algorithm will never manipulate raw user inputs directly; edits are isolated to transient request wrappers.
- **Async-Only:** All I/O is non-blocking. Zero synchronous calls in the hot path.
- **Structured Logging:** JSON logs with `request_id` correlation per request.

---

## 5. Deployment Topology (Phase 3)

```
                    ┌─────────────┐
                    │   nginx     │
                    │  (TLS term) │
                    └──────┬──────┘
                           │
                    ┌──────┴──────┐
                    │  TokenSieve │
                    │  (uvicorn)  │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
        ┌─────▼─────┐ ┌───▼───┐ ┌─────▼─────┐
        │  Redis    │ │Prom   │ │  Upstream  │
        │  (cache)  │ │(met.) │ │  API Pool  │
        └───────────┘ └───────┘ └───────────┘
```

### Infrastructure Components

| Component | Role | Phase |
|-----------|------|-------|
| Nginx | TLS termination, load balancing | Phase 3 |
| TokenSieve | Core proxy gateway | Phase 1-3 |
| Redis | Semantic cache (Phase 2+) | Phase 2+ |
| Prometheus | Metrics scraping | Phase 3 |
| Grafana | Dashboard visualization | Phase 3 |

---

## 6. File Structure

```
tokensieve/
├── app/
│   ├── api/
│   │   ├── middleware.py      # Metrics, request ID middleware
│   │   └── router.py          # /v1/chat/completions route
│   ├── core/
│   │   ├── config.py          # pydantic-settings from .env
│   │   ├── errors.py          # Custom exceptions
│   │   └── circuit_breaker.py # Sliding-window failure monitor
│   ├── models/
│   │   └── schemas.py         # Pydantic request/response schemas
│   ├── services/
│   │   ├── token_counter.py   # TokenProfilingService (tiktoken)
│   │   ├── cost_tracker.py    # CostCalculator
│   │   ├── proxy.py           # ProxyService with circuit breaker
│   │   ├── context_pruner.py  # ContextCompactor (Phase 2+)
│   │   └── tokenization/      # Tokenizer registry & strategies
│   └── main.py                # FastAPI app factory + lifespan
├── tests/
│   ├── test_core.py           # Core phase tests
│   ├── test_phase2.py         # Phase 2 tests
│   └── load_test.py           # Locust load test skeleton
├── infra/metrics/
│   └── prometheus.yml         # Prometheus scrape config
├── .env.example               # Environment variable template
├── Dockerfile                 # Multi-stage build
├── docker-compose.yml         # Local dev stack
└── .github/workflows/ci.yml   # GitHub Actions CI pipeline