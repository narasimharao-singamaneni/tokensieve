# TokenSieve – Proxy Gateway Architecture

## 1. System Components

### Ingestion Gateway (FastAPI ASGI)
- **Responsibility:** Owns the edge network interface.
- **Behavior:** Intercepts incoming standard JSON payloads, validates structure using Pydantic contracts, and coordinates execution phases without blocking the primary ASGI event loop.

### Token Profiler Engine (Tiktoken Core)
- **Responsibility:** Owns prompt analytics and volume verification.
- **Behavior:** Calculates real-time input token counts using model-specific Byte Pair Encoding (BPE) matrices without mutating payload state.

### Context Compactor (State-Aware Pruner)
- **Responsibility:** Owns historical context optimization.
- **Behavior:** Strips redundant system prompt restatements, flattens tool execution frames, and drops old conversational turns according to strict mathematical thresholds.

### Semantic Routing Engine (ChromaDB Cache)
- **Responsibility:** Owns operational execution placement.
- **Behavior:** Performs low-latency semantic lookup on previous prompt hashes to execute high-speed local hits or routes queries to appropriate infrastructure tiers (Cheap vs. Premium pools).

---

## 2. Ingestion Execution Flow

```markdown
Client Request → Gateway Validation → Token Profiling → Context Compactor → Semantic Cache Check → Upstream Dispatch
```


1. **Ingest & Validate:** Client targets `TokenSieve` via an OpenAI/Groq compatible HTTP route. The gateway checks payload integrity via Pydantic.
2. **Profile Volume:** The raw payload message array is passed to the Profiler to establish baseline token scale.
3. **Compact State:** If total volume exceeds threshold boundaries, the Context Compactor prunes the message frame.
4. **Evaluate Route:** The system looks up intent against local semantic cache metrics to choose the target model tier.
5. **Dispatch Upstream:** The unified payload is forwarded to the external provider using non-blocking asynchronous HTTPX clients.

---

## 3. Guarantees & Operational Constraints

- **Schema Invariance:** The output payload structure returned to the client must perfectly match standard provider response interfaces, ensuring zero downstream pipeline breakage.
- **Strict Latency Bound:** Internal processing overhead (token tracking + compilation) must stay under 15ms per request.
- **Isolated State:** The compaction algorithm will never manipulate raw user inputs directly; edits are isolated to transient request wrappers.