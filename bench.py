#!/usr/bin/env python3
"""TokenSieve Benchmark — Gateway benchmark with baseline/pruned/savings comparison.

Usage:
    uv run bench.py --requests 3

Metrics reported per context size:
    - Latency (p50, p95, avg) in milliseconds
    - Input/output token counts (baseline vs pruned)
    - Token savings percentage
    - Success/error rates

Outputs:
    - Console table with latency stats and savings
    - JSON report at benchmarks/latest.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any


# ── Gateway endpoint ──────────────────────────────────────────────────────
GATEWAY_URL = os.getenv("BENCHMARK_GATEWAY", "http://localhost:8000/v1/chat/completions")


# ── Context length payloads ──────────────────────────────────────────────

def _build_context_payload(model: str, config_key: str) -> dict[str, Any]:
    """Build benchmark payload for a given context size."""
    configs = {
        "short": {
            "system": "You are a helpful assistant. Provide concise and accurate answers.",
            "turns": [
                ("user", "What is Python?"),
                ("assistant", "Python is a high-level programming language known for readability."),
                ("user", "Is it good for web development?"),
                ("assistant", "Yes, Python is excellent for web development with frameworks like Django and FastAPI."),
            ],
            "final_user": "Summarize what we discussed above.",
        },
        "medium": {
            "system": (
                "You are an expert software engineer assistant. You provide detailed technical "
                "answers, code examples, and architectural guidance. Your responses should be "
                "accurate, well-structured, and helpful for developers of all skill levels.\n\n"
                "Key guidelines:\n"
                "- Always explain your reasoning\n"
                "- Provide code examples when relevant\n"
                "- Mention best practices and potential pitfalls\n"
                "- Be concise but thorough\n\n"
            ),
            "turns": [
                ("user", "What are the best practices for REST API design?"),
                ("assistant", (
                    "Here are key REST API design best practices:\n\n"
                    "1. Use proper HTTP methods: GET for retrieval, POST for creation,\n"
                    "   PUT/PATCH for updates, DELETE for removal.\n\n"
                    "2. Use nouns not verbs in endpoints:\n"
                    "   - /users (correct) vs /get_users (incorrect)\n\n"
                    "3. Version your API: /v1/users, /v2/users\n\n"
                    "4. Use proper status codes:\n"
                    "   - 200 OK, 201 Created, 204 No Content\n"
                    "   - 400 Bad Request, 401 Unauthorized, 404 Not Found\n"
                    "   - 500 Internal Server Error\n\n"
                    "5. Support pagination, filtering, and sorting.\n\n"
                )),
                ("user", "How do I handle authentication in my API?"),
                ("assistant", (
                    "For API authentication, consider these approaches:\n\n"
                    "1. **API Keys**: Simple but less secure. Use for service-to-service.\n\n"
                    "2. **JWT (JSON Web Tokens)**: Stateless, ideal for microservices.\n"
                    "   - Store in memory or localStorage\n"
                    "   - Set reasonable expiration times\n"
                    "   - Always use HTTPS\n\n"
                    "3. **OAuth 2.0**: Industry standard for delegated access.\n"
                    "   - Use existing providers (Google, GitHub) when possible\n"
                    "   - Implement PKCE for public clients\n\n"
                    "4. **mTLS**: Mutual TLS for high-security requirements.\n\n"
                    "Recommendation: Start with JWT + refresh tokens for most use cases.\n\n"
                )),
                ("user", "What about rate limiting and CORS?"),
                ("assistant", (
                    "Rate limiting and CORS are critical for API security:\n\n"
                    "**Rate Limiting:**\n"
                    "- Use token bucket or sliding window algorithms\n"
                    "- Return standard headers: X-RateLimit-Limit, X-RateLimit-Remaining\n"
                    "- Consider per-user and global limits\n"
                    "- Redis is ideal for distributed rate limiting\n\n"
                    "**CORS:**\n"
                    "- Be specific with allowed origins (never use * in production)\n"
                    "- Use preflight caching via Access-Control-Max-Age\n"
                    "- Only expose necessary headers with Access-Control-Expose-Headers\n"
                    "- Handle credentials carefully with Access-Control-Allow-Credentials\n\n"
                )),
            ],
            "final_user": (
                "Given everything we've discussed about REST APIs, authentication, and rate limiting,\n"
                "what would be your recommended architecture for building a production-ready API?\n"
                "Please provide a high-level design with technology recommendations.\n"
            ),
        },
        "long": {
            "system": (
                "You are a senior principal engineer and architect. You specialize in distributed "
                "systems, microservices architecture, database design, and cloud infrastructure.\n\n"
                "When answering questions:\n"
                "- Provide detailed architectural diagrams in text form\n"
                "- Consider scalability, reliability, and cost implications\n"
                "- Mention trade-offs between different approaches\n"
                "- Reference real-world examples when applicable\n"
                "- Include performance considerations and monitoring strategies\n\n"
                "Your expertise areas include:\n"
                "- Kubernetes and container orchestration\n"
                "- Event-driven architecture and message queues\n"
                "- Database sharding, replication, and consistency models\n"
                "- CDN design and edge computing\n"
                "- CI/CD pipelines and DevOps practices\n"
                "- Security: zero-trust, WAF, DDoS protection\n"
                "- Observability: metrics, logging, tracing\n"
                "- Capacity planning and auto-scaling strategies\n\n"
            ),
            "turns": [
                ("user", (
                    "I need to design a scalable e-commerce platform. What's your recommended "
                    "microservices architecture? We expect 1M+ users."
                )),
                ("assistant", (
                    "For a 1M+ user e-commerce platform, here's my recommended architecture:\n\n"
                    "**Core Services:**\n"
                    "1. **API Gateway** (Kong/Traefik) - Rate limiting, auth, routing\n"
                    "2. **User Service** - Auth, profiles, preferences\n"
                    "3. **Product Catalog** - Product info, categories, search\n"
                    "4. **Order Service** - Order lifecycle, state machine\n"
                    "5. **Payment Service** - Integration with Stripe/PayPal\n"
                    "6. **Inventory Service** - Stock management, warehousing\n"
                    "7. **Cart Service** - Shopping cart, wishlists (Redis-backed)\n"
                    "8. **Notification Service** - Email, SMS, push\n"
                    "9. **Review/Recommendation Service** - ML-based suggestions\n"
                    "10. **Analytics Service** - Real-time metrics, dashboards\n\n"
                    "**Data Layer:**\n"
                    "- PostgreSQL (relational data), MongoDB (catalog docs), Redis (cache/session)\n"
                    "- Elasticsearch for product search\n"
                    "- S3 + CDN for media assets\n\n"
                )),
                ("user", (
                    "How should I handle the database design for orders? This is critical."
                )),
                ("assistant", (
                    "**Order Database Design:**\n\n"
                    "Use a **polyglot persistence** approach:\n\n"
                    "**Orders PostgreSQL Schema:**\n"
                    "- Use separate tables: orders, order_items, order_payments\n"
                    "- Add partitioning by date for write scalability\n"
                    "- Implement optimistic locking (version column)\n"
                    "- Use event sourcing for audit trail\n\n"
                    "**Order State Machine:**\n"
                    "pending -> confirmed -> paid -> processing -> shipped -> delivered\n"
                    "                              -> cancelled\n\n"
                    "**Key considerations:**\n"
                    "- Saga pattern for distributed transactions\n"
                    "- CQRS for read/write separation on order queries\n"
                    "- Eventual consistency for inventory deduplication\n"
                    "- CDC (Change Data Capture) for analytics pipeline\n\n"
                )),
                ("user", "What about scalability patterns for Black Friday-level traffic?"),
                ("assistant", (
                    "**Black Friday Scale Patterns:**\n\n"
                    "**1. Multi-layer Caching:**\n"
                    "- CDN edge cache (CloudFront) for product pages: 90% hit rate target\n"
                    "- Redis cluster for session/cart data\n"
                    "- Application-level LRU cache with TTL\n"
                    "- Write-through cache for catalog updates\n\n"
                    "**2. Auto-scaling:**\n"
                    "- Kubernetes HPA based on CPU + custom metrics (queue depth)\n"
                    "- Scale factors: 10x for critical services during peaks\n"
                    "- Pre-warm scaling 30min before expected traffic spikes\n"
                    "- Spot instances with graceful degradation fallback\n\n"
                    "**3. Traffic Management:**\n"
                    "- Circuit breakers on all inter-service calls\n"
                    "- Queue-based load leveling (SQS/SNS or RabbitMQ)\n"
                    "- Degraded mode: disable non-critical features\n"
                    "- Geo-based routing to distribute load across regions\n\n"
                )),
                ("user", "How do I handle payment processing at scale?"),
                ("assistant", (
                    "**Payment Processing at Scale:**\n\n"
                    "**Architecture:**\n"
                    "- Use a **payment orchestration layer** to route to Stripe/Adyen/PayPal\n"
                    "- Implement idempotency keys for all payment operations\n"
                    "- Store encrypted payment tokens, never raw card data (PCI compliance)\n"
                    "- Async processing via message queue for post-payment workflows\n\n"
                    "**Key Patterns:**\n"
                    "- Two-phase commit for order confirmation + payment capture\n"
                    "- Retry with exponential backoff + jitter for payment gateway calls\n"
                    "- Dead letter queues for failed payments (manual review)\n"
                    "- Parallel processing: process multiple payment providers simultaneously\n\n"
                    "**Compliance:**\n"
                    "- PCI DSS Level 1 certification required\n"
                    "- Tokenization via Stripe.js/PayPal SDK\n"
                    "- Regular penetration testing and vulnerability assessments\n\n"
                )),
                ("user", "What monitoring and observability do I need?"),
                ("assistant", (
                    "**Observability Stack for E-commerce:**\n\n"
                    "**Metrics (Prometheus/Grafana):**\n"
                    "- Business: orders/min, revenue/hour, cart abandonment rate\n"
                    "- Infrastructure: CPU, memory, disk, network per service\n"
                    "- Application: p99 latency, error rate, queue depth\n"
                    "- Custom: inventory low-stock alerts, payment failure rate\n\n"
                    "**Distributed Tracing (Jaeger/Tempo):**\n"
                    "- Trace across all 10+ microservices for order lifecycle\n"
                    "- Propagate trace context via W3C TraceContext\n"
                    "- Sample 5% of traces by default, 100% for errored requests\n\n"
                    "**Logging (ELK/Loki):**\n"
                    "- Structured JSON logs with correlation IDs\n"
                    "- Centralized log aggregation across all services\n"
                    "- Log-based alerts for error patterns\n\n"
                    "**Synthetic Monitoring:**\n"
                    "- Health check probes every 30s from multiple regions\n"
                    "- E2E transaction monitoring: browse -> add to cart -> checkout\n"
                    "- Real user monitoring (RUM) for frontend performance\n\n"
                )),
                ("user", (
                    "Finally, what about security considerations? This platform will handle sensitive "
                    "customer data and financial transactions."
                )),
                ("assistant", (
                    "**Security for E-commerce Platform:**\n\n"
                    "**1. Application Security:**\n"
                    "- OWASP Top 10 mitigation (WAF, CSP headers, input validation)\n"
                    "- Dependency scanning (Snyk/Dependabot) in CI/CD\n"
                    "- Secrets management: HashiCorp Vault or AWS Secrets Manager\n"
                    "- Regular pentests and bug bounty programs\n\n"
                    "**2. Data Protection:**\n"
                    "- Encryption at rest: AES-256 for all databases, S3 buckets\n"
                    "- Encryption in transit: TLS 1.3 everywhere\n"
                    "- PII data classification and access controls\n"
                    "- GDPR/CCPA compliance: data deletion requests, consent tracking\n\n"
                    "**3. Network Security:**\n"
                    "- Zero-trust network: mTLS between all services\n"
                    "- DDoS protection: Cloudflare/AWS Shield\n"
                    "- VPC with private subnets for databases\n"
                    "- IP allowlisting for admin access\n\n"
                    "**4. Compliance:**\n"
                    "- PCI DSS Level 1 (payment processing)\n"
                    "- SOC 2 Type II certification\n"
                    "- Regular vulnerability scans and penetration tests\n\n"
                )),
            ],
            "final_user": (
                "**Given everything we've discussed about our e-commerce platform - the microservices "
                "architecture, database design, Black Friday scalability, payment processing, monitoring, "
                "and security requirements - please provide a comprehensive executive summary with:**\n\n"
                "1. Your top 5 architectural priorities and why they matter most\n"
                "2. A phased implementation roadmap (phase 1: launch, phase 2: scale, phase 3: optimize)\n"
                "3. Critical risks and mitigation strategies\n"
                "4. Recommended technology stack with specific tools and versions\n"
                "5. Estimated infrastructure costs at different scales (10K, 100K, 1M users)\n\n"
                "This will help me present a complete architecture proposal to stakeholders.\n"
            ),
        },
    }

    cfg = configs[config_key]
    messages: list[dict[str, str]] = [
        {"role": "system", "content": cfg["system"]},
    ]
    for role, content in cfg["turns"]:
        messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": cfg["final_user"]})

    return {
        "model": os.getenv("BENCHMARK_MODEL", "qwen3.6:35b"),
        "messages": messages,
        "stream": False,
    }


# ── Gateway request ───────────────────────────────────────────────────────

async def _gateway_request(
    payload: dict[str, Any],
    enable_context_optimization: bool = True,
) -> tuple[str | None, dict[str, int] | None, float]:
    """Send a single chat completion to the TokenSieve gateway.

    Args:
        payload: The request payload dict.
        enable_context_optimization: If True, context optimization is enabled on the gateway.

    Returns:
        (content_or_error, usage_dict_or_None, latency_seconds)
    """
    # Add context optimization setting via query parameter
    separator = "&" if "?" in GATEWAY_URL else "?"
    url = f"{GATEWAY_URL}{separator}optimization={'true' if enable_context_optimization else 'false'}"

    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=360) as resp:
            raw = resp.read().decode()
            data = json.loads(raw)
            content = ""
            usage: dict[str, int] | None = None

            # Extract from OpenAI-compatible response format
            if isinstance(data, dict):
                choices = data.get("choices", [])
                if choices:
                    message = choices[0].get("message", {})
                    content = message.get("content", "") or ""

                usage_data = data.get("usage", {})
                if isinstance(usage_data, dict) and usage_data.get("prompt_tokens"):
                    usage = {
                        "input_tokens": usage_data["prompt_tokens"],
                        "output_tokens": usage_data["completion_tokens"],
                        "total_tokens": usage_data.get("total_tokens", 0),
                    }

            latency_s = time.perf_counter() - start
            return content, usage, latency_s

    except urllib.error.HTTPError as exc:
        latency_s = time.perf_counter() - start
        error_body = ""
        try:
            error_body = exc.read().decode()
        except Exception:
            pass
        msg = f"HTTP {exc.code}"
        if error_body:
            try:
                error_data = json.loads(error_body)
                msg = error_data.get("error", error_data.get("detail", f"HTTP {exc.code}"))
            except (json.JSONDecodeError, KeyError):
                pass
        return msg, None, latency_s
    except Exception as exc:
        latency_s = time.perf_counter() - start
        return str(exc), None, latency_s


# ── Latency helpers ─────────────────────────────────────────────────────

def _compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute p50, p95, avg from a list of millisecond values."""
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "avg_ms": 0.0}
    s = sorted(latencies_ms)
    n = len(s)
    p50_idx = n // 2
    p95_idx = min(int(n * 0.95), n - 1)
    return {
        "p50_ms": round(s[p50_idx], 1),
        "p95_ms": round(s[p95_idx], 1),
        "avg_ms": round(sum(s) / n, 1),
    }


# ── Benchmark per context size ───────────────────────────────────────────

async def _warmup(enable_optimization: bool, count: int = 1) -> None:
    print(f"  Warmup ({count} request{'s'[:1]}) with optimization={'true' if enable_optimization else 'false'}...")
    for _ in range(count):
        payload = _build_context_payload("", "short")
        _, _, _ = await _gateway_request(payload, enable_optimization)
        await asyncio.sleep(0.3)


async def _bench_raw(
    config_key: str, n_requests: int, enable_optimization: bool
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Benchmark gateway with or without context optimization."""
    payload = _build_context_payload("", config_key)
    opt_label = "pruned" if enable_optimization else "baseline"
    print(f"  -> {n_requests} request{'s'[:1]} ({opt_label})...")
    results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    total_input_tokens = 0
    total_output_tokens = 0

    for i in range(n_requests):
        content, usage, latency_s = await _gateway_request(payload, enable_optimization)
        latencies_ms.append(latency_s * 1000)

        if usage:
            total_input_tokens += usage.get("input_tokens", 0)
            total_output_tokens += usage.get("output_tokens", 0)

        # Extract savings from response if available
        savings_data = None
        full_content = content or ""
        is_error = full_content.startswith("HTTP") or full_content.startswith("Error") or full_content.startswith("failed")

        results.append({
            "req": i + 1,
            "latency_ms": round(latency_s * 1000, 1),
            "status": "error" if is_error else "ok",
            "content": full_content,
            "savings": savings_data,
        })
        marker = "!" if is_error else "."
        print(f"    req {i+1}: {latencies_ms[-1]:.0f}ms{marker}", end="")

    stats = _compute_latency_stats(latencies_ms)
    success_count = sum(1 for r in results if r["status"] == "ok")
    avg_input = total_input_tokens // n_requests if n_requests > 0 else 0
    avg_output = total_output_tokens // n_requests if n_requests > 0 else 0

    return results, {
        **stats,
        "success_rate": round(success_count / n_requests * 100, 1) if n_requests > 0 else 0,
        "avg_input_tokens": avg_input,
        "avg_output_tokens": avg_output,
    }


# ── Full benchmark ──────────────────────────────────────────────────────

SIZES: list[str] = ["short", "medium", "long"]


async def run_full_benchmark(requests_per_size: int = 3) -> dict[str, Any]:
    """Run the complete benchmark suite across all context sizes."""
    print(f"\n{'='*70}")
    model = os.getenv("BENCHMARK_MODEL", "qwen3.6:35b")
    print(f"  TokenSieve Benchmark - Gateway ({model})")
    print(f"  Base URL: {GATEWAY_URL}")
    print(f"{'='*70}\n")

    report: dict[str, Any] = {
        "model": model,
        "gateway_url": GATEWAY_URL,
        "requests_per_size": requests_per_size,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "contexts": {},
    }

    for size in SIZES:
        print(f"\n  --- [{size.upper()} context] ---")

        # Baseline (no optimization)
        await _warmup(False, count=1)
        baseline_results, baseline_stats = await _bench_raw(size, requests_per_size, False)

        # Pruned (with optimization)
        await _warmup(True, count=1)
        pruned_results, pruned_stats = await _bench_raw(size, requests_per_size, True)

        # Compute savings
        baseline_input = baseline_stats.get("avg_input_tokens", 0)
        pruned_input = pruned_stats.get("avg_input_tokens", 0)
        baseline_output = baseline_stats.get("avg_output_tokens", 0)
        pruned_output = pruned_stats.get("avg_output_tokens", 0)

        input_reduction_pct = round(
            (1 - pruned_input / baseline_input) * 100, 1
        ) if baseline_input > 0 else 0.0
        output_reduction_pct = round(
            (1 - pruned_output / baseline_output) * 100, 1
        ) if baseline_output > 0 else 0.0
        total_savings = baseline_input + baseline_output - pruned_input - pruned_output

        report["contexts"][size] = {
            "baseline": {
                "latency_p50_ms": baseline_stats["p50_ms"],
                "latency_p95_ms": baseline_stats["p95_ms"],
                "avg_latency_ms": baseline_stats["avg_ms"],
                "input_tokens": baseline_input,
                "output_tokens": baseline_output,
                "success_rate_pct": baseline_stats["success_rate"],
            },
            "pruned": {
                "latency_p50_ms": pruned_stats["p50_ms"],
                "latency_p95_ms": pruned_stats["p95_ms"],
                "avg_latency_ms": pruned_stats["avg_ms"],
                "input_tokens": pruned_input,
                "output_tokens": pruned_output,
                "success_rate_pct": pruned_stats["success_rate"],
            },
            "savings": {
                "input_token_reduction_pct": input_reduction_pct,
                "output_token_reduction_pct": output_reduction_pct,
                "total_token_savings": total_savings,
                "cost_usd_saved": round(total_savings * 0.00001, 6),
            },
        }

        # Console summary per size
        print(f"\n    Baseline: p50={baseline_stats['p50_ms']:>7.1f}ms | "
              f"input={baseline_input:>6,d} tok | output={baseline_output:>6,d} tok")
        print(f"    Pruned:   p50={pruned_stats['p50_ms']:>7.1f}ms | "
              f"input={pruned_input:>6,d} tok | output={pruned_output:>6,d} tok")
        print(f"    Savings:  input reduction={input_reduction_pct:>5.1f}% | "
              f"total saved={total_savings:>7,d} tokens\n")

    # Save report
    report_path = Path("benchmarks/latest.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  Benchmark complete. Report saved to {report_path}")
    print(f"{'='*70}\n")

    return report


async def main(requests: int = 3) -> None:
    """Entry point."""
    await run_full_benchmark(requests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TokenSieve Benchmark")
    parser.add_argument("--requests", type=int, default=3, help="Requests per context size")
    args = parser.parse_args()
    asyncio.run(main(args.requests))
