#!/usr/bin/env python3
"""TokenSieve Benchmark — Prove input/output token savings.

Compares baseline (no optimization) vs optimized (input dedup + output budget).

Usage:
    uv run bench.py --requests 15

Outputs: benchmark/latest.json + console summary
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any


# ── Gateway endpoint ──────────────────────────────────────────────────────
GATEWAY_URL = os.getenv("BENCHMARK_GATEWAY", "http://localhost:8000/v1/chat/completions")


# ── Test prompts designed to trigger each optimization ───────────────────

def _build_context_payload(config_key: str) -> dict[str, Any]:
    """Build benchmark payloads designed to trigger optimizations.

    Each payload includes:
    - Redundant words to trigger word dedup
    - Overlapping user messages to trigger sentence merge
    - Open-ended questions to trigger output budget capping
    """
    configs: dict[str, dict[str, Any]] = {
        "short": {
            "model": os.getenv("BENCHMARK_MODEL", "mlx-community--Qwen3.6-27B-4bit"),
            "messages": [
                {"role": "system", "content": "You are a helpful assistant. Provide concise and accurate answers."},
                # Word dedup triggers: "hello hello" → "hello", "explain explain" → "explain"
                {"role": "user", "content": "hello hello how are are you today today?"},
                # Overlapping user messages: both ask about status
                {"role": "user", "content": "how are you doing?"},
                # Similar question — should be merged with previous
                {"role": "user", "content": "how are you feeling today?"},
            ],
        },
        "medium": {
            "model": os.getenv("BENCHMARK_MODEL", "mlx-community--Qwen3.6-27B-4bit"),
            "messages": [
                {"role": "system", "content": "You are a software engineering assistant. Provide detailed technical answers with code examples."},
                # Clean question — no dedup needed
                {"role": "user", "content": "What are the best practices for REST API design?"},
                # Redundant words + overlapping intent with next message
                {"role": "user", "content": "explain explain how does does authentication work work in APIs?"},
                # Very similar to previous — should be merged
                {"role": "user", "content": "can you can you explain how authentication works in REST APIs?"},
                # Different question — should be kept separate
                {"role": "user", "content": "How do I handle rate limiting and CORS?"},
            ],
        },
        "long": {
            "model": os.getenv("BENCHMARK_MODEL", "mlx-community--Qwen3.6-27B-4bit"),
            "messages": [
                {"role": "system", "content": "You are a senior architect. Provide detailed design documents with trade-offs and technology recommendations."},
                # Multiple overlapping messages about same topic
                {"role": "user", "content": "design design a scalable e-commerce platform for 1M users with microservices architecture."},
                {"role": "user", "content": "how should I design a scalable e-commerce platform with microservices?"},  # Should merge with above
                {"role": "user", "content": "tell me tell me about the database design for orders orders for the platform."},
                # Slightly different — edge case
                {"role": "user", "content": "what about scalability patterns for handling black friday traffic spikes?"},
                # Intent keyword: "write" → output cap!
                {"role": "user", "content": "write write a comprehensive implementation implementation plan with phases and timeline."},
                # Intent keyword: "summarize" → short output cap!
                {"role": "user", "content": "summarize the key architectural decisions."},
            ],
        },
    }

    cfg = configs[config_key]
    return {
        "model": cfg["model"],
        "messages": cfg["messages"],
    }


# ── Gateway request ───────────────────────────────────────────────────────

async def _gateway_request(
    payload: dict[str, Any],
    enable_optimization: bool,
) -> tuple[str | None, dict[str, int] | None, dict[str, Any] | None, float]:
    """Send request to TokenSieve gateway.

    Returns: (content, usage, optimization_metadata, latency_seconds)
    """
    import urllib.request
    import urllib.error

    separator = "&" if "?" in GATEWAY_URL else "?"
    url = f"{GATEWAY_URL}{separator}optimization={'true' if enable_optimization else 'false'}"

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
            optimization: dict[str, Any] | None = None

            if isinstance(data, dict):
                choices = data.get("choices", [])
                if choices:
                    msg = choices[0].get("message", {})
                    content = msg.get("content", "") or ""

                usage = data.get("usage")
                optimization = data.get("optimization")

            latency_s = time.perf_counter() - start
            return content, usage, optimization, latency_s

    except urllib.error.HTTPError as exc:
        latency_s = time.perf_counter() - start
        error_body = ""
        try:
            error_body = exc.read().decode()
        except Exception:
            pass
        return f"HTTP {exc.code}", None, None, latency_s
    except Exception as exc:
        latency_s = time.perf_counter() - start
        return str(exc), None, None, latency_s


# ── Stats helpers ─────────────────────────────────────────────────────

def _compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute p50, p95, avg from milliseconds."""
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


# ── Benchmark per context ──────────────────────────────────────────────

async def _bench_context(
    config_key: str,
    n_requests: int,
    enable_optimization: bool,
) -> dict[str, Any]:
    """Run benchmark for one context size and optimization mode."""
    payload = _build_context_payload(config_key)
    opt_label = "optimized" if enable_optimization else "baseline"
    print(f"  [{config_key.upper()}] {n_requests}x {opt_label}...")

    latencies_ms: list[float] = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_input_original = 0
    total_input_optimized = 0
    total_input_saved = 0
    success_count = 0
    directive_count = 0
    max_tokens_capped_count = 0

    for i in range(n_requests):
        content, usage, optimization, latency_s = await _gateway_request(
            payload, enable_optimization
        )
        latencies_ms.append(latency_s * 1000)

        if usage and not content.startswith("HTTP"):
            success_count += 1
            total_input_tokens += usage.get("prompt_tokens", 0)
            total_output_tokens += usage.get("completion_tokens", 0)

            if optimization:
                total_input_original += optimization.get("input_tokens_original", 0)
                total_input_optimized += optimization.get("input_tokens_optimized", 0)
                total_input_saved += optimization.get("input_tokens_saved", 0)
                if optimization.get("directive_applied") != "none":
                    directive_count += 1
                if optimization.get("max_tokens_capped"):
                    max_tokens_capped_count += 1

        marker = "✗" if content.startswith("HTTP") else "✓"
        avg_latency = latencies_ms[-1]
        print(f"    req {i+1}: {avg_latency:>8.0f}ms {marker}", end="")

        # Small delay between requests to avoid overwhelming the LLM
        if i < n_requests - 1:
            await asyncio.sleep(0.5)

    print()

    avg_input = total_input_tokens // n_requests if n_requests > 0 and success_count > 0 else 0
    avg_output = total_output_tokens // n_requests if n_requests > 0 and success_count > 0 else 0
    avg_orig = total_input_original // n_requests if n_requests > 0 else 0
    avg_opt = total_input_optimized // n_requests if n_requests > 0 else 0
    avg_saved = total_input_saved // n_requests if n_requests > 0 else 0

    stats = _compute_latency_stats(latencies_ms)

    return {
        **stats,
        "success_rate": round(success_count / n_requests * 100, 1),
        "avg_input_tokens": avg_input,
        "avg_output_tokens": avg_output,
        "avg_input_original": avg_orig,
        "avg_input_optimized": avg_opt,
        "avg_input_saved": avg_saved,
        "directive_applied_pct": round(directive_count / n_requests * 100, 1),
        "max_tokens_capped_pct": round(max_tokens_capped_count / n_requests * 100, 1),
    }


# ── Full benchmark ──────────────────────────────────────────────────────

SIZES: list[str] = ["short"]


async def run_full_benchmark(requests_per_size: int = 15) -> dict[str, Any]:
    """Run complete benchmark across all context sizes."""
    print(f"\n{'='*70}")
    model = os.getenv("BENCHMARK_MODEL", "mlx-community--Qwen3.6-27B-4bit")
    print(f"  TokenSieve Benchmark — Input/Output Token Optimization")
    print(f"  Gateway: {GATEWAY_URL}")
    print(f"  Model:   {model}")
    print(f"  Runs:    {requests_per_size} per context size")
    print(f"{'='*70}\n")

    report: dict[str, Any] = {
        "model": model,
        "gateway_url": GATEWAY_URL,
        "requests_per_size": requests_per_size,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "contexts": {},
    }

    for size in SIZES:
        print(f"\n  --- [{size.upper()} context] ---\n")

        # Run baseline first
        baseline = await _bench_context(size, requests_per_size, False)

        # Small delay between modes
        await asyncio.sleep(1)

        # Run optimized
        optimized = await _bench_context(size, requests_per_size, True)

        # Compute savings
        input_saved = baseline["avg_input_tokens"] - optimized["avg_input_tokens"]
        output_saved = baseline["avg_output_tokens"] - optimized["avg_output_tokens"]
        total_tokens_saved = input_saved + output_saved

        input_reduction_pct = round(
            (input_saved / baseline["avg_input_tokens"] * 100)
            if baseline["avg_input_tokens"] > 0 else 0.0,
            1,
        )
        output_reduction_pct = round(
            (output_saved / baseline["avg_output_tokens"] * 100)
            if baseline["avg_output_tokens"] > 0 else 0.0,
            1,
        )

        report["contexts"][size] = {
            "baseline": {
                "latency_p50_ms": baseline["p50_ms"],
                "latency_p95_ms": baseline["p95_ms"],
                "avg_latency_ms": baseline["avg_ms"],
                "input_tokens": baseline["avg_input_tokens"],
                "output_tokens": baseline["avg_output_tokens"],
                "success_rate_pct": baseline["success_rate"],
            },
            "optimized": {
                "latency_p50_ms": optimized["p50_ms"],
                "latency_p95_ms": optimized["p95_ms"],
                "avg_latency_ms": optimized["avg_ms"],
                "input_tokens_original": optimized["avg_input_original"],
                "input_tokens_optimized": optimized["avg_input_optimized"],
                "input_tokens_saved": optimized["avg_input_saved"],
                "output_tokens": optimized["avg_output_tokens"],
                "directive_applied_pct": optimized["directive_applied_pct"],
                "max_tokens_capped_pct": optimized["max_tokens_capped_pct"],
                "success_rate_pct": optimized["success_rate"],
            },
            "savings": {
                "input_tokens_saved": input_saved,
                "input_reduction_pct": input_reduction_pct,
                "output_tokens_saved": output_saved,
                "output_reduction_pct": output_reduction_pct,
                "total_tokens_saved": total_tokens_saved,
            },
        }

        # Console summary
        print(f"\n    Baseline:   p50={baseline['p50_ms']:>7.0f}ms  |  "
              f"input={baseline['avg_input_tokens']:>5}  output={baseline['avg_output_tokens']:>5}")
        print(f"    Optimized:  p50={optimized['p50_ms']:>7.0f}ms  |  "
              f"input={optimized['avg_input_optimized']:>5}  output={optimized['avg_output_tokens']:>5}  "
              f"(orig={optimized['avg_input_original']})")
        print(f"    📉 Input saved:   {input_saved:+d} tokens ({input_reduction_pct:+.1f}%)")
        print(f"    📉 Output saved:  {output_saved:+d} tokens ({output_reduction_pct:+.1f}%)")
        print(f"    📉 Total saved:   {total_tokens_saved:+d} tokens")

        if optimized["directive_applied_pct"] > 0:
            print(f"    ✓ Directive applied:  {optimized['directive_applied_pct']:.0f}% of requests")
        if optimized["max_tokens_capped_pct"] > 0:
            print(f"    ✓ Max tokens capped:  {optimized['max_tokens_capped_pct']:.0f}% of requests")

    # Save report
    report_path = Path("benchmarks/latest.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  Benchmark complete. Report saved to {report_path}")
    print(f"{'='*70}\n")

    return report


async def main(requests: int = 15) -> None:
    """Entry point."""
    await run_full_benchmark(requests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TokenSieve Benchmark")
    parser.add_argument(
        "--requests", type=int, default=3,
        help="Requests per context size (default: 3, use --requests 15 for full benchmark)"
    )
    args = parser.parse_args()
    asyncio.run(main(args.requests))
