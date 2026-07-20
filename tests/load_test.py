# noqa: D100
"""Locust load-test skeleton for TokenSieve upstream proxy path."""

import json
from locust import HttpUser, task, between


class ProxyLoadTest(HttpUser):
    """Simulates concurrent chat-completions traffic against the upstream proxy."""

    wait_time = between(0.5, 2.0)
    host = "http://localhost:8000"

    @task
    def chat_completion(self) -> None:
        """Send a synthetic /v1/chat/completions request."""
        payload = {
            "model": "Qwen/Qwen35B-A3B",
            "messages": [{"role": "user", "content": "Hello, world!"}],
            "max_tokens": 64,
            "temperature": 0.7,
        }
        resp = self.client.post("/v1/chat/completions", json=payload)
        # Accept 2xx or 503 (circuit-open) as valid responses for load test
        assert resp.status_code in (200, 503), f"Unexpected: {resp.status_code}"