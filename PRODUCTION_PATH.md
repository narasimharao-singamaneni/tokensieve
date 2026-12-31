# TokenSieve — Production Rollout Runbook

> ⚠️ **Note:** Parts of this runbook are aspirational. The `/metrics` endpoint, Grafana
> dashboards, Redis, semantic cache, and some rollback env vars (`UPSTREAM_ENDPOINT`,
> `CIRCUIT_BREAKER_THRESHOLD`) described below are **not implemented** in this codebase.
> Treat the deployment steps as a sketch for learning purposes, not a verified procedure.

## 🏁 Quick Start

```bash
# Clone repo
git clone git@github.com:narasimharao-singamaneni/tokensieve.git && cd tokensieve

# Install dependencies
uv sync

# Copy environment template
cp .env.example .env   # then edit with real secrets (API keys)

# Run migrations / startup checks (none in Phase 1)
uv run mypy app/ --ignore-missing-imports
uv run pytest tests/ -v

# Launch dev server
uv run main.py
```

**Default Dev Server:** `http://localhost:8000`

---

## 🧪 Smoke Tests (Local)

```bash
# Core functionality smoke test
uv run pytest tests/test_core.py -v

# Verify proxy forwarding, token counting, cost tracking
curl -s http://localhost:8000/healthz | jq .
```

---

## ☁️ Cloud Deploy Checklist (AWS)

| Step | Action |
|------|--------|
| 1 | Create ECS Cluster (Fargate) in target VPC/subnets |
| 2 | Build Docker image: `docker build -t tokensieve:$TAG .` |
| 3 | Push to ECR: `aws ecr get-login-password \| docker login ...` |
| 4 | Create ECS Task Definition referencing ECR image + `.env` secrets via SSM Parameter Store / Secrets Manager |
| 5 | Create/attach Application Load Balancer (ALB) — TLS termination on ALB, HTTP to container |
| 6 | Deploy service: `aws ecs create-service` with desired count ≥ 2 across ≥ 2 AZs |
| 7 | Update ALB target group health check path to `/healthz` |
| 8 | Verify: `curl https://<alb-dns>/healthz` → `{"status":"healthy", ...}` |

---

## 🔧 Ops Runbook & Monitoring (Phase 3+)

### Metrics

- **Endpoint:** `GET /metrics` — Prometheus-format metrics
- **Scrape Interval:** 15s (configured in `infra/metrics/prometheus.yml`)
- **Key Metrics:** `proxy_request_total`, `proxy_latency_seconds`, `token_in_count`, `token_out_count`, `cost_usd_total`, `circuit_breaker_state`

### Dashboard

- **Grafana URL:** `http://localhost:3000` (via docker-compose)
- **Default Credentials:** admin / admin
- Import dashboard from `infra/metrics/grafana/dashboards/tokensieve.json` (create when needed)

### Logs

- **Format:** JSON structured logs with `request_id` field
- **Severity Levels:** INFO, WARNING, ERROR
- Collect via Fluentd/Fluent Bit → S3/ElasticSearch in production

---

## ⚠️ Rollback Procedures

| Failure Mode | Action |
|-------------|--------|
| High 5xx error rate (>10%) | Trigger ECS blue-green rollback to last stable task def |
| Cost anomaly (>threshold) | Kill proxy route; set `UPSTREAM_ENDPOINT` to empty string → all requests return fallback |
| Upstream downtime (30 min+) | Flip circuit breaker manually: set `CIRCUIT_BREAKER_THRESHOLD=0.0` in `.env` |

---

## 🔐 Security & Compliance Notes

- **PII Handling:** No PII is stored locally; payloads are transient and forwarded upstream.
- **Secrets Management:** Never commit `.env`. Use SSM Parameter Store / Vault for secrets.
- **TLS:** Terminate TLS at ALB/Ingress. Internal traffic is HTTP (via service mesh mTLS if available).
- **Rate Limiting:** Apply rate limiting at the ALB/WAF layer, not in TokenSieve core.
- **Audit Logging:** Log all request metadata (not payload body) to audit trail for compliance.

---

## 📦 Infrastructure as Code (Terraform Module — Future)

```hcl
# Minimal required resources:
resource "aws_ecs_cluster" "tokensieve" {}
resource "aws_ecs_task_definition" "tokensieve" {}
resource "aws_ecs_service" "tokensieve" {}
resource "aws_lb" "tokensieve" {}
resource "aws_lb_target_group" "tokensieve" {}
```

---

## 🧩 Phase 2 → Phase 3 Migration Notes

1. **Remove Redis dependency:** Comment out Redis service in `docker-compose.yml` if not yet implemented.
2. **Disable semantic cache:** Set `CACHE_ENABLED=false` in `.env`.
3. **Enable metrics:** Set `METRICS_ENABLED=true` in `.env`.
4. **Validate compatibility:** Run full test suite: `uv run pytest tests/ -v` before merging.