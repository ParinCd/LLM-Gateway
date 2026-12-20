# LLM Gateway — Fallback Routing

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)
[![Redis](https://img.shields.io/badge/Redis-7-DC382D.svg)](https://redis.io/)
[![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-OTLP-425CC7.svg)](https://opentelemetry.io/)
[![Tests](https://img.shields.io/badge/tests-4%20passed-brightgreen.svg)](#7-testing)

An OpenAI-compatible **reverse proxy for LLM providers**. Applications talk to one endpoint; the gateway authenticates the team, enforces rate limits and spend budgets, and routes each request through an ordered **fallback chain** across **OpenAI**, **Anthropic** and **Ollama**, with retries and circuit breakers so a provider outage does not become your outage.

| Capability | Implementation |
|---|---|
| **Per-team API keys** | Constant-time Bearer-token comparison (`hmac.compare_digest`), keys defined in `config/teams.yaml` |
| **Rate limiting** | Atomic Redis **token bucket** (Lua script), returns `X-RateLimit-*` headers and `429 Retry-After` |
| **Spend budgets** | Daily and monthly USD caps per team, tracked in Redis, enforced with `402 Payment Required` |
| **Provider failover** | Ordered chain per team, retries with exponential backoff + jitter |
| **Circuit breakers** | Per-provider `CLOSED → OPEN → HALF_OPEN` state machine |
| **Observability** | OpenTelemetry traces (OTLP → Collector → Jaeger), Prometheus metrics, auto-provisioned Grafana dashboard |

---

## Table of contents

1. [Architecture](#1-architecture)
2. [Request lifecycle](#2-request-lifecycle)
3. [Core mechanisms](#3-core-mechanisms)
4. [Project structure](#4-project-structure)
5. [Quick start](#5-quick-start)
6. [Configuration reference](#6-configuration-reference)
7. [Testing](#7-testing)
8. [API reference](#8-api-reference)
9. [Observability](#9-observability)
10. [Results: real outputs](#10-results-real-outputs)
11. [Design notes and known limitations](#11-design-notes-and-known-limitations)

---

## 1. Architecture

```mermaid
flowchart LR
    Client["Client app (Bearer team key)"] --> A

    subgraph GW["FastAPI gateway"]
        A["Auth"] --> RL["Rate limiter"]
        RL --> B["Budget check"]
        B --> R["Fallback router"]
        R <--> CB["Circuit breakers (in-memory)"]
        R --> T["Telemetry"]
    end

    RL <--> Redis[("Redis: token buckets and spend")]
    B <--> Redis
    R --> OAI["OpenAI"]
    R --> ANT["Anthropic"]
    R --> OLL["Ollama"]

    T -->|OTLP| OTEL["OTel Collector"]
    OTEL --> Jaeger["Jaeger UI"]
    T -->|metrics| Prom["Prometheus"]
    Prom --> Graf["Grafana"]
```

Docker Compose brings up seven services: `gateway`, `redis`, `otel-collector`, `jaeger`, `prometheus`, `grafana`, plus an optional `ollama` container (`--profile ollama`).

---

## 2. Request lifecycle

`POST /v1/chat/completions` runs these steps in order. The first failing gate short-circuits the request.

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant R as Redis
    participant P1 as Provider 1
    participant P2 as Provider 2

    C->>G: POST /v1/chat/completions (Bearer key)
    G->>G: 1. Authenticate team (401 if invalid)
    G->>R: 2. Token bucket (Lua, atomic)
    R-->>G: allowed / remaining / retry_after
    Note over G: 429 + Retry-After if empty
    G->>R: 3. Read daily + monthly spend
    Note over G: 402 if either cap reached
    G->>P1: 4. Call primary (retry w/ backoff)
    P1--xG: 429 / 5xx / timeout
    G->>G: record failure → breaker
    G->>P2: 5. Fall back to next target
    P2-->>G: completion + token usage
    G->>R: 6. Price tokens, INCRBYFLOAT spend
    G-->>C: 200 + X-LLM-* headers + gateway metadata
```

If every target fails, is unconfigured, or has an open breaker, the client receives **`503`** with the per-target error list.

---

## 3. Core mechanisms

### 3.1 Token-bucket rate limiter (`app/rate_limiter.py`)

Each team owns one Redis hash (`llm_gw:rl:<team_id>`) holding `tokens` and `ts`. A single **Lua script** refills, checks and decrements in one atomic round-trip, so concurrent gateway replicas cannot race.

```
tokens = min(capacity, tokens + elapsed × refill_per_second)
if tokens >= cost:  tokens -= cost  → allowed
else:               retry_after = (cost − tokens) / refill_per_second
```

* `capacity` = burst size; `refill_per_second` = sustained rate.
* Key TTL is `max(60, 2 × capacity / refill)` seconds, so idle buckets expire.
* `Retry-After` is rounded up to a whole second (minimum 1).

### 3.2 Budget tracker (`app/budget.py`)

Spend is stored as floats in UTC-bucketed keys:

| Key | Retention |
|---|---|
| `llm_gw:budget:day:<team>:<YYYY-MM-DD>` | 48 h |
| `llm_gw:budget:month:<team>:<YYYY-MM>` | 40 days |

Cost per request is `prompt_tokens/1M × input_price + completion_tokens/1M × output_price`, looked up in `config/pricing.yaml` (unknown models use the `default` price). A team is **exceeded** when either daily *or* monthly spend ≥ its cap.

### 3.3 Fallback router (`app/router.py`)

For each target in the chain, in order:

1. Skip if the provider is **unknown** or **not configured** (no API key).
2. Skip if its **circuit breaker is OPEN**.
3. Call it with up to `MAX_RETRIES_PER_PROVIDER` retries. Only *retryable* errors are retried (see table below); wait is `0.25 × 2^retry + U(0, 0.15)` seconds.
4. On success: close the breaker, price the call, record spend, emit metrics, return.
5. On failure: record it against the breaker and move to the next target.

**Model selection.** The optional `model` field changes the chain order but never removes fallbacks:

| `model` value | Effect |
|---|---|
| omitted | Use the team's chain as configured |
| `"provider/model"` e.g. `ollama/llama3.2:3b` | Pin that target as primary, remaining chain follows |
| a bare model name present in the chain | Promote that target to primary |

**Retryable errors**

| Provider | Retryable | Non-retryable |
|---|---|---|
| OpenAI | 408, 409, 429, ≥500, timeout, network error | other 4xx, missing key |
| Anthropic | 408, 409, 429, 529, ≥500, timeout, network error | other 4xx, missing key |
| Ollama | 408, 429, ≥500, timeout, unreachable | other 4xx |

### 3.4 Circuit breaker (`app/circuit_breaker.py`)

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN: failures reach threshold
    OPEN --> HALF_OPEN: recovery window elapsed
    HALF_OPEN --> CLOSED: probe succeeds
    HALF_OPEN --> OPEN: probe fails
```

* One breaker per provider, guarded by an `asyncio.Lock`.
* In `HALF_OPEN` exactly **one** probe request is allowed at a time.
* A failure is counted once per *target attempt sequence* (after retries are exhausted), not once per retry.

### 3.5 Provider adapters (`app/providers/`)

All adapters implement `BaseProvider` (`is_configured()`, `chat_completion()`) and translate the OpenAI-style request into the upstream's native format, returning a normalised `ProviderResult`. Errors are normalised to `ProviderError(status_code, retryable)`.

| Adapter | Upstream endpoint | Notes |
|---|---|---|
| `OpenAIProvider` | `POST {base}/chat/completions` | Bearer auth |
| `AnthropicProvider` | `POST {base}/v1/messages` | `system` messages are merged into the top-level `system` field; `end_turn` → `stop` |
| `OllamaProvider` | `POST {base}/api/chat` | Tokens from `prompt_eval_count` / `eval_count`; no key needed |

A provider counts as *configured* when it has a real key (placeholders starting `sk-your-` / `sk-ant-your-` are rejected), or for Ollama, a base URL.

---

## 4. Project structure

```text
llm-gateway/
├── app/
│   ├── main.py              # FastAPI app, endpoints, lifespan wiring
│   ├── config.py            # Settings (env) + YAML loaders for teams and pricing
│   ├── schemas.py           # OpenAI-compatible request/response Pydantic models
│   ├── auth.py              # Team + admin Bearer auth (constant-time compare)
│   ├── rate_limiter.py      # Redis Lua token bucket
│   ├── budget.py            # Daily / monthly spend tracker
│   ├── circuit_breaker.py   # Per-provider breaker registry
│   ├── router.py            # Fallback routing engine (retries, backoff, metrics)
│   ├── telemetry.py         # OpenTelemetry setup + Prometheus metric definitions
│   └── providers/
│       ├── base.py          # BaseProvider, ProviderResult, ProviderError
│       ├── openai_provider.py
│       ├── anthropic_provider.py
│       └── ollama_provider.py
├── config/
│   ├── teams.yaml           # Teams, keys, budgets, rate limits, fallback chains
│   └── pricing.yaml         # $ per 1M input/output tokens per model
├── observability/
│   ├── otel-collector-config.yaml
│   ├── prometheus.yml
│   └── grafana/
│       ├── dashboards/llm-gateway.json
│       └── provisioning/    # datasource + dashboard auto-provisioning
├── tests/test_gateway.py
├── Dockerfile               # python:3.12-slim, non-root user, healthcheck
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 5. Quick start

### Docker Compose (full stack)

```bash
cp .env.example .env          # add OPENAI_API_KEY / ANTHROPIC_API_KEY / OLLAMA_BASE_URL
docker compose up --build

# optional: run Ollama in Docker too
# (set OLLAMA_BASE_URL=http://ollama:11434 in .env first)
docker compose --profile ollama up --build
```

| Service | URL |
|---|---|
| Gateway + Swagger | http://localhost:8000/docs |
| Health | http://localhost:8000/healthz |
| Metrics | http://localhost:8000/metrics |
| Prometheus | http://localhost:9090 |
| Grafana (`admin` / `admin`) | http://localhost:3000 |
| Jaeger | http://localhost:16686 |

### Local (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
redis-server --daemonize yes                # Redis is required
uvicorn app.main:app --port 8000
```

### First request

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer gw-eng-demo-key" \
  -H "Content-Type: application/json" \
  -d '{"messages":[
        {"role":"system","content":"Be concise."},
        {"role":"user","content":"Explain circuit breakers in two sentences."}]}'
```

---

## 6. Configuration reference

### Environment variables (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | – / `https://api.openai.com/v1` | OpenAI credentials and endpoint |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` | – / `https://api.anthropic.com` | Anthropic credentials and endpoint |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `REDIS_URL` | `redis://localhost:6379/0` | Rate-limit and budget store |
| `ADMIN_API_KEY` | `gw-admin-change-me` | Key for `/admin/*` — **change it** |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Upstream HTTP timeout |
| `MAX_RETRIES_PER_PROVIDER` | `1` | Retries per target before falling back |
| `CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `3` | Consecutive failures to open a breaker |
| `CIRCUIT_BREAKER_RECOVERY_SECONDS` | `30` | Time before a half-open probe |
| `TEAMS_CONFIG_PATH` / `PRICING_CONFIG_PATH` | `config/*.yaml` | Config file locations |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset | Set to enable trace export |
| `OTEL_SERVICE_NAME` | `llm-gateway` | Service name on spans |
| `LOG_LEVEL` | `INFO` | Python log level |

### Teams (`config/teams.yaml`)

| Team | Key | Daily / monthly budget | Rate limit | Fallback chain |
|---|---|---|---|---|
| `engineering` | `gw-eng-demo-key` | $25 / $500 | burst 60, 1 req/s | openai `gpt-4o-mini` → anthropic `claude-3-5-haiku-latest` → ollama `llama3.2:3b` |
| `research` | `gw-res-demo-key` | $100 / $2,000 | burst 120, 2 req/s | anthropic `claude-3-5-sonnet-latest` → openai `gpt-4o` → ollama `llama3.1:8b` |
| `sandbox` | `gw-sbx-demo-key` | $2 / $20 | burst 10, 0.2 req/s | ollama `llama3.2:3b` → openai `gpt-4o-mini` |

> ⚠️ These are **demo keys**. Replace them with strong secrets before any real deployment.

### Pricing (`config/pricing.yaml`)

USD per 1M tokens (input / output). Models not listed fall back to `default` ($1.00 / $3.00). Ollama models are priced at $0.

---

## 7. Testing

```bash
pip install -r requirements.txt
pytest -v
```

The suite uses stub providers and an in-memory budget tracker, so it needs neither Redis nor network access.

| Test | Verifies |
|---|---|
| `test_router_falls_back_on_primary_failure` | OpenAI 429 → served by Anthropic, `fallback_used=True`, Ollama untouched, spend recorded |
| `test_router_raises_when_all_providers_fail` | `AllProvidersFailedError` when the whole chain fails |
| `test_circuit_breaker_opens_after_threshold` | Opens at threshold, blocks calls, closes on success |
| `test_pricing_estimate_cost` | 100k in + 50k out on `gpt-4o-mini` = $0.045; Ollama = $0 |

---

## 8. API reference

Interactive docs are served at `/docs` (Swagger) when running.

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/v1/chat/completions` | Team key | OpenAI-compatible chat completion through the fallback chain |
| `GET` | `/v1/models` | Team key | Models in the team's fallback chain |
| `GET` | `/v1/budget` | Team key | Daily / monthly spend and remaining budget |
| `GET` | `/admin/teams` | Admin key | All teams, spend, limits, chains, breaker states |
| `POST` | `/admin/teams/{id}/reset-budget` | Admin key | Reset a team's daily and monthly spend |
| `GET` | `/healthz` | – | Redis status, provider configuration, breaker snapshot |
| `GET` | `/metrics` | – | Prometheus exposition |

### `POST /v1/chat/completions` request body

| Field | Type | Default | Constraints |
|---|---|---|---|
| `messages` | array of `{role, content}` | required | ≥ 1; role ∈ `system`, `user`, `assistant` |
| `model` | string | team chain | bare model or `provider/model` |
| `temperature` | float | `0.7` | 0 – 2 |
| `max_tokens` | int | `1024` | 1 – 16384 |
| `metadata` | object | – | free-form |

The response is the standard chat-completion shape plus a `gateway` block:
`provider`, `model`, `team_id`, `fallback_used`, `attempts`, `cost_usd`, `daily_remaining_usd`, `monthly_remaining_usd`, `latency_ms`, `errors[]`.

### Response headers

| Header | Meaning |
|---|---|
| `X-Request-ID` | Echoes the client's value, or a generated `req-…` ID |
| `X-RateLimit-Limit` / `X-RateLimit-Remaining` | Bucket capacity and tokens left |
| `X-LLM-Provider` / `X-LLM-Model` | Upstream that actually served the call |
| `X-LLM-Fallback-Used` | `true` if not served by the first target |
| `X-LLM-Budget-Remaining` | Daily USD remaining |
| `Retry-After` | Seconds to wait (only on `429`) |

### Status codes

| Code | Cause |
|---|---|
| `200` | Success |
| `401` | Missing, malformed or invalid team key |
| `402` | Daily or monthly budget exhausted |
| `403` | Admin key required / wrong |
| `422` | Request body failed validation |
| `429` | Rate limit exceeded (see `Retry-After`) |
| `503` | Every provider in the chain failed or was unavailable |

---

## 9. Observability

### Prometheus metrics

| Metric | Type | Labels |
|---|---|---|
| `llm_gateway_requests_total` | counter | team, provider, model, status |
| `llm_gateway_fallbacks_total` | counter | team, from_provider, to_provider, reason |
| `llm_gateway_rate_limit_hits_total` | counter | team |
| `llm_gateway_budget_exceeded_total` | counter | team |
| `llm_gateway_tokens_total` | counter | team, provider, model, type |
| `llm_gateway_cost_usd_total` | counter | team, provider, model |
| `llm_gateway_request_latency_seconds` | histogram | team, provider, model |
| `llm_gateway_provider_attempt_latency_seconds` | histogram | provider, model, outcome |
| `llm_gateway_team_daily_budget_remaining_usd` | gauge | team |
| `llm_gateway_circuit_breaker_state` | gauge | provider (0=closed, 1=open, 2=half-open) |

### Tracing

FastAPI and httpx are auto-instrumented. Each upstream attempt gets a span `llm.provider.<name>` with attributes `llm.team_id`, `llm.provider`, `llm.model`, `llm.retry`, `llm.tokens.prompt`, `llm.tokens.completion`, `llm.error.retryable`. Exceptions are recorded on the span. `/healthz` and `/metrics` are excluded.

### Grafana

The dashboard `llm-gateway.json` is provisioned automatically (10 s refresh) with seven panels: requests/sec by provider, fallback events/min, p95 latency by provider, circuit-breaker state, cumulative cost by team, rate-limit hits/min, and remaining daily budget by team.

---

## 10. Results: real outputs

> **How these were produced.** Everything below was captured from an actual run of this code: the unit tests under `pytest`, then the gateway (`uvicorn`) against a **real Redis 7** instance. The three upstream providers were replaced by a local **mock server** so failures could be triggered on demand (OpenAI returning `429`, Ollama returning `500`). Response text is therefore mock content; token counts, cost, headers, status codes, breaker states and metrics are produced by the gateway itself. Latency figures reflect the local setup and are not benchmarks.

### 10.1 Unit tests

```text
collected 4 items

tests/test_gateway.py::test_router_falls_back_on_primary_failure PASSED  [ 25%]
tests/test_gateway.py::test_router_raises_when_all_providers_fail PASSED [ 50%]
tests/test_gateway.py::test_circuit_breaker_opens_after_threshold PASSED [ 75%]
tests/test_gateway.py::test_pricing_estimate_cost PASSED                 [100%]

============================== 4 passed in 1.21s ===============================
```

### 10.2 Health check

```bash
curl localhost:8000/healthz
```
```json
{
  "status": "ok",
  "redis": true,
  "providers": { "openai": true, "anthropic": true, "ollama": true },
  "circuit_breakers": {}
}
```

### 10.3 Automatic failover (OpenAI `429` → Anthropic)

The engineering team's primary (`openai/gpt-4o-mini`) is rate-limited upstream. The gateway retries once, then falls back.

```bash
curl -i -X POST localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer gw-eng-demo-key" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"system","content":"Be concise."},
                   {"role":"user","content":"Explain circuit breakers in two sentences."}]}'
```
```http
HTTP/1.1 200 OK
x-request-id: req-16e15a4c9390
x-ratelimit-limit: 60
x-ratelimit-remaining: 59
x-llm-provider: anthropic
x-llm-model: claude-3-5-haiku-latest
x-llm-fallback-used: true
x-llm-budget-remaining: 24.999847
```
```json
{
  "id": "msg_mock_anthropic",
  "object": "chat.completion",
  "model": "claude-3-5-haiku-latest",
  "choices": [{
    "index": 0,
    "message": { "role": "assistant", "content": "A circuit breaker halts requests to an unhealthy dependency after repeated failures. After a cooldown it lets one probe through to check recovery." },
    "finish_reason": "stop"
  }],
  "usage": { "prompt_tokens": 26, "completion_tokens": 33, "total_tokens": 59 },
  "gateway": {
    "provider": "anthropic",
    "model": "claude-3-5-haiku-latest",
    "team_id": "engineering",
    "fallback_used": true,
    "attempts": 3,
    "cost_usd": 0.0001528,
    "daily_remaining_usd": 24.999847,
    "monthly_remaining_usd": 499.999847,
    "latency_ms": 413.83,
    "errors": ["openai/gpt-4o-mini: HTTP 429: {\"error\":{\"message\":\"Rate limit reached\"}}"]
  }
}
```

`attempts: 3` = 2 OpenAI tries (initial + 1 retry, ~0.25–0.4 s backoff between them) + 1 Anthropic success. Cost check: 26 × $0.80/1M + 33 × $4.00/1M = **$0.0001528** ✔.

### 10.4 Pinning a provider

```bash
-d '{"model":"ollama/llama3.2:3b","messages":[{"role":"user","content":"Hello!"}]}'
```
```http
HTTP/1.1 200 OK
x-ratelimit-remaining: 58
x-llm-provider: ollama
x-llm-model: llama3.2:3b
x-llm-fallback-used: false
```

### 10.5 Circuit breaker opens, then recovers

With OpenAI failing, three consecutive failures trip its breaker. Later requests skip it with **zero** wasted upstream calls (`attempts: 1` instead of `3`):

```text
req 1 -> anthropic  fallback=True  attempts=3  errors=['openai/gpt-4o-mini: HTTP 429: ...']
req 2 -> anthropic  fallback=True  attempts=3  errors=['openai/gpt-4o-mini: HTTP 429: ...']
req 3 -> anthropic  fallback=True  attempts=1  errors=['openai/gpt-4o-mini: circuit breaker OPEN']
```
```json
"circuit_breakers": {
  "openai":    { "state": "open",   "consecutive_failures": 3, "seconds_until_probe": 30.0 },
  "anthropic": { "state": "closed", "consecutive_failures": 0, "seconds_until_probe": 0.0 },
  "ollama":    { "state": "closed", "consecutive_failures": 0, "seconds_until_probe": 0.0 }
}
```

After OpenAI is restored and the 30 s window elapses, the next request is the half-open probe. It succeeds, traffic returns to the primary and the breaker closes:

```http
HTTP/1.1 200 OK
x-llm-provider: openai
x-llm-model: gpt-4o-mini
x-llm-fallback-used: false
```
```json
{ "state": "closed", "consecutive_failures": 0, "seconds_until_probe": 0.0 }
```

### 10.6 Rate limiting (sandbox team: burst 10, 0.2 req/s)

Twelve rapid requests. The bucket drains one token per call, then rejects:

```text
HTTP/1.1 200 OK                x-ratelimit-remaining: 9
HTTP/1.1 200 OK                x-ratelimit-remaining: 8
        ... (7 more) ...
HTTP/1.1 200 OK                x-ratelimit-remaining: 0
HTTP/1.1 429 Too Many Requests retry-after: 5
HTTP/1.1 429 Too Many Requests retry-after: 5
```
```json
{ "detail": "Rate limit exceeded for team 'sandbox'." }
```

`retry-after: 5` matches the config: 1 token ÷ 0.2 tokens/s = 5 s.

### 10.7 Budget enforcement

Research team's daily spend was pushed over its $100 cap (by setting the Redis spend key directly, to avoid burning real money):

```http
HTTP/1.1 402 Payment Required
```
```json
{ "detail": "Budget exceeded for team 'research' (daily: $100.5000/$100.00, monthly: $0.0000/$2000.00)." }
```

Admin reset, after which the same request succeeds again:

```bash
curl -X POST localhost:8000/admin/teams/research/reset-budget -H "Authorization: Bearer gw-admin-change-me"
```
```json
{ "team_id": "research", "status": "budget_reset" }
```
```text
after reset: HTTP 200
```

### 10.8 Total outage → 503 with per-provider reasons

```http
HTTP/1.1 503 Service Unavailable
```
```json
{
  "detail": {
    "message": "All providers failed.",
    "errors": [
      "ollama/llama3.2:3b: HTTP 500: {\"error\":\"down\"}",
      "openai/gpt-4o-mini: HTTP 429: {\"error\":{\"message\":\"Rate limit reached\"}}"
    ]
  }
}
```

### 10.9 Budget and model discovery

```bash
curl localhost:8000/v1/budget -H "Authorization: Bearer gw-eng-demo-key"
```
```json
{
  "team_id": "engineering",
  "team_name": "Platform Engineering",
  "daily_spend_usd": 0.000153,
  "daily_budget_usd": 25.0,
  "daily_remaining_usd": 24.999847,
  "monthly_spend_usd": 0.000153,
  "monthly_budget_usd": 500.0,
  "monthly_remaining_usd": 499.999847
}
```
```bash
curl localhost:8000/v1/models -H "Authorization: Bearer gw-eng-demo-key"
```
```json
{ "object": "list", "data": [
  { "id": "openai/gpt-4o-mini",                "object": "model", "owned_by": "openai" },
  { "id": "anthropic/claude-3-5-haiku-latest", "object": "model", "owned_by": "anthropic" },
  { "id": "ollama/llama3.2:3b",                "object": "model", "owned_by": "ollama" }
]}
```

### 10.10 Auth failures

```text
GET /v1/budget  (Bearer nope)         → 401 {"detail":"Invalid team API key."}
GET /v1/budget  (no header)           → 401 {"detail":"Missing or malformed Authorization: Bearer <api_key> header."}
GET /admin/teams (team key)           → 403 {"detail":"Admin API key required."}
```

### 10.11 Prometheus metrics after the run

```text
llm_gateway_requests_total{provider="anthropic",model="claude-3-5-haiku-latest",status="ok",team="engineering"} 5.0
llm_gateway_requests_total{provider="ollama",model="llama3.2:3b",status="ok",team="sandbox"} 10.0
llm_gateway_requests_total{provider="none",model="none",status="error",team="sandbox"} 1.0
llm_gateway_fallbacks_total{from_provider="openai",to_provider="anthropic",reason="http_429",team="engineering"} 3.0
llm_gateway_fallbacks_total{from_provider="openai",to_provider="anthropic",reason="circuit_open",team="engineering"} 2.0
llm_gateway_fallbacks_total{from_provider="ollama",to_provider="openai",reason="http_500",team="sandbox"} 1.0
llm_gateway_rate_limit_hits_total{team="sandbox"} 3.0
llm_gateway_budget_exceeded_total{team="research"} 1.0
llm_gateway_cost_usd_total{provider="anthropic",model="claude-3-5-haiku-latest",team="engineering"} 0.000764
llm_gateway_circuit_breaker_state{provider="openai"} 0.0
```

Note how fallbacks are labelled by *reason* (`http_429` vs `circuit_open`), which makes it easy to tell a live provider fault from a breaker short-circuit in Grafana.

---

## 11. Design notes and known limitations

Worth knowing before production use (observed from the code, not from the run above):

* **Circuit-breaker state is per-process.** With multiple gateway replicas, each keeps its own breaker; they are not shared through Redis. Rate limits and budgets *are* shared.
* **Budget check and spend recording are separate steps.** A request is admitted if spend is *below* the cap, then its actual cost is added afterwards, so concurrent in-flight requests can overshoot a cap slightly. Cost is only known after the response.
* **Costs are estimates** from the static `pricing.yaml`; reconcile against provider invoices.
* **No streaming.** `/v1/chat/completions` returns a complete response only.
* **Text-only messages** (`role` ∈ system/user/assistant); no tool calls or multimodal content.
* **`/metrics`, `/healthz` and `/docs` are unauthenticated.** Restrict them at the network layer.
* **Team keys live in a YAML file** and are loaded at startup; changing them requires a restart. Consider a secrets manager for production.
* **Redis is a hard dependency** for every chat request; if it is unreachable the request fails.
* The Dockerfile copies only `app/` and `config/`, so `.env` and the observability configs are supplied by Compose at runtime.

---

## License

Add a license of your choice (e.g. MIT) before publishing.
