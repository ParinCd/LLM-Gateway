from __future__ import annotations

import logging
from typing import Optional

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Gauge, Histogram

logger = logging.getLogger(__name__)

# --- Prometheus metrics ---

REQUESTS_TOTAL = Counter(
    "llm_gateway_requests_total",
    "Total LLM requests processed by the gateway",
    ["team", "provider", "model", "status"],
)

FALLBACKS_TOTAL = Counter(
    "llm_gateway_fallbacks_total",
    "Total times a request fell back from one provider to another",
    ["team", "from_provider", "to_provider", "reason"],
)

RATE_LIMIT_HITS_TOTAL = Counter(
    "llm_gateway_rate_limit_hits_total",
    "Total requests rejected by the Redis token bucket rate limiter",
    ["team"],
)

BUDGET_EXCEEDED_TOTAL = Counter(
    "llm_gateway_budget_exceeded_total",
    "Total requests rejected because a team exceeded its budget",
    ["team"],
)

TOKENS_TOTAL = Counter(
    "llm_gateway_tokens_total",
    "Total prompt and completion tokens processed",
    ["team", "provider", "model", "type"],
)

COST_USD_TOTAL = Counter(
    "llm_gateway_cost_usd_total",
    "Cumulative estimated LLM spend in USD",
    ["team", "provider", "model"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "llm_gateway_request_latency_seconds",
    "End-to-end gateway latency per request",
    ["team", "provider", "model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0),
)

PROVIDER_ATTEMPT_LATENCY_SECONDS = Histogram(
    "llm_gateway_provider_attempt_latency_seconds",
    "Latency of individual upstream provider attempts",
    ["provider", "model", "outcome"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0),
)

BUDGET_REMAINING_USD = Gauge(
    "llm_gateway_team_daily_budget_remaining_usd",
    "Remaining daily USD budget per team",
    ["team"],
)

CIRCUIT_BREAKER_STATE = Gauge(
    "llm_gateway_circuit_breaker_state",
    "Circuit breaker state (0=closed, 1=open, 2=half_open)",
    ["provider"],
)

STATE_TO_NUMERIC = {"closed": 0, "open": 1, "half_open": 2}


def setup_telemetry(app, service_name: str, otlp_endpoint: Optional[str]) -> trace.Tracer:
    resource = Resource.create({"service.name": service_name})
    tracer_provider = TracerProvider(resource=resource)

    if otlp_endpoint:
        try:
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
            tracer_provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info("OpenTelemetry OTLP exporter configured for %s", otlp_endpoint)
        except Exception as exc:  # pragma: no cover - defensive startup
            logger.warning("Failed to configure OTLP exporter (%s); continuing without export.", exc)

    trace.set_tracer_provider(tracer_provider)
    FastAPIInstrumentor.instrument_app(app, excluded_urls="/healthz,/metrics")
    HTTPXClientInstrumentor().instrument()
    return trace.get_tracer(service_name)
