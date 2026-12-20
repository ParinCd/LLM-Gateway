from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis

from app.auth import authenticate_admin, authenticate_team
from app.budget import RedisBudgetTracker
from app.circuit_breaker import CircuitBreakerRegistry
from app.config import Settings, TeamConfig, load_pricing, load_teams
from app.providers import AnthropicProvider, OllamaProvider, OpenAIProvider
from app.rate_limiter import RedisTokenBucketLimiter
from app.router import AllProvidersFailedError, FallbackRouter
from app.schemas import BudgetStatusResponse, ChatCompletionRequest, ChatCompletionResponse
from app.telemetry import (
    BUDGET_EXCEEDED_TOTAL,
    BUDGET_REMAINING_USD,
    RATE_LIMIT_HITS_TOTAL,
    setup_telemetry,
)


def create_app() -> FastAPI:
    settings = Settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.teams_by_key = load_teams(settings.teams_config_path)
        app.state.pricing = load_pricing(settings.pricing_config_path)
        app.state.redis = Redis.from_url(settings.redis_url, decode_responses=True)
        app.state.http_client = httpx.AsyncClient(timeout=settings.request_timeout_seconds)

        app.state.rate_limiter = RedisTokenBucketLimiter(app.state.redis)
        app.state.budget_tracker = RedisBudgetTracker(app.state.redis)
        app.state.circuit_breakers = CircuitBreakerRegistry(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )

        providers = {
            "openai": OpenAIProvider(
                client=app.state.http_client,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
            ),
            "anthropic": AnthropicProvider(
                client=app.state.http_client,
                api_key=settings.anthropic_api_key,
                base_url=settings.anthropic_base_url,
            ),
            "ollama": OllamaProvider(
                client=app.state.http_client,
                base_url=settings.ollama_base_url,
            ),
        }
        app.state.providers = providers
        app.state.router = FallbackRouter(
            providers=providers,
            pricing=app.state.pricing,
            budget=app.state.budget_tracker,
            circuit_breakers=app.state.circuit_breakers,
            tracer=app.state.tracer,
            max_retries_per_provider=settings.max_retries_per_provider,
        )
        try:
            yield
        finally:
            await app.state.http_client.aclose()
            await app.state.redis.aclose()

    app = FastAPI(
        title="LLM Gateway Fallback Routing",
        description="OpenAI-compatible proxy with per-team Redis token bucket rate limits, budgets, and provider failover.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.tracer = setup_telemetry(
        app=app,
        service_name=settings.otel_service_name,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
    )

    @app.get("/healthz", tags=["ops"])
    async def healthz(request: Request):
        redis_ok = False
        try:
            redis_ok = bool(await request.app.state.redis.ping())
        except Exception:
            redis_ok = False
        configured_providers = {
            name: p.is_configured() for name, p in request.app.state.providers.items()
        }
        return {
            "status": "ok" if redis_ok else "degraded",
            "redis": redis_ok,
            "providers": configured_providers,
            "circuit_breakers": await request.app.state.circuit_breakers.snapshot(),
        }

    @app.get("/metrics", tags=["ops"])
    async def metrics():
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models", tags=["gateway"])
    async def list_models(team: TeamConfig = Depends(authenticate_team)):
        return {
            "object": "list",
            "data": [
                {"id": f"{t.provider}/{t.model}", "object": "model", "owned_by": t.provider}
                for t in team.fallback_chain
            ],
        }

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse, tags=["gateway"])
    async def chat_completions(
        payload: ChatCompletionRequest,
        request: Request,
        response: Response,
        team: TeamConfig = Depends(authenticate_team),
    ):
        request_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        response.headers["X-Request-ID"] = request_id

        # 1. Redis token bucket rate limit check
        rl = await request.app.state.rate_limiter.acquire(
            team_id=team.id,
            capacity=team.rate_limit.capacity,
            refill_per_second=team.rate_limit.refill_per_second,
            cost=1.0,
        )
        response.headers["X-RateLimit-Limit"] = str(int(rl.capacity))
        response.headers["X-RateLimit-Remaining"] = str(int(rl.remaining))
        if not rl.allowed:
            RATE_LIMIT_HITS_TOTAL.labels(team=team.id).inc()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded for team '{team.id}'.",
                headers={"Retry-After": str(rl.retry_after_seconds)},
            )

        # 2. Per-team budget check (daily & monthly USD caps)
        budget_status = await request.app.state.budget_tracker.get_status(
            team_id=team.id,
            daily_budget_usd=team.daily_budget_usd,
            monthly_budget_usd=team.monthly_budget_usd,
        )
        BUDGET_REMAINING_USD.labels(team=team.id).set(budget_status.daily_remaining_usd)
        if budget_status.exceeded:
            BUDGET_EXCEEDED_TOTAL.labels(team=team.id).inc()
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=(
                    f"Budget exceeded for team '{team.id}' "
                    f"(daily: ${budget_status.daily_spend_usd:.4f}/${budget_status.daily_budget_usd:.2f}, "
                    f"monthly: ${budget_status.monthly_spend_usd:.4f}/${budget_status.monthly_budget_usd:.2f})."
                ),
            )

        # 3. Route request through provider fallback chain
        try:
            completion = await request.app.state.router.route(team=team, request=payload)
        except AllProvidersFailedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"message": "All providers failed.", "errors": exc.errors},
            ) from exc

        response.headers["X-LLM-Provider"] = completion.gateway.provider
        response.headers["X-LLM-Model"] = completion.gateway.model
        response.headers["X-LLM-Fallback-Used"] = str(completion.gateway.fallback_used).lower()
        response.headers["X-LLM-Budget-Remaining"] = f"{completion.gateway.daily_remaining_usd:.6f}"
        return completion

    @app.get("/v1/budget", response_model=BudgetStatusResponse, tags=["gateway"])
    async def get_my_budget(request: Request, team: TeamConfig = Depends(authenticate_team)):
        snap = await request.app.state.budget_tracker.get_status(
            team_id=team.id,
            daily_budget_usd=team.daily_budget_usd,
            monthly_budget_usd=team.monthly_budget_usd,
        )
        return BudgetStatusResponse(
            team_id=team.id,
            team_name=team.name,
            daily_spend_usd=snap.daily_spend_usd,
            daily_budget_usd=snap.daily_budget_usd,
            daily_remaining_usd=snap.daily_remaining_usd,
            monthly_spend_usd=snap.monthly_spend_usd,
            monthly_budget_usd=snap.monthly_budget_usd,
            monthly_remaining_usd=snap.monthly_remaining_usd,
        )

    @app.get("/admin/teams", tags=["admin"], dependencies=[Depends(authenticate_admin)])
    async def admin_teams(request: Request):
        items = []
        for team in request.app.state.teams_by_key.values():
            snap = await request.app.state.budget_tracker.get_status(
                team_id=team.id,
                daily_budget_usd=team.daily_budget_usd,
                monthly_budget_usd=team.monthly_budget_usd,
            )
            items.append(
                {
                    "id": team.id,
                    "name": team.name,
                    "daily_spend_usd": snap.daily_spend_usd,
                    "daily_budget_usd": snap.daily_budget_usd,
                    "monthly_spend_usd": snap.monthly_spend_usd,
                    "monthly_budget_usd": snap.monthly_budget_usd,
                    "rate_limit": team.rate_limit.model_dump(),
                    "fallback_chain": [t.model_dump() for t in team.fallback_chain],
                }
            )
        return {
            "teams": items,
            "circuit_breakers": await request.app.state.circuit_breakers.snapshot(),
        }

    @app.post(
        "/admin/teams/{team_id}/reset-budget",
        tags=["admin"],
        dependencies=[Depends(authenticate_admin)],
    )
    async def admin_reset_budget(team_id: str, request: Request):
        await request.app.state.budget_tracker.reset_team(team_id)
        return {"team_id": team_id, "status": "budget_reset"}

    return app


app = create_app()
