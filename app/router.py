from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from typing import Dict, List, Tuple

from opentelemetry import trace

from app.budget import RedisBudgetTracker
from app.circuit_breaker import CircuitBreakerRegistry
from app.config import PricingConfig, RouteTarget, TeamConfig
from app.providers.base import BaseProvider, ProviderError
from app.schemas import (
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    GatewayMeta,
    UsageInfo,
)
from app.telemetry import (
    BUDGET_REMAINING_USD,
    CIRCUIT_BREAKER_STATE,
    COST_USD_TOTAL,
    FALLBACKS_TOTAL,
    PROVIDER_ATTEMPT_LATENCY_SECONDS,
    REQUEST_LATENCY_SECONDS,
    REQUESTS_TOTAL,
    STATE_TO_NUMERIC,
    TOKENS_TOTAL,
)

logger = logging.getLogger(__name__)


class AllProvidersFailedError(Exception):
    def __init__(self, errors: List[str]) -> None:
        super().__init__("All providers in the fallback chain failed.")
        self.errors = errors


class FallbackRouter:
    """Routes chat completion requests through each team's fallback chain with retries and circuit breakers."""

    def __init__(
        self,
        providers: Dict[str, BaseProvider],
        pricing: PricingConfig,
        budget: RedisBudgetTracker,
        circuit_breakers: CircuitBreakerRegistry,
        tracer: trace.Tracer,
        max_retries_per_provider: int = 1,
    ) -> None:
        self._providers = providers
        self._pricing = pricing
        self._budget = budget
        self._circuit_breakers = circuit_breakers
        self._tracer = tracer
        self._max_retries = max(0, max_retries_per_provider)

    def _build_chain(self, team: TeamConfig, requested_model: str | None) -> List[RouteTarget]:
        chain = list(team.fallback_chain)
        if not requested_model:
            return chain

        # Support explicit "provider/model" pinning ahead of the fallback chain.
        if "/" in requested_model:
            prov, model = requested_model.split("/", 1)
            if prov in self._providers:
                pinned = RouteTarget(provider=prov, model=model)
                return [pinned] + [t for t in chain if not (t.provider == prov and t.model == model)]

        # If requested model matches a target in the chain, promote it to primary.
        matching = [t for t in chain if t.model == requested_model]
        if matching:
            primary = matching[0]
            return [primary] + [t for t in chain if t != primary]

        return chain

    async def route(self, team: TeamConfig, request: ChatCompletionRequest) -> ChatCompletionResponse:
        start = time.perf_counter()
        chain = self._build_chain(team, request.model)
        errors: List[str] = []
        attempts = 0
        previous_provider: str | None = None
        last_reason: str = ""

        for idx, target in enumerate(chain):
            provider = self._providers.get(target.provider)
            if provider is None:
                errors.append(f"{target.provider}/{target.model}: unknown provider")
                continue

            if not provider.is_configured():
                err = f"{target.provider}/{target.model}: not configured"
                errors.append(err)
                previous_provider, last_reason = target.provider, "unconfigured"
                continue

            if not await self._circuit_breakers.can_execute(target.provider):
                err = f"{target.provider}/{target.model}: circuit breaker OPEN"
                errors.append(err)
                CIRCUIT_BREAKER_STATE.labels(provider=target.provider).set(STATE_TO_NUMERIC["open"])
                previous_provider, last_reason = target.provider, "circuit_open"
                continue

            if previous_provider is not None:
                FALLBACKS_TOTAL.labels(
                    team=team.id,
                    from_provider=previous_provider,
                    to_provider=target.provider,
                    reason=last_reason or "error",
                ).inc()

            success, result_or_err, attempt_count, reason = await self._call_with_retries(
                provider=provider,
                target=target,
                request=request,
                team_id=team.id,
            )
            attempts += attempt_count

            if success:
                result = result_or_err
                new_state = await self._circuit_breakers.record_success(target.provider)
                CIRCUIT_BREAKER_STATE.labels(provider=target.provider).set(STATE_TO_NUMERIC[new_state.value])

                cost_usd = self._pricing.estimate_cost(
                    result.provider,
                    result.model,
                    result.prompt_tokens,
                    result.completion_tokens,
                )
                snapshot = await self._budget.record_spend(
                    team_id=team.id,
                    amount_usd=cost_usd,
                    daily_budget_usd=team.daily_budget_usd,
                    monthly_budget_usd=team.monthly_budget_usd,
                )

                elapsed_s = time.perf_counter() - start
                REQUESTS_TOTAL.labels(
                    team=team.id,
                    provider=result.provider,
                    model=result.model,
                    status="ok",
                ).inc()
                TOKENS_TOTAL.labels(
                    team=team.id, provider=result.provider, model=result.model, type="prompt"
                ).inc(result.prompt_tokens)
                TOKENS_TOTAL.labels(
                    team=team.id, provider=result.provider, model=result.model, type="completion"
                ).inc(result.completion_tokens)
                COST_USD_TOTAL.labels(
                    team=team.id, provider=result.provider, model=result.model
                ).inc(cost_usd)
                REQUEST_LATENCY_SECONDS.labels(
                    team=team.id, provider=result.provider, model=result.model
                ).observe(elapsed_s)
                BUDGET_REMAINING_USD.labels(team=team.id).set(snapshot.daily_remaining_usd)

                return ChatCompletionResponse(
                    id=result.response_id or f"chatcmpl-{uuid.uuid4().hex[:16]}",
                    created=int(time.time()),
                    model=result.model,
                    choices=[
                        ChatChoice(
                            index=0,
                            message=ChatChoiceMessage(content=result.content),
                            finish_reason=result.finish_reason,
                        )
                    ],
                    usage=UsageInfo(
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                        total_tokens=result.prompt_tokens + result.completion_tokens,
                    ),
                    gateway=GatewayMeta(
                        provider=result.provider,
                        model=result.model,
                        team_id=team.id,
                        fallback_used=(idx > 0),
                        attempts=attempts,
                        cost_usd=cost_usd,
                        daily_remaining_usd=snapshot.daily_remaining_usd,
                        monthly_remaining_usd=snapshot.monthly_remaining_usd,
                        latency_ms=round(elapsed_s * 1000, 2),
                        errors=errors,
                    ),
                )

            # Target failed -> update circuit breaker and proceed to next fallback target.
            errors.append(result_or_err)
            new_state = await self._circuit_breakers.record_failure(target.provider)
            CIRCUIT_BREAKER_STATE.labels(provider=target.provider).set(STATE_TO_NUMERIC[new_state.value])
            previous_provider, last_reason = target.provider, reason

        REQUESTS_TOTAL.labels(team=team.id, provider="none", model="none", status="error").inc()
        raise AllProvidersFailedError(errors)

    async def _call_with_retries(
        self,
        provider: BaseProvider,
        target: RouteTarget,
        request: ChatCompletionRequest,
        team_id: str,
    ) -> Tuple[bool, object, int, str]:
        attempts = 0
        last_error = ""
        last_reason = "error"

        for retry in range(self._max_retries + 1):
            attempts += 1
            t0 = time.perf_counter()
            with self._tracer.start_as_current_span(f"llm.provider.{target.provider}") as span:
                span.set_attribute("llm.team_id", team_id)
                span.set_attribute("llm.provider", target.provider)
                span.set_attribute("llm.model", target.model)
                span.set_attribute("llm.retry", retry)
                try:
                    result = await provider.chat_completion(target.model, request)
                    PROVIDER_ATTEMPT_LATENCY_SECONDS.labels(
                        provider=target.provider, model=target.model, outcome="ok"
                    ).observe(time.perf_counter() - t0)
                    span.set_attribute("llm.tokens.prompt", result.prompt_tokens)
                    span.set_attribute("llm.tokens.completion", result.completion_tokens)
                    return True, result, attempts, "ok"
                except ProviderError as exc:
                    PROVIDER_ATTEMPT_LATENCY_SECONDS.labels(
                        provider=target.provider, model=target.model, outcome="error"
                    ).observe(time.perf_counter() - t0)
                    last_reason = f"http_{exc.status_code}" if exc.status_code else "error"
                    last_error = f"{target.provider}/{target.model}: {exc.message}"
                    span.record_exception(exc)
                    span.set_attribute("llm.error.retryable", exc.retryable)
                    logger.warning(
                        "Provider attempt failed team=%s provider=%s model=%s retry=%d err=%s",
                        team_id,
                        target.provider,
                        target.model,
                        retry,
                        exc.message,
                    )
                    if not exc.retryable or retry >= self._max_retries:
                        break
                    # Exponential backoff with small jitter.
                    await asyncio.sleep((0.25 * (2 ** retry)) + random.uniform(0.0, 0.15))

        return False, last_error, attempts, last_reason
