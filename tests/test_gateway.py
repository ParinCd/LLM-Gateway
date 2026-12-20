from __future__ import annotations

import pytest
from opentelemetry import trace

from app.budget import BudgetSnapshot
from app.circuit_breaker import CircuitBreakerRegistry, CircuitState
from app.config import ModelPrice, PricingConfig, RateLimitConfig, RouteTarget, TeamConfig
from app.providers.base import BaseProvider, ProviderError, ProviderResult
from app.router import AllProvidersFailedError, FallbackRouter
from app.schemas import ChatCompletionRequest, ChatMessage


class StubProvider(BaseProvider):
    def __init__(self, name: str, configured: bool = True, fail: bool = False, status_code: int = 500) -> None:
        self.name = name
        self._configured = configured
        self._fail = fail
        self._status_code = status_code
        self.calls = 0

    def is_configured(self) -> bool:
        return self._configured

    async def chat_completion(self, model: str, request: ChatCompletionRequest) -> ProviderResult:
        self.calls += 1
        if self._fail:
            raise ProviderError(self.name, "upstream boom", status_code=self._status_code, retryable=True)
        return ProviderResult(
            provider=self.name,
            model=model,
            content=f"hello from {self.name}",
            prompt_tokens=100,
            completion_tokens=50,
        )


class InMemoryBudgetTracker:
    def __init__(self) -> None:
        self.daily = 0.0
        self.monthly = 0.0

    async def record_spend(
        self,
        team_id: str,
        amount_usd: float,
        daily_budget_usd: float,
        monthly_budget_usd: float,
    ) -> BudgetSnapshot:
        self.daily += amount_usd
        self.monthly += amount_usd
        return BudgetSnapshot(
            daily_spend_usd=self.daily,
            daily_budget_usd=daily_budget_usd,
            monthly_spend_usd=self.monthly,
            monthly_budget_usd=monthly_budget_usd,
        )


def _sample_team() -> TeamConfig:
    return TeamConfig(
        id="engineering",
        name="Engineering",
        api_key="test-key",
        daily_budget_usd=10.0,
        monthly_budget_usd=100.0,
        rate_limit=RateLimitConfig(capacity=10, refill_per_second=1.0),
        fallback_chain=[
            RouteTarget(provider="openai", model="gpt-4o-mini"),
            RouteTarget(provider="anthropic", model="claude-3-5-haiku-latest"),
            RouteTarget(provider="ollama", model="llama3.2:3b"),
        ],
    )


def _sample_pricing() -> PricingConfig:
    return PricingConfig(
        default=ModelPrice(input_per_1m=1.0, output_per_1m=2.0),
        models={
            "openai": {"gpt-4o-mini": ModelPrice(input_per_1m=0.15, output_per_1m=0.60)},
            "anthropic": {"claude-3-5-haiku-latest": ModelPrice(input_per_1m=0.80, output_per_1m=4.00)},
            "ollama": {"llama3.2:3b": ModelPrice(input_per_1m=0.0, output_per_1m=0.0)},
        },
    )


@pytest.mark.asyncio
async def test_router_falls_back_on_primary_failure():
    openai = StubProvider("openai", fail=True, status_code=429)
    anthropic = StubProvider("anthropic", fail=False)
    ollama = StubProvider("ollama", fail=False)
    budget = InMemoryBudgetTracker()

    router = FallbackRouter(
        providers={"openai": openai, "anthropic": anthropic, "ollama": ollama},
        pricing=_sample_pricing(),
        budget=budget,
        circuit_breakers=CircuitBreakerRegistry(failure_threshold=2, recovery_seconds=30.0),
        tracer=trace.get_tracer("test"),
        max_retries_per_provider=0,
    )

    req = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")])
    resp = await router.route(_sample_team(), req)

    assert resp.gateway.provider == "anthropic"
    assert resp.gateway.fallback_used is True
    assert resp.choices[0].message.content == "hello from anthropic"
    assert openai.calls == 1
    assert anthropic.calls == 1
    assert ollama.calls == 0
    assert budget.daily > 0.0


@pytest.mark.asyncio
async def test_router_raises_when_all_providers_fail():
    router = FallbackRouter(
        providers={
            "openai": StubProvider("openai", fail=True),
            "anthropic": StubProvider("anthropic", fail=True),
            "ollama": StubProvider("ollama", fail=True),
        },
        pricing=_sample_pricing(),
        budget=InMemoryBudgetTracker(),
        circuit_breakers=CircuitBreakerRegistry(failure_threshold=3, recovery_seconds=30.0),
        tracer=trace.get_tracer("test"),
        max_retries_per_provider=0,
    )
    req = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")])
    with pytest.raises(AllProvidersFailedError):
        await router.route(_sample_team(), req)


@pytest.mark.asyncio
async def test_circuit_breaker_opens_after_threshold():
    cb = CircuitBreakerRegistry(failure_threshold=2, recovery_seconds=60.0)
    assert await cb.can_execute("openai") is True
    state = await cb.record_failure("openai")
    assert state == CircuitState.CLOSED
    state = await cb.record_failure("openai")
    assert state == CircuitState.OPEN
    assert await cb.can_execute("openai") is False
    state = await cb.record_success("openai")
    assert state == CircuitState.CLOSED
    assert await cb.can_execute("openai") is True


def test_pricing_estimate_cost():
    pricing = _sample_pricing()
    # 100k input ($0.015) + 50k output ($0.030) = $0.045
    assert pricing.estimate_cost("openai", "gpt-4o-mini", 100_000, 50_000) == pytest.approx(0.045)
    assert pricing.estimate_cost("ollama", "llama3.2:3b", 100_000, 50_000) == 0.0
