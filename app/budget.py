from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from redis.asyncio import Redis


@dataclass(frozen=True)
class BudgetSnapshot:
    daily_spend_usd: float
    daily_budget_usd: float
    monthly_spend_usd: float
    monthly_budget_usd: float

    @property
    def daily_remaining_usd(self) -> float:
        return max(0.0, round(self.daily_budget_usd - self.daily_spend_usd, 6))

    @property
    def monthly_remaining_usd(self) -> float:
        return max(0.0, round(self.monthly_budget_usd - self.monthly_spend_usd, 6))

    @property
    def exceeded(self) -> bool:
        return (
            self.daily_spend_usd >= self.daily_budget_usd
            or self.monthly_spend_usd >= self.monthly_budget_usd
        )


class RedisBudgetTracker:
    """Tracks per-team daily and monthly LLM spend in Redis."""

    def __init__(self, redis_client: Redis, key_prefix: str = "llm_gw:budget") -> None:
        self._redis = redis_client
        self._key_prefix = key_prefix

    def _keys(self, team_id: str) -> tuple[str, str]:
        now = datetime.now(timezone.utc)
        day_key = f"{self._key_prefix}:day:{team_id}:{now.strftime('%Y-%m-%d')}"
        month_key = f"{self._key_prefix}:month:{team_id}:{now.strftime('%Y-%m')}"
        return day_key, month_key

    async def get_status(
        self,
        team_id: str,
        daily_budget_usd: float,
        monthly_budget_usd: float,
    ) -> BudgetSnapshot:
        day_key, month_key = self._keys(team_id)
        pipe = self._redis.pipeline()
        pipe.get(day_key)
        pipe.get(month_key)
        day_raw, month_raw = await pipe.execute()
        return BudgetSnapshot(
            daily_spend_usd=round(float(day_raw or 0.0), 6),
            daily_budget_usd=daily_budget_usd,
            monthly_spend_usd=round(float(month_raw or 0.0), 6),
            monthly_budget_usd=monthly_budget_usd,
        )

    async def record_spend(
        self,
        team_id: str,
        amount_usd: float,
        daily_budget_usd: float,
        monthly_budget_usd: float,
    ) -> BudgetSnapshot:
        day_key, month_key = self._keys(team_id)
        if amount_usd <= 0:
            return await self.get_status(team_id, daily_budget_usd, monthly_budget_usd)

        pipe = self._redis.pipeline()
        pipe.incrbyfloat(day_key, amount_usd)
        pipe.expire(day_key, 60 * 60 * 48)          # Retain 48h
        pipe.incrbyfloat(month_key, amount_usd)
        pipe.expire(month_key, 60 * 60 * 24 * 40)   # Retain 40 days
        day_total, _, month_total, _ = await pipe.execute()
        return BudgetSnapshot(
            daily_spend_usd=round(float(day_total), 6),
            daily_budget_usd=daily_budget_usd,
            monthly_spend_usd=round(float(month_total), 6),
            monthly_budget_usd=monthly_budget_usd,
        )

    async def reset_team(self, team_id: str) -> None:
        day_key, month_key = self._keys(team_id)
        await self._redis.delete(day_key, month_key)
