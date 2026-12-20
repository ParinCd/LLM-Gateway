from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RateLimitConfig(BaseModel):
    capacity: float = Field(gt=0, description="Maximum burst tokens in the bucket")
    refill_per_second: float = Field(gt=0, description="Steady token refill rate per second")


class RouteTarget(BaseModel):
    provider: str
    model: str


class TeamConfig(BaseModel):
    id: str
    name: str
    api_key: str
    daily_budget_usd: float = Field(ge=0)
    monthly_budget_usd: float = Field(ge=0)
    rate_limit: RateLimitConfig
    fallback_chain: List[RouteTarget]


class ModelPrice(BaseModel):
    input_per_1m: float = Field(ge=0)
    output_per_1m: float = Field(ge=0)


class PricingConfig(BaseModel):
    default: ModelPrice
    models: Dict[str, Dict[str, ModelPrice]] = Field(default_factory=dict)

    def estimate_cost(self, provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        price = self.models.get(provider, {}).get(model, self.default)
        cost = (prompt_tokens / 1_000_000.0) * price.input_per_1m
        cost += (completion_tokens / 1_000_000.0) * price.output_per_1m
        return round(cost, 8)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"

    ollama_base_url: str = "http://localhost:11434"

    redis_url: str = "redis://localhost:6379/0"
    admin_api_key: str = "gw-admin-change-me"
    log_level: str = "INFO"

    request_timeout_seconds: float = 30.0
    max_retries_per_provider: int = 1
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_recovery_seconds: float = 30.0

    teams_config_path: str = "config/teams.yaml"
    pricing_config_path: str = "config/pricing.yaml"

    otel_exporter_otlp_endpoint: Optional[str] = None
    otel_service_name: str = "llm-gateway"


def load_teams(path: str) -> Dict[str, TeamConfig]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    teams: Dict[str, TeamConfig] = {}
    for entry in raw.get("teams", []):
        team = TeamConfig.model_validate(entry)
        teams[team.api_key] = team
    return teams


def load_pricing(path: str) -> PricingConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return PricingConfig.model_validate(raw)
