from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = Field(
        default=None,
        description="Optional model override (or 'provider/model'). Omit to use the team's fallback chain.",
    )
    messages: List[ChatMessage] = Field(min_length=1)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=1024, gt=0, le=16384)
    metadata: Optional[Dict[str, Any]] = None


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: str = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class GatewayMeta(BaseModel):
    provider: str
    model: str
    team_id: str
    fallback_used: bool
    attempts: int
    cost_usd: float
    daily_remaining_usd: float
    monthly_remaining_usd: float
    latency_ms: float
    errors: List[str] = Field(default_factory=list)


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatChoice]
    usage: UsageInfo
    gateway: GatewayMeta


class BudgetStatusResponse(BaseModel):
    team_id: str
    team_name: str
    daily_spend_usd: float
    daily_budget_usd: float
    daily_remaining_usd: float
    monthly_spend_usd: float
    monthly_budget_usd: float
    monthly_remaining_usd: float
