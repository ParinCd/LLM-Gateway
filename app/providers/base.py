from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.schemas import ChatCompletionRequest


class ProviderError(Exception):
    """Normalized exception raised when an upstream LLM provider fails."""

    def __init__(
        self,
        provider: str,
        message: str,
        status_code: int | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class ProviderResult:
    provider: str
    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"
    response_id: str = ""


class BaseProvider(ABC):
    name: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if the provider has credentials/endpoint ready."""

    @abstractmethod
    async def chat_completion(self, model: str, request: ChatCompletionRequest) -> ProviderResult:
        """Send a normalized chat completion request to the upstream provider."""
