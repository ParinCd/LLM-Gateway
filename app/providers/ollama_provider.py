from __future__ import annotations

import httpx

from app.providers.base import BaseProvider, ProviderError, ProviderResult
from app.schemas import ChatCompletionRequest


class OllamaProvider(BaseProvider):
    name = "ollama"

    def __init__(self, client: httpx.AsyncClient, base_url: str) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")

    def is_configured(self) -> bool:
        return bool(self._base_url)

    async def chat_completion(self, model: str, request: ChatCompletionRequest) -> ProviderResult:
        payload = {
            "model": model,
            "messages": [m.model_dump() for m in request.messages],
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        try:
            resp = await self._client.post(f"{self._base_url}/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, f"Request timed out: {exc}", status_code=504, retryable=True) from exc
        except httpx.RequestError as exc:
            raise ProviderError(self.name, f"Ollama unreachable: {exc}", status_code=502, retryable=True) from exc

        if resp.status_code >= 400:
            retryable = resp.status_code in (408, 429) or resp.status_code >= 500
            raise ProviderError(
                self.name,
                f"HTTP {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
                retryable=retryable,
            )

        data = resp.json()
        message = data.get("message", {})
        return ProviderResult(
            provider=self.name,
            model=data.get("model", model),
            content=message.get("content", ""),
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            finish_reason="stop",
            response_id="",
        )
