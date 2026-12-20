from __future__ import annotations

import httpx

from app.providers.base import BaseProvider, ProviderError, ProviderResult
from app.schemas import ChatCompletionRequest


class OpenAIProvider(BaseProvider):
    name = "openai"

    def __init__(self, client: httpx.AsyncClient, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    def is_configured(self) -> bool:
        return bool(self._api_key) and not self._api_key.startswith("sk-your-")

    async def chat_completion(self, model: str, request: ChatCompletionRequest) -> ProviderResult:
        if not self.is_configured():
            raise ProviderError(self.name, "OPENAI_API_KEY is not configured.", status_code=401, retryable=False)

        payload = {
            "model": model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = await self._client.post(f"{self._base_url}/chat/completions", json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, f"Request timed out: {exc}", status_code=504, retryable=True) from exc
        except httpx.RequestError as exc:
            raise ProviderError(self.name, f"Network error: {exc}", status_code=502, retryable=True) from exc

        if resp.status_code >= 400:
            retryable = resp.status_code in (408, 409, 429) or resp.status_code >= 500
            raise ProviderError(
                self.name,
                f"HTTP {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
                retryable=retryable,
            )

        data = resp.json()
        choice = data["choices"][0]
        usage = data.get("usage", {})
        return ProviderResult(
            provider=self.name,
            model=data.get("model", model),
            content=choice["message"].get("content", ""),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            finish_reason=choice.get("finish_reason") or "stop",
            response_id=data.get("id", ""),
        )
