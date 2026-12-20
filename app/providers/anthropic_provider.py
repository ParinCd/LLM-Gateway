from __future__ import annotations

import httpx

from app.providers.base import BaseProvider, ProviderError, ProviderResult
from app.schemas import ChatCompletionRequest


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def __init__(self, client: httpx.AsyncClient, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    def is_configured(self) -> bool:
        return bool(self._api_key) and not self._api_key.startswith("sk-ant-your-")

    async def chat_completion(self, model: str, request: ChatCompletionRequest) -> ProviderResult:
        if not self.is_configured():
            raise ProviderError(self.name, "ANTHROPIC_API_KEY is not configured.", status_code=401, retryable=False)

        system_parts: list[str] = []
        messages: list[dict[str, str]] = []
        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                messages.append({"role": msg.role, "content": msg.content})

        payload: dict[str, object] = {
            "model": model,
            "max_tokens": request.max_tokens or 1024,
            "temperature": request.temperature if request.temperature is not None else 0.7,
            "messages": messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        try:
            resp = await self._client.post(f"{self._base_url}/v1/messages", json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, f"Request timed out: {exc}", status_code=504, retryable=True) from exc
        except httpx.RequestError as exc:
            raise ProviderError(self.name, f"Network error: {exc}", status_code=502, retryable=True) from exc

        if resp.status_code >= 400:
            retryable = resp.status_code in (408, 409, 429, 529) or resp.status_code >= 500
            raise ProviderError(
                self.name,
                f"HTTP {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
                retryable=retryable,
            )

        data = resp.json()
        text_blocks = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        usage = data.get("usage", {})
        stop_reason = data.get("stop_reason") or "stop"
        finish_reason = "stop" if stop_reason == "end_turn" else stop_reason
        return ProviderResult(
            provider=self.name,
            model=data.get("model", model),
            content="".join(text_blocks),
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
            finish_reason=finish_reason,
            response_id=data.get("id", ""),
        )
