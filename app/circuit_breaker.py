from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from enum import Enum


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class _ProviderCircuit:
    state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    opened_at: float = 0.0
    half_open_in_flight: bool = False


class CircuitBreakerRegistry:
    """In-memory per-provider circuit breaker with CLOSED -> OPEN -> HALF_OPEN transitions."""

    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 30.0) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._recovery_seconds = max(1.0, recovery_seconds)
        self._circuits: dict[str, _ProviderCircuit] = {}
        self._lock = asyncio.Lock()

    def _get(self, provider: str) -> _ProviderCircuit:
        if provider not in self._circuits:
            self._circuits[provider] = _ProviderCircuit()
        return self._circuits[provider]

    async def can_execute(self, provider: str) -> bool:
        async with self._lock:
            circuit = self._get(provider)
            if circuit.state == CircuitState.CLOSED:
                return True
            if circuit.state == CircuitState.OPEN:
                if (time.monotonic() - circuit.opened_at) >= self._recovery_seconds:
                    circuit.state = CircuitState.HALF_OPEN
                    circuit.half_open_in_flight = True
                    return True
                return False
            # HALF_OPEN: allow only one probe request at a time.
            if not circuit.half_open_in_flight:
                circuit.half_open_in_flight = True
                return True
            return False

    async def record_success(self, provider: str) -> CircuitState:
        async with self._lock:
            circuit = self._get(provider)
            circuit.state = CircuitState.CLOSED
            circuit.consecutive_failures = 0
            circuit.opened_at = 0.0
            circuit.half_open_in_flight = False
            return circuit.state

    async def record_failure(self, provider: str) -> CircuitState:
        async with self._lock:
            circuit = self._get(provider)
            circuit.half_open_in_flight = False
            if circuit.state == CircuitState.HALF_OPEN:
                circuit.state = CircuitState.OPEN
                circuit.opened_at = time.monotonic()
                return circuit.state

            circuit.consecutive_failures += 1
            if circuit.consecutive_failures >= self._failure_threshold:
                circuit.state = CircuitState.OPEN
                circuit.opened_at = time.monotonic()
            return circuit.state

    async def snapshot(self) -> dict[str, dict[str, object]]:
        async with self._lock:
            out: dict[str, dict[str, object]] = {}
            now = time.monotonic()
            for name, circuit in self._circuits.items():
                out[name] = {
                    "state": circuit.state.value,
                    "consecutive_failures": circuit.consecutive_failures,
                    "seconds_until_probe": max(
                        0.0,
                        round(self._recovery_seconds - (now - circuit.opened_at), 1),
                    )
                    if circuit.state == CircuitState.OPEN
                    else 0.0,
                }
            return out
