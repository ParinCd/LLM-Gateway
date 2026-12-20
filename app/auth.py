from __future__ import annotations

import hmac
from typing import Dict

from fastapi import Header, HTTPException, Request, status

from app.config import TeamConfig


def _extract_bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization: Bearer <api_key> header.",
        )
    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Empty API key.",
        )
    return token


async def authenticate_team(
    request: Request,
    authorization: str | None = Header(default=None),
) -> TeamConfig:
    api_key = _extract_bearer(authorization)
    teams_by_key: Dict[str, TeamConfig] = request.app.state.teams_by_key
    for configured_key, team in teams_by_key.items():
        if hmac.compare_digest(api_key, configured_key):
            return team
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid team API key.",
    )


async def authenticate_admin(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    api_key = _extract_bearer(authorization)
    expected: str = request.app.state.settings.admin_api_key
    if not hmac.compare_digest(api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin API key required.",
        )
