"""LiteLLM Factory sign-in endpoint.

The Factory service runs on its own hostname and holds no LiteLLM login of
its own. `/factory/ticket` gives a signed-in dashboard user a signed ticket
that names them, their teams, and when their dashboard session ends, which the
service trades for its own session. The ticket is the credential, so it stays
short lived.
"""

import os
import secrets
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Annotated, Final

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict

from litellm.proxy._types import UI_TEAM_ID, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

router: Final = APIRouter()

FACTORY_TICKET_AUDIENCE: Final = "litellm-factory"
FACTORY_TICKET_TTL_SECONDS: Final = 60
_DEFAULT_SESSION_SECONDS: Final = 24 * 60 * 60


class FactoryTeam(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    alias: str


class FactoryTicketResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    factory_url: str
    ticket: str
    expires_in: int


def _session_expiry(expires: datetime | str | None) -> int | None:
    """Dashboard session keys carry `expires` as a datetime from the database or an ISO string from the cache."""
    if expires is None:
        return None
    moment: Final = datetime.fromisoformat(expires.replace("Z", "+00:00")) if isinstance(expires, str) else expires
    aware: Final = moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    return int(aware.timestamp())


def sign_factory_ticket(
    *,
    signing_key: str,
    user_id: str,
    email: str | None,
    role: str | None,
    teams: Sequence[FactoryTeam],
    session_expires: datetime | str | None,
    now: int,
) -> str:
    session_exp: Final = _session_expiry(session_expires) or now + _DEFAULT_SESSION_SECONDS
    return jwt.encode(
        {
            "aud": FACTORY_TICKET_AUDIENCE,
            "sub": user_id,
            "email": email,
            "role": role,
            "teams": [team.model_dump() for team in teams],
            "exp": min(now + FACTORY_TICKET_TTL_SECONDS, session_exp),
            "session_exp": session_exp,
            "jti": secrets.token_urlsafe(16),
        },
        signing_key,
        algorithm="HS256",
    )


async def _teams_of(user_id: str) -> tuple[FactoryTeam, ...]:
    from litellm.proxy.auth.auth_checks import get_team_object, get_user_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    user: Final = await get_user_object(
        user_id=user_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        user_id_upsert=False,
        proxy_logging_obj=proxy_logging_obj,
    )
    team_ids: Final = tuple(user.teams) if user else ()
    rows: Final = [
        await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        for team_id in team_ids
    ]
    return tuple(FactoryTeam(id=row.team_id, alias=row.team_alias or row.team_id) for row in rows)


@router.get(
    "/factory/ticket",
    response_model=FactoryTicketResponse,
    tags=["factory"],
)
async def factory_ticket(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> FactoryTicketResponse:
    """
    Sign a short-lived ticket that lets the caller open LiteLLM Factory.

    Returns 404 until `LITELLM_FACTORY_URL` and `LITELLM_FACTORY_SIGNING_KEY` are set on the proxy.
    """
    factory_url: Final = os.environ.get("LITELLM_FACTORY_URL", "").rstrip("/")
    signing_key: Final = os.environ.get("LITELLM_FACTORY_SIGNING_KEY", "")
    if not factory_url or not signing_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="LiteLLM Factory is not set up. Set LITELLM_FACTORY_URL and LITELLM_FACTORY_SIGNING_KEY.",
        )
    user_id: Final = user_api_key_dict.user_id
    is_dashboard_session: Final = (
        user_api_key_dict.team_id == UI_TEAM_ID or user_api_key_dict.dashboard_session_origin is not None
    )
    if not user_id or not is_dashboard_session:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Factory sessions belong to a user. Sign in to the dashboard as a user to open Factory.",
        )
    role: Final = user_api_key_dict.user_role
    return FactoryTicketResponse(
        factory_url=factory_url,
        ticket=sign_factory_ticket(
            signing_key=signing_key,
            user_id=user_id,
            email=user_api_key_dict.user_email,
            role=role.value if role is not None else None,
            teams=await _teams_of(user_id),
            session_expires=user_api_key_dict.expires,
            now=int(time.time()),
        ),
        expires_in=FACTORY_TICKET_TTL_SECONDS,
    )
