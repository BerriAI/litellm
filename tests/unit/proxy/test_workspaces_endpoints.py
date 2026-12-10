import secrets
import time
from datetime import datetime, timezone
from typing import Final

import jwt
import pytest
from fastapi import HTTPException, Response

from litellm.proxy import workspaces_endpoints
from litellm.proxy._types import UI_TEAM_ID, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.workspaces_endpoints import (
    WORKSPACES_TICKET_AUDIENCE,
    WORKSPACES_TICKET_TTL_SECONDS,
    WorkspaceTeam,
    sign_workspaces_ticket,
    workspaces_ticket,
)

SIGNING_KEY: Final = secrets.token_urlsafe(32)
TEAMS: Final = (WorkspaceTeam(id="team-1", alias="Platform"),)


def _decode(ticket: str, key: str = SIGNING_KEY) -> dict[str, object]:
    return jwt.decode(ticket, key, algorithms=["HS256"], audience=WORKSPACES_TICKET_AUDIENCE)


def _configure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_WORKSPACES_URL", "https://workspaces.example.com/")
    monkeypatch.setenv("LITELLM_WORKSPACES_SIGNING_KEY", SIGNING_KEY)

    async def teams_of(user_id: str) -> tuple[WorkspaceTeam, ...]:
        return TEAMS

    monkeypatch.setattr(workspaces_endpoints, "_teams_of", teams_of)


def test_ticket_names_the_user_and_expires_within_a_minute() -> None:
    now: Final = int(time.time())
    session_expires: Final = datetime.fromtimestamp(now + 3600, tz=timezone.utc)

    claims: Final = _decode(
        sign_workspaces_ticket(
            signing_key=SIGNING_KEY,
            user_id="dev-1",
            email="dev@example.com",
            role="internal_user",
            teams=TEAMS,
            session_expires=session_expires,
            now=now,
        )
    )

    assert claims["sub"] == "dev-1"
    assert claims["teams"] == [{"id": "team-1", "alias": "Platform"}]
    assert claims["exp"] == now + WORKSPACES_TICKET_TTL_SECONDS
    assert claims["session_exp"] == now + 3600


def test_ticket_never_outlives_the_dashboard_session() -> None:
    now: Final = int(time.time())
    session_expires: Final = datetime.fromtimestamp(now + 10, tz=timezone.utc)

    claims: Final = _decode(
        sign_workspaces_ticket(
            signing_key=SIGNING_KEY,
            user_id="dev-1",
            email=None,
            role=None,
            teams=(),
            session_expires=session_expires,
            now=now,
        )
    )

    assert claims["exp"] == now + 10


def test_ticket_reads_a_session_expiry_cached_as_text() -> None:
    now: Final = int(time.time())
    session_expires: Final = datetime.fromtimestamp(now + 10, tz=timezone.utc).isoformat()

    claims: Final = _decode(
        sign_workspaces_ticket(
            signing_key=SIGNING_KEY,
            user_id="dev-1",
            email=None,
            role=None,
            teams=(),
            session_expires=session_expires,
            now=now,
        )
    )

    assert claims["session_exp"] == now + 10


def test_ticket_is_rejected_under_another_signing_key() -> None:
    ticket: Final = sign_workspaces_ticket(
        signing_key=SIGNING_KEY,
        user_id="dev-1",
        email=None,
        role=None,
        teams=(),
        session_expires=None,
        now=int(time.time()),
    )

    with pytest.raises(jwt.InvalidSignatureError):
        _decode(ticket, key=secrets.token_urlsafe(32))


@pytest.mark.asyncio
async def test_route_returns_a_ticket_for_the_signed_in_user(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch)

    response: Final = await workspaces_ticket(
        Response(),
        UserAPIKeyAuth(
            user_id="dev-1",
            user_email="dev@example.com",
            user_role=LitellmUserRoles.INTERNAL_USER,
            team_id=UI_TEAM_ID,
        ),
    )

    claims: Final = _decode(response.ticket)
    assert response.workspaces_url == "https://workspaces.example.com"
    assert claims["sub"] == "dev-1"
    assert claims["email"] == "dev@example.com"
    assert claims["role"] == "internal_user"
    assert claims["teams"] == [{"id": "team-1", "alias": "Platform"}]


@pytest.mark.asyncio
async def test_route_is_not_found_until_workspaces_is_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_WORKSPACES_URL", raising=False)
    monkeypatch.delenv("LITELLM_WORKSPACES_SIGNING_KEY", raising=False)

    with pytest.raises(HTTPException) as exc:
        await workspaces_ticket(Response(), UserAPIKeyAuth(user_id="dev-1", team_id=UI_TEAM_ID))

    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_route_refuses_a_caller_with_no_user(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch)

    with pytest.raises(HTTPException) as exc:
        await workspaces_ticket(Response(), UserAPIKeyAuth(user_id=None, team_id=UI_TEAM_ID))

    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_route_refuses_a_virtual_key_that_is_not_a_dashboard_session(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch)

    with pytest.raises(HTTPException) as exc:
        await workspaces_ticket(Response(), UserAPIKeyAuth(user_id="dev-1", team_id="team-1"))

    assert exc.value.status_code == 403
