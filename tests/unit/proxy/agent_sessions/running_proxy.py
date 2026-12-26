"""Real proxy routes behind real auth, with one live session token. Only the database rows are fakes."""

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final

import httpx
import pytest
from fastapi import Depends, FastAPI, Request

import litellm.proxy.proxy_server as server
from litellm.proxy._types import (
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    ProxyException,
    UserAPIKeyAuth,
    hash_token,
)
from litellm.proxy.agent_sessions import request_auth
from litellm.proxy.agent_sessions.endpoints import agent_sessions_router
from litellm.proxy.agent_sessions.gate import RecentStandings, SessionGate
from litellm.proxy.agent_sessions.lifecycle import AgentSessions
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.services.runtime import describe_session_services
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.agent_session_repository import AgentSessionRepository
from litellm.types.proxy.agent_sessions import AGENT_SESSION_TOKEN_PREFIX, AgentSessionGrant
from tests._master_key import MASTER_KEY
from tests.unit.proxy._prisma import prisma_with_empty_config
from tests.unit.proxy.agent_sessions.key_desk import KeyDesk
from tests.unit.proxy.rust_auth_stores import (
    FakeAgentSessionStore,
    RustAuthStores,
    StoredSession,
)

MODEL: Final = "claude-opus-5-6"
OTHER_MODEL: Final = "claude-sonnet-5-6"
TOKEN: Final = f"{AGENT_SESSION_TOKEN_PREFIX}{'t' * 12}"
SESSION_ID: Final = "as_1"


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Proxy:
    def __init__(self, stores: RustAuthStores, cache: UserApiKeyCache, clock: Clock) -> None:
        self.stores: Final = stores
        self.cache: Final = cache
        self.clock: Final = clock
        self.app: Final = FastAPI()
        self.app.include_router(agent_sessions_router(describe_session_services))
        self.app.add_exception_handler(ProxyException, server.openai_exception_handler)
        self.app.get("/v1/models")(server.model_list)

        @self.app.api_route("/{path:path}", methods=["GET", "POST", "DELETE"])
        @self.app.post("/engines/{model:path}/chat/completions")
        @self.app.post("/v1beta/models/{model_name:path}:generateContent")
        async def reached(request: Request, auth: UserAPIKeyAuth = Depends(user_api_key_auth)) -> dict[str, str]:
            return {"reached": request.url.path.removeprefix("/")}

    @property
    def session(self) -> FakeAgentSessionStore:
        return self.stores.agent_session

    def grant(self, **changes: object) -> None:
        grant: Final = AgentSessionGrant.model_validate(
            {
                "session_id": SESSION_ID,
                "agent_id": "moyai",
                "team_id": "team-b",
                "user_id": "alice",
                "models": [MODEL],
                "mcp_servers": [],
                **changes,
            }
        )
        self.stores.key.rows[hash_token(TOKEN)] = {
            "token": hash_token(TOKEN),
            "key_type": "agent_session",
            "agent_id": "moyai",
            "team_id": "team-b",
            "user_id": grant.user_id and "alice",
            "models": list(grant.models) or ["no-default-models"],
            "permissions": {"agent_session": grant.model_dump(mode="json")},
        }

    def team(self, **fields: object) -> None:
        self.cache.set_cache(
            AuthObject.team("team-b"),
            LiteLLM_TeamTableCachedObj.model_validate({"team_id": "team-b", "models": [MODEL, OTHER_MODEL], **fields}),
            model_type=LiteLLM_TeamTableCachedObj,
        )

    def person(self, **fields: object) -> None:
        self.cache.set_cache(
            AuthObject.user("alice"),
            LiteLLM_UserTable.model_validate({"user_id": "alice", **fields}),
            model_type=LiteLLM_UserTable,
        )

    async def call(
        self,
        method: str,
        path: str,
        body: Mapping[str, object] | None = None,
        headers: Mapping[str, str] | None = None,
        token: str = TOKEN,
    ) -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://proxy") as client:
            return await client.request(
                method, path, json=body, headers={"authorization": f"Bearer {token}", **(headers or {})}
            )

    async def model_call(self, model: str = MODEL, **body: object) -> httpx.Response:
        return await self.call("POST", "/v1/chat/completions", {"model": model, "messages": [], **body})


def refusal(response: httpx.Response) -> tuple[int, str | None]:
    return response.status_code, response.headers.get("x-litellm-error")


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores) -> Proxy:
    cache: Final = UserApiKeyCache()
    clock: Final = Clock()
    desk: Final = KeyDesk()
    sessions: Final = AgentSessions(AgentSessionRepository(), desk.create, desk.evict)
    monkeypatch.setattr(request_auth, "SESSION_GATE", SessionGate(sessions, RecentStandings(clock)))
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {"enable_agent_sessions": True})
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    now: Final = datetime(2026, 12, 1, tzinfo=timezone.utc)
    rust_auth_stores.agent_session.rows[SESSION_ID] = StoredSession(
        SESSION_ID, hash_token(TOKEN), "moyai", "team-b", "alice", now, now + timedelta(minutes=10), now + timedelta(1)
    )
    running: Final = Proxy(rust_auth_stores, cache, clock)
    running.grant()
    running.team()
    running.person()
    return running
