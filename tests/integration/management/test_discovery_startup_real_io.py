import asyncio
import json
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from psycopg.conninfo import conninfo_to_dict
from pydantic import JsonValue, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_discovery.api import router
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.records import Unavailable
from litellm.proxy.agent_discovery.sources import create, stop
from litellm.proxy.agent_discovery.startup import lifespan
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from tests.integration._support.client import Gateway, gateway_from_environment
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration.management._discovery import (
    AWS,
    saved,
)
from tests.integration.management._discovery_startup import isolated_store
from tests.unit.proxy.agent_endpoints.discovery_switch import switch_discovery
from tests.unit.proxy.conftest import fips_mode, fips_openssl  # noqa: F401  # pytest fixtures

pytestmark: Final = pytest.mark.asyncio


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


async def eventually(condition: Callable[[], Awaitable[bool]], within: float = 45) -> None:
    async def poll() -> None:
        while not await condition():
            await asyncio.sleep(0.05)

    await asyncio.wait_for(poll(), within)


async def test_discovery_reconnects_with_the_current_prisma_url(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    app: Final = FastAPI()
    url: Final = os.environ["DATABASE_URL"]
    prefix: Final = url + ("&" if "?" in url else "?") + "pool_timeout=1&schema=public&application_name="
    monkeypatch.setenv("DATABASE_URL", prefix + "original")
    async with lifespan(app, lambda: None):
        active: Final[object] = getattr(app.state, "discovery", None)
        assert isinstance(active, Store)
        for name in ("original", "rotated", "refreshed"):
            monkeypatch.setenv("DATABASE_URL", prefix + name)
            async with active.transaction(read=True) as tx:
                assert await (await tx.db.execute("SELECT current_setting('application_name') AS name")).fetchone() == {
                    "name": name
                }
        monkeypatch.delenv("DATABASE_URL")
        with pytest.raises(Unavailable):
            async with active.transaction(read=True):
                pytest.fail("a missing database URL must not reuse old credentials")
        monkeypatch.setenv("DATABASE_URL", url)
    assert getattr(app.state, "discovery", None) is None


async def test_discovery_uses_the_public_schema_when_the_url_names_none(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: Final = conninfo_to_dict(os.environ["DATABASE_URL"].partition("?")[0])
    address: Final = f"{given['user']}:{given['password']}@{given['host']}:{given['port']}/{given['dbname']}"
    monkeypatch.setenv("DATABASE_URL", f"postgresql://{address}?options=-csearch_path%3Dpg_catalog")
    app: Final = FastAPI()
    async with lifespan(app, lambda: None):
        active: Final[object] = getattr(app.state, "discovery", None)
        assert isinstance(active, Store)
        await create(active, AWS)


@pytest.mark.parametrize(
    ("query", "starts"),
    [
        ("sslmode=require&sslaccept=strict", False),
        ("sslmode=require&sslidentity=client.p12", False),
        ("sslmode=require&sslaccept=strict&sslrootcert=ca.pem", False),
        ("sslmode=require&sslaccept=strict&sslcert=ca.pem", True),
        ("sslmode=require&sslaccept=accept_invalid_certs", True),
        ("sslmode=disable&sslaccept=strict", True),
    ],
)
async def test_discovery_stays_off_when_it_cannot_keep_the_tls_checks_of_the_url(
    store: Store, monkeypatch: pytest.MonkeyPatch, query: str, starts: bool
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user@127.0.0.1:1/none?" + query)
    async with lifespan(FastAPI(), lambda: None) as task:
        assert (task is not None) is starts


async def test_discovery_only_runs_during_a_configured_lifespan(
    store: Store, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    app: Final = FastAPI()
    with monkeypatch.context() as patch:
        patch.setenv("DATABASE_URL", "")
        async with lifespan(app, lambda: None) as task:
            assert task is None
            assert getattr(app.state, "discovery", None) is None
    assert "Check DATABASE_URL" in caplog.text
    source: Final = await create(store, AWS)
    # A proxy that cannot start a Python child serves what it has and claims nothing.
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-python"))

    async def warned() -> bool:
        return "Discovery cannot scan" in caplog.text

    async with lifespan(app, lambda: None) as running_task:
        assert running_task is not None
        assert isinstance(getattr(app.state, "discovery", None), Store)
        await eventually(warned)
        assert (await saved(store, source.source_id)).attempted is None
    assert getattr(app.state, "discovery", None) is None


@pytest.mark.usefixtures("fips_mode")
async def test_discovery_stays_off_in_the_fips_build(
    store: Store, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    app: Final = FastAPI()
    async with lifespan(app, lambda: None) as task:
        assert task is None
        assert getattr(app.state, "discovery", None) is None
    warnings: Final = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["Discovery is off: the FIPS build of LiteLLM does not support it yet"]


async def test_discovery_routes_exist_only_while_the_setting_is_on(
    store: Store, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm._logging import verbose_proxy_logger
    from litellm.proxy.agent_discovery.startup import lifespan

    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    app: Final = FastAPI()
    app.include_router(router)
    assert callable(user_api_key_auth)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, user_id="viewer"
    )
    switch_discovery(monkeypatch, True)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test/v1/agents/discovery/") as client:
        with monkeypatch.context() as patch:
            patch.setenv("DATABASE_URL", "")
            async with lifespan(app, lambda: None) as task:
                assert task is None
                assert (await client.get("sources")).status_code == 503
        assert "Check DATABASE_URL" in caplog.text
        await create(store, AWS)
        with monkeypatch.context() as patch:
            patch.setattr(sys, "executable", str(tmp_path / "missing-python"))

            async def warned() -> bool:
                return "Discovery cannot scan" in caplog.text

            async with lifespan(app, lambda: None):
                await eventually(warned)
                blocked: Final = await client.get("sources")
                assert blocked.status_code == 200
                assert blocked.json()["sources"][0]["attempted"] is None
        assert await stop(store, True, "operator")
        async with lifespan(app, lambda: None):
            response: Final = await client.get("sources")
            assert response.status_code == 200, response.text
            assert response.json()["stopped"] is True
            assert response.headers["cache-control"] == "no-store"
        assert (await client.get("sources")).status_code == 503
        switch_discovery(monkeypatch, False)
        assert (await client.get("sources")).status_code == 404


_PEER: Final[Mapping[str, JsonValue]] = {
    "protocolVersion": "0.3",
    "name": "Support",
    "description": "Synthetic peer",
    "version": "1.0.0",
    "url": "http://127.0.0.1:9/",
    "capabilities": {"streaming": False},
    "defaultInputModes": ["text"],
    "defaultOutputModes": ["text"],
    "skills": [],
}


_CHANGING: Final = frozenset({"agent_id", "created_at", "updated_at"})


def _stable(value: JsonValue) -> JsonValue:
    """The answer without what differs between any two requests."""
    if isinstance(value, dict):
        return {key: _stable(item) for key, item in value.items() if key not in _CHANGING}
    if isinstance(value, list):
        return [_stable(item) for item in value]
    return value


def _agent_and_inference_answers(proxy: Gateway) -> tuple[tuple[int, JsonValue], ...]:
    def ask(method: str, path: str, body: Mapping[str, JsonValue] | None = None) -> tuple[int, JsonValue]:
        response: Final = proxy.request(method, path, body)
        return response.status_code, TypeAdapter(JsonValue).validate_json(response.content)

    agent: Final[Mapping[str, JsonValue]] = {
        "agent_name": "discovery-unchanged",
        "agent_card_params": dict(_PEER),
        "litellm_params": {"cost_per_query": 0.1},
    }
    created: Final = proxy.request("POST", "/v1/agents", agent)
    path: Final = f"/v1/agents/{created.json()['agent_id']}"
    chat: Final = proxy.request(
        "POST", "/v1/chat/completions", {"model": "discovery-mock", "messages": [{"role": "user", "content": "hi"}]}
    )
    answers: Final = (
        (created.status_code, TypeAdapter(JsonValue).validate_json(created.content)),
        ask("GET", path),
        ask("GET", "/v1/agents"),
        ask("PATCH", path, {"litellm_params": {"cost_per_query": 0.2}}),
        ask("PUT", path, {**agent, "agent_name": "discovery-replaced"}),
        (chat.status_code, chat.json()["choices"][0]["message"]["content"]),
        ask("GET", "/v1/agents/discovery"),
        ask("GET", "/v1/agents/identity/providers"),
        ask("POST", path + "/kill_switch"),
        ask("POST", path + "/make_public"),
        ask("DELETE", path),
        ask("GET", path),
    )
    identity: Final = path.rsplit("/", 1)[1]
    origin: Final = str(proxy.client.base_url).rstrip("/")

    def placed(body: JsonValue) -> JsonValue:
        text: Final = json.dumps(body).replace(identity, "<agent>").replace(origin, "<proxy>")
        return TypeAdapter(JsonValue).validate_json(text)

    return tuple((status, _stable(placed(body))) for status, body in answers)


@pytest.mark.parametrize("discovery", [False, True], ids=["off", "on"])
def test_agent_routes_and_inference_answer_the_same_with_discovery_off_and_on(discovery: bool, tmp_path: Path) -> None:
    settings: Final = {
        "enable_resource_discovery": True,
    }
    model: Final = {"model": "openai/discovery-mock", "api_key": "synthetic-key", "mock_response": "unchanged"}
    config: Final = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "model_list": [{"model_name": "discovery-mock", "litellm_params": model}],
                "general_settings": settings if discovery else {},
            }
        )
    )
    with (
        gateway_from_environment() as shared,
        owned_proxy(shared, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as proxy,
    ):
        # The switch took effect before anything is compared.
        listed: Final = proxy.request("GET", "/v1/agents/discovery/sources")
        assert (listed.status_code, listed.json()) == (
            (200, {"stopped": False, "sources": []}) if discovery else (404, {"detail": "Not Found"})
        )
        assert _agent_and_inference_answers(proxy) == _EXPECTED_ANSWERS


_CARD: Final[JsonValue] = {
    "url": "http://127.0.0.1:9/",
    "name": "Support",
    "skills": [
        {"id": "chat", "name": "Chat", "tags": ["chat"], "description": "Conversational interaction with the agent."}
    ],
    "version": "1.0.0",
    "provider": {"url": "<proxy>", "organization": "LiteLLM Proxy"},
    "security": [{"LiteLLMKey": []}],
    "description": "Synthetic peer",
    "capabilities": {},
    "protocolVersion": "0.3",
    "securitySchemes": {"LiteLLMKey": {"type": "http", "scheme": "bearer", "description": "LiteLLM virtual key"}},
    "defaultInputModes": ["text"],
    "defaultOutputModes": ["text"],
    "supportedInterfaces": [{"url": "<proxy>/a2a/<agent>", "protocolBinding": "JSONRPC", "protocolVersion": "0.3"}],
}


_AGENT: Final[Mapping[str, JsonValue]] = {
    "identity": None,
    "identity_managed": False,
    "enabled": True,
    "execution_mode": "autonomous",
    "jwt_auth_configured": False,
    "agent_name": "discovery-unchanged",
    "litellm_params": {"cost_per_query": 0.1},
    "agent_card_params": _CARD,
    "object_permission": None,
    "spend": 0.0,
    "tpm_limit": None,
    "rpm_limit": None,
    "session_tpm_limit": None,
    "session_rpm_limit": None,
    "static_headers": {},
    "extra_headers": [],
    "access_group_ids": [],
    "kill_switch": None,
    "keys": None,
    "search_score": None,
    "created_by": "default_user_id",
    "updated_by": "default_user_id",
}


_EXPECTED_ANSWERS: Final[tuple[tuple[int, JsonValue], ...]] = (
    (200, dict(_AGENT)),
    (200, dict(_AGENT)),
    (200, [{**_AGENT, "litellm_params": {"cost_per_query": 0.1, "is_public": False}}]),
    (200, {**_AGENT, "litellm_params": {"cost_per_query": 0.2}}),
    (200, {**_AGENT, "agent_name": "discovery-replaced"}),
    (200, "unchanged"),
    (404, {"detail": "Agent with ID discovery not found"}),
    (200, []),
    (400, {"detail": "Agent with ID <agent> has no kill_switch configured"}),
    (
        200,
        {
            "message": "Successfully updated public agent groups",
            "public_agent_groups": ["<agent>"],
            "updated_by": "default_user_id",
        },
    ),
    (200, {"message": "Agent <agent> deleted successfully"}),
    (404, {"detail": "Agent with ID <agent> not found"}),
)
