import json
import re
import threading
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final, TypeAlias
from unittest.mock import MagicMock

import pytest

from litellm.redis.stores.connection import connect
from litellm.redis.stores.spend_counters import SpendCounterStore
from pydantic import BaseModel

import litellm
import litellm.proxy.proxy_server as proxy_server
from litellm.caching.dual_cache import DualCache
from litellm.proxy._types import (
    LiteLLM_EndUserTable,
    LiteLLM_ProjectTableCachedObj,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import ProxyLogging
from litellm.redis.stores.auth_cache import AuthObject
from litellm.router import Router

_ProxyObject = (
    LiteLLM_TeamTableCachedObj
    | LiteLLM_UserTable
    | LiteLLM_EndUserTable
    | LiteLLM_ProjectTableCachedObj
    | LiteLLM_TeamMembership
)


def _cache_key(row: _ProxyObject) -> AuthObject:
    match row:
        case LiteLLM_TeamTableCachedObj():
            return AuthObject.team(row.team_id)
        case LiteLLM_UserTable():
            return AuthObject.user(row.user_id)
        case LiteLLM_EndUserTable():
            return AuthObject.end_user(row.user_id)
        case LiteLLM_ProjectTableCachedObj():
            return AuthObject.project(row.project_id)
        case LiteLLM_TeamMembership():
            return AuthObject.team_membership_reservation(user_id=row.user_id, team_id=row.team_id)


@dataclass(frozen=True, slots=True)
class ProxyAuthState:
    """A running proxy with a master key, so the centralized auth checks run, and its auth cache to seed."""

    cache: UserApiKeyCache
    monkeypatch: pytest.MonkeyPatch

    def seed(self, *rows: _ProxyObject) -> None:
        for row in rows:
            stored: Final[BaseModel] = row
            self.cache.set_cache(key=_cache_key(row), value=stored)

    def serve(self, router: Router) -> None:
        self.monkeypatch.setattr(proxy_server, "llm_router", router)


@pytest.fixture
def proxy_auth_state(monkeypatch: pytest.MonkeyPatch) -> ProxyAuthState:
    cache: Final = UserApiKeyCache()
    proxy_globals: Final = {
        "master_key": "sk-test-master",
        "prisma_client": MagicMock(),
        "user_api_key_cache": cache,
        "spend_counter_cache": DualCache(),
        "spend_counter_store": SpendCounterStore(connect(None).spend_counters()),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=cache),
        "general_settings": {},
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
        "llm_router": None,
        "llm_model_list": None,
    }
    for name, value in proxy_globals.items():
        monkeypatch.setattr(proxy_server, name, value)
    return ProxyAuthState(cache=cache, monkeypatch=monkeypatch)


WITHOUT_LOW_TIERS_MODEL: Final = "reasoner-without-low-tiers"
WITHOUT_MINIMAL_MODEL: Final = "reasoner-without-minimal"


def _reasoner_refusing(
    model: str, model_cost_key: str, provider: str, refused_efforts: frozenset[str]
) -> Iterator[str]:
    litellm.model_cost[model_cost_key] = {
        "litellm_provider": provider,
        "mode": "responses",
        "supports_reasoning": True,
        **{
            f"supports_{effort}_reasoning_effort": effort not in refused_efforts
            for effort in ("none", "minimal", "low")
        },
    }
    litellm.get_model_info.cache_clear()
    try:
        yield f"{provider}/{model}"
    finally:
        litellm.model_cost.pop(model_cost_key, None)
        litellm.get_model_info.cache_clear()


@pytest.fixture
def openai_model_without_low_tiers(local_model_cost_map: None) -> Iterator[str]:
    yield from _reasoner_refusing(
        WITHOUT_LOW_TIERS_MODEL, WITHOUT_LOW_TIERS_MODEL, "openai", frozenset({"none", "minimal", "low"})
    )


@pytest.fixture
def azure_model_without_low_tiers(local_model_cost_map: None) -> Iterator[str]:
    yield from _reasoner_refusing(
        WITHOUT_LOW_TIERS_MODEL, f"azure/{WITHOUT_LOW_TIERS_MODEL}", "azure", frozenset({"none", "minimal", "low"})
    )


@pytest.fixture
def azure_model_without_minimal(local_model_cost_map: None) -> Iterator[str]:
    yield from _reasoner_refusing(
        WITHOUT_MINIMAL_MODEL, f"azure/{WITHOUT_MINIMAL_MODEL}", "azure", frozenset({"none", "minimal"})
    )


DROP_MISMATCHED_THINKING: Final = {"prefix_mismatch_behavior": "drop_block"}
THINKING_BINDING_BETA: Final = "thinking-binding-controls-2026-08-01"
_SIGNATURE: Final = re.compile(rb'"signature"\s*:\s*"([^"]*)"')
_BINDING_MISMATCH: Final = json.dumps(
    {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "messages.1.content.0: Invalid `signature` in `thinking` block. "
            "The block is bound to a different conversation.",
        },
    }
).encode()

ClaudeTurn: TypeAlias = tuple[str, Sequence[Mapping[str, object]]]
ClaudeReply: TypeAlias = Callable[[Mapping[str, object]], ClaudeTurn]


@dataclass(frozen=True, slots=True)
class ClaudeRequest:
    beta: str
    body: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class ClaudeUpstream:
    requests: Sequence[ClaudeRequest]


async def returning_a_bad_request(call: Awaitable[object]) -> object:
    try:
        return await call
    except litellm.BadRequestError as error:
        return error


def signed_by(model: str) -> str:
    return f"signed-by-{model}"


def _rejects_the_thinking(content: bytes, body: Mapping[str, object]) -> bool:
    thinking: Final = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("block_binding") == DROP_MISMATCHED_THINKING:
        return False
    own: Final = signed_by(str(body.get("model"))).encode()
    return any(signature != own for signature in _SIGNATURE.findall(content))


def _serve_claude(reply: ClaudeReply, servers: ExitStack) -> tuple[ClaudeUpstream, str]:
    requests: Final[list[ClaudeRequest]] = []  # mutable-ok: the server thread appends each request as it arrives

    class Claude(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            content: Final = self.rfile.read(int(self.headers["Content-Length"]))
            body: Final = json.loads(content)
            requests.append(ClaudeRequest(beta=self.headers.get("anthropic-beta", ""), body=body))
            stop_reason, blocks = reply(body)
            answer: Final = (
                _BINDING_MISMATCH
                if _rejects_the_thinking(content, body)
                else json.dumps(
                    {
                        "id": "msg_test",
                        "type": "message",
                        "role": "assistant",
                        "model": body.get("model"),
                        "content": blocks,
                        "stop_reason": stop_reason,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 5},
                    }
                ).encode()
            )
            self.send_response(400 if answer is _BINDING_MISMATCH else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Claude)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    servers.callback(server.shutdown)
    return ClaudeUpstream(requests=requests), f"http://127.0.0.1:{server.server_port}"


@pytest.fixture
def claude_binding_thinking(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[ClaudeReply], ClaudeUpstream]]:
    """Starts a local Claude Messages API that rejects a thinking block another model signed, as Claude does
    for a block bound to a different conversation, unless the request lets it drop mismatched blocks."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    litellm.in_memory_llm_clients_cache.flush_cache()

    with ExitStack() as servers:

        def serve(reply: ClaudeReply) -> ClaudeUpstream:
            upstream, api_base = _serve_claude(reply, servers)
            monkeypatch.setenv("ANTHROPIC_API_BASE", api_base)
            return upstream

        yield serve
