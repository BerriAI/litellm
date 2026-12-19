"""
Mock tests for LiteLLMA2ACardResolver.

Tests that the card resolver tries both old and new well-known paths.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final
from unittest.mock import MagicMock, patch

import httpx
import pytest

from litellm.a2a_protocol.card_resolver import (
    LiteLLMA2ACardResolver,
    fix_agent_card_url,
    get_agent_card_url,
    is_localhost_or_internal_url,
    normalize_agent_card_interfaces,
    resolve_a2a_protocol_version,
    set_agent_card_url,
)
from litellm.a2a_protocol.exceptions import A2AAgentCardDiscoveryError


@pytest.mark.asyncio
async def test_card_resolver_fallback_from_new_to_old_path():
    """
    Test that the card resolver tries the new path (/.well-known/agent-card.json) first,
    and falls back to the old path (/.well-known/agent.json) if the new path fails.
    """
    # Mock the AgentCard
    mock_agent_card = MagicMock()
    mock_agent_card.name = "Test Agent"
    mock_agent_card.description = "A test agent"

    # Track which paths were called
    paths_called = []

    # Create a mock for the parent's get_agent_card method
    async def mock_parent_get_agent_card(self, relative_card_path=None, http_kwargs=None):
        paths_called.append(relative_card_path)
        if relative_card_path == "/.well-known/agent-card.json":
            # First call (new path) fails
            raise Exception("404 Not Found")
        else:
            # Second call (old path) succeeds
            return mock_agent_card

    # Create a mock httpx client
    mock_httpx_client = MagicMock()

    # Patch the parent class's get_agent_card method
    # We need to patch the actual parent class method that super() calls
    with patch.object(
        LiteLLMA2ACardResolver.__bases__[0],
        "get_agent_card",
        mock_parent_get_agent_card,
    ):
        resolver = LiteLLMA2ACardResolver(httpx_client=mock_httpx_client, base_url="http://test-agent:8000")
        result = await resolver.get_agent_card()

        # Verify both paths were tried in correct order
        assert len(paths_called) == 2
        assert paths_called[0] == "/.well-known/agent-card.json"  # New path tried first
        assert paths_called[1] == "/.well-known/agent.json"  # Old path tried second

        # Verify the result
        assert result == mock_agent_card
        assert result.name == "Test Agent"


def test_is_localhost_or_internal_url():
    """Test that localhost/internal URLs are correctly detected."""
    # Should return True for localhost variants
    assert is_localhost_or_internal_url("http://localhost:8000/") is True
    assert is_localhost_or_internal_url("http://0.0.0.0:8001/") is True

    # Should return False for public URLs
    assert is_localhost_or_internal_url("https://my-agent.example.com/") is False
    assert is_localhost_or_internal_url(None) is False


def test_fix_agent_card_url_replaces_localhost():
    """Test that fix_agent_card_url replaces localhost URLs with base_url."""
    # Create mock agent card with localhost URL
    mock_card = MagicMock()
    mock_card.url = "http://0.0.0.0:8001/"

    # Fix the URL
    result = fix_agent_card_url(mock_card, "https://my-public-agent.example.com")

    # Verify localhost URL was replaced with base_url
    assert result.url == "https://my-public-agent.example.com/"


def test_set_agent_card_url_updates_top_level_and_supported_interface():
    card = SimpleNamespace(
        url="http://localhost:10001/",
        supported_interfaces=[SimpleNamespace(url="http://0.0.0.0:10001/")],
    )

    set_agent_card_url(card, "https://my-public-agent.example.com")

    assert card.url == "https://my-public-agent.example.com/"
    assert card.supported_interfaces[0].url == "https://my-public-agent.example.com/"


def test_fix_agent_card_url_updates_interface_when_top_level_is_localhost():
    card = SimpleNamespace(
        url="http://localhost:10001/",
        supported_interfaces=[SimpleNamespace(url="http://0.0.0.0:10001/")],
    )

    result = fix_agent_card_url(card, "https://my-public-agent.example.com")

    assert result.url == "https://my-public-agent.example.com/"
    assert result.supported_interfaces[0].url == "https://my-public-agent.example.com/"


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        (SimpleNamespace(url="https://agent.example.com/"), "https://agent.example.com/"),
        (
            SimpleNamespace(url="", supported_interfaces=[SimpleNamespace(url="https://interface.example.com/")]),
            "https://interface.example.com/",
        ),
        (
            SimpleNamespace(supported_interfaces=[SimpleNamespace(url="https://interface.example.com/")]),
            "https://interface.example.com/",
        ),
        (SimpleNamespace(url=""), None),
        (SimpleNamespace(url=None, supported_interfaces=[]), None),
        (SimpleNamespace(), None),
    ],
    ids=[
        "top_level_url",
        "empty_url_falls_to_interface",
        "interfaces_only",
        "empty_url_without_interfaces",
        "no_interfaces",
        "bare",
    ],
)
def test_get_agent_card_url_prefers_the_top_level_url_then_the_first_interface(
    card: SimpleNamespace, expected: str | None
):
    assert get_agent_card_url(card) == expected


def test_normalize_agent_card_interfaces_downgrades_miscased_interfaces_to_the_0_3_dialect():
    pb2 = pytest.importorskip("a2a.types.a2a_pb2")

    card = pb2.AgentCard(
        name="langgraph",
        supported_interfaces=[
            pb2.AgentInterface(url="http://a/", protocol_binding="jsonrpc", protocol_version="1.0"),
            pb2.AgentInterface(url="http://b/", protocol_binding="JSONRPC", protocol_version="1.0"),
            pb2.AgentInterface(url="http://c/", protocol_binding="websocket", protocol_version="1.0"),
        ],
    )

    normalized = normalize_agent_card_interfaces(card)

    assert [(i.protocol_binding, i.protocol_version) for i in normalized.supported_interfaces] == [
        ("JSONRPC", "0.3"),
        ("JSONRPC", "1.0"),
        ("websocket", "1.0"),
    ]
    assert card.supported_interfaces[0].protocol_binding == "jsonrpc"
    assert card.supported_interfaces[0].protocol_version == "1.0"


def test_normalize_agent_card_interfaces_applies_override_to_canonical_bindings_without_mutating_input():
    pb2 = pytest.importorskip("a2a.types.a2a_pb2")
    card = pb2.AgentCard(
        name="langgraph",
        supported_interfaces=[
            pb2.AgentInterface(url="http://a/", protocol_binding="jsonrpc", protocol_version="1.0"),
            pb2.AgentInterface(url="http://b/", protocol_binding="JSONRPC", protocol_version="1.0"),
            pb2.AgentInterface(url="http://c/", protocol_binding="HTTP+JSON", protocol_version="1.0"),
            pb2.AgentInterface(url="http://d/", protocol_binding="GRPC", protocol_version="1.0"),
            pb2.AgentInterface(url="http://e/", protocol_binding="websocket", protocol_version="1.0"),
        ],
    )

    normalized = normalize_agent_card_interfaces(card, protocol_version="0.3")

    assert [(item.protocol_binding, item.protocol_version) for item in normalized.supported_interfaces] == [
        ("JSONRPC", "0.3"),
        ("JSONRPC", "0.3"),
        ("HTTP+JSON", "0.3"),
        ("GRPC", "0.3"),
        ("websocket", "1.0"),
    ]
    assert card.supported_interfaces[0].protocol_binding == "jsonrpc"
    assert [(item.protocol_binding, item.protocol_version) for item in card.supported_interfaces] == [
        ("jsonrpc", "1.0"),
        ("JSONRPC", "1.0"),
        ("HTTP+JSON", "1.0"),
        ("GRPC", "1.0"),
        ("websocket", "1.0"),
    ]


def test_normalize_agent_card_interfaces_override_opts_out_of_mis_cased_downgrade():
    pb2 = pytest.importorskip("a2a.types.a2a_pb2")
    card = pb2.AgentCard(
        name="langgraph",
        supported_interfaces=[
            pb2.AgentInterface(url="http://a/", protocol_binding="jsonrpc", protocol_version="1.0"),
        ],
    )

    normalized = normalize_agent_card_interfaces(card, protocol_version="1.0")

    assert normalized.supported_interfaces[0].protocol_binding == "JSONRPC"
    assert normalized.supported_interfaces[0].protocol_version == "1.0"
    assert card.supported_interfaces[0].protocol_binding == "jsonrpc"
    assert card.supported_interfaces[0].protocol_version == "1.0"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0.3", "0.3"),
        (" 0.3 ", "0.3"),
        ("0.3.0", "0.3"),
        (0.3, "0.3"),
        (1.0, "1.0"),
        ("1.0.0", "1.0"),
        (None, None),
        (True, None),
        (1, None),
        ("2.0", None),
        ("abc", None),
        ("", None),
        (["0.3"], None),
    ],
)
def test_resolve_a2a_protocol_version(value, expected):
    assert resolve_a2a_protocol_version(value) == expected


_FOUNDRY_BASE_URL: Final = "https://foundry.example.com/a2a"

_FOUNDRY_CARD_JSON: Final = {
    "name": "Foundry Agent",
    "description": "A test agent",
    "url": "https://foundry.example.com/a2a",
    "version": "1.0",
    "capabilities": {"streaming": True},
    "defaultInputModes": ["text"],
    "defaultOutputModes": ["text"],
    "skills": [{"id": "chat", "name": "chat", "description": "Chat", "tags": ["chat"]}],
    "protocolVersion": "1.0",
}


class _FakeHttpxClient:
    """Answers GETs from a path -> (status, body) map and records the path of each call."""

    def __init__(self, base_url: str, responses: dict[str, tuple[int, dict[str, Any]]]) -> None:
        self._base_url = base_url.rstrip("/")
        self._responses = responses
        self.calls: list[str] = []

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        path: Final = url.removeprefix(self._base_url)
        self.calls.append(path)
        status_code, body = self._responses[path]
        return httpx.Response(status_code, json=body, request=httpx.Request("GET", url))


@pytest.mark.asyncio
async def test_card_resolver_falls_through_to_the_foundry_card_path():
    httpx_client = _FakeHttpxClient(
        base_url=_FOUNDRY_BASE_URL,
        responses={
            "/.well-known/agent-card.json": (404, {"error": "not found"}),
            "/.well-known/agent.json": (404, {"error": "not found"}),
            "/agentCard/v1.0": (200, dict(_FOUNDRY_CARD_JSON)),
        },
    )

    resolver = LiteLLMA2ACardResolver(httpx_client=httpx_client, base_url=_FOUNDRY_BASE_URL)
    result = await resolver.get_agent_card()

    assert httpx_client.calls == ["/.well-known/agent-card.json", "/.well-known/agent.json", "/agentCard/v1.0"]
    assert result.name == "Foundry Agent"
    assert result.supported_interfaces[0].url == "https://foundry.example.com/a2a"


@pytest.mark.asyncio
async def test_card_resolver_explicit_path_skips_the_probes():
    httpx_client = _FakeHttpxClient(
        base_url=_FOUNDRY_BASE_URL,
        responses={"/agentCard/v1.0": (200, dict(_FOUNDRY_CARD_JSON))},
    )

    resolver = LiteLLMA2ACardResolver(httpx_client=httpx_client, base_url=_FOUNDRY_BASE_URL)
    result = await resolver.get_agent_card(relative_card_path="agentCard/v1.0")

    assert httpx_client.calls == ["/agentCard/v1.0"]
    assert result.name == "Foundry Agent"


@pytest.mark.asyncio
async def test_card_resolver_names_every_probed_path_when_discovery_fails():
    httpx_client = _FakeHttpxClient(
        base_url=_FOUNDRY_BASE_URL,
        responses={
            "/.well-known/agent-card.json": (404, {"error": "not found"}),
            "/.well-known/agent.json": (401, {"error": "unauthorized"}),
            "/agentCard/v1.0": (404, {"error": "not found"}),
        },
    )

    resolver = LiteLLMA2ACardResolver(httpx_client=httpx_client, base_url=_FOUNDRY_BASE_URL)
    with pytest.raises(A2AAgentCardDiscoveryError) as raised:
        await resolver.get_agent_card()

    assert raised.value.status_code == 401
    message = str(raised.value)
    assert _FOUNDRY_BASE_URL in message
    assert "/.well-known/agent-card.json (" in message and "HTTP 404" in message
    assert "/.well-known/agent.json (" in message and "HTTP 401" in message
    assert "/agentCard/v1.0 (" in message


@pytest.mark.asyncio
async def test_card_resolver_discovery_error_is_404_when_every_probe_is_404():
    resolver = LiteLLMA2ACardResolver(
        httpx_client=_FakeHttpxClient(
            base_url=_FOUNDRY_BASE_URL,
            responses={
                "/.well-known/agent-card.json": (404, {"error": "not found"}),
                "/.well-known/agent.json": (404, {"error": "not found"}),
                "/agentCard/v1.0": (404, {"error": "not found"}),
            },
        ),
        base_url=_FOUNDRY_BASE_URL,
    )

    with pytest.raises(A2AAgentCardDiscoveryError) as raised:
        await resolver.get_agent_card()

    assert raised.value.status_code == 404


def test_card_resolver_imports_without_a2a_sdk_and_raises_import_error_on_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BlockA2AFinder:
        def find_spec(self, fullname: str, _path: object, _target: object = None) -> None:
            if fullname == "a2a" or fullname.startswith("a2a."):
                raise ModuleNotFoundError("No module named 'a2a'")

    for name in list(sys.modules):
        if name == "a2a" or name.startswith("a2a."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_BlockA2AFinder(), *sys.meta_path])

    module_path: Final = Path(__file__).resolve().parents[3] / "litellm" / "a2a_protocol" / "card_resolver.py"
    spec: Final = importlib.util.spec_from_file_location("_test_card_resolver_no_a2a", module_path)
    assert spec is not None and spec.loader is not None
    module: Final = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(ImportError, match="a2a-sdk"):
        module.LiteLLMA2ACardResolver(httpx_client=MagicMock(), base_url=_FOUNDRY_BASE_URL)


_RS_ORIGIN: Final = "http://rsagent:3000"
_RS_CARD_JSON: Final = {**_FOUNDRY_CARD_JSON, "name": "rs agent", "url": f"{_RS_ORIGIN}/jsonrpc"}
_NOT_FOUND: Final = (404, {"error": "not found"})


@pytest.mark.asyncio
async def test_card_resolver_falls_back_to_the_origin_well_known_path_for_a_sub_path_endpoint():
    """A2A 1.0 serves the card at the origin even when the JSON-RPC endpoint is a sub-path."""
    httpx_client = _FakeHttpxClient(
        base_url=_RS_ORIGIN,
        responses={
            "/jsonrpc/.well-known/agent-card.json": _NOT_FOUND,
            "/jsonrpc/.well-known/agent.json": _NOT_FOUND,
            "/jsonrpc/agentCard/v1.0": _NOT_FOUND,
            "/.well-known/agent-card.json": (200, dict(_RS_CARD_JSON)),
        },
    )

    resolver = LiteLLMA2ACardResolver(httpx_client=httpx_client, base_url=f"{_RS_ORIGIN}/jsonrpc")
    result = await resolver.get_agent_card()

    assert httpx_client.calls == [
        "/jsonrpc/.well-known/agent-card.json",
        "/jsonrpc/.well-known/agent.json",
        "/jsonrpc/agentCard/v1.0",
        "/.well-known/agent-card.json",
    ]
    assert result.name == "rs agent"


@pytest.mark.asyncio
async def test_card_resolver_prefers_the_path_relative_card_over_the_origin():
    httpx_client = _FakeHttpxClient(
        base_url=_RS_ORIGIN,
        responses={"/jsonrpc/.well-known/agent-card.json": (200, dict(_RS_CARD_JSON))},
    )

    resolver = LiteLLMA2ACardResolver(httpx_client=httpx_client, base_url=f"{_RS_ORIGIN}/jsonrpc")
    await resolver.get_agent_card()

    assert httpx_client.calls == ["/jsonrpc/.well-known/agent-card.json"]


@pytest.mark.asyncio
async def test_card_resolver_does_not_probe_the_origin_twice_when_the_base_url_is_the_origin():
    httpx_client = _FakeHttpxClient(
        base_url=_RS_ORIGIN,
        responses={
            "/.well-known/agent-card.json": _NOT_FOUND,
            "/.well-known/agent.json": _NOT_FOUND,
            "/agentCard/v1.0": _NOT_FOUND,
        },
    )

    resolver = LiteLLMA2ACardResolver(httpx_client=httpx_client, base_url=f"{_RS_ORIGIN}/")
    with pytest.raises(A2AAgentCardDiscoveryError):
        await resolver.get_agent_card()

    assert httpx_client.calls == ["/.well-known/agent-card.json", "/.well-known/agent.json", "/agentCard/v1.0"]


@pytest.mark.asyncio
async def test_card_resolver_names_the_origin_probes_when_discovery_fails():
    httpx_client = _FakeHttpxClient(
        base_url=_RS_ORIGIN,
        responses={
            "/jsonrpc/.well-known/agent-card.json": _NOT_FOUND,
            "/jsonrpc/.well-known/agent.json": _NOT_FOUND,
            "/jsonrpc/agentCard/v1.0": _NOT_FOUND,
            "/.well-known/agent-card.json": _NOT_FOUND,
            "/.well-known/agent.json": _NOT_FOUND,
        },
    )

    resolver = LiteLLMA2ACardResolver(httpx_client=httpx_client, base_url=f"{_RS_ORIGIN}/jsonrpc")
    with pytest.raises(A2AAgentCardDiscoveryError) as raised:
        await resolver.get_agent_card()

    assert raised.value.status_code == 404
    assert f"{_RS_ORIGIN}/.well-known/agent-card.json (" in str(raised.value)
    assert f"{_RS_ORIGIN}/.well-known/agent.json (" in str(raised.value)
