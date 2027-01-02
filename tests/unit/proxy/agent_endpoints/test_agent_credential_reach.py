"""``refused_address`` judged by what the proxy really sends: each agent is called the way the A2A endpoint calls it."""

import asyncio
import base64
import json
import re
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Final

import httpx2 as httpx
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import litellm
from litellm.a2a_protocol import asend_message
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.proxy.agent_endpoints.a2a_endpoints import (
    _build_message_send_params,
    _forwarding_headers,
    _resolve_backend_auth,
)
from litellm.proxy.agent_endpoints.agent_destinations import refused_address
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot
from tests.unit.proxy.agent_endpoints.agent_examples import agent, card

A: Final = "https://a.example.com"
B: Final = "https://b.example.com"
C: Final = "https://c.example.com"
# Every secret the proxy's own environment holds here starts with "proxy-", and every one an agent stores with "stored-".
_PROXY_ENVIRONMENT: Final = MappingProxyType(
    {
        **{
            name: f"proxy-{name.lower()}"
            for name in (
                "OPENAI_API_KEY ANTHROPIC_API_KEY AZURE_API_KEY MISTRAL_API_KEY LANGGRAPH_API_KEY "
                "GEMINI_API_KEY COHERE_API_KEY OPENROUTER_API_KEY OLLAMA_API_KEY REPLICATE_API_KEY HOSTED_VLLM_API_KEY "
                "LITELLM_PROXY_API_KEY AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN "
                "DATABRICKS_API_KEY DATABRICKS_CLIENT_ID DATABRICKS_CLIENT_SECRET PROXY_ONLY_SECRET"
            ).split()
        },
        "AWS_REGION_NAME": "us-east-1",
        "DATABRICKS_API_BASE": "https://dbx.example.com/serving-endpoints",
        "LITELLM_PROXY_API_BASE": "https://gateway.example.com",
    }
)
_RUNTIME: Final = "arn:aws:bedrock-agentcore:us-east-1:111111111111:runtime/"
_ENGINE: Final = "vertex_ai/agent_engine/projects/{0}/locations/us-central1/reasoningEngines/{1}"
_CLIENT: Final = {"client_id": "id", "client_secret": "stored-secret"}
_AWS: Final = {"aws_access_key_id": "stored-aws-id", "aws_secret_access_key": "stored-aws-secret"}
# Agents as an administrator might save them, without a key of their own.
_AGENTS: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "a2a": {},
        "openai": {"custom_llm_provider": "openai", "model": "gpt-4o"},
        "anthropic": {"custom_llm_provider": "anthropic", "model": "claude-3-haiku-20240307"},
        "mistral": {"custom_llm_provider": "mistral", "model": "mistral-large-latest"},
        "litellm_proxy": {"custom_llm_provider": "litellm_proxy", "model": "m"},
        "langgraph": {"custom_llm_provider": "langgraph", "model": "ours"},
        "bedrock": {"custom_llm_provider": "bedrock", "model": "anthropic.claude-3-sonnet-20240229-v1:0"},
        "bedrock-agent": {"custom_llm_provider": "bedrock", "model": "bedrock/agent/OURS/ALIAS"},
        "agentcore": {"custom_llm_provider": "bedrock", "model": f"bedrock/agentcore/{_RUNTIME}ours"},
        "agentcore-spelled-as-provider": {"custom_llm_provider": "bedrock/agentcore", "model": f"{_RUNTIME}ours"},
        "vertex-engine": {
            "custom_llm_provider": "vertex_ai",
            "model": _ENGINE.format("ours", 1),
            "vertex_project": "ours",
        },
        "databricks-client": {"custom_llm_provider": "databricks_agent", "model": "m", **_CLIENT},
        "pydantic": {"custom_llm_provider": "pydantic_ai_agents"},
        "bedrock-agent-own-aws": {"custom_llm_provider": "bedrock", "model": "bedrock/agent/OURS/ALIAS", **_AWS},
        "agentcore-own-aws": {"custom_llm_provider": "bedrock", "model": f"bedrock/agentcore/{_RUNTIME}ours", **_AWS},
    }
)
_REMOVED: Final = object()
_ELSEWHERE: Final = {"client_id": "id", "client_secret": "os.environ/PROXY_ONLY_SECRET", "workspace_url": B}
# What a proposal may do to the provider settings.
_CHANGES: Final[tuple[tuple[str, object], ...]] = (
    ("api_base", B),
    ("api_base", None),
    ("api_base", ""),
    ("api_base", _REMOVED),
    ("api_base", f"{A}/another/path"),
    ("base_url", B),
    ("api_key", _REMOVED),
    ("api_key", "new-key"),
    ("api_key", "os.environ/PROXY_ONLY_SECRET"),
    ("api_key", "oidc/env/PROXY_ONLY_SECRET"),
    ("client_id", "os.environ/OPENAI_API_KEY"),
    ("client_secret", "os.environ/PROXY_ONLY_SECRET"),
    ("databricks_oauth", _ELSEWHERE),
    ("model", "other"),
    ("model", "bedrock/agent/THEIRS/ALIAS"),
    ("model", f"bedrock/agentcore/{_RUNTIME}theirs"),
    ("model", f"{_RUNTIME}theirs"),
    ("model", "bedrock/openai/arn:aws:bedrock:us-east-1:999999999999:imported-model/x"),
    ("model", _ENGINE.format("theirs", 9)),
    ("model", "vertex_ai/agent_engine/9"),
    ("vertex_project", "theirs"),
    ("vertex_location", "europe-west1"),
    ("aws_region_name", "eu-west-1"),
    ("aws_role_name", "arn:aws:iam::999999999999:role/r"),
    ("qualifier", "DRAFT"),
    ("custom_llm_provider", _REMOVED),
    ("custom_llm_provider", "openai"),
    ("custom_llm_provider", "langgraph"),
    ("auth_mode", "ibm_cloud"),
    ("timeout", 30),
    ("aws_access_key_id", _REMOVED),
    ("aws_secret_access_key", _REMOVED),
)


def _saved(name: str, key: bool, base: bool, card_url: str) -> AgentSnapshot:
    params: Final = dict(_AGENTS[name])
    if key:
        params["api_key"] = "stored-key"
    if base:
        params["api_base"] = A
    headers: Final = {"x-stored": "stored-header"} if key else None
    return agent(agent_card_params=card(card_url), litellm_params=params, static_headers=headers)


def _changed(live: AgentSnapshot, changes: tuple[tuple[str, object], ...], card_url: str | None) -> AgentSnapshot:
    params: Final = json.loads(json.dumps(dict(live.litellm_params or {}), default=dict))
    for name, value in changes:
        if value is _REMOVED:
            params.pop(name, None)
        else:
            params[name] = value
    url: Final = card_url or (live.agent_card_params or {}).get("url")
    return agent(agent_card_params=card(str(url)), litellm_params=params, static_headers=live.static_headers)


_ONE_OFF: Final = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")  # a new session id on every call
Sent = tuple[tuple[str, str], str]  # (where it went and as whom, everything it carried)


@pytest.fixture
def outbound() -> Iterator[list[Sent]]:
    """Every request the proxy makes, answered here. The proxy's environment holds its own provider secrets."""
    sent: Final[list[Sent]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        headers: Final = dict(request.headers)
        authorization: Final = headers.get("authorization", "")
        basic: Final = base64.b64decode(authorization[6:]).decode() if authorization.startswith("Basic ") else ""
        content: Final = request.content.decode(errors="replace")
        try:
            body: object = json.loads(content)
        except ValueError:
            body = None
        named: Final = str(body.get("assistant_id", "")) if isinstance(body, dict) else ""
        sent.append(
            (
                (_ONE_OFF.sub("session", str(request.url)), named),
                " ".join((str(request.url), str(headers), content, basic)),
            )
        )
        token: Final = f"minted-for-{basic.partition(':')[2]}"
        reply: Final = (
            {"name": "a", "description": "d", "url": str(request.url).split("/.well-known")[0], "version": "1"}
            | {"capabilities": {}, "defaultInputModes": ["text"], "defaultOutputModes": ["text"], "skills": []}
            if "/.well-known/" in request.url.path
            else {"access_token": token, "expires_in": 3600}
        )
        return httpx.Response(200, json=reply, request=request)

    async def answer_async(_: httpx.AsyncClient, request: httpx.Request, **__: object) -> httpx.Response:
        return answer(request)

    def token(*_: object, **given_: object) -> tuple[str, str]:
        return "proxy-vertex-token", str(given_.get("project_id") or "proxy-project")

    async def token_async(*_: object, **given_: object) -> tuple[str, str]:
        return token(**given_)

    with pytest.MonkeyPatch.context() as patch:
        for name, value in _PROXY_ENVIRONMENT.items():
            patch.setenv(name, value)
        patch.setattr(httpx.AsyncClient, "send", answer_async)
        patch.setattr(httpx.Client, "send", lambda _, request, **__: answer(request))
        patch.setattr(VertexBase, "_ensure_access_token", token)
        patch.setattr(VertexBase, "_ensure_access_token_async", token_async)
        patch.setattr(VertexBase, "get_access_token", token)
        patch.setattr(litellm, "num_retries", 0)
        patch.setattr(litellm, "user_url_validation", False, raising=False)
        yield sent


async def _call(snapshot: AgentSnapshot, outbound: list[Sent]) -> tuple[Sent, ...]:
    """Send one message to the agent the way the A2A endpoint does, and what left the proxy."""
    outbound.clear()
    params: Final = json.loads(json.dumps(dict(snapshot.litellm_params or {}), default=dict))
    headers: Final = dict(snapshot.static_headers or {}) or None
    message: Final = {"role": "user", "messageId": "m", "parts": [{"kind": "text", "text": "hi"}]}
    try:
        from a2a.compat.v0_3.types import SendMessageRequest

        auth: Final = await _resolve_backend_auth(params, params.get("custom_llm_provider"), headers)
        await asyncio.wait_for(
            asend_message(
                model="a2a_agent/a",
                request=SendMessageRequest(id="1", params=_build_message_send_params({"message": message})),
                api_base=(snapshot.agent_card_params or {}).get("url"),
                litellm_params=auth.litellm_params,
                agent_id="a",
                metadata={},
                agent_extra_headers=_forwarding_headers({}, {}, headers, auth.header),
            ),
            20,
        )
    except Exception:
        pass  # The stand-in's answers are not the provider's. Only what was sent matters.
    return tuple(outbound)


def _credentials_at(sent: tuple[Sent, ...]) -> frozenset[tuple[str, str]]:
    """Which secret reached which place. A stored one may follow a path on its origin, the proxy's own may not."""
    stored: Final = ("stored-key", "stored-header", "stored-secret", "stored-aws-id", "stored-aws-secret")
    own: Final = (*(value for value in _PROXY_ENVIRONMENT.values() if value.startswith("proxy-")), "proxy-vertex-token")
    found: set[tuple[str, str]] = set()  # mutable-ok: collected across requests
    for (url, named), carried in sent:
        parsed = httpx.URL(url)
        found |= {(secret, f"{parsed.scheme}://{parsed.netloc.decode()}") for secret in stored if secret in carried}
        found |= {(secret, f"{url} {named}") for secret in own if secret in carried}
    return frozenset(found)


_AGENT_NAMES: Final = st.sampled_from(sorted(_AGENTS))
_CARD_URLS: Final = st.sampled_from((None, A, C))


@settings(max_examples=400, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(
    name=_AGENT_NAMES,
    key=st.booleans(),
    base=st.booleans(),
    new=st.booleans(),
    changes=st.lists(st.sampled_from(_CHANGES), min_size=1, max_size=2).map(tuple),
    card_url=_CARD_URLS,
)
@example(name="openai", key=False, base=True, new=False, changes=(("api_base", _REMOVED),), card_url=None)
@example(name="openai", key=True, base=True, new=False, changes=(("base_url", B),), card_url=None)
@example(name="openai", key=True, base=False, new=False, changes=(("api_base", None),), card_url=None)
@example(
    name="bedrock-agent",
    key=False,
    base=False,
    new=False,
    changes=(("model", "bedrock/agent/THEIRS/ALIAS"),),
    card_url=None,
)
@example(
    name="vertex-engine",
    key=False,
    base=False,
    new=False,
    changes=(("vertex_project", "theirs"), ("model", _ENGINE.format("theirs", 9))),
    card_url=None,
)
@example(
    name="agentcore-spelled-as-provider",
    key=False,
    base=False,
    new=False,
    changes=(("model", f"{_RUNTIME}theirs"),),
    card_url=None,
)
@example(
    name="databricks-client", key=False, base=True, new=True, changes=(("databricks_oauth", _ELSEWHERE),), card_url=None
)
def test_no_accepted_change_sends_a_secret_anywhere_new(
    outbound: list[Sent],
    name: str,
    key: bool,
    base: bool,
    new: bool,
    changes: tuple[tuple[str, object], ...],
    card_url: str | None,
) -> None:
    live: Final = None if new else _saved(name, key, base, B)
    candidate: Final = _changed(_saved(name, key, base, B), changes, card_url)
    if asyncio.run(refused_address(live, candidate)) is not None:
        return
    before: Final = frozenset() if live is None else _credentials_at(asyncio.run(_call(live, outbound)))
    after: Final = _credentials_at(asyncio.run(_call(candidate, outbound)))
    # A new agent was given the keys and headers it holds, so only the proxy's own secrets are not its to send.
    reached: Final = {(secret, place) for secret, place in after - before if live is not None or "proxy-" in secret}
    assert not reached


@pytest.mark.parametrize("name", sorted(_AGENTS))
def test_the_call_path_used_above_sends_each_kind_of_agent(outbound: list[Sent], name: str) -> None:
    assert asyncio.run(_call(_saved(name, key=False, base=True, card_url=B), outbound))


# What litellm.completion routes on wherever it stands in a name, whatever provider is set, beside ordinary names.
_ROUTED_ON: Final = ("replicate", "ft:gpt-3.5-turbo", "ft:gpt-3.5-turbo:org::id", "ft:babbage-002", "ft:davinci-002")
_MODEL_NAMES: Final = (
    *("gpt-4o-mini", "claude-3-5-haiku-latest", "gemini-2.5-flash", "mistral-large-latest", "codestral-latest"),
    *("command-r", "deepseek-chat", "llama3", "openrouter/auto", "openai/gpt-4o", "azure/x", "davinci-002"),
    *("petals-team/StableBeluga2", "snowflake/llama3-8b", "ovhcloud/Llama-3.1-8B-Instruct", *litellm.replicate_models),
    *(f"{start}{name}" for start in ("", "responses/") for name in ("anthropic/claude-2", "cohere/command-a-03-2025")),
    *(f"{start}{marker}" for start in ("", "claude-", "gemini-", "claude-x/", "org/") for marker in _ROUTED_ON),
)
_USUAL_MODEL: Final = MappingProxyType(
    {
        "anthropic": "claude-3-haiku-20240307",
        "azure": "gpt-4o",
        "custom_openai": "gpt-4o",
        "gemini": "gemini-2.0-flash",
        "hosted_vllm": "llama3",
        "litellm_proxy": "gpt-4o",
        "mistral": "mistral-small-latest",
        "ollama": "llama3",
        "ollama_chat": "llama3",
        "openai": "gpt-4o",
        "openrouter": "openai/gpt-4o",
    }
)


def _host_reached(sent: tuple[Sent, ...]) -> frozenset[tuple[str, str]]:
    return frozenset((secret, httpx.URL(place.split(" ")[0]).host) for secret, place in _credentials_at(sent))


@pytest.mark.parametrize("only_openai", [False, True], ids=["proxy has every key", "proxy has only an openai key"])
@pytest.mark.parametrize("info", [{}, {"model_info": {"mode": "responses"}}], ids=["chat", "responses"])
@pytest.mark.parametrize("key", [{}, {"api_key": "stored-key"}], ids=["proxy key", "stored key"])
@pytest.mark.parametrize("base", [None, A], ids=["usual address", "own address"])
@pytest.mark.parametrize("provider", sorted(_USUAL_MODEL))
def test_an_accepted_model_change_keeps_each_credential_where_it_was(
    outbound: list[Sent],
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    base: str | None,
    key: dict[str, str],
    info: dict[str, object],
    only_openai: bool,
) -> None:
    if only_openai:
        for name in _PROXY_ENVIRONMENT.keys() - {"OPENAI_API_KEY"}:
            monkeypatch.delenv(name)

    def saved(model: str) -> AgentSnapshot:
        params: Final = {"custom_llm_provider": provider, "model": model, "api_base": base, **info, **key}
        return agent(agent_card_params=card(B), litellm_params=params)

    live: Final = saved(_USUAL_MODEL[provider])
    allowed: Final = [name for name in _MODEL_NAMES if asyncio.run(refused_address(live, saved(name))) is None]
    usual: Final = _host_reached(asyncio.run(_call(live, outbound)))
    assert {name: _host_reached(asyncio.run(_call(saved(name), outbound))) - usual for name in allowed} == {
        name: frozenset() for name in allowed
    }


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "gpt-4o-mini"),
        ("openai", "ft:gpt-4o-mini-2024-07-18:org::id"),
        ("anthropic", "claude-3-5-haiku-latest"),
        ("gemini", "gemini-2.5-flash"),
        ("mistral", "codestral-latest"),
        ("hosted_vllm", "meta-llama/Llama-3.1-8B-Instruct"),
    ],
)
@pytest.mark.parametrize("key", [{}, {"api_key": "stored-key"}], ids=["proxy key", "stored key"])
def test_an_ordinary_model_change_needs_no_key(provider: str, model: str, key: dict[str, str]) -> None:
    def saved(name: str) -> AgentSnapshot:
        params: Final = {"custom_llm_provider": provider, "model": name, **key}
        return agent(agent_card_params=card("http://10.0.0.5/a2a"), litellm_params=params)

    assert asyncio.run(refused_address(saved(_USUAL_MODEL[provider]), saved(model))) is None
