import json
import logging
from collections.abc import Mapping
from datetime import datetime
from types import SimpleNamespace
from typing import Final
from uuid import uuid4

import httpx2 as httpx
import pytest
import respx
from pydantic import JsonValue

import litellm
from litellm.llms.anthropic.messages.native import handler as python_messages
from litellm.caching.dual_cache import DualCache
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.llms.anthropic.cache_aware_routing import AnthropicCacheRouting
from litellm.llms.anthropic.count_tokens import handler as count_handler
from litellm.llms.anthropic.messages.native.transformation import DEFAULT_ANTHROPIC_API_VERSION, AnthropicMessagesConfig
from litellm.llms.anthropic.prompt_cache_prediction import (
    CountedPromptCachePlan,
    NativePredictionTarget,
    PromptCachePlan,
    UnsupportedCachePlan,
    aresolve_prediction_target,
    cache_scope,
    count_cache_plan,
    count_prompt_tokens,
    lookup,
    parse_cache_plan,
    parse_observed_cache,
    parse_prompt,
    prepare_native_baseline_body,
    resolve_baseline_prediction_target,
    resolve_prediction_target,
    supported_prediction_headers,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.models.credentials import CredentialItem
from litellm.proxy import proxy_server
from litellm.proxy.hooks.prompt_cache_prediction import PromptCacheObserver
from litellm.proxy.management_endpoints.prompt_cache_prediction import predict_arm
from litellm.proxy.utils import InternalUsageCache
from litellm.types.router import Deployment, GenericLiteLLMParams, LiteLLM_Params, ModelInfo
from litellm.types.utils import CacheCreationTokenDetails, ModelResponse, PromptTokensDetailsWrapper, Usage

_MODEL: Final = "claude-sonnet-5"
_KEY: Final = "test-provider-key"
_CALLER: Final = "test-caller-hash"
_DEPLOYMENT: Final = "test-native-deployment"
_GOOGLE_METADATA_IDENTITY: Final = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"


def _body() -> dict[str, JsonValue]:
    return {
        "model": _MODEL,
        "system": "Keep this context",
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "A cacheable prefix", "cache_control": {"type": "ephemeral"}}],
            }
        ],
    }


async def _observe(cache: DualCache, headers: Mapping[str, str]) -> None:
    observer: Final = PromptCacheObserver(InternalUsageCache(dual_cache=cache), clock=lambda: 1010.0)
    wire: Final = httpx.Request("POST", "https://api.anthropic.com/v1/messages", headers=headers, json=_body())
    response: Final = ModelResponse(
        model=_MODEL,
        usage=Usage(
            prompt_tokens=311,
            completion_tokens=2,
            total_tokens=313,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=100,
                cache_creation_tokens=200,
                cache_creation_token_details=CacheCreationTokenDetails(
                    ephemeral_5m_input_tokens=200, ephemeral_1h_input_tokens=0
                ),
            ),
        ),
    )
    await observer.async_log_success_event(
        {
            "call_type": "anthropic_messages",
            "custom_llm_provider": "anthropic",
            "httpx_response": httpx.Response(200, request=wire),
            "first_api_call_start_time": datetime.fromtimestamp(1000.0),
            "standard_logging_object": {
                "status": "success",
                "model_id": _DEPLOYMENT,
                "metadata": {"user_api_key_hash": _CALLER},
            },
        },
        response,
        datetime.fromtimestamp(1010.0),
        datetime.fromtimestamp(1010.0),
    )


@pytest.mark.parametrize("version", [None, "2099-01-01", DEFAULT_ANTHROPIC_API_VERSION])
@pytest.mark.asyncio
async def test_observer_records_only_version_supported_by_token_counter(version: str | None) -> None:
    cache: Final = DualCache()
    prefix: Final = parse_prompt(_body())
    assert prefix is not None
    await _observe(cache, {"x-api-key": _KEY, **({"anthropic-version": version} if version is not None else {})})
    default_scope: Final = cache_scope(_CALLER, _DEPLOYMENT, _KEY, _MODEL)
    found: Final = await lookup(cache, default_scope, prefix, now=1010.0)
    assert (found is not None) == (version == DEFAULT_ANTHROPIC_API_VERSION)
    if version != DEFAULT_ANTHROPIC_API_VERSION:
        other_scope: Final = cache_scope(_CALLER, _DEPLOYMENT, _KEY, _MODEL, version or "")
        assert await lookup(cache, other_scope, prefix, now=1010.0) is None


@pytest.mark.parametrize(
    "headers, supported",
    [
        ({}, True),
        ({"Anthropic-Version": DEFAULT_ANTHROPIC_API_VERSION}, True),
        ({"anthropic-version": "2099-01-01"}, False),
        ({"Anthropic-Beta": ""}, False),
        ({"anthropic-beta": "future-feature"}, False),
        ({"anthropic-beta": "resumption-2026-10-08"}, True),
        ({"Anthropic-Beta": " resumption-2026-10-08 "}, True),
        ({"anthropic-beta": "resumption-2026-10-08,future-feature"}, False),
        ({"anthropic-beta": "resumption-2026-10-08,"}, False),
    ],
)
def test_prediction_header_eligibility(headers: Mapping[str, str], supported: bool) -> None:
    assert supported_prediction_headers(headers) is supported


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_base, count_url",
    [
        (None, "https://api.anthropic.com/v1/messages/count_tokens"),
        ("https://gateway.example/v1/messages", "https://gateway.example/v1/messages/count_tokens"),
    ],
)
async def test_provider_count_uses_same_version_and_preserves_native_input(
    monkeypatch: pytest.MonkeyPatch, api_base: str | None, count_url: str
) -> None:
    body: Final = _body()
    requests: Final[list[httpx.Request]] = []

    def provider(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"input_tokens": 311})

    client: Final = AsyncHTTPHandler()
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    monkeypatch.setattr(count_handler, "get_async_httpx_client", lambda **kwargs: client)
    try:
        assert await count_prompt_tokens(_MODEL, _KEY, body, api_base=api_base) == 311
    finally:
        await client.client.aclose()
    assert len(requests) == 1
    assert requests[0].headers["anthropic-version"] == DEFAULT_ANTHROPIC_API_VERSION
    assert requests[0].url == count_url
    assert json.loads(requests[0].content) == body


@pytest.mark.parametrize("api_key", ["os.environ/LIT7658_PROVIDER_KEY", "oidc/env/LIT7658_PROVIDER_KEY"])
@pytest.mark.parametrize("source", ["static", "database"])
@pytest.mark.asyncio
async def test_environment_credential_matches_native_count_and_observed_scope(
    source: str,
    api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIT7658_PROVIDER_KEY", _KEY)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "anthropic_messages", python_messages.anthropic_messages)
    params: Final = {
        "model": f"anthropic/{_MODEL}",
        "api_key": api_key,
        "api_base": "https://api.anthropic.com",
    }
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "test-native",
                "litellm_params": dict(params),
                "model_info": {"id": _DEPLOYMENT},
            }
        ]
        if source == "static"
        else [],
        num_retries=0,
    )
    if source == "database":
        monkeypatch.setattr(proxy_server, "llm_router", router)
        assert (
            proxy_server.ProxyConfig()._add_deployment(
                [
                    SimpleNamespace(
                        model_id=_DEPLOYMENT,
                        model_name="test-native",
                        model_info={},
                        litellm_params=dict(params),
                    )
                ]
            )
            == 1
        )
    deployment: Final = router.get_deployment(_DEPLOYMENT)
    assert deployment is not None
    target: Final = await aresolve_prediction_target(deployment.litellm_params)
    assert isinstance(target, NativePredictionTarget)
    body: Final = _body()
    with respx.mock() as upstream:
        native: Final = upstream.post("https://api.anthropic.com/v1/messages").respond(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": _MODEL,
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 11, "output_tokens": 1, "cache_read_input_tokens": 300},
            },
        )
        counter: Final = upstream.post("https://api.anthropic.com/v1/messages/count_tokens").respond(
            200,
            json={"input_tokens": 311},
        )
        await router.aanthropic_messages(
            model="test-native",
            max_tokens=1,
            **{key: value for key, value in body.items() if key != "model"},
        )
        assert await count_prompt_tokens(target.model, target.api_key, body) == 311
    assert native.call_count == counter.call_count == 1
    assert native.calls.last.request.headers["x-api-key"] == counter.calls.last.request.headers["x-api-key"] == _KEY
    observed: Final = parse_observed_cache(
        native.calls.last.request,
        ModelResponse(
            model=_MODEL,
            usage=Usage(
                prompt_tokens=311,
                completion_tokens=1,
                total_tokens=312,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=300),
            ),
        ),
        _CALLER,
        _DEPLOYMENT,
    )
    assert observed is not None
    assert observed.scope == cache_scope(_CALLER, _DEPLOYMENT, target.api_key, target.model)


@pytest.mark.parametrize(
    ("token", "reason"),
    [
        (_KEY, "no_compatible_observation"),
        (None, "unsupported_provider_credentials"),
        ("sk-ant-oat01-test", "unsupported_provider_credentials"),
    ],
    ids=["resolved", "unresolvable", "oauth-token"],
)
@pytest.mark.asyncio
async def test_prediction_counts_with_the_secret_behind_an_admin_oidc_api_key(
    token: str | None, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if token is None:
        monkeypatch.delenv("LIT7658_PROVIDER_KEY", raising=False)
    else:
        monkeypatch.setenv("LIT7658_PROVIDER_KEY", token)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "test-native",
                "litellm_params": {"model": f"anthropic/{_MODEL}", "api_key": "oidc/env/LIT7658_PROVIDER_KEY"},
                "model_info": {"id": _DEPLOYMENT},
            }
        ]
    )
    deployment: Final = router.get_deployment(_DEPLOYMENT)
    assert deployment is not None
    body: Final = _body()
    prefix: Final = parse_prompt(body)
    assert prefix is not None
    counted_with: Final[list[str]] = []

    async def count(model: str, api_key: str, body: Mapping[str, JsonValue]) -> int | None:
        counted_with.append(api_key)
        return 2048

    arm: Final = await predict_arm(deployment, body, prefix, _CALLER, DualCache(), count)

    assert arm.reason == reason
    assert set(counted_with) == ({token} if token == _KEY else set())


@pytest.mark.asyncio
async def test_an_observation_under_the_wire_key_warms_a_deployment_with_an_admin_oidc_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIT7658_PROVIDER_KEY", _KEY)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "test-native",
                "litellm_params": {"model": f"anthropic/{_MODEL}", "api_key": "oidc/env/LIT7658_PROVIDER_KEY"},
                "model_info": {"id": _DEPLOYMENT},
            }
        ]
    )
    deployment: Final = router.get_deployment(_DEPLOYMENT)
    assert deployment is not None
    routing: Final = AnthropicCacheRouting.from_body({**_body(), "max_tokens": 16})
    assert routing is not None
    cache: Final = DualCache()
    await _observe(cache, {"x-api-key": _KEY, "anthropic-version": DEFAULT_ANTHROPIC_API_VERSION})

    assert await routing.is_warm(deployment, _CALLER, cache, now=1010.0) is True


@pytest.mark.asyncio
async def test_warmth_check_never_fetches_a_google_id_token_and_reads_one_a_request_fetched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GCE_METADATA_HOST", raising=False)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "test-native",
                "litellm_params": {
                    "model": f"anthropic/{_MODEL}",
                    "api_key": f"oidc/google/https://warmth.example.test/{uuid4().hex}",
                },
                "model_info": {"id": _DEPLOYMENT},
            }
        ]
    )
    deployment: Final = router.get_deployment(_DEPLOYMENT)
    assert deployment is not None
    routing: Final = AnthropicCacheRouting.from_body({**_body(), "max_tokens": 16})
    assert routing is not None
    cache: Final = DualCache()
    await _observe(cache, {"x-api-key": _KEY, "anthropic-version": DEFAULT_ANTHROPIC_API_VERSION})

    with respx.mock() as upstream:
        metadata: Final = upstream.get(_GOOGLE_METADATA_IDENTITY).mock(return_value=httpx.Response(200, text=_KEY))
        before_any_request: Final = await routing.is_warm(deployment, _CALLER, cache, now=1010.0)
        fetches_before_any_request: Final = metadata.call_count
        _ = await aresolve_prediction_target(deployment.litellm_params)
        after_a_request: Final = await routing.is_warm(deployment, _CALLER, cache, now=1010.0)

    assert (before_any_request, fetches_before_any_request) == (False, 0)
    assert after_a_request is True and metadata.call_count == 1


@pytest.mark.parametrize("inline_key", [None, _KEY])
@pytest.mark.asyncio
async def test_named_credential_is_explicitly_unsupported_before_count(
    inline_key: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="test-named",
                credential_info={},
                credential_values={"api_key": "test-named-provider-key"},
            )
        ],
    )
    deployment: Final = Deployment(
        model_name="test-native",
        litellm_params=LiteLLM_Params(
            model=f"anthropic/{_MODEL}",
            api_key=inline_key,
            litellm_credential_name="test-named",
        ),
        model_info=ModelInfo(id=_DEPLOYMENT),
    )
    body: Final = _body()
    prefix: Final = parse_prompt(body)
    assert prefix is not None

    async def count(model: str, api_key: str, body: Mapping[str, JsonValue]) -> int | None:
        pytest.fail("Unsupported named credentials must not reach provider counting")

    arm: Final = await predict_arm(deployment, body, prefix, _CALLER, DualCache(), count)
    assert arm.cache_state == "unknown"
    assert arm.reason == "unsupported_deployment_configuration"
    assert arm.estimate is None and arm.cold is None and arm.warm is None


def _cache_plan(body: Mapping[str, JsonValue]) -> PromptCachePlan:
    plan: Final = parse_cache_plan(body)
    assert isinstance(plan, PromptCachePlan)
    return plan


def _text(text: str, ttl: str | None = None) -> dict[str, JsonValue]:
    return {"type": "text", "text": text, **({"cache_control": {"type": "ephemeral", "ttl": ttl}} if ttl else {})}


def _prompt(*blocks: dict[str, JsonValue], role: str = "user", **options: JsonValue) -> dict[str, JsonValue]:
    return {**options, "messages": [{"role": role, "content": list(blocks)}]}


@pytest.mark.parametrize("text, supported", [("", False), (" \t", False), ("Context", True)])
def test_public_predictor_preserves_string_message_policy(text: str, supported: bool) -> None:
    body: Final = _body()
    messages: Final = body["messages"]
    assert isinstance(messages, list)
    request: Final[dict[str, JsonValue]] = {**body, "messages": [{"role": "user", "content": text}, *messages]}
    assert (parse_prompt(request) is not None) is supported


def test_cache_plan_preserves_hierarchical_prefixes_and_public_policy() -> None:
    body: Final = _prompt(
        _text("First turn", "5m"),
        system=[_text("Stable instructions", "1h")],
        tools=[
            {"name": "lookup", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
        ],
    )
    plan: Final = _cache_plan(body)
    changed: Final = _cache_plan({**body, "system": [_text("Changed instructions", "1h")]})
    assert tuple(marker.ttl_seconds for marker in plan.breakpoints) == (3600, 3600, 300)
    assert plan.breakpoints[0].fingerprint == changed.breakpoints[0].fingerprint
    assert all(
        left.fingerprint != right.fingerprint for left, right in zip(plan.breakpoints[1:], changed.breakpoints[1:])
    )
    assert plan.breakpoints[0].prefix_body == {
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
        "messages": [],
    }
    assert parse_prompt(body) is None


@pytest.mark.parametrize(
    "kind, added, matches",
    [
        ("text", 19, True),
        ("text", 20, False),
        ("tool_use", 30, True),
        ("tool_result", 30, True),
    ],
)
def test_cache_plan_lookback_counts_native_positions(
    kind: str,
    added: int,
    matches: bool,
) -> None:
    previous: Final = _cache_plan(_body())
    appended: Final[list[dict[str, JsonValue]]] = [
        {"type": "tool_use", "id": f"tool_{index}", "name": "lookup", "input": {}}
        if kind == "tool_use"
        else {"type": "tool_result", "tool_use_id": f"tool_{index}", "content": "done"}
        if kind == "tool_result"
        else {"type": "text", "text": f"Added {index}"}
        for index in range(added)
    ]
    current: Final = _cache_plan(
        {
            **_body(),
            **_prompt(
                _text("A cacheable prefix"),
                *appended[:-1],
                {**appended[-1], "cache_control": {"type": "ephemeral"}},
            ),
        }
    )
    assert (previous.breakpoints[0].fingerprint in current.breakpoints[0].lookback_fingerprints) is matches


@pytest.mark.parametrize(
    "change, same_prefix, same_content",
    [
        ("tool_order", False, False),
        ("effort", False, False),
        ("standard_speed", True, True),
        ("ttl", False, True),
    ],
)
def test_cache_plan_identity_respects_settings_and_preserves_content(
    change: str,
    same_prefix: bool,
    same_content: bool,
) -> None:
    tool_input: Final[dict[str, JsonValue]] = {"a": 1, "b": 2, "cache_control": {"ttl": "user-data"}}
    block: Final[dict[str, JsonValue]] = {
        "type": "tool_use",
        "id": "tool_1",
        "name": "lookup",
        "input": tool_input,
        "cache_control": {"type": "ephemeral", "ttl": "5m"},
    }
    changed_block: Final = (
        {**block, "input": dict(reversed(tool_input.items()))}
        if change == "tool_order"
        else {**block, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
        if change == "ttl"
        else block
    )
    before: Final = _cache_plan(_prompt(block, role="assistant", output_config={"effort": "low"})).breakpoints[0]
    after: Final = _cache_plan(
        _prompt(
            changed_block,
            role="assistant",
            output_config={"effort": "high" if change == "effort" else "low"},
            **({"speed": "standard"} if change == "standard_speed" else {}),
        )
    ).breakpoints[0]
    assert (before.fingerprint == after.fingerprint) is same_prefix
    assert (before.fingerprint in after.lookback_fingerprints) is same_prefix
    assert (before.content_fingerprint == after.content_fingerprint) is same_content
    assert (before.content_fingerprint in after.lookback_content_fingerprints) is same_content
    assert "user-data" in json.dumps(dict(before.prefix_body))
    assert not supported_prediction_headers({"anthropic-beta": "fast-mode-2026-02-01"})


def test_cache_plan_automatic_cache_and_thinking_use_last_cacheable_block() -> None:
    body: Final = _prompt(
        _text("A stable answer"),
        {"type": "thinking", "thinking": "Thinking", "signature": "signature"},
        role="assistant",
        thinking={"type": "adaptive"},
        cache_control={"type": "ephemeral", "ttl": "1h"},
    )
    plan: Final = _cache_plan(body)
    assert len(plan.breakpoints) == 1
    assert plan.breakpoints[0].ttl_seconds == 3600
    assert plan.breakpoints[0].prefix_body == {
        "thinking": {"type": "adaptive"},
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "A stable answer"},
                ],
            }
        ],
    }
    assert parse_prompt(body) is None


@pytest.mark.parametrize(
    "body, reason",
    [
        (_prompt({"type": "image"}), "unsupported_prompt_shape"),
        ({**_body(), "unknown_native_setting": True}, "unsupported_prompt_shape"),
        ({**_body(), "cache_control": {"type": "ephemeral", "ttl": "1h"}}, "conflicting_cache_ttl"),
        (_prompt(_text("five", "5m"), _text("hour", "1h")), "invalid_cache_ttl_order"),
    ],
)
def test_cache_plan_unsupported_is_explicit(
    body: Mapping[str, JsonValue],
    reason: str,
) -> None:
    result: Final = parse_cache_plan(body)
    assert isinstance(result, UnsupportedCachePlan)
    assert result.reason == reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, counts, reason",
    [
        (None, (100, 150, 200), None),
        (None, (100, 201, 200), "inconsistent_prefix_token_count"),
        (None, (151, 150, 200), "inconsistent_prefix_token_count"),
        (None, (None, 150, 200), "token_count_unavailable"),
        ("claude-opus-5", (100, 150, 200), None),
        ("claude-sonnet-5", (100, 150, 200), None),
        ("declared-cache-model", (100, 150, 200), None),
        ("unknown-cache-model", (100, 150, 200), "unsupported_thinking_cache_semantics"),
        ("claude-haiku-4-5", (100, 150, 200), "unsupported_thinking_cache_semantics"),
        ("claude-sonnet-4-5", (100, 150, 200), "unsupported_thinking_cache_semantics"),
    ],
)
async def test_cache_plan_count_conserves_total_and_rejects_unknown(
    model: str | None,
    counts: tuple[int | None, int | None, int],
    reason: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "declared-cache-model",
        {
            "litellm_provider": "anthropic",
            "mode": "chat",
            "supports_thinking_cache_preservation": True,
        },
    )
    plan: Final = _cache_plan(
        _prompt(
            {"type": "thinking", "thinking": "Retained thought", "signature": "signature"}
            if model
            else _text("first", "5m"),
            _text("second", "5m"),
            _text("uncached"),
            role="assistant" if model else "user",
        )
    )

    async def count(model: str, api_key: str, body: Mapping[str, JsonValue]) -> int | None:
        assert reason != "unsupported_thinking_cache_semantics", "Unverified thinking retention must skip counting"
        if body is plan.full_body:
            return counts[2]
        return counts[0] if body is plan.breakpoints[0].prefix_body else counts[1]

    result: Final = await count_cache_plan(model or _MODEL, _KEY, plan, count)
    if reason is not None:
        assert isinstance(result, UnsupportedCachePlan)
        assert result.reason == reason
    else:
        assert isinstance(result, CountedPromptCachePlan)
        assert result.total_tokens == 200
        assert tuple(marker.prefix_tokens for marker in result.breakpoints) == ((100,) if model else (100, 150))


@pytest.mark.asyncio
@pytest.mark.parametrize("section", ["system", "tools"])
@pytest.mark.parametrize(
    ("rejected", "reason"),
    [(None, None), (1, "uncountable_system_or_tools_prefix"), (2, "token_count_unavailable")],
    ids=["counted", "system-or-tools-prefix-rejected", "message-prefix-rejected"],
)
async def test_native_count_preserves_settings_and_requires_every_prefix(
    section: str,
    rejected: int | None,
    reason: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    params: Final = LiteLLM_Params(
        model=f"anthropic/{_MODEL}",
        api_key=_KEY,
        api_base="https://gateway.example/v1/messages",
    )
    target: Final = resolve_baseline_prediction_target(params)
    assert isinstance(target, NativePredictionTarget)
    assert target.api_base == params.api_base
    assert not isinstance(resolve_prediction_target(params), NativePredictionTarget)
    body: Final = _body()
    marker: Final[dict[str, JsonValue]] = {"type": "ephemeral", "ttl": "1h"}
    body[section] = (
        [_text("A cached system", "1h")]
        if section == "system"
        else [
            {
                "name": "lookup",
                "input_schema": {"type": "object"},
                "cache_control": marker,
            }
        ]
    )
    plan: Final = _cache_plan(
        {
            **body,
            **_prompt(
                _text("A later prefix", "5m"),
                _text("An uncached suffix"),
                thinking={"type": "adaptive"},
                tool_choice={"type": "auto"},
                output_config={"effort": "high"},
            ),
        }
    )
    assert len(plan.breakpoints) == 2
    assert plan.breakpoints[0].prefix_body["messages"] == []

    async def count(model: str, api_key: str, body: Mapping[str, JsonValue]) -> int | None:
        return await count_prompt_tokens(
            model,
            api_key,
            {**body, "max_tokens": 100},
            api_base=target.api_base,
        )

    with respx.mock(assert_all_called=False) as upstream:
        endpoint: Final = "https://gateway.example/v1/messages/count_tokens"
        routes: Final = tuple(
            upstream.post(endpoint, json={**body, "model": _MODEL}).respond(
                400 if index == rejected else 200,
                json={"detail": {"error": "messages parameter is required"}}
                if index == rejected
                else {"input_tokens": tokens},
            )
            for index, (body, tokens) in enumerate(
                (
                    (plan.full_body, 6000),
                    (plan.breakpoints[0].prefix_body, 5000),
                    (plan.breakpoints[1].prefix_body, 5800),
                )
            )
        )
        unexpected: Final = upstream.post(endpoint).respond(200, json={"input_tokens": 1})
        result: Final = await count_cache_plan(target.model, target.api_key, plan, count)

    if reason is not None:
        assert isinstance(result, UnsupportedCachePlan)
        assert result.reason == reason
    else:
        assert isinstance(result, CountedPromptCachePlan)
        assert result.total_tokens == 6000
        assert tuple(marker.prefix_tokens for marker in result.breakpoints) == (5000, 5800)
    assert tuple(route.call_count for route in routes) == (1, 1, 1)
    assert unexpected.call_count == 0


@pytest.mark.usefixtures("local_model_cost_map")
def test_native_baseline_body_drops_a_non_numeric_budget_without_logging_a_drop(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    request: Final = {
        "model": "claude-opus-5",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "enabled", "budget_tokens": "high"},
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        body: Final = prepare_native_baseline_body(request, "anthropic/claude-opus-5")

    assert body is not None
    assert body["thinking"] == {"type": "adaptive"}
    assert [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()] == []


@pytest.mark.usefixtures("local_model_cost_map")
def test_native_baseline_body_drops_an_unmatched_advisor_block_without_logging_a_drop(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    request: Final = {
        "model": "claude-opus-5",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_2", "content": "advice"},
                    {"type": "text", "text": "ok"},
                ],
            },
            {"role": "user", "content": "go on"},
        ],
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        body: Final = prepare_native_baseline_body(request, "anthropic/claude-opus-5")

    assert body is not None
    assert body["messages"][1]["content"] == [{"type": "text", "text": "ok"}]
    assert [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()] == []


@pytest.mark.usefixtures("local_model_cost_map")
def test_native_baseline_body_leaves_out_a_listed_sampling_param_the_model_does_not_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    request: Final = {
        "model": "claude-opus-4-8",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        "top_k": 5,
        "additional_drop_params": ["top_k"],
    }

    body: Final = prepare_native_baseline_body(request, "anthropic/claude-opus-4-8")

    assert body is not None
    assert "top_k" not in body
    assert body["max_tokens"] == 64

@pytest.mark.usefixtures("local_model_cost_map")
def test_native_baseline_body_honors_per_request_drop_params_for_none_on_an_always_thinking_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    request: Final = {
        "model": "claude-opus-5-5",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none",
        "drop_params": True,
    }

    body: Final = prepare_native_baseline_body(request, "anthropic/claude-opus-5-5")

    assert body is not None
    assert "thinking" not in body


@pytest.mark.usefixtures("local_model_cost_map")
def test_native_baseline_body_drops_a_non_string_reasoning_effort_without_logging_a_drop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    request: Final = {
        "model": "claude-opus-5",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": 5,
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        body: Final = prepare_native_baseline_body(request, "anthropic/claude-opus-5")

    assert body is not None
    assert "reasoning_effort" not in body
    assert [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()] == []


def test_native_baseline_body_matches_the_sent_body_when_drop_params_meets_an_auto_added_beta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    thinking: Final = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}
    messages: Final = [{"role": "user", "content": "Say hi in French"}]
    predicted: Final = prepare_native_baseline_body(
        {"model": "claude-opus-4-8", "messages": messages, "max_tokens": 64, "thinking": thinking}, "claude-opus-4-8"
    )
    config: Final = AnthropicMessagesConfig()
    headers, _ = config.validate_anthropic_messages_environment(
        headers={},
        model="claude-opus-4-8",
        messages=[dict(message) for message in messages],
        optional_params={"max_tokens": 64, "thinking": dict(thinking)},
        litellm_params={},
        api_key="sk-ant-test",
    )
    sent: Final = config.transform_anthropic_messages_request(
        model="claude-opus-4-8",
        messages=[dict(message) for message in messages],
        anthropic_messages_optional_request_params={"max_tokens": 64, "thinking": dict(thinking)},
        litellm_params=GenericLiteLLMParams(),
        headers=headers,
    )
    assert predicted is not None
    assert predicted["thinking"] == sent["thinking"] == thinking
