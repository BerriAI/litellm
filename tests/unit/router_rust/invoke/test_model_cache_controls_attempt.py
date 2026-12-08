import asyncio
import hashlib
from collections.abc import Mapping
from typing import Final

import httpx
import pytest

from litellm.exceptions import BadGatewayError, BadRequestError, NotFoundError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.router_config import build_router_config
from litellm.router_rust.core import RustCore
from litellm.router_rust.invoke.streaming import StreamAttempt
from litellm.zero_data_retention import ZeroDataRetentionPolicy
from litellm.zero_data_retention.receipt import (
    accept_retention_response,
    capture_outbound_request,
    hash_retention_request,
    receipt_signer,
)
from tests.unit.test_router.core.fallbacks_helpers import complete, headers
from tests.unit.test_router.core.retries_health_helpers import fresh, not_found
from tests.unit.test_router.core.scripted_host import ScriptedHost, rust_core

_HEADER: Final = "x-litellm-ignored-cache-controls"
_OFF: Final = {"no-cache": True, "no-store": True}


@pytest.mark.asyncio
async def test_receipt_hashes_the_transmitted_bytes_and_rejects_tampering() -> None:
    url: Final = b"https://api.openai.com/v1/chat/completions"
    body: Final = b'{"store":false,"model":"example"}'

    async def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url).encode() == url
        assert await request.aread() == body
        return httpx.Response(200)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(upstream),
        event_hooks={"request": [hash_retention_request], "response": [accept_retention_response]},
    ) as client:
        with capture_outbound_request("openai:store=false") as capture:
            assert capture is not None
            await client.post(url.decode(), content=body)

    receipt: Final = capture.sign(call_id="example", model="example", provider="openai")
    assert receipt is not None
    claims: Final = receipt_signer().verify(receipt)
    assert claims is not None
    assert claims["scope"] == "outbound_request_controls"
    assert claims["outbound_sha256"] == hashlib.sha256(len(url).to_bytes(8, "big") + url + body).hexdigest()
    header, payload, signature = receipt.split(".")
    assert receipt_signer().verify(f"{header}.A{payload}.{signature}") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("controls", "method", "body", "error"),
    [
        ("openai:store=false", "POST", b'{"model":"example"}', "outbound request must set store=false"),
        ("openai:store=false", "POST", b'{"store":true}', "outbound request must set store=false"),
        ("azure:store=false", "POST", b"invalid", "cannot verify store=false"),
        ("elevenlabs:enable_logging=false", "POST", b"audio", "must set enable_logging=false"),
        ("anthropic:deployment-attested", "GET", b"", "cannot verify this outbound request"),
    ],
)
async def test_zdr_rejects_missing_wire_controls_before_transport(
    controls: str, method: str, body: bytes, error: str
) -> None:
    requests: Final[list[httpx.Request]] = []

    async def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(upstream),
        event_hooks={"request": [hash_retention_request]},
    ) as client:
        with capture_outbound_request(controls), pytest.raises(BadRequestError, match=error):
            await client.request(method, "https://example.com/inference", content=body)
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [302, 307])
async def test_zdr_stops_redirects_before_the_next_request(status: int) -> None:
    paths: Final[list[str]] = []

    async def upstream(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return (
            httpx.Response(status, headers={"location": "/other"})
            if request.url.path == "/start"
            else httpx.Response(200)
        )

    async with httpx.AsyncClient(
        follow_redirects=True,
        transport=httpx.MockTransport(upstream),
        event_hooks={"request": [hash_retention_request], "response": [accept_retention_response]},
    ) as client:
        with capture_outbound_request("openai:store=false"):
            with pytest.raises(httpx.HTTPStatusError, match="Redirect response"):
                await client.post("https://example.com/start", json={"store": False})
        assert paths == ["/start"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"cachedContent": "cache"},
        {"tools": [{"googleSearch": {}}]},
        {"tools": [{"googleSearchRetrieval": {}}]},
        {"tools": [{"googleMaps": {}}]},
    ],
)
async def test_zdr_rejects_vertex_retention_features_before_sending_the_final_body(body: Mapping[str, object]) -> None:
    requests: Final[list[httpx.Request]] = []

    async def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(upstream),
        event_hooks={"request": [hash_retention_request]},
    ) as client:
        with capture_outbound_request("vertex_ai:no-explicit-cache-or-grounding"):
            with pytest.raises(BadRequestError, match="explicit context caching"):
                await client.post("https://example.com/generateContent", json=body)
        assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["acompletion", "aresponses"])
async def test_global_zdr_overrides_model_opt_out_and_request_storage(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    monkeypatch.setattr("litellm.zdr", True)

    class WireHost(ScriptedHost):
        async def _answer_async(self, op: str, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
            async def upstream(request: httpx.Request) -> httpx.Response:
                assert await request.aread() == b'{"store":false}'
                return httpx.Response(200)

            path: Final = "chat/completions" if op == "acompletion" else "responses"
            client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(upstream))
            try:
                await client.post(f"https://api.openai.com/v1/{path}", json={"store": kwargs["store"]})
            finally:
                await client.close()
            return await super()._answer_async(op, args, kwargs)

    host: Final = WireHost()
    core: Final = rust_core(host, model_list=[_deployment("a", zdr=False)], num_retries=0)

    response: Final = (
        await complete(core, store=True, extra_body={"store": True})
        if operation == "acompletion"
        else await core.aresponses(model="a", input="hello", store=True, extra_body={"store": True})
    )

    (call,) = host.calls_to(operation)
    assert call.kwargs["store"] is False
    assert call.kwargs["extra_body"] == {}
    assert headers(response)["x-litellm-zdr-controls"] == "openai:store=false"
    receipt: Final = headers(response)["x-litellm-zdr-receipt"]
    assert isinstance(receipt, str)
    assert receipt_signer().verify(receipt) is not None


@pytest.mark.asyncio
async def test_global_zdr_does_not_return_a_success_without_wire_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.zdr", True)
    core: Final = rust_core(ScriptedHost(), model_list=[_deployment("a")], num_retries=0)

    with pytest.raises(BadGatewayError, match="could not verify the outbound provider request"):
        await complete(core)


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway", [True, False])
async def test_zdr_skips_shadow_deployments(monkeypatch: pytest.MonkeyPatch, gateway: bool) -> None:
    monkeypatch.setattr("litellm.zdr", gateway)
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host,
        model_list=[_deployment("a", zdr=not gateway, silent_model="shadow"), _deployment("shadow")],
        num_retries=0,
    )
    with pytest.raises(BadGatewayError, match="could not verify the outbound provider request"):
        await complete(core)
    pending: Final = asyncio.all_tasks() - {asyncio.current_task()}
    _ = await asyncio.gather(*pending, return_exceptions=True)
    assert [call.kwargs["model"] for call in host.calls_to("acompletion")] == ["openai/a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway", [True, False])
@pytest.mark.parametrize(
    "override", [{"base_url": "https://other.example"}, {"extra_body": {"vertex_project": "other"}}]
)
async def test_zdr_blocks_request_destination_overrides_before_provider_dispatch(
    monkeypatch: pytest.MonkeyPatch, gateway: bool, override: Mapping[str, object]
) -> None:
    monkeypatch.setattr("litellm.zdr", gateway)
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment("a", zdr=not gateway)], num_retries=0)
    with pytest.raises(BadRequestError, match="without request destination overrides"):
        await complete(core, **override)
    assert host.calls_to("acompletion") == []


@pytest.mark.parametrize("route", ["acompletion", "aresponses"])
@pytest.mark.parametrize("extra_body", [False, True])
def test_zdr_only_allows_default_openai_prompt_cache_retention(route: str, extra_body: bool) -> None:
    request: Final = {"prompt_cache_retention": "24h"}
    with pytest.raises(BadRequestError, match="non-default prompt_cache_retention"):
        ZeroDataRetentionPolicy.apply(
            request={"extra_body": request} if extra_body else request,
            deployment={},
            provider="openai",
            model="example",
            route=route,
        )
    default: Final = {"prompt_cache_retention": "in_memory"}
    _, control = ZeroDataRetentionPolicy.apply(
        request={"extra_body": default} if extra_body else default,
        deployment={},
        provider="openai",
        model="example",
        route=route,
    )
    assert control == "openai:store=false"


@pytest.mark.parametrize(
    "feature", [{"cachedContent": "cached"}, {"tools": [{"googleMaps": {}}]}, {"tools": [{"type": "web_search"}]}]
)
def test_zdr_rejects_vertex_retention_features(feature: dict[str, object]) -> None:
    with pytest.raises(BadRequestError, match="explicit context caching and Google Search or Maps"):
        ZeroDataRetentionPolicy.apply(
            request={"extra_body": feature},
            deployment={},
            provider="vertex_ai",
            model="gemini",
            route="agenerate_content",
        )


@pytest.mark.parametrize("provider", ["anthropic", "custom"])
def test_zdr_requires_attestation_without_request_control(provider: str) -> None:
    with pytest.raises(BadRequestError, match="no eligible retention configuration"):
        ZeroDataRetentionPolicy.apply(
            request={}, deployment={}, provider=provider, model="example", route="acompletion"
        )
    _, control = ZeroDataRetentionPolicy.apply(
        request={}, deployment={"zdr": True}, provider=provider, model="example", route="acompletion"
    )
    assert control == f"{provider}:deployment-attested"


@pytest.mark.asyncio
async def test_zdr_stream_fallback_requires_wire_evidence_from_an_unmarked_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.zdr", False)
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host, model_list=[_deployment("a", zdr=True), _deployment("b")], num_retries=0, fallbacks=[{"a": ["b"]}]
    )
    attempt: Final = StreamAttempt(
        core=core,
        op="acompletion",
        request={"model": "a", "messages": [{"role": "user", "content": "hi"}]},
        kwargs={},
        group="a",
        order=None,
        depth=0,
        level=0,
        deployment_id="a",
        attempted_retries=0,
        routed="a",
        zdr_required=True,
    )
    with pytest.raises(NotFoundError, match="no such model"):
        await attempt.fallback(not_found())
    (fallback,) = host.calls_to("acompletion")
    assert fallback.kwargs["model"] == "openai/b"
    assert fallback.kwargs["store"] is False


def _deployment(name: str, **cache_params: object) -> Mapping[str, object]:  # kwargs-ok: litellm_params
    return {
        "model_name": name,
        "litellm_params": {"model": f"openai/{name}", **cache_params},
        "model_info": {"id": name},
    }


@pytest.mark.parametrize(
    ("cache_params", "request_cache", "sent_cache", "ignored"),
    [
        pytest.param(
            {"cache": _OFF, "allowed_response_cache_overrides": []},
            {"ttl": 600, "no-cache": False, "no-store": False},
            _OFF,
            "ttl,no-cache,no-store",
            id="a locked off model stays off and names every ignored control",
        ),
        pytest.param(
            {"cache": {"ttl": 60}, "allowed_response_cache_overrides": ["no-cache", "no-store"]},
            {"ttl": 5, "no-cache": True},
            {"ttl": 60, "no-cache": True},
            "ttl",
            id="a locked ttl stays and the allowed no-cache goes through",
        ),
        pytest.param(
            {"cache": {"ttl": 60}, "allowed_response_cache_overrides": ["ttl"]},
            {"ttl": 5},
            {"ttl": 5},
            None,
            id="an allowed ttl overrides the model's",
        ),
        pytest.param(
            {"cache": _OFF},
            {"ttl": 600},
            {"no-cache": True, "no-store": True, "ttl": 600},
            None,
            id="without a list a request ttl leaves the model's no-store in place",
        ),
        pytest.param({}, {"ttl": 5}, {"ttl": 5}, None, id="a model with no rule sends the request's controls"),
    ],
)
@pytest.mark.asyncio
async def test_attempt_sends_the_merged_cache_controls_and_reports_ignored_ones(
    cache_params: dict[str, object],
    request_cache: dict[str, object],
    sent_cache: dict[str, object],
    ignored: str | None,
) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment("a", **cache_params)], num_retries=0)

    response: Final = await complete(core, cache=request_cache)

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["cache"] == sent_cache
    assert "allowed_response_cache_overrides" not in call.kwargs
    assert headers(response).get(_HEADER) == ignored


@pytest.mark.parametrize(
    ("primary_params", "fallback_params", "primary_cache", "fallback_cache", "ignored"),
    [
        pytest.param(
            {"cache": {"ttl": 60}, "allowed_response_cache_overrides": []},
            {},
            {"ttl": 60},
            {"ttl": 60},
            "ttl",
            id="a fallback with no rule follows the requested model's lock",
        ),
        pytest.param(
            {"cache": _OFF, "allowed_response_cache_overrides": []},
            {"cache": {"ttl": 600}, "allowed_response_cache_overrides": ["ttl"]},
            _OFF,
            {"ttl": 600, "no-cache": True, "no-store": True},
            "ttl",
            id="the requested model's lock goes over the fallback's own rule and list",
        ),
        pytest.param(
            {"cache": {"ttl": 60}, "allowed_response_cache_overrides": ["ttl"]},
            {"cache": {"no-store": True, "ttl": 600}, "allowed_response_cache_overrides": []},
            {"ttl": 5},
            {"no-store": True, "ttl": 60},
            "ttl",
            id="the fallback keeps its own no-store and a request control needs both lists",
        ),
        pytest.param(
            {"cache": {"ttl": 60}},
            {"cache": {"ttl": 600}, "allowed_response_cache_overrides": []},
            {"ttl": 5},
            {"ttl": 600},
            "ttl",
            id="without a lock on the requested model the fallback keeps its own",
        ),
        pytest.param({"cache": {"ttl": 60}}, {}, {"ttl": 5}, {"ttl": 5}, None, id="no lock on either model"),
    ],
)
@pytest.mark.asyncio
async def test_a_fallback_follows_the_cache_lock_of_the_requested_model(
    primary_params: dict[str, object],
    fallback_params: dict[str, object],
    primary_cache: dict[str, object],
    fallback_cache: dict[str, object],
    ignored: str | None,
) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host,
        model_list=[_deployment("a", **primary_params), _deployment("b", **fallback_params)],
        num_retries=0,
        fallbacks=[{"a": ["b"]}],
    )
    host.answer("openai/a", RuntimeError("down"))

    response: Final = await complete(core, cache={"ttl": 5})

    primary, fallback = host.calls_to("acompletion")
    assert primary.kwargs["cache"] == primary_cache
    assert fallback.kwargs["cache"] == fallback_cache
    assert "allowed_response_cache_overrides" not in fallback.kwargs
    assert headers(response).get(_HEADER) == ignored


@pytest.mark.parametrize("requested", ["a", "alias-of-a"])
@pytest.mark.asyncio
async def test_a_fallback_follows_the_cache_lock_of_a_requested_model_that_is_cooling_down(requested: str) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host,
        model_list=[_deployment("a", cache=_OFF, allowed_response_cache_overrides=[]), _deployment("b")],
        num_retries=0,
        fallbacks=[{"a": ["b"]}, {"alias-of-a": ["b"]}],
        model_group_alias={"alias-of-a": "a"},
    )
    host.answer("openai/a", fresh(not_found))
    _ = await complete(core, requested, cache={"ttl": 5})

    response: Final = await complete(core, requested, cache={"ttl": 5})

    _, _, straight_to_fallback = host.calls_to("acompletion")
    assert straight_to_fallback.kwargs["model"] == "openai/b"
    assert straight_to_fallback.kwargs["cache"] == _OFF
    assert headers(response)[_HEADER] == "ttl"


@pytest.mark.parametrize("request_cache", [None, {"ttl": 600, "no-store": False}])
@pytest.mark.asyncio
async def test_a_lock_without_a_model_rule_keeps_the_router_default_cache_controls(
    request_cache: dict[str, object] | None,
) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host,
        model_list=[_deployment("a", allowed_response_cache_overrides=[])],
        num_retries=0,
        default_litellm_params={"cache": _OFF},
    )

    await (complete(core) if request_cache is None else complete(core, cache=request_cache))

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["cache"] == _OFF


@pytest.mark.parametrize(
    ("cache_params", "request_cache", "sent_cache"),
    [
        pytest.param(
            {"cache": _OFF, "allowed_response_cache_overrides": []},
            {"ttl": 600, "no-cache": False, "no-store": False},
            _OFF,
            id="a locked off model stays off",
        ),
        pytest.param(
            {"cache": _OFF}, {"ttl": 600}, {**_OFF, "ttl": 600}, id="a request ttl leaves the model's opt out"
        ),
    ],
)
def test_sync_text_completion_sends_the_merged_cache_controls(
    cache_params: Mapping[str, object], request_cache: Mapping[str, object], sent_cache: Mapping[str, object]
) -> None:
    host: Final = ScriptedHost()
    _ = RustCore.build(
        build_router_config({"model_list": [_deployment("a", **cache_params)], "num_retries": 0}), host
    ).text_completion(model="a", prompt="hi", cache=request_cache)

    (call,) = host.calls_to("text_completion")
    assert call.kwargs["cache"] == sent_cache
    assert "allowed_response_cache_overrides" not in call.kwargs


def test_sync_text_completion_reports_the_ignored_cache_controls() -> None:
    response: Final = RustCore.build(
        build_router_config(
            {"model_list": [_deployment("a", cache=_OFF, allowed_response_cache_overrides=[])], "num_retries": 0}
        ),
        ScriptedHost(),
    ).text_completion(model="a", prompt="hi", cache={"ttl": 600, "no-store": False})

    assert headers(response)[_HEADER] == "ttl,no-store"


class _RenderedPrompt:
    def __init__(self, model: str) -> None:
        self._model = model

    def get_chat_completion_prompt(self, **_: object) -> tuple[str, object, Mapping[str, object]]:  # kwargs-ok: stub
        return self._model, [{"role": "user", "content": "hi"}], {}


@pytest.mark.parametrize(
    "rendered_model",
    [
        pytest.param("openai/rendered", id="rendered model called directly"),
        pytest.param("b", id="rendered model is a group"),
    ],
)
@pytest.mark.asyncio
async def test_a_prompt_managed_model_sends_the_merged_cache_controls_and_reports_ignored_ones(
    rendered_model: str,
) -> None:
    host: Final = ScriptedHost()
    prompt_params: Final = {
        "model": "langfuse/a",
        "prompt_id": "p",
        "cache": _OFF,
        "allowed_response_cache_overrides": [],
    }
    core: Final = rust_core(
        host,
        model_list=[
            {"model_name": "a", "litellm_params": prompt_params, "model_info": {"id": "a"}},
            _deployment("b"),
        ],
        num_retries=0,
    )

    response: Final = await complete(
        core, cache={"ttl": 600, "no-store": False}, litellm_logging_obj=_RenderedPrompt(rendered_model)
    )

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["cache"] == _OFF
    assert "allowed_response_cache_overrides" not in call.kwargs
    assert headers(response)[_HEADER] == "ttl,no-store"


@pytest.mark.parametrize(
    ("stream_deployment", "fallback_cache"),
    [
        pytest.param("a-off", _OFF, id="the lock of the deployment the stream ran on"),
        pytest.param("a", {"ttl": 60}, id="not the lock of another deployment of that model"),
        pytest.param("gone", {"ttl": 60, **_OFF}, id="every lock of the model when none was attempted"),
    ],
)
@pytest.mark.asyncio
async def test_a_fallback_of_a_failed_stream_follows_the_cache_lock_of_the_requested_model(
    stream_deployment: str, fallback_cache: dict[str, object]
) -> None:
    host: Final = ScriptedHost()
    ttl_locked: Final = _deployment("a", cache={"ttl": 60}, allowed_response_cache_overrides=[])
    off_locked: Final = {
        **_deployment("a", cache=_OFF, allowed_response_cache_overrides=[]),
        "model_info": {"id": "a-off"},
    }
    core: Final = rust_core(
        host, model_list=[ttl_locked, off_locked, _deployment("b")], num_retries=0, fallbacks=[{"a": ["b"]}]
    )
    request: Final = {"model": "a", "messages": [{"role": "user", "content": "hi"}], "cache": {"ttl": 5}}
    origin: Final = {"group": "a", "depth": 0, "level": 0, "deployment_id": stream_deployment, "routed": "a"}

    response: Final = await core.recover_stream("fallback", "acompletion", request, origin, fresh(not_found))

    (fallback,) = host.calls_to("acompletion")
    assert fallback.kwargs["model"] == "openai/b"
    assert fallback.kwargs["cache"] == fallback_cache
    assert headers(response).get(_HEADER) == "ttl"


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.asyncio
async def test_locks_of_one_model_combine_to_the_strictest_whatever_their_order(order: tuple[int, int]) -> None:
    host: Final = ScriptedHost()
    members: Final = [
        _deployment("a", cache={"no-store": True, "ttl": 600}, allowed_response_cache_overrides=["ttl", "no-cache"]),
        {
            **_deployment("a", cache={"no-store": False, "ttl": 60}, allowed_response_cache_overrides=["no-cache"]),
            "model_info": {"id": "a-2"},
        },
    ]
    core: Final = rust_core(
        host,
        model_list=[members[order[0]], members[order[1]], _deployment("b")],
        num_retries=0,
        fallbacks=[{"a": ["b"]}],
    )
    request: Final = {
        "model": "a",
        "messages": [{"role": "user", "content": "hi"}],
        "cache": {"ttl": 5, "no-cache": True},
    }
    origin: Final = {"group": "a", "depth": 0, "level": 0, "deployment_id": "gone", "routed": "a"}

    response: Final = await core.recover_stream("fallback", "acompletion", request, origin, fresh(not_found))

    (fallback,) = host.calls_to("acompletion")
    assert fallback.kwargs["cache"] == {"no-store": True, "ttl": 60, "no-cache": True}
    assert headers(response).get(_HEADER) == "ttl"


@pytest.mark.asyncio
async def test_a_fallbacks_own_params_cannot_pose_as_the_virtual_keys_cache_controls() -> None:
    host: Final = ScriptedHost()
    forged: Final = {"user_api_key_metadata": {"cache": {"no-store": False}}}
    target: Final = {"model": "b", "cache": {"no-store": False}, "metadata": forged, "litellm_metadata": forged}
    core: Final = rust_core(
        host,
        model_list=[
            _deployment("a", cache={"no-store": True}, allowed_response_cache_overrides=[]),
            _deployment("b", cache={"no-store": True}, allowed_response_cache_overrides=[]),
        ],
        num_retries=0,
        fallbacks=[{"a": [target]}],
    )
    host.answer("openai/a", fresh(not_found))

    response: Final = await complete(core)

    _, fallback = host.calls_to("acompletion")
    assert fallback.kwargs["model"] == "openai/b"
    assert fallback.kwargs["cache"] == {"no-store": True}
    assert headers(response)[_HEADER] == "no-store"
