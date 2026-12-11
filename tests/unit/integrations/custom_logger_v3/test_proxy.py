from collections.abc import Mapping

import pytest
from fastapi import HTTPException

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger_v3.authoring import CallbackV3, hook
from litellm.integrations.custom_logger_v3.capabilities import (
    BoundCapabilities,
    CapabilityBackends,
    CapabilityHost,
    InMemoryCounterBackend,
    InMemoryKvBackend,
)
from litellm.integrations.custom_logger_v3.contract import Hook, Record, Surface
from litellm.integrations.custom_logger_v3.keys import OutputKey, RecordKey, SurfaceKey
from litellm.integrations.custom_logger_v3.manifest import OutputDecl
from litellm.integrations.custom_logger_v3.outcomes import Abort, CallFailed, Patch, Reroute
from litellm.integrations.custom_logger_v3.plan import HookPlan
from litellm.integrations.custom_logger_v3.planner import InvalidManifest, PlanSet
from litellm.integrations.custom_logger_v3.proxy import (
    run_post_call_failure,
    run_post_call_success,
    run_pre_call,
)
from litellm.integrations.custom_logger_v3.registry import Registry
from litellm.integrations.custom_logger_v3.view import View
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.utils import ProxyLogging

AUTH = UserAPIKeyAuth(api_key="test-key", team_id="team-a")
MESSAGES = SurfaceKey(Surface.request_messages)
METADATA = SurfaceKey(Surface.metadata)
PARAMS = SurfaceKey(Surface.request_params)
HEADERS = SurfaceKey(Surface.request_headers)
RESPONSE_BODY = SurfaceKey(Surface.response_body)
TICKET = OutputKey("rewriter", "ticket")


def _request() -> dict[str, object]:
    return {
        "model": "gpt",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {"tier": "free"},
        "temperature": 0.2,
        "proxy_server_request": {"headers": {"x-team": "a"}},
        "litellm_call_id": "call-1",
    }


def _registry(*callbacks: CallbackV3) -> Registry:
    every = tuple(range(len(callbacks)))
    plan = HookPlan(writer_stages=(every,))
    return Registry(
        callbacks=callbacks,
        plans=PlanSet({Hook.pre_call: plan, Hook.post_call: plan}),
        host=CapabilityHost(CapabilityBackends(counters=InMemoryCounterBackend(), kv=InMemoryKvBackend())),
    )


class Rewriter(CallbackV3):
    name = "rewriter"
    outputs = (OutputDecl("ticket", "str"),)

    @hook(
        "pre_call",
        reads=("request.params", "request.headers"),
        writes=("request.messages", "request.params", "request.headers", "metadata", "rewriter.ticket"),
    )
    def rewrite(self, view: View, caps: BoundCapabilities) -> Patch:
        params = view[PARAMS]
        assert isinstance(params, Mapping)
        return (
            Patch()
            .set(MESSAGES, [{"role": "system", "content": "be brief"}])
            .set(PARAMS, {**params, "max_tokens": 10})
            .merge(HEADERS, {"x-checked": "1"})
            .merge(METADATA, {"team": view[RecordKey(Record.key_identity)].team_id})
            .set(TICKET, "t-1")
        )

    @hook("post_call", reads=("rewriter.ticket",), writes=("response.body",))
    def stamp(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().set(RESPONSE_BODY, {"ticket": view[TICKET]})


async def test_a_pre_call_patch_becomes_a_changed_request_dict():
    request = _request()

    patched = await run_pre_call(_registry(Rewriter()), request, AUTH)

    assert patched["messages"] == [{"role": "system", "content": "be brief"}]
    assert patched["metadata"] == {"tier": "free", "team": "team-a"}
    assert (patched["temperature"], patched["max_tokens"]) == (0.2, 10)
    assert patched["proxy_server_request"] == {"headers": {"x-team": "a", "x-checked": "1"}}
    assert (patched["model"], patched["litellm_call_id"]) == ("gpt", "call-1")
    assert request == _request()


async def test_a_pre_call_output_is_readable_in_post_call_of_the_same_request():
    registry = _registry(Rewriter())
    request = await run_pre_call(registry, _request(), AUTH)

    response = await run_post_call_success(registry, request, {"id": "resp"}, AUTH)

    assert response == {"ticket": "t-1"}


class Blocks(CallbackV3):
    name = "blocks"

    @hook("pre_call", may_abort=True)
    def block(self, view: View, caps: BoundCapabilities) -> Abort:
        return Abort(status=429, message="team over budget", headers={"retry-after": "60"})


async def test_a_pre_call_abort_raises_the_proxy_http_error():
    with pytest.raises(HTTPException) as raised:
        await run_pre_call(_registry(Blocks()), _request(), AUTH)

    assert raised.value.status_code == 429
    assert raised.value.detail == {"error": "team over budget"}
    assert raised.value.headers == {"retry-after": "60"}


class Reroutes(CallbackV3):
    name = "reroutes"

    @hook("pre_call", may_abort=True, reads=())
    def route(self, view: View, caps: BoundCapabilities) -> Reroute:
        return Reroute(model="gpt-mini")


async def test_a_pre_call_reroute_changes_the_request_model():
    patched = await run_pre_call(_registry(Reroutes()), _request(), AUTH)

    assert patched["model"] == "gpt-mini"


class TranslatesErrors(CallbackV3):
    name = "translates"

    @hook("post_call", writes=("error",))
    def translate(self, view: View, caps: BoundCapabilities) -> Patch | None:
        result = view[SurfaceKey(Surface.response_body)]
        error = view[RecordKey(Record.error)]
        if result is not None or not isinstance(error, Exception):
            return None
        return Patch().set(RecordKey(Record.error), HTTPException(status_code=503, detail=f"retry later: {error}"))


async def test_a_post_call_error_patch_becomes_the_returned_http_error():
    failed = await run_post_call_failure(_registry(TranslatesErrors()), _request(), RuntimeError("upstream"), AUTH)

    assert failed is not None
    assert (failed.status_code, failed.detail) == (503, "retry later: upstream")


async def test_an_invalid_v3_configuration_fails_the_request():
    with pytest.raises(HTTPException) as raised:
        await run_pre_call(InvalidManifest(message="bad writes"), _request(), AUTH)

    assert raised.value.status_code == 500


def _planner_available() -> bool:
    try:
        from litellm.rust_bridge._rust import plan_callbacks_v3  # noqa: F401  # probes the native planner build
    except ImportError:
        return False
    return True


NEEDS_PLANNER = pytest.mark.skipif(
    not _planner_available(), reason="the native plan_callbacks_v3 binding is not built yet"
)


@NEEDS_PLANNER
async def test_proxy_pre_call_hook_runs_registered_v3_callbacks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "callbacks", [Rewriter()])
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

    patched = await proxy_logging.pre_call_hook(user_api_key_dict=AUTH, data=_request(), call_type="completion")

    assert patched is not None
    assert patched["messages"] == [{"role": "system", "content": "be brief"}]

    monkeypatch.setattr(litellm, "callbacks", [Blocks()])
    with pytest.raises(HTTPException) as raised:
        await proxy_logging.pre_call_hook(user_api_key_dict=AUTH, data=_request(), call_type="completion")
    assert raised.value.status_code == 429


@NEEDS_PLANNER
async def test_proxy_post_call_failure_hook_returns_the_v3_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "callbacks", [TranslatesErrors()])
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

    failed = await proxy_logging.post_call_failure_hook(
        request_data=_request(), original_exception=RuntimeError("upstream"), user_api_key_dict=AUTH
    )

    assert failed is not None
    assert failed.status_code == 503
