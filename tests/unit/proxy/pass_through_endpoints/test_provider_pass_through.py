import asyncio
import json
import logging
from dataclasses import replace
from typing import Final

import httpx
import pytest
import respx
from fastapi import Depends, FastAPI, Request, Response

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.requested_model import MAX_LOGGED_MODELS
from litellm.proxy.common_utils.http_parsing_utils import read_request_body
from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
from litellm.proxy.pass_through_endpoints.provider_pass_through import (
    BuiltRequest,
    InBody,
    IncomingRequest,
    ProviderPassThrough,
    Refused,
    check_and_send,
    url_under,
)
from litellm.types.utils import LlmProviders

_UPSTREAM: Final = "https://provider.example.com/base"


def _build(incoming: IncomingRequest) -> BuiltRequest:
    return BuiltRequest(
        url=url_under(_UPSTREAM, incoming.endpoint), headers={"x-provider-key": f"{incoming.api_key}"}, stream=False
    )


_ENTRY: Final = ProviderPassThrough(
    provider=LlmProviders.MISTRAL, models=(InBody("model"), InBody("candidates.*.model")), build=_build, bills=()
)


class _Rewrites(CustomLogger):
    def __init__(self, changes: dict[str, object]) -> None:
        super().__init__()
        self.changes: Final = changes

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        return {**data, **self.changes}


class _RenamesInPlace(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        data["candidates"][0]["model"] = "other"
        return data


async def _send(
    monkeypatch: pytest.MonkeyPatch,
    body: dict[str, object] | None,
    hook: CustomLogger,
    entry: ProviderPassThrough = _ENTRY,
    method: str = "POST",
    form: list[tuple[str, tuple[None, str]]] | None = None,
) -> httpx.Response:
    monkeypatch.setenv("MISTRAL_API_KEY", "<API_KEY>")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    app: Final = FastAPI()

    async def authenticated(request: Request) -> UserAPIKeyAuth:
        await read_request_body(request)
        return UserAPIKeyAuth(models=["listed"])

    @app.api_route("/mistral/{endpoint:path}", methods=["GET", "POST"])
    async def route(
        endpoint: str, request: Request, fastapi_response: Response, caller: UserAPIKeyAuth = Depends(authenticated)
    ) -> object:
        return await check_and_send(entry, endpoint, PassthroughEndpointRouter(), request, fastapi_response, caller)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
        response: Final = await client.request(method, "/mistral/v1/chat?a=b", json=body, files=form)
    for _ in range(100):
        await asyncio.sleep(0)
    return response


def _logged_models(caplog: pytest.LogCaptureFixture) -> list[str]:
    messages: Final = (record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING)
    return [message.split("models=")[1].split(" key_alias")[0] for message in messages if "names a model" in message]


async def test_sends_what_the_provider_built_and_relays_the_reply(
    monkeypatch: pytest.MonkeyPatch, httpx_transport: None, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(f"{_UPSTREAM}/v1/chat").respond(status_code=418, json={"id": "reply"})

    response: Final = await _send(monkeypatch, {"model": "listed", "n": 1}, _Rewrites({}))

    sent: Final = upstream.calls.last.request
    assert (response.status_code, response.json()) == (418, {"id": "reply"})
    assert json.loads(sent.content) == {"model": "listed", "n": 1}
    assert (sent.headers["x-provider-key"], sent.url.query) == ("<API_KEY>", b"a=b")


@pytest.mark.parametrize(
    ("body", "changes", "logged"),
    [
        ({"model": "listed"}, {"model": "other"}, ['["other"]']),
        ({"model": "listed"}, {"candidates": [{"model": "other"}, {"model": "listed"}]}, ['["other"]']),
        ({"model": "listed"}, {"model": "other", "candidates": [{"model": "third"}]}, ['["other", "third"]']),
        ({"model": "listed"}, {"model": "mistral/listed"}, ['["mistral/listed"]']),
        ({"model": "other"}, {}, []),
        ({"model": "other"}, {"candidates": [{"model": "listed"}]}, []),
        ({"model": "listed"}, {"unrelated": "other"}, []),
        ({"model": "listed", "candidates": [{"model": "other"}]}, {}, ['["other"]']),
        ({"model": "listed, listed"}, {}, []),
        (
            {"model": "listed", "candidates": [{"model": f"m{i:02}"} for i in range(MAX_LOGGED_MODELS + 1)]},
            {},
            [json.dumps([f"m{i:02}" for i in range(MAX_LOGGED_MODELS)])],
        ),
    ],
    ids=[
        "changed",
        "added-in-a-list",
        "two-places",
        "new-spelling",
        "auth-already-decided",
        "added-and-listed",
        "not-a-model-field",
        "auth-does-not-read-it",
        "several-in-one-string",
        "too-many",
    ],
)
async def test_logs_a_model_that_auth_did_not_read_and_the_caller_does_not_list(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
    body: dict[str, object],
    changes: dict[str, object],
    logged: list[str],
) -> None:
    upstream: Final = respx_mock.post(f"{_UPSTREAM}/v1/chat").respond(json={})

    response: Final = await _send(monkeypatch, body, _Rewrites(changes))

    assert (response.status_code, json.loads(upstream.calls.last.request.content)) == (200, {**body, **changes})
    assert _logged_models(caplog) == logged


async def test_a_hook_that_edits_the_body_in_place_is_still_logged(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    respx_mock.post(f"{_UPSTREAM}/v1/chat").respond(json={})

    await _send(monkeypatch, {"model": "listed", "candidates": [{"model": "listed"}]}, _RenamesInPlace())

    assert _logged_models(caplog) == ['["other"]']


async def test_reads_every_value_of_a_repeated_form_field_and_no_field_the_form_does_not_send(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    upstream: Final = respx_mock.post(f"{_UPSTREAM}/v1/chat").respond(json={})
    form: Final = [("model", (None, "first")), ("model", (None, "listed"))]

    await _send(monkeypatch, None, _Rewrites({"model": "hook"}), form=form)

    sent: Final = upstream.calls.last.request.content
    assert (b"first" in sent, b"listed" in sent, b"hook" in sent) == (True, True, False)
    assert _logged_models(caplog) == ['["first"]']


async def test_a_body_that_is_not_sent_logs_nothing(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    upstream: Final = respx_mock.get(f"{_UPSTREAM}/v1/chat").respond(json={})

    await _send(monkeypatch, None, _Rewrites({"model": "other"}), method="GET")

    assert upstream.calls.last.request.content == b""
    assert _logged_models(caplog) == []


@pytest.mark.parametrize("stream", [True, False])
async def test_a_stream_is_relayed_without_waiting_for_its_length(
    monkeypatch: pytest.MonkeyPatch, httpx_transport: None, respx_mock: respx.MockRouter, stream: bool
) -> None:
    respx_mock.post(f"{_UPSTREAM}/v1/chat").respond(json={})
    entry: Final = replace(_ENTRY, build=lambda incoming: replace(_build(incoming), stream=stream))

    response: Final = await _send(monkeypatch, {"model": "listed"}, _Rewrites({}), entry)

    assert ("content-length" in response.headers) is not stream


async def test_logs_name_the_entrys_provider(
    monkeypatch: pytest.MonkeyPatch, httpx_transport: None, respx_mock: respx.MockRouter
) -> None:
    names: Final = asyncio.Queue[object]()

    class Logs(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            names.put_nowait(kwargs.get("custom_llm_provider"))

    respx_mock.post(f"{_UPSTREAM}/v1/chat").respond(json={})
    monkeypatch.setattr(litellm, "_async_success_callback", [Logs()])

    await _send(monkeypatch, {"model": "listed"}, _Rewrites({}))

    assert await asyncio.wait_for(names.get(), timeout=20) == "mistral"


def test_neither_request_prints_the_providers_key() -> None:
    incoming: Final = IncomingRequest(endpoint="v1/chat", api_key="<API_KEY>", body={})

    assert "<API_KEY>" not in repr((incoming, _build(incoming)))


async def test_a_provider_can_refuse_a_request_for_what_its_body_says(
    monkeypatch: pytest.MonkeyPatch, httpx_transport: None, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(f"{_UPSTREAM}/v1/chat").respond(json={})
    entry: Final = replace(
        _ENTRY,
        build=lambda incoming: Refused(422, "too many") if incoming.body.get("n") == 2 else _build(incoming),
    )

    sent: Final = await _send(monkeypatch, {"model": "listed", "n": 1}, _Rewrites({}), entry)
    refused: Final = await _send(monkeypatch, {"model": "listed", "n": 2}, _Rewrites({}), entry)

    assert (sent.status_code, refused.status_code, refused.json()) == (200, 422, {"detail": "too many"})
    assert upstream.call_count == 1


@pytest.mark.parametrize(
    ("base", "endpoint", "url"),
    [
        ("https://p.example.com", "v1/chat", "https://p.example.com/v1/chat"),
        ("https://p.example.com", "/v1/chat/", "https://p.example.com/v1/chat/"),
        ("https://p.example.com/base/", "v1/chat", "https://p.example.com/base/v1/chat"),
        ("https://p.example.com/base", "../../v1/chat", "https://p.example.com/base/"),
        ("https://p.example.com/base", "v1/chat?x=1", "https://p.example.com/base/v1/chat"),
    ],
)
def test_url_under_stays_under_the_base_path(base: str, endpoint: str, url: str) -> None:
    assert str(url_under(base, endpoint)) == url
