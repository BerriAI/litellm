import hashlib
import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import HTTP
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

import httpx
import pytest
from integration._support import codex_vendor, responses_vendor
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.forward_proxy import tunnelling_forward_proxy
from integration._support.process import OwnedState, owned_proxy
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

_API: Final = "/backend-api"
_MODELS: Final = f"{_API}/codex/models"
_RESPONSES: Final = f"{_API}/codex/responses"
_TRANSCRIBE: Final = f"{_API}/transcribe"
_VOICE_CALL: Final = f"{_API}/wham/realtime/calls"
_VOICES: Final = f"{_API}/settings/voices"
_ACCOUNTS: Final = f"{_API}/wham/accounts/check"
_ANALYTICS: Final = f"{_API}/codex/analytics-events/events"
_CODEX_OTHER: Final = f"{_API}/codex/usage"
_CATALOG: Final = {"models": [{"slug": "subscription-model"}]}
_TRANSCRIPT: Final = {"text": "Please add a test for dictation."}
_AUDIO: Final = b"\x1a\x45\xdf\xa3\x80\x00\xff"
_TYPE: Final = "audio/webm;codecs=opus"
_VOICE_QUERY: Final = MappingProxyType({"intent": "quicksilver", "architecture": "avas"})
_VOICE_HEADERS: Final = MappingProxyType(
    {
        "openai-alpha": "quicksilver=v2",
        "chatgpt-account-id": "account-desktop",
        "originator": "codex_desktop",
        "session-id": "desktop-session",
        "thread-id": "desktop-thread",
        "voice-session-id": "desktop-voice",
        "x-codex-turn-metadata": '{"turn_id":"desktop-turn"}',
    }
)
_VOICE_MODEL: Final = "gpt-live-1.1-codex"
_VOICE_BODY: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"sdp": "v=0\r\ns=offer\r\n", "session": {"model": _VOICE_MODEL}}
)
_VOICE_ANSWER: Final = {"sdp": "v=0\r\ns=answer\r\n"}
_VOICE_OPTIONS: Final = {"voices": [{"id": "test-voice"}]}
_ACCOUNT_REPLY: Final = {"accounts": {"test-workspace": {"account_id": "test-workspace"}}}
_EVENT: Final = {"events": [{"event_name": "desktop-test"}]}
_USAGE: Final = {"usage": {"requests": 1}}
_WEBVIEW_REPLIES: Final = MappingProxyType(
    {
        _TRANSCRIBE: Reply(body=json.dumps(_TRANSCRIPT).encode()),
        _VOICE_CALL: Reply(status=201, body=json.dumps(_VOICE_ANSWER).encode()),
        _VOICES: Reply(body=json.dumps(_VOICE_OPTIONS).encode()),
        _ACCOUNTS: Reply(body=json.dumps(_ACCOUNT_REPLY).encode()),
        _ANALYTICS: Reply(status=204, body=b""),
        _CODEX_OTHER: Reply(body=json.dumps(_USAGE).encode()),
    }
)
_CODEX_VENDOR: Final = codex_vendor.CodexVendor()


def _chatgpt(request: Request) -> Reply:
    path: Final = urlsplit(request.target).path
    if path == _MODELS:
        return Reply(body=json.dumps(_CATALOG).encode(), headers=MappingProxyType({"etag": '"codex-catalog"'}))
    if path == _RESPONSES:
        return _CODEX_VENDOR.respond(request)
    return _WEBVIEW_REPLIES.get(path, Reply(status=404, body=b'{"error":"unexpected ChatGPT path"}'))


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    wire: Wire
    key: str
    user: str


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("codex-backend-api")
    cert, key_file = write_self_signed_cert(directory, ("chatgpt.com",))
    with wire_server(_chatgpt, tls=server_context(cert, key_file)) as wire, gateway_from_environment() as base:
        port: Final = urlsplit(wire.url).port
        assert port is not None
        with (
            tunnelling_forward_proxy(port) as tunnel,
            owned_proxy(
                base,
                directory,
                {
                    "HTTPS_PROXY": tunnel.url,
                    "NO_PROXY": "127.0.0.1,localhost",
                    "AIOHTTP_TRUST_ENV": "True",
                    "SSL_VERIFY": str(cert),
                },
                config=codex_vendor.proxy_config(directory, probe=False),
                workers=2,
                state=OwnedState.PRIVATE,
            ) as proxy,
            proxy.scenario() as scenario,
        ):
            user: Final = scenario.user()
            yield _Rig(proxy, wire, scenario.key(user_id=user), user)


def _bearer(token: str) -> Mapping[str, str]:
    return MappingProxyType({"authorization": f"Bearer {token}", "chatgpt-account-id": "account-desktop"})


def _desktop_headers(rig: _Rig, token: str, *, key: str | None = None) -> Mapping[str, str]:
    return MappingProxyType({**_bearer(token), "x-litellm-api-key": key if key is not None else rig.key})


def _forwarded(rig: _Rig, method: str, path: str, token: str) -> Request:
    requests: Final = rig.wire.drain()
    assert [(call.method, urlsplit(call.target).path) for call in requests] == [(method, path)], requests
    (call,) = requests
    assert call.headers["host"] == "chatgpt.com", call.headers
    assert call.headers["authorization"] == f"Bearer {token}", call.headers
    assert call.headers["chatgpt-account-id"] == "account-desktop", call.headers
    assert "x-litellm-api-key" not in call.headers, call.headers
    return call


@pytest.fixture
def bound_bearer(rig: _Rig) -> str:
    return _bind_bearer(rig)


def _bind_bearer(rig: _Rig, *, key: str | None = None) -> str:
    rig.wire.drain()
    token: Final = f"synthetic-chatgpt-{uuid.uuid4().hex}"
    response: Final = rig.gateway.client.get(
        _MODELS, params={"client_version": "0.171.0"}, headers=_desktop_headers(rig, token, key=key)
    )
    assert response.status_code == 200, response.text
    _ = _forwarded(rig, "GET", _MODELS, token)
    return token


def _dictation(rig: _Rig, bearer: str, language: str | None = None) -> httpx.Response:
    return rig.gateway.client.post(
        _TRANSCRIBE,
        headers=_bearer(bearer),
        files={"file": ("codex.webm", _AUDIO, _TYPE)},
        data={} if language is None else {"language": language},
    )


@pytest.mark.parametrize("language", (None, "en"), ids=("no-language", "with-language"))
def test_dictation_forwards_audio_and_optional_language(rig: _Rig, bound_bearer: str, language: str | None) -> None:
    response: Final = _dictation(rig, bound_bearer, language)
    assert response.status_code == 200, response.text
    assert response.json() == _TRANSCRIPT
    call: Final = _forwarded(rig, "POST", _TRANSCRIBE, bound_bearer)
    envelope: Final = f"Content-Type: {call.headers['content-type']}\r\n\r\n".encode() + call.body
    multipart: Final = BytesParser(policy=HTTP).parsebytes(envelope)
    assert multipart.is_multipart(), call.headers
    assert sorted(
        (
            part.get_param("name", header="content-disposition"),
            part.get_filename(),
            part.get_content_type(),
            part.get_param("codecs"),
            part.get_payload(decode=True),
        )
        for part in multipart.iter_parts()
    ) == [
        ("file", "codex.webm", "audio/webm", "opus", _AUDIO),
        *(() if language is None else (("language", None, "text/plain", None, language.encode()),)),
    ]


def test_voice_call_forwards_webrtc_json_query_and_desktop_headers(rig: _Rig, bound_bearer: str) -> None:
    response: Final = rig.gateway.client.post(
        _VOICE_CALL,
        headers={**_bearer(bound_bearer), **_VOICE_HEADERS},
        params=_VOICE_QUERY,
        json=dict(_VOICE_BODY),
    )
    assert response.status_code == 201, response.text
    assert response.json() == _VOICE_ANSWER
    call: Final = _forwarded(rig, "POST", _VOICE_CALL, bound_bearer)
    assert dict(httpx.QueryParams(urlsplit(call.target).query)) == _VOICE_QUERY, call.target
    assert {name: call.headers.get(name) for name in _VOICE_HEADERS} == _VOICE_HEADERS, call.headers
    assert responses_vendor.JSON_OBJECT.validate_json(call.body) == _VOICE_BODY


@pytest.mark.parametrize(
    ("path", "expected"),
    ((_VOICES, _VOICE_OPTIONS), (_ACCOUNTS, _ACCOUNT_REPLY), (_CODEX_OTHER, _USAGE)),
    ids=("voice-picker", "workspace-check", "other-codex-path"),
)
def test_webview_get_relays_chatgpt_response(
    rig: _Rig, bound_bearer: str, path: str, expected: Mapping[str, JsonValue]
) -> None:
    response: Final = rig.gateway.client.get(path, headers=_bearer(bound_bearer))
    assert response.status_code == 200, response.text
    assert response.json() == expected
    _ = _forwarded(rig, "GET", path, bound_bearer)


def test_codex_analytics_is_forwarded_as_webview_traffic(rig: _Rig, bound_bearer: str) -> None:
    response: Final = rig.gateway.client.post(_ANALYTICS, headers=_bearer(bound_bearer), json=_EVENT)
    assert response.status_code == 204, response.text
    assert response.content == b""
    call: Final = _forwarded(rig, "POST", _ANALYTICS, bound_bearer)
    assert responses_vendor.JSON_OBJECT.validate_json(call.body) == _EVENT


@pytest.mark.parametrize(
    ("method", "path"),
    (
        ("POST", _TRANSCRIBE),
        ("POST", _VOICE_CALL),
        ("GET", _VOICES),
        ("GET", _ACCOUNTS),
        ("POST", _ANALYTICS),
        ("GET", _CODEX_OTHER),
    ),
    ids=("dictation", "voice-call", "voice-picker", "workspace-check", "analytics", "other-codex-path"),
)
def test_unbound_bearer_never_reaches_chatgpt(rig: _Rig, method: str, path: str) -> None:
    rig.wire.drain()
    bearer: Final = "synthetic-chatgpt-never-bound"
    response: Final = (
        _dictation(rig, bearer)
        if path == _TRANSCRIBE
        else rig.gateway.client.request(method, path, headers=_bearer(bearer))
    )
    assert rig.wire.drain() == ()
    assert response.status_code == 401, response.text


def test_dictation_usage_is_attributed_to_the_bound_virtual_key(rig: _Rig, bound_bearer: str) -> None:
    response: Final = _dictation(rig, bound_bearer)
    assert response.status_code == 200, response.text
    _ = _forwarded(rig, "POST", _TRANSCRIBE, bound_bearer)
    call_id: Final = response.headers["x-litellm-call-id"]
    (row,) = eventually(
        lambda: rig.gateway.rows('SELECT api_key, "user" FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (call_id,)),
        lambda rows: len(rows) == 1,
        seconds=70,
    )
    assert row == {"api_key": hashlib.sha256(rig.key.encode()).hexdigest(), "user": rig.user}


def test_bound_bearer_cannot_use_an_exhausted_key(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        key: Final = scenario.key(user_id=rig.user, max_budget=1.0)
        token: Final = _bind_bearer(rig, key=key)
        rig.gateway.post("/key/update", {"key": key, "max_budget": 0.01, "spend": 1.0})

        denied: Final = _dictation(rig, token)
        assert denied.status_code == 422, denied.text
        assert "Budget has been exceeded!" in denied.text
        assert rig.wire.drain() == ()


def test_native_and_bound_bearer_requests_share_the_keys_rate_limit(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        token: Final = _bind_bearer(rig, key=scenario.key(user_id=rig.user, rpm_limit=2))
        accepted: Final = _dictation(rig, token)
        assert accepted.status_code == 200, accepted.text
        _ = _forwarded(rig, "POST", _TRANSCRIBE, token)

        denied: Final = _dictation(rig, token)
        assert denied.status_code == 429, denied.text
        assert rig.wire.drain() == ()


def test_bound_requests_obey_the_key_owners_request_limit(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        owner: Final = scenario.user(rpm_limit=2)
        token: Final = _bind_bearer(rig, key=scenario.key(user_id=owner))
        accepted: Final = _dictation(rig, token)
        assert accepted.status_code == 200, accepted.text
        _ = _forwarded(rig, "POST", _TRANSCRIBE, token)

        denied: Final = _dictation(rig, token)
        assert denied.status_code == 429, denied.text
        assert rig.wire.drain() == ()


def test_bound_voice_call_obeys_the_keys_session_model_budget(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        key: Final = scenario.key(
            user_id=rig.user, model_max_budget={_VOICE_MODEL: {"max_budget": 0, "budget_duration": "1d"}}
        )
        token: Final = _bind_bearer(rig, key=key)

        denied: Final = rig.gateway.client.post(_VOICE_CALL, headers=_bearer(token), json=dict(_VOICE_BODY))
        assert denied.status_code == 422, denied.text
        assert f"exceeded budget for model={_VOICE_MODEL}" in denied.text
        assert rig.wire.drain() == ()


def test_bound_voice_call_keeps_the_client_body_after_model_alias_resolution(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        key: Final = scenario.key(
            user_id=rig.user, router_settings={"model_group_alias": {_VOICE_MODEL: "configured-voice-model"}}
        )
        token: Final = _bind_bearer(rig, key=key)

        response: Final = rig.gateway.client.post(_VOICE_CALL, headers=_bearer(token), json=dict(_VOICE_BODY))
        assert response.status_code == 201, response.text
        call: Final = _forwarded(rig, "POST", _VOICE_CALL, token)
        assert responses_vendor.JSON_OBJECT.validate_json(call.body) == _VOICE_BODY


def test_bound_voice_call_obeys_its_session_models_request_limit(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        token: Final = _bind_bearer(rig, key=scenario.key(user_id=rig.user, model_rpm_limit={_VOICE_MODEL: 1}))
        accepted: Final = rig.gateway.client.post(_VOICE_CALL, headers=_bearer(token), json=dict(_VOICE_BODY))
        assert accepted.status_code == 201, accepted.text
        forwarded: Final = _forwarded(rig, "POST", _VOICE_CALL, token)
        assert responses_vendor.JSON_OBJECT.validate_json(forwarded.body) == _VOICE_BODY

        denied: Final = rig.gateway.client.post(_VOICE_CALL, headers=_bearer(token), json=dict(_VOICE_BODY))
        assert denied.status_code == 429, denied.text
        assert rig.wire.drain() == ()


def test_native_codex_models_keeps_the_existing_catalog_and_two_header_auth(rig: _Rig) -> None:
    rig.wire.drain()
    token: Final = "synthetic-chatgpt-native"
    response: Final = rig.gateway.client.get(
        _MODELS, params={"client_version": "0.171.0"}, headers=_desktop_headers(rig, token)
    )
    assert response.status_code == 200, response.text
    catalog: Final = responses_vendor.JSON_OBJECT.validate_json(response.content)
    models: Final = catalog["models"]
    assert isinstance(models, list), response.text
    assert all(entry in models for entry in _CATALOG["models"]), response.text
    assert response.headers["etag"]
    upstream: Final = _forwarded(rig, "GET", _MODELS, token)
    assert urlsplit(upstream.target).query == "client_version=0.171.0"
    bearer_only: Final = rig.gateway.client.get(_MODELS, headers=_bearer(token))
    assert 400 <= bearer_only.status_code < 500, bearer_only.text
    assert rig.wire.drain() == ()


def test_native_codex_responses_keeps_the_existing_sse_and_two_header_auth(rig: _Rig) -> None:
    rig.wire.drain()
    token: Final = "synthetic-chatgpt-native"
    marker: Final = uuid.uuid4().hex
    body: Final = {
        "model": "subscription-model",
        "input": [{"type": "message", "role": "user", "content": f"Say marker-{marker}"}],
        "stream": True,
    }
    response: Final = rig.gateway.client.post(_RESPONSES, headers=_desktop_headers(rig, token), json=body)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream"), response.headers
    assert responses_vendor.answer(marker) in response.text, response.text
    assert "response.completed" in response.text, response.text
    upstream: Final = _forwarded(rig, "POST", _RESPONSES, token)
    assert responses_vendor.JSON_OBJECT.validate_json(upstream.body) == body
    bearer_only: Final = rig.gateway.client.post(_RESPONSES, headers=_bearer(token), json=body)
    assert 400 <= bearer_only.status_code < 500, bearer_only.text
    assert rig.wire.drain() == ()
