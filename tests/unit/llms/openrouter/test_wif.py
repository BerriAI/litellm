import asyncio
import json
import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs
from uuid import uuid4

import google.auth
import httpx
import pytest
import responses
import respx
from google.oauth2.credentials import Credentials

import litellm
from litellm.llms.base_llm.auth.token_exchange import JwtBearerTokenExchangeEngine
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.openrouter.wif import get_openrouter_wif_token

_BASE: Final = "https://openrouter.ai/api/v1"
_EXCHANGE: Final = f"{_BASE}/oauth/token"
_CHAT: Final = f"{_BASE}/chat/completions"
_MODEL: Final = "openrouter/auto"
_POLICY: Final = "OPENROUTER_FEDERATION_POLICY_ID"
_REF: Final = "OPENROUTER_IDENTITY_TOKEN_REF"
_SA: Final = "OPENROUTER_GOOGLE_SERVICE_ACCOUNT"


@pytest.fixture(autouse=True)
def _clear_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (_POLICY, _REF, _SA, "OPENROUTER_API_KEY", "OR_API_KEY", "OPENROUTER_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openrouter_key", None)


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch) -> str:
    policy_id = str(uuid4())
    monkeypatch.setenv(_POLICY, policy_id)
    monkeypatch.setenv(_REF, "oidc/env/WORKLOAD_ID")
    monkeypatch.setenv("WORKLOAD_ID", "workload-subject")
    return policy_id


def _grant(token: str = "inference-access", **overrides: object) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "access_token": token,
            "token_type": "Bearer",
            "scope": "inference",
            "expires_in": 900,
            "issued_token_type": "urn:ietf:params:oauth:token-type:access_token",
            **overrides,
        },
    )


def _chat_response(stream: bool = False) -> httpx.Response:
    message = {"role": "assistant", "content": "hello"}
    body = {
        "id": "response",
        "model": _MODEL,
        "created": 1,
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop", "delta" if stream else "message": message}],
    }
    if stream:
        return httpx.Response(
            200, text=f"data: {json.dumps(body)}\n\ndata: [DONE]\n\n", headers={"content-type": "text/event-stream"}
        )
    return httpx.Response(200, json=body)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_chat_exchanges_only_the_identity_and_sends_only_the_access_token(
    policy: str, stream: bool, asynchronous: bool, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="LiteLLM")
    caller = threading.get_ident()

    def exchange(request: httpx.Request) -> httpx.Response:
        if asynchronous:
            assert threading.get_ident() != caller
        return _grant()

    with respx.mock() as routes:
        grant = routes.post(_EXCHANGE).mock(side_effect=exchange)
        chat = routes.post(_CHAT).mock(return_value=_chat_response(stream))
        kwargs = dict(
            model=_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            stream=stream,
            extra_body={"provider": {"order": ["example"]}},
        )
        if asynchronous:
            client = AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport())
            try:
                result = await litellm.acompletion(**kwargs, client=client)
                chunks = [chunk async for chunk in result] if stream else [result]
            finally:
                await client.client.aclose()
        else:
            result = litellm.completion(**kwargs)
            chunks = list(result) if stream else [result]
    assert chunks[-1].choices[0].finish_reason == "stop"
    if stream:
        assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "hello"
    else:
        assert chunks[0].choices[0].message.content == "hello"
    (exchange_call,) = grant.calls
    assert exchange_call.request.headers["content-type"] == "application/x-www-form-urlencoded"
    assert parse_qs(exchange_call.request.content.decode()) == {
        "grant_type": ["urn:ietf:params:oauth:grant-type:token-exchange"],
        "subject_token_type": ["urn:ietf:params:oauth:token-type:jwt"],
        "subject_token": ["workload-subject"],
        "federation_policy_id": [policy],
        "scope": ["inference"],
    }
    (completion,) = chat.calls
    assert completion.request.headers.get_list("Authorization") == ["Bearer " + "inference-access"]
    assert json.loads(completion.request.content)["provider"] == {"order": ["example"]}
    for sensitive in ("workload-subject", "inference-access"):
        assert sensitive not in completion.request.content.decode()
        assert sensitive not in caplog.text


def test_api_key_only_uses_existing_custom_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "configured-key")
    with respx.mock() as routes:
        chat = routes.post("https://gateway.example/v1/chat/completions").mock(return_value=_chat_response())
        litellm.completion(
            model=_MODEL, messages=[{"role": "user", "content": "hi"}], api_base="https://gateway.example/v1"
        )
    assert chat.calls.last.request.headers["Authorization"] == "Bearer " + "configured-key"


def _token(engine: JwtBearerTokenExchangeEngine) -> str:
    token = get_openrouter_wif_token(model=_MODEL, api_base=_BASE, api_key=None, headers={}, engine=engine)
    assert token is not None
    return token.get_secret_value()


async def test_cache_coalesces_and_refreshes_short_grants(policy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0
    engine = JwtBearerTokenExchangeEngine(clock=lambda: now)
    with respx.mock() as routes:
        exchange = routes.post(_EXCHANGE).mock(side_effect=[_grant("first", expires_in=8), _grant("second")])
        tokens = await asyncio.gather(*(asyncio.to_thread(_token, engine) for _ in range(8)))
        assert tokens == ["first"] * 8
        now = 3.0
        assert _token(engine) == "first"
        assert exchange.call_count == 1
        monkeypatch.setenv("WORKLOAD_ID", "rotated-subject")
        now = 7.5
        assert _token(engine) == "second"
        assert parse_qs(exchange.calls.last.request.content.decode())["subject_token"] == ["rotated-subject"]


def test_cache_isolated_by_policy_and_identity(policy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = JwtBearerTokenExchangeEngine()
    with respx.mock() as routes:
        routes.post(_EXCHANGE).mock(side_effect=[_grant("first"), _grant("other-policy"), _grant("other-identity")])
        assert _token(engine) == "first"
        monkeypatch.setenv(_POLICY, str(uuid4()))
        assert _token(engine) == "other-policy"
        monkeypatch.setenv(_REF, "oidc/env/OTHER_ID")
        monkeypatch.setenv("OTHER_ID", "other-subject")
        assert _token(engine) == "other-identity"


@pytest.mark.parametrize("setting", [_REF, _POLICY, "OPENROUTER_API_KEY", "OR_API_KEY", _SA])
def test_incomplete_or_mixed_credentials_never_send_a_request(
    policy: str, setting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if setting in (_REF, _POLICY):
        monkeypatch.delenv(setting)
    else:
        monkeypatch.setenv(setting, "conflict")
    with respx.mock() as routes:
        with pytest.raises(litellm.AuthenticationError):
            litellm.completion(model=_MODEL, messages=[{"role": "user", "content": "hi"}])
        assert not routes.calls


@pytest.mark.parametrize(
    ("base", "headers"),
    [
        ("http://openrouter.ai/api/v1", {}),
        ("https://openrouter.ai.example/api/v1", {}),
        (_BASE, {"aUtHoRiZation": "override"}),
        (_BASE, {"Host": "elsewhere.example"}),
    ],
)
def test_refuses_untrusted_destinations_and_header_overrides(
    policy: str, base: str, headers: Mapping[str, str]
) -> None:
    with respx.mock() as routes:
        with pytest.raises(litellm.AuthenticationError):
            litellm.completion(
                model=_MODEL, messages=[{"role": "user", "content": "hi"}], api_base=base, extra_headers=headers
            )
        assert not routes.calls


@pytest.mark.parametrize(
    "invalid",
    [
        {"expires_in": 0},
        {"expires_in": -1},
        {"expires_in": 901},
        {"expires_in": None},
        {"expires_in": True},
        {"access_token": " "},
        {"access_token": "invalid\nvalue"},
        {"token_type": "Basic"},
        {"scope": "management"},
        {"issued_token_type": "refresh_token"},
    ],
)
def test_invalid_grants_never_reach_inference(policy: str, invalid: Mapping[str, object]) -> None:
    with respx.mock() as routes:
        routes.post(_EXCHANGE).mock(return_value=_grant(**invalid))
        with pytest.raises(litellm.AuthenticationError, match="Invalid token exchange response"):
            _token(JwtBearerTokenExchangeEngine())
        assert len(routes.calls) == 1


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (
            httpx.Response(400, json={"error": "invalid_grant", "error_description": "workload-subject"}),
            litellm.AuthenticationError,
        ),
        (httpx.Response(307, headers={"Location": "https://elsewhere.invalid/"}), litellm.AuthenticationError),
        (httpx.Response(429), litellm.RateLimitError),
        (httpx.Response(503), litellm.ServiceUnavailableError),
        (httpx.ReadTimeout("timeout"), litellm.ServiceUnavailableError),
    ],
)
def test_exchange_error_never_discloses_the_identity_or_retries_with_a_key(
    policy: str, response: httpx.Response | Exception, error: type[Exception], caplog: pytest.LogCaptureFixture
) -> None:
    with respx.mock() as routes:
        routes.post(_EXCHANGE).mock(side_effect=[response])
        with pytest.raises(error) as raised:
            litellm.completion(model=_MODEL, messages=[{"role": "user", "content": "hi"}], num_retries=0)
        assert len(routes.calls) == 1
    assert "workload-subject" not in str(raised.value) + caplog.text


def test_rate_limit_only_passes_the_retry_delay_to_the_router(policy: str) -> None:
    with respx.mock() as routes:
        routes.post(_EXCHANGE).mock(
            return_value=httpx.Response(429, headers={"Retry-After": "21", "Set-Cookie": "sensitive"})
        )
        with pytest.raises(litellm.RateLimitError) as raised:
            litellm.completion(model=_MODEL, messages=[{"role": "user", "content": "hi"}], num_retries=0)
    assert raised.value.headers == {"retry-after": "21"}


def test_metadata_uses_the_configured_audience(policy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    audience = "https://recipient.example/" + policy
    monkeypatch.setenv(_REF, f"oidc/google/{audience}")
    with respx.mock() as routes:
        metadata = routes.get(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity",
            params={"audience": audience},
        ).mock(return_value=httpx.Response(200, text="metadata-identity"))
        grant = routes.post(_EXCHANGE).mock(return_value=_grant())
        assert _token(JwtBearerTokenExchangeEngine()) == "inference-access"
    assert metadata.calls.last.request.headers["Metadata-Flavor"] == "Google"
    assert parse_qs(grant.calls.last.request.content.decode())["subject_token"] == ["metadata-identity"]


@responses.activate
def test_adc_subjects_are_isolated_from_each_other_and_metadata(policy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = JwtBearerTokenExchangeEngine()
    audience = f"https://recipient.example/{policy}"
    monkeypatch.setenv(_REF, f"oidc/google/{audience}")
    monkeypatch.setattr(google.auth, "default", lambda scopes: (Credentials(token="user-access"), None))
    with respx.mock() as routes:
        grant = routes.post(_EXCHANGE).mock(side_effect=[_grant("one"), _grant("two"), _grant("three")])
        for identity in ("one", "two"):
            account = f"{identity}@example.iam.gserviceaccount.com"
            monkeypatch.setenv(_SA, account)
            responses.post(
                f"https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/{account}:generateIdToken",
                json={"token": f"id-{identity}"},
                match=[responses.matchers.json_params_matcher({"audience": audience, "includeEmail": False})],
            )
            assert _token(engine) == identity
            assert parse_qs(grant.calls.last.request.content.decode())["subject_token"] == [f"id-{identity}"]
        monkeypatch.delenv(_SA)
        routes.get(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity",
            params={"audience": audience},
        ).mock(return_value=httpx.Response(200, text="machine-identity"))
        assert _token(engine) == "three"
        assert parse_qs(grant.calls.last.request.content.decode())["subject_token"] == ["machine-identity"]


async def test_router_reads_a_projected_token_file_without_a_static_key(
    policy: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "identity"
    source.write_text("projected-identity\n")
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    monkeypatch.setenv(_REF, f"oidc/file/{source}")
    router = litellm.Router(
        model_list=[{"model_name": "chat", "litellm_params": {"model": _MODEL, "api_key": None, "api_base": _BASE}}],
        num_retries=0,
    )
    client = AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport())
    try:
        with respx.mock() as routes:
            grant = routes.post(_EXCHANGE).mock(return_value=_grant())
            chat = routes.post(_CHAT).mock(return_value=_chat_response())
            result = await router.acompletion(model="chat", messages=[{"role": "user", "content": "hi"}], client=client)
    finally:
        await client.close()
    assert result.choices[0].message.content == "hello"
    assert chat.calls.last.request.headers["Authorization"] == "Bearer " + "inference-access"
    assert parse_qs(grant.calls.last.request.content.decode())["subject_token"] == ["projected-identity"]
