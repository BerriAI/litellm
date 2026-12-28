"""Unit tests for per-user GitHub Copilot OAuth connections (per_user_auth)."""

import asyncio
import datetime
import json
import time
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import litellm
from litellm.constants import GITHUB_COPILOT_DEFAULT_HOST, GITHUB_COPILOT_USER_SESSION_TTL_SECONDS
from litellm.exceptions import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    CallerCredentialAuthenticationError,
    CallerCredentialRateLimitError,
    ServiceUnavailableError,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.github_copilot.github_host import github_host_endpoints
from litellm.llms.github_copilot.per_user_auth import (
    _SESSION_CACHE,
    GITHUB_COPILOT_USER_SESSION_KWARG_KEY,
    GithubCopilotUserSession,
    _session_cache_key,
    aattach_github_copilot_user_session,
    acheck_copilot_seat,
    apoll_device_flow,
    aresolve_copilot_user_session,
    astart_device_flow,
    attach_github_copilot_user_session,
    evict_copilot_user_session,
    github_copilot_auth_mode,
    github_copilot_user_session_from,
    require_github_copilot_user_session,
    resolve_copilot_user_session,
    validated_copilot_api_base,
)
from litellm.types.utils import CredentialItem, ModelResponse

COPILOT_USER_URL = "https://api.github.com/copilot_internal/user"
_NOT_CONNECTED_TYPE: Final = "github_copilot_not_connected"
DEVICE_CODE_URL = "https://github.com/login/device/code"
ACCESS_TOKEN_URL = "https://github.com/login/oauth/access_token"
_GITHUB_ENDPOINTS: Final = github_host_endpoints("github.com")


def _credential(
    auth_type: str | None = "per_user_oauth",
    github_host: str | None = None,
) -> CredentialItem:
    values: Final = {} if auth_type is None else {"github_copilot_auth_type": auth_type}
    return CredentialItem(
        credential_name="copilot-cred",
        credential_values={
            **values,
            **({"github_copilot_host": github_host} if github_host is not None else {}),
        },
        credential_info={},
    )


def _user_payload(api_base="https://api.githubcopilot.com"):
    return {
        "endpoints": {"api": api_base},
    }


@contextmanager
def github_http(respond: Callable[[httpx.Request], httpx.Response]):
    """Swap both module-level HTTP clients for httpx MockTransport versions and
    collect every request, so tests assert on the real HTTP edge (URL, headers)
    while no socket is ever opened."""
    requests: list[httpx.Request] = []

    def capture(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return respond(request)

    async_client = AsyncHTTPHandler(transport=httpx.MockTransport(capture))
    sync_client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(capture)))
    with (
        patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=async_client),
        patch("litellm.llms.custom_httpx.llm_http_handler.get_async_httpx_client", return_value=async_client),
        patch("litellm.llms.custom_httpx.llm_http_handler.get_httpx_client", return_value=sync_client),
        patch.object(litellm, "module_level_client", sync_client),
    ):
        yield requests


def _user_responder(payload=None, status=200):
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == COPILOT_USER_URL:
            return httpx.Response(status, json=payload or _user_payload(), request=request)
        pytest.fail(f"unexpected request to {request.url}")

    return respond


@pytest.fixture(autouse=True)
def _clear_session_cache():
    _SESSION_CACHE.flush_cache()
    yield
    _SESSION_CACHE.flush_cache()


@pytest.fixture
def per_user_credential():
    with patch.object(litellm, "credential_list", [_credential()]):
        yield


def test_named_per_user_credential_selects_per_user_mode(per_user_credential):
    assert github_copilot_auth_mode("copilot-cred", None) is True


def test_named_shared_credential_stays_shared_even_if_kwargs_ask_for_per_user():
    with patch.object(litellm, "credential_list", [_credential(auth_type="shared")]):
        assert github_copilot_auth_mode("copilot-cred", "per_user_oauth") is False


def test_named_credential_without_flag_stays_shared():
    with patch.object(litellm, "credential_list", [_credential(auth_type=None)]):
        assert github_copilot_auth_mode("copilot-cred", None) is False


def test_per_user_kwargs_without_credential_name_raise_400():
    with pytest.raises(BadRequestError):
        github_copilot_auth_mode(None, "per_user_oauth")


def test_unknown_named_credential_falls_back_to_kwargs():
    with patch.object(litellm, "credential_list", []):
        assert github_copilot_auth_mode("missing-cred", "per_user_oauth") is True
        assert github_copilot_auth_mode("missing-cred", None) is False


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("https://api.githubcopilot.com", "https://api.githubcopilot.com"),
        ("https://api.githubcopilot.com/", "https://api.githubcopilot.com"),
        ("https://tenant.githubcopilot.com:443", "https://tenant.githubcopilot.com:443"),
        ("githubcopilot.com", "https://api.githubcopilot.com"),  # no scheme -> default
        ("http://api.githubcopilot.com", "https://api.githubcopilot.com"),  # http rejected
        ("https://evil.com", "https://api.githubcopilot.com"),
        ("https://githubcopilot.com.evil.com", "https://api.githubcopilot.com"),
        ("https://user:pw@api.githubcopilot.com", "https://api.githubcopilot.com"),
        ("https://api.githubcopilot.com:8080", "https://api.githubcopilot.com"),
        (None, "https://api.githubcopilot.com"),
        (1234, "https://api.githubcopilot.com"),
        ("https://API.GITHUBCOPILOT.COM", "https://API.GITHUBCOPILOT.COM"),
    ],
)
def test_validated_copilot_api_base(raw, expected):
    assert validated_copilot_api_base(raw, github_host_endpoints("github.com")) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "https://copilot-api.evil.ghe.com",
        "https://api.githubcopilot.com",
        "http://copilot-api.octo.ghe.com",
        "https://user@copilot-api.octo.ghe.com",
        "https://copilot-api.octo.ghe.com:8443",
    ],
)
def test_ghe_user_response_must_stay_on_its_tenant_host(raw: object) -> None:
    endpoints: Final = github_host_endpoints("octo.ghe.com")
    assert validated_copilot_api_base(raw, endpoints) == "https://copilot-api.octo.ghe.com"


def test_github_com_user_response_rejects_a_ghe_copilot_host() -> None:
    endpoints: Final = github_host_endpoints("github.com")
    assert validated_copilot_api_base("https://copilot-api.octo.ghe.com", endpoints) == "https://api.githubcopilot.com"


def test_ghe_user_lookup_uses_stored_host_not_request_kwargs():
    credential: Final = CredentialItem(
        credential_name="copilot-cred",
        credential_values={"github_copilot_auth_type": "per_user_oauth", "github_copilot_host": "octo.ghe.com"},
        credential_info={},
    )

    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.octo.ghe.com/copilot_internal/user"
        return httpx.Response(200, json=_user_payload(api_base="https://copilot-api.octo.ghe.com"), request=request)

    with patch.object(litellm, "credential_list", [credential]), github_http(respond) as requests:
        kwargs: Final = _kwargs_with_connection(github_host="octo.ghe.com")
        kwargs["github_copilot_host"] = "evil.ghe.com"
        attach_github_copilot_user_session(kwargs)

    session: Final = github_copilot_user_session_from(kwargs)
    assert session is not None and session.api_base == "https://copilot-api.octo.ghe.com"
    assert len(requests) == 1


def test_invalid_stored_host_fails_before_user_lookup():
    credential: Final = CredentialItem(
        credential_name="copilot-cred",
        credential_values={"github_copilot_auth_type": "per_user_oauth", "github_copilot_host": "https://octo.ghe.com"},
        credential_info={},
    )
    with patch.object(litellm, "credential_list", [credential]):
        with github_http(lambda request: pytest.fail(f"unexpected request to {request.url}")) as requests:
            with pytest.raises(BadRequestError):
                attach_github_copilot_user_session(_kwargs_with_connection())
    assert not requests


def test_session_repr_and_str_hide_the_token(caplog):
    session = GithubCopilotUserSession(token="secret-copilot-token", api_base="https://api.githubcopilot.com")
    assert "secret-copilot-token" not in repr(session)
    assert "secret-copilot-token" not in str(session)
    with caplog.at_level("DEBUG"):
        import logging

        logging.getLogger("litellm").debug("session: %s", session)
    assert "secret-copilot-token" not in caplog.text


def test_user_lookup_returns_github_token_and_caches_per_user():
    api_base: Final = "https://tenant.githubcopilot.com"
    with github_http(_user_responder(payload=_user_payload(api_base=api_base))) as requests:
        s1 = resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        assert len(requests) == 1
        assert str(requests[0].url) == COPILOT_USER_URL
        assert requests[0].headers["Authorization"] == "token gh-token"
        s2 = resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        assert len(requests) == 1
        assert s2.token == s1.token == "gh-token"
        assert s1.api_base == api_base
        resolve_copilot_user_session("user-b", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        assert len(requests) == 2
        resolve_copilot_user_session("user-a", "gh-token-2", "copilot-cred", _GITHUB_ENDPOINTS)
        assert len(requests) == 3


def test_cached_session_is_not_reused_after_github_token_changes():
    with github_http(_user_responder()) as requests:
        resolve_copilot_user_session("user-a", "gh-token-a", "copilot-cred", _GITHUB_ENDPOINTS)
        resolve_copilot_user_session("user-a", "gh-token-b", "copilot-cred", _GITHUB_ENDPOINTS)

    assert [request.headers["Authorization"] for request in requests] == ["token gh-token-a", "token gh-token-b"]


@pytest.mark.parametrize("status", [401, 403, 404])
def test_user_lookup_auth_failures_raise_caller_auth_error_and_evict(status):
    with github_http(_user_responder(status=status)):
        with pytest.raises(CallerCredentialAuthenticationError) as exc:
            resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        assert "Reconnect GitHub Copilot for credential 'copilot-cred' in the LiteLLM UI (LLM Credentials)" in str(
            exc.value
        )
        assert exc.value.type == _NOT_CONNECTED_TYPE
        assert (
            _SESSION_CACHE.get_cache(_session_cache_key("user-a", "copilot-cred", GITHUB_COPILOT_DEFAULT_HOST)) is None
        )


def test_user_lookup_429_raises_caller_rate_limit():
    with github_http(_user_responder(status=429)):
        with pytest.raises(CallerCredentialRateLimitError):
            resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)


def test_user_lookup_other_failure_raises_service_unavailable_without_body():
    with github_http(_user_responder(status=500, payload={"secret": "body"})):
        with pytest.raises(ServiceUnavailableError) as exc:
            resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        assert "body" not in str(exc.value)


def test_session_cache_uses_fixed_ttl():
    with (
        patch("litellm.llms.github_copilot.per_user_auth.time.time", return_value=1000) as clock,
        github_http(_user_responder()) as requests,
    ):
        resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        clock.return_value = 1000 + GITHUB_COPILOT_USER_SESSION_TTL_SECONDS - 1
        resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        assert len(requests) == 1
        clock.return_value = 1000 + GITHUB_COPILOT_USER_SESSION_TTL_SECONDS + 1
        resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        assert len(requests) == 2


@pytest.mark.asyncio
async def test_acheck_copilot_seat_rejects_models_403(per_user_credential):
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == COPILOT_USER_URL:
            return httpx.Response(200, json=_user_payload(), request=request)
        if str(request.url) == "https://api.githubcopilot.com/models":
            return httpx.Response(403, request=request)
        pytest.fail(f"unexpected request to {request.url}")

    with github_http(respond) as requests:
        with pytest.raises(CallerCredentialAuthenticationError) as exc:
            await acheck_copilot_seat("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)

    assert exc.value.type == _NOT_CONNECTED_TYPE
    assert [str(request.url) for request in requests] == [
        COPILOT_USER_URL,
        "https://api.githubcopilot.com/models",
    ]
    assert requests[1].headers["Authorization"] == "Bearer gh-token"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error_type"),
    [(429, CallerCredentialRateLimitError), (500, ServiceUnavailableError)],
)
async def test_acheck_copilot_seat_maps_models_failures(
    per_user_credential,
    status: int,
    error_type: type[Exception],
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == COPILOT_USER_URL:
            return httpx.Response(200, json=_user_payload(), request=request)
        if str(request.url) == "https://api.githubcopilot.com/models":
            return httpx.Response(status, request=request)
        pytest.fail(f"unexpected request to {request.url}")

    with github_http(respond):
        with pytest.raises(error_type):
            await acheck_copilot_seat("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)


@pytest.mark.asyncio
async def test_acheck_copilot_seat_maps_models_request_errors(per_user_credential) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == COPILOT_USER_URL:
            return httpx.Response(200, json=_user_payload(), request=request)
        if str(request.url) == "https://api.githubcopilot.com/models":
            raise httpx.ConnectError("connection failed", request=request)
        pytest.fail(f"unexpected request to {request.url}")

    with github_http(respond):
        with pytest.raises(APIConnectionError, match="models check request failed"):
            await acheck_copilot_seat("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)


@pytest.mark.asyncio
async def test_acheck_copilot_seat_passes_when_models_are_usable(per_user_credential):
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == COPILOT_USER_URL:
            return httpx.Response(200, json=_user_payload(), request=request)
        if str(request.url) == "https://api.githubcopilot.com/models":
            return httpx.Response(200, json={"data": []}, request=request)
        pytest.fail(f"unexpected request to {request.url}")

    with github_http(respond) as requests:
        session = await acheck_copilot_seat("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)

    assert session.token == "gh-token"
    assert session.api_base == "https://api.githubcopilot.com"
    assert [str(request.url) for request in requests] == [
        COPILOT_USER_URL,
        "https://api.githubcopilot.com/models",
    ]


@pytest.mark.asyncio
async def test_acheck_copilot_seat_checks_with_the_configured_client_headers(
    per_user_credential, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_USER_AGENT", "configured-client/2.0")
    monkeypatch.setenv("GITHUB_COPILOT_EDITOR_VERSION", "")

    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == COPILOT_USER_URL:
            return httpx.Response(200, json=_user_payload(), request=request)
        if str(request.url) == "https://api.githubcopilot.com/models":
            return httpx.Response(200, json={"data": []}, request=request)
        pytest.fail(f"unexpected request to {request.url}")

    with github_http(respond) as requests:
        _ = await acheck_copilot_seat("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)

    models_check: Final = requests[-1].headers
    assert (models_check.get_list("user-agent"), "editor-version" in models_check) == (
        ["configured-client/2.0"],
        False,
    ), models_check


@pytest.mark.asyncio
async def test_aresolve_single_flight_one_http_call():
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_user_payload(), request=request)

    with github_http(respond) as requests:
        s1, s2 = await asyncio.gather(
            aresolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS),
            aresolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS),
        )
        assert len(requests) == 1
        assert s1.token == s2.token == "gh-token"


@pytest.mark.asyncio
async def test_aresolve_401_raises_and_evicts():
    with github_http(_user_responder(status=401)):
        with pytest.raises(CallerCredentialAuthenticationError):
            await aresolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        assert (
            _SESSION_CACHE.get_cache(_session_cache_key("user-a", "copilot-cred", GITHUB_COPILOT_DEFAULT_HOST)) is None
        )


ACCOUNT_URL = "https://api.github.com/copilot_internal/user"
EXCHANGE_URL: Final = "https://api.github.com/copilot_internal/v2/token"
_CUSTOM_CLIENT_ID: Final = "Ov23liCustomOrgApp"
_ACCOUNT_API_BASE: Final = "https://api.business.githubcopilot.com"


def _account_payload(access_type_sku="copilot_enterprise_seat", chat_enabled=True, api_base=_ACCOUNT_API_BASE):
    return {"access_type_sku": access_type_sku, "chat_enabled": chat_enabled, "endpoints": {"api": api_base}}


def _account_responder(payload=None, status=200, model_payload=None):
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == ACCOUNT_URL:
            return httpx.Response(status, json=payload or _account_payload(), request=request)
        if model_payload is not None and request.url.host.endswith("githubcopilot.com"):
            return httpx.Response(200, json=model_payload, request=request)
        pytest.fail(f"unexpected request to {request.url}")

    return respond


@pytest.fixture(params=[None, _CUSTOM_CLIENT_ID], ids=["default-client-id", "custom-client-id"])
def copilot_client_id(request, monkeypatch: pytest.MonkeyPatch):
    if request.param is None:
        monkeypatch.delenv("GITHUB_COPILOT_CLIENT_ID", raising=False)
        return
    monkeypatch.setenv("GITHUB_COPILOT_CLIENT_ID", request.param)


@pytest.mark.asyncio
async def test_user_lookup_uses_the_github_token_for_any_client_id(copilot_client_id):
    endpoints: Final = github_host_endpoints("github.com")
    with github_http(_account_responder()) as requests:
        first = await aresolve_copilot_user_session("user-a", "gho_org_app", "copilot-cred", endpoints)
        second = await aresolve_copilot_user_session("user-a", "gho_org_app", "copilot-cred", endpoints)

    assert [str(r.url) for r in requests] == [ACCOUNT_URL]
    assert requests[0].headers["Authorization"] == "token gho_org_app"
    assert first.token == second.token == "gho_org_app"
    assert first.api_base == _ACCOUNT_API_BASE


@pytest.mark.parametrize(
    "payload",
    [
        _account_payload(access_type_sku="no_access", chat_enabled=False),
        _account_payload(chat_enabled=False),
        _account_payload(access_type_sku="no_access"),
    ],
)
def test_user_lookup_without_a_copilot_seat_raises_reconnect(copilot_client_id, payload):
    with github_http(_account_responder(payload)):
        with pytest.raises(CallerCredentialAuthenticationError) as exc:
            resolve_copilot_user_session("user-a", "gho_org_app", "copilot-cred", github_host_endpoints("github.com"))
    assert exc.value.type == _NOT_CONNECTED_TYPE


@pytest.mark.parametrize("status", [401, 403, 404])
def test_rejected_user_lookup_raises_reconnect(copilot_client_id, status):
    with github_http(_account_responder(status=status)):
        with pytest.raises(CallerCredentialAuthenticationError):
            resolve_copilot_user_session("user-a", "gho_org_app", "copilot-cred", github_host_endpoints("github.com"))


def test_user_lookup_api_base_must_stay_on_copilot_hosts(copilot_client_id):
    with github_http(_account_responder(_account_payload(api_base="https://evil.example"))):
        session = resolve_copilot_user_session(
            "user-a", "gho_org_app", "copilot-cred", github_host_endpoints("github.com")
        )
    assert session.api_base == "https://api.githubcopilot.com"


def _kwargs_with_connection(
    token: str = "gho_user_token",
    github_host: str | None = "github.com",
) -> dict[str, object]:
    return {
        "litellm_credential_name": "copilot-cred",
        "secret_fields": {
            "user_provider_credentials_user_id": "user-a",
            "user_provider_credentials": {
                "copilot-cred": {
                    "access_token": token,
                    **({"github_host": github_host} if github_host is not None else {}),
                }
            },
        },
    }


@pytest.mark.asyncio
async def test_aattach_injects_session_into_kwargs(per_user_credential):
    with github_http(_user_responder()):
        kwargs = _kwargs_with_connection()
        await aattach_github_copilot_user_session(kwargs)
        session = github_copilot_user_session_from(kwargs)
        assert session is not None
        assert session.token == "gho_user_token"


def test_attach_sync_injects_session(per_user_credential):
    with github_http(_user_responder()):
        kwargs = _kwargs_with_connection()
        attach_github_copilot_user_session(kwargs)
        assert isinstance(kwargs[GITHUB_COPILOT_USER_SESSION_KWARG_KEY], GithubCopilotUserSession)


_CONNECT_STEP: Final = (
    "Connect GitHub Copilot for credential 'copilot-cred' in the LiteLLM UI (LLM Credentials), "
    "or run: lite --base-url <proxy URL> --api-key <this key> credentials connect copilot-cred"
)


def test_attach_per_user_when_connections_failed_to_load_does_not_blame_the_key(per_user_credential):
    kwargs = {
        "litellm_credential_name": "copilot-cred",
        "secret_fields": {"user_provider_credentials_user_id": "user-a"},
    }
    with pytest.raises(CallerCredentialAuthenticationError) as exc:
        attach_github_copilot_user_session(kwargs)
    assert exc.value.status_code == 401
    assert exc.value.type is None
    assert (
        "LiteLLM could not load the stored GitHub Copilot connections for user 'user-a'. "
        "Check the proxy logs for the database error and retry."
    ) in str(exc.value), str(exc.value)


@pytest.mark.parametrize(
    ("secret_fields", "cause", "error_type"),
    [
        ({}, "This LiteLLM key is not assigned to a LiteLLM user. Use a key that belongs to your own user.", None),
        (
            {"user_provider_credentials_user_id": "user-a", "user_provider_credentials": {}},
            "User 'user-a' (the owner of this key) has not connected GitHub Copilot for 'copilot-cred'.",
            _NOT_CONNECTED_TYPE,
        ),
    ],
    ids=["key_without_user", "user_never_connected"],
)
def test_attach_per_user_without_connection_names_the_cause_and_fix(
    per_user_credential,
    secret_fields: dict[str, object],
    cause: str,
    error_type: str | None,
):
    kwargs = {"litellm_credential_name": "copilot-cred", "secret_fields": secret_fields}
    with pytest.raises(CallerCredentialAuthenticationError) as exc:
        attach_github_copilot_user_session(kwargs)
    assert exc.value.status_code == 401
    assert exc.value.type == error_type
    assert f"{cause} {_CONNECT_STEP}" in str(exc.value), str(exc.value)


@pytest.mark.parametrize(
    ("credential_host", "connection_host"),
    [("github.com", "octo.ghe.com"), ("octo.ghe.com", "github.com")],
)
def test_attach_rejects_connection_from_a_different_github_host(
    credential_host: str,
    connection_host: str,
):
    with patch.object(litellm, "credential_list", [_credential(github_host=credential_host)]):
        kwargs: Final = _kwargs_with_connection(github_host=connection_host)
        with github_http(lambda request: pytest.fail(f"unexpected user lookup at {request.url}")) as requests:
            with pytest.raises(CallerCredentialAuthenticationError) as exc:
                attach_github_copilot_user_session(kwargs)
    expected: Final = (
        f"User 'user-a' connected GitHub Copilot on '{connection_host}', but 'copilot-cred' uses "
        f"'{credential_host}'. {_CONNECT_STEP}"
    )
    assert expected in str(exc.value), str(exc.value)
    assert exc.value.type == _NOT_CONNECTED_TYPE
    assert not requests


def test_per_user_params_without_an_attached_session_answer_not_connected(per_user_credential):
    with pytest.raises(CallerCredentialAuthenticationError) as exc:
        require_github_copilot_user_session({"litellm_credential_name": "copilot-cred"})
    assert _CONNECT_STEP in str(exc.value), str(exc.value)
    assert exc.value.type == _NOT_CONNECTED_TYPE


def test_a_typed_seat_failure_keeps_its_metric_and_log_class_names(per_user_credential):
    from litellm.exceptions import logged_class_name
    from litellm.integrations.prometheus import PrometheusLogger

    with pytest.raises(CallerCredentialAuthenticationError) as exc:
        require_github_copilot_user_session({"litellm_credential_name": "copilot-cred"})

    assert (
        PrometheusLogger._get_exception_class_name(exc.value),
        logged_class_name(exc.value),
        f"{type(exc.value).__module__}.{type(exc.value).__qualname__}",
    ) == (
        "Github_copilot.CallerCredentialAuthenticationError",
        "CallerCredentialAuthenticationError",
        "litellm.exceptions.CallerCredentialAuthenticationError",
    )
    assert exc.value.type == _NOT_CONNECTED_TYPE


def test_legacy_connection_without_host_uses_github_com(per_user_credential):
    with github_http(_user_responder()) as requests:
        kwargs: Final = _kwargs_with_connection(github_host=None)
        attach_github_copilot_user_session(kwargs)
    assert len(requests) == 1
    assert str(requests[0].url) == COPILOT_USER_URL


def test_attach_shared_mode_does_nothing_without_connection():
    with patch.object(litellm, "credential_list", [_credential(auth_type=None)]):
        kwargs = {"litellm_credential_name": "copilot-cred"}
        attach_github_copilot_user_session(kwargs)
        assert GITHUB_COPILOT_USER_SESSION_KWARG_KEY not in kwargs


def test_evict_drops_cached_session():
    with github_http(_user_responder()) as requests:
        resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        evict_copilot_user_session("user-a", "copilot-cred", _GITHUB_ENDPOINTS.host)
        resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
        assert len(requests) == 2


@pytest.mark.asyncio
async def test_astart_device_flow_shape():
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == DEVICE_CODE_URL
        return httpx.Response(
            200,
            json={
                "device_code": "dc",
                "user_code": "UC-123",
                "verification_uri": "https://github.com/login/device",
                "expires_in": 900,
                "interval": 5,
            },
            request=request,
        )

    with github_http(respond):
        start = await astart_device_flow(_GITHUB_ENDPOINTS)
        assert (start.device_code, start.user_code, start.verification_uri, start.expires_in, start.interval) == (
            "dc",
            "UC-123",
            "https://github.com/login/device",
            900,
            5,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "github_error,expected_status",
    [
        ("authorization_pending", "pending"),
        ("slow_down", "slow_down"),
        ("expired_token", "expired"),
        ("access_denied", "denied"),
    ],
)
async def test_apoll_device_flow_error_mapping(github_error, expected_status):
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == ACCESS_TOKEN_URL
        return httpx.Response(200, json={"error": github_error}, request=request)

    with github_http(respond):
        poll = await apoll_device_flow("dc", _GITHUB_ENDPOINTS)
        assert poll.status == expected_status


@pytest.mark.asyncio
async def test_apoll_device_flow_connected():
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == ACCESS_TOKEN_URL
        return httpx.Response(200, json={"access_token": "gho_x"}, request=request)

    with github_http(respond):
        poll = await apoll_device_flow("dc", _GITHUB_ENDPOINTS)
        assert poll.status == "connected" and poll.access_token == "gho_x"


def test_is_github_copilot_per_user_request():
    from litellm.llms.github_copilot.per_user_auth import is_github_copilot_per_user_request

    session = GithubCopilotUserSession(token="t", api_base="https://api.githubcopilot.com")
    assert is_github_copilot_per_user_request({GITHUB_COPILOT_USER_SESSION_KWARG_KEY: session}) is True
    assert is_github_copilot_per_user_request({}) is False
    assert is_github_copilot_per_user_request({GITHUB_COPILOT_USER_SESSION_KWARG_KEY: "not-a-session"}) is False
    assert is_github_copilot_per_user_request({"litellm_credential_name": "copilot-cred"}) is False


def _chat_completion_response():
    from litellm.utils import convert_to_model_response_object

    return convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
        model_response_object=ModelResponse(),
    )


def _secret_fields(user_id: str, github_token: str):
    return {
        "user_provider_credentials_user_id": user_id,
        "user_provider_credentials": {
            "copilot-cred": {
                "access_token": github_token,
                "github_host": GITHUB_COPILOT_DEFAULT_HOST,
            }
        },
    }


def test_two_per_user_calls_with_identical_bodies_both_reach_upstream(  # test-quality-ok: upstream dispatch count is the observable signal of the cache exclusion
    per_user_credential, monkeypatch
):
    """Response-cache keys ignore caller identity: without the exclusion the second user's call
    would be served from the first's cache entry and neither run on their own seat."""
    from litellm.caching import Cache

    monkeypatch.setattr(litellm, "cache", Cache())
    with (
        github_http(_user_responder()),
        patch(
            "litellm.main.openai_chat_completions.completion",
            return_value=_chat_completion_response(),
        ) as mock_completion,
    ):
        base = {
            "model": "github_copilot/gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "litellm_credential_name": "copilot-cred",
        }
        litellm.completion(**base, secret_fields=_secret_fields("user-a", "gho_a"))
        litellm.completion(**base, secret_fields=_secret_fields("user-b", "gho_b"))
        assert mock_completion.call_count == 2


@pytest.mark.asyncio
async def test_two_per_user_async_calls_with_identical_bodies_both_reach_upstream(  # test-quality-ok: upstream dispatch count is the observable signal of the cache exclusion
    per_user_credential, monkeypatch
):
    """Async path: per-user calls must bypass async_get_cache read and write the same way."""
    from litellm.caching import Cache

    monkeypatch.setattr(litellm, "cache", Cache())
    with (
        github_http(_user_responder()),
        patch(
            "litellm.main.openai_chat_completions.acompletion",
            new=AsyncMock(return_value=_chat_completion_response()),
        ) as mock_completion,
    ):
        base = {
            "model": "github_copilot/gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "litellm_credential_name": "copilot-cred",
        }
        await litellm.acompletion(**base, secret_fields=_secret_fields("user-a", "gho_a"))
        await litellm.acompletion(**base, secret_fields=_secret_fields("user-b", "gho_b"))
        assert mock_completion.call_count == 2


def test_shared_mode_second_identical_call_hits_response_cache(  # test-quality-ok: the cache hit is only observable as the upstream not being dispatched
    tmp_path, monkeypatch
):
    """Control: shared device-login github_copilot keeps caching exactly as before, so a second
    identical call does not touch the upstream."""
    from litellm.caching import Cache

    (tmp_path / "access-token").write_text("shared-copilot-token")
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))

    monkeypatch.setattr(litellm, "cache", Cache())
    with (
        github_http(_user_responder()),
        patch(
            "litellm.main.openai_chat_completions.completion",
            return_value=_chat_completion_response(),
        ) as mock_completion,
    ):
        call = {
            "model": "github_copilot/gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        }
        litellm.completion(**call)
        litellm.completion(**call)
        assert mock_completion.call_count == 1, "shared mode must still serve the second call from cache"


def _embedding_response_payload():
    return {
        "object": "list",
        "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 4, "total_tokens": 4},
    }


def _responses_payload():
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-5.3-codex",
        "output": [
            {
                "type": "message",
                "id": "m1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
    }


def _anthropic_messages_payload():
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "hi"}],
        "model": "claude-haiku-4.5",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 4, "output_tokens": 2},
    }


def _copilot_surface_responder(model_payload):
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == COPILOT_USER_URL:
            return httpx.Response(200, json=_user_payload(), request=request)
        if request.url.host.endswith("githubcopilot.com"):
            return httpx.Response(200, json=model_payload, request=request)
        pytest.fail(f"unexpected request to {request.url}")

    return respond


def _no_authenticator():
    from litellm.llms.github_copilot.authenticator import Authenticator

    return patch.object(  # test-quality-ok: patching the shared-login edge asserts it is never consulted
        Authenticator, "get_api_key", side_effect=AssertionError("shared Authenticator must not run")
    )


def _assert_user_lookup_then_model_call(requests, github_token, model_host="https://api.githubcopilot.com"):
    lookup = [r for r in requests if str(r.url) == COPILOT_USER_URL]
    upstream = [r for r in requests if r.url.host.endswith("githubcopilot.com")]
    assert lookup, "expected the GitHub user lookup request"
    assert upstream, "expected the model request to the Copilot host"
    assert lookup[0].headers["Authorization"] == f"token {github_token}"
    assert upstream[0].headers["Authorization"] == f"Bearer {github_token}"
    assert upstream[0].url.host == httpx.URL(model_host).host


def test_e2e_completion_per_user_credential(per_user_credential):
    with (
        github_http(_user_responder()) as requests,
        _no_authenticator(),
        patch(
            "litellm.main.openai_chat_completions.completion",
            return_value=_chat_completion_response(),
        ) as mock_completion,
    ):
        response = litellm.completion(
            model="github_copilot/gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_a"),
        )
    assert len(requests) == 1 and str(requests[0].url) == COPILOT_USER_URL
    assert requests[0].headers["Authorization"] == "token gho_a"
    call_kwargs = mock_completion.call_args.kwargs
    assert call_kwargs["api_key"] == "gho_a"
    assert call_kwargs["api_base"] == "https://api.githubcopilot.com"
    extra_headers = call_kwargs["optional_params"]["extra_headers"]
    assert extra_headers["Authorization"] == "Bearer gho_a"
    assert response.usage.total_tokens > 0


def test_e2e_completion_per_user_session_token_wins_over_caller_authorization(per_user_credential):
    """The session token reaches the wire even when the caller passes their own
    Authorization in extra_headers (chat dispatches through _complete_custom_openai)."""
    with (
        github_http(_user_responder()),
        _no_authenticator(),
        patch(
            "litellm.main.openai_chat_completions.completion",
            return_value=_chat_completion_response(),
        ) as mock_completion,
    ):
        litellm.completion(
            model="github_copilot/gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_a"),
            extra_headers={"Authorization": "Bearer caller-token", "x-custom": "keep"},
        )
    extra_headers = mock_completion.call_args.kwargs["optional_params"]["extra_headers"]
    assert extra_headers["Authorization"] == "Bearer gho_a"
    assert extra_headers["x-custom"] == "keep"


_EVIL_AUTH_HEADERS = {"authorization": "Bearer caller-evil", "x-keep": "1"}


def _assert_session_token_on_the_wire(requests, github_token="gho_a"):
    upstream = [r for r in requests if r.url.host.endswith("githubcopilot.com")]
    assert upstream, "expected the model request to the Copilot host"
    assert upstream[0].headers["authorization"] == f"Bearer {github_token}"


def test_e2e_completion_per_user_caller_authorization_cannot_override_session(per_user_credential):
    """Caller-supplied Authorization must be stripped at the wrapper: chat's SDK
    client owns its own httpx transport, so the capture point is the headers
    handed to openai_chat_completions.completion."""
    caller_headers: dict[str, str] = dict(_EVIL_AUTH_HEADERS)
    with (
        github_http(_user_responder()),
        _no_authenticator(),
        patch(
            "litellm.main.openai_chat_completions.completion",
            return_value=_chat_completion_response(),
        ) as mock_completion,
    ):
        litellm.completion(
            model="github_copilot/gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_a"),
            extra_headers=caller_headers,
        )
    extra_headers = mock_completion.call_args.kwargs["optional_params"]["extra_headers"]
    assert extra_headers["Authorization"] == "Bearer gho_a"
    assert "authorization" not in extra_headers
    assert extra_headers["x-keep"] == "1"
    assert caller_headers == dict(_EVIL_AUTH_HEADERS), "the caller's dict must not be mutated"


def test_e2e_embedding_per_user_caller_authorization_cannot_override_session(per_user_credential):
    with (
        github_http(_copilot_surface_responder(_embedding_response_payload())) as requests,
        _no_authenticator(),
    ):
        litellm.embedding(
            model="github_copilot/text-embedding-3-small",
            input=["hi"],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_a"),
            extra_headers=dict(_EVIL_AUTH_HEADERS),
        )
    _assert_session_token_on_the_wire(requests)


def test_e2e_per_user_sends_the_github_token_to_the_accounts_copilot_host(per_user_credential, copilot_client_id):
    with (
        github_http(_account_responder(model_payload=_embedding_response_payload())) as requests,
        _no_authenticator(),
    ):
        litellm.embedding(
            model="github_copilot/text-embedding-3-small",
            input=["hi"],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_org_app"),
        )
    assert EXCHANGE_URL not in [str(r.url) for r in requests]
    upstream = [r for r in requests if r.url.host.endswith("githubcopilot.com")]
    assert upstream[0].url.host == httpx.URL(_ACCOUNT_API_BASE).host
    assert upstream[0].headers["authorization"] == "Bearer gho_org_app"


def test_e2e_responses_per_user_caller_authorization_cannot_override_session(per_user_credential):
    with (
        github_http(_copilot_surface_responder(_responses_payload())) as requests,
        _no_authenticator(),
    ):
        litellm.responses(
            model="github_copilot/gpt-5.3-codex",
            input=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_a"),
            extra_headers=dict(_EVIL_AUTH_HEADERS),
        )
    _assert_session_token_on_the_wire(requests)


@pytest.mark.asyncio
async def test_e2e_anthropic_messages_per_user_caller_authorization_cannot_override_session(
    per_user_credential,
):
    with (
        github_http(_copilot_surface_responder(_anthropic_messages_payload())) as requests,
        _no_authenticator(),
    ):
        await litellm.anthropic.messages.acreate(
            model="github_copilot/claude-haiku-4.5",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_a"),
            extra_headers=dict(_EVIL_AUTH_HEADERS),
        )
    _assert_session_token_on_the_wire(requests)


@pytest.mark.parametrize(
    ("call", "payload"),
    (
        (
            partial(litellm.embedding, model="github_copilot/text-embedding-3-small", input=["hi"]),
            _embedding_response_payload(),
        ),
        (
            partial(litellm.responses, model="github_copilot/gpt-5.3-codex", input=[{"role": "user", "content": "hi"}]),
            _responses_payload(),
        ),
    ),
    ids=("embeddings", "responses"),
)
def test_e2e_per_user_requests_carry_the_configured_client_headers(
    per_user_credential,
    monkeypatch: pytest.MonkeyPatch,
    call: Callable[..., object],
    payload: dict[str, object],
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_USER_AGENT", "configured-client/2.0")
    monkeypatch.setenv("GITHUB_COPILOT_EDITOR_VERSION", "")

    with github_http(_copilot_surface_responder(payload)) as requests, _no_authenticator():
        _ = call(litellm_credential_name="copilot-cred", secret_fields=_secret_fields("user-a", "gho_a"))

    upstream: Final = next(r for r in requests if r.url.host.endswith("githubcopilot.com")).headers
    assert (upstream.get_list("user-agent"), "editor-version" in upstream) == (["configured-client/2.0"], False), upstream


def test_e2e_embedding_per_user_credential(per_user_credential):
    with (
        github_http(_copilot_surface_responder(_embedding_response_payload())) as requests,
        _no_authenticator(),
    ):
        response = litellm.embedding(
            model="github_copilot/text-embedding-3-small",
            input=["hi"],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_a"),
        )
    _assert_user_lookup_then_model_call(requests, "gho_a")
    assert requests[-1].url.path == "/embeddings"
    assert response.usage.prompt_tokens == 4


def test_e2e_responses_per_user_credential(per_user_credential):
    with (
        github_http(_copilot_surface_responder(_responses_payload())) as requests,
        _no_authenticator(),
    ):
        response = litellm.responses(
            model="github_copilot/gpt-5.3-codex",
            input=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_a"),
        )
    _assert_user_lookup_then_model_call(requests, "gho_a")
    assert requests[-1].url.path == "/responses"
    assert response.usage.total_tokens == 6


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streaming"])
@pytest.mark.asyncio
async def test_chat_bridged_to_responses_uses_per_user_credential(per_user_credential, is_async, stream):
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/responses" or not stream:
            return _copilot_surface_responder(_responses_payload())(request)
        events: Final = (
            {
                "type": "response.output_text.delta",
                "item_id": "m1",
                "output_index": 0,
                "content_index": 0,
                "delta": "hi",
            },
            {"type": "response.completed", "response": _responses_payload()},
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        )

    with github_http(respond) as requests:
        params: Final = {
            "model": "github_copilot/gpt-5.3-codex",
            "messages": [{"role": "user", "content": "hi"}],
            "litellm_credential_name": "copilot-cred",
            "secret_fields": _secret_fields("user-a", "gho_a"),
            "stream": stream,
        }
        response: Final = await litellm.acompletion(**params) if is_async else litellm.completion(**params)
        chunks: Final = (tuple([chunk async for chunk in response]) if is_async else tuple(response)) if stream else ()
        text: Final = (
            "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
            if stream
            else response.choices[0].message.content
        )

    assert text == "hi"
    _assert_user_lookup_then_model_call(requests, "gho_a")
    assert requests[-1].url.path == "/responses"


@pytest.mark.asyncio
async def test_e2e_anthropic_messages_per_user_credential(per_user_credential):
    with (
        github_http(_copilot_surface_responder(_anthropic_messages_payload())) as requests,
        _no_authenticator(),
    ):
        response = await litellm.anthropic.messages.acreate(
            model="github_copilot/claude-haiku-4.5",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_secret_fields("user-a", "gho_a"),
        )
    _assert_user_lookup_then_model_call(requests, "gho_a")
    assert requests[-1].url.path == "/v1/messages"
    assert response["usage"]["input_tokens"] == 4


_MODEL_NOT_SUPPORTED: Final = {
    "error": {
        "message": "The requested model is not supported.",
        "code": "model_not_supported",
        "param": "model",
        "type": "invalid_request_error",
    }
}
_ALICE_ACCOUNT: Final = (
    "not available for GitHub account 'alice-gh', which LiteLLM user 'user-a' connected for LiteLLM credential "
    "'copilot-cred'. That can be a different account from the one signed in to your editor."
)


def _alice_secret_fields():
    connection: Final = _secret_fields("user-a", "gho_a")["user_provider_credentials"]["copilot-cred"]
    return {
        "user_provider_credentials_user_id": "user-a",
        "user_provider_credentials": {"copilot-cred": {**connection, "github_login": "alice-gh"}},
    }


def _copilot_rejects_the_model(request: httpx.Request) -> httpx.Response:
    if str(request.url) == COPILOT_USER_URL:
        return httpx.Response(200, json=_user_payload(), request=request)
    if request.url.host.endswith("githubcopilot.com"):
        return httpx.Response(400, json=_MODEL_NOT_SUPPORTED, request=request)
    pytest.fail(f"unexpected request to {request.url}")


def test_e2e_completion_model_not_supported_names_the_connected_github_account(per_user_credential):
    from openai import OpenAI

    copilot_client: Final = OpenAI(
        api_key="unused",
        base_url="https://api.githubcopilot.com",
        http_client=httpx.Client(transport=httpx.MockTransport(_copilot_rejects_the_model)),
        max_retries=0,
    )
    with (
        github_http(_user_responder()),
        _no_authenticator(),
        pytest.raises(BadRequestError) as caught,
    ):
        litellm.completion(
            model="github_copilot/claude-opus-4.6",
            messages=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_alice_secret_fields(),
            client=copilot_client,
        )
    assert _ALICE_ACCOUNT in caught.value.message, caught.value.message


def test_e2e_responses_model_not_supported_names_the_connected_github_account(per_user_credential):
    with (
        github_http(_copilot_rejects_the_model),
        _no_authenticator(),
        pytest.raises(BadRequestError) as caught,
    ):
        litellm.responses(
            model="github_copilot/gpt-5.3-codex",
            input=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_alice_secret_fields(),
        )
    assert _ALICE_ACCOUNT in caught.value.message, caught.value.message


@pytest.mark.asyncio
async def test_e2e_anthropic_messages_model_not_supported_names_the_connected_github_account(per_user_credential):
    with (
        github_http(_copilot_rejects_the_model),
        _no_authenticator(),
        pytest.raises(BadRequestError) as caught,
    ):
        await litellm.anthropic.messages.acreate(
            model="github_copilot/claude-haiku-4.5",
            custom_llm_provider="github_copilot",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields=_alice_secret_fields(),
        )
    assert _ALICE_ACCOUNT in caught.value.message, caught.value.message


_CONNECT_MESSAGE = "has not connected GitHub Copilot for 'copilot-cred'"


def test_e2e_completion_not_connected_raises_connect_401(per_user_credential):
    with pytest.raises(AuthenticationError, match=_CONNECT_MESSAGE) as exc:
        litellm.completion(
            model="github_copilot/gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields={"user_provider_credentials_user_id": "user-a", "user_provider_credentials": {}},
        )
    assert exc.value.type == _NOT_CONNECTED_TYPE


def test_e2e_embedding_not_connected_raises_connect_401(per_user_credential):
    with pytest.raises(AuthenticationError, match=_CONNECT_MESSAGE) as exc:
        litellm.embedding(
            model="github_copilot/text-embedding-3-small",
            input=["hi"],
            litellm_credential_name="copilot-cred",
            secret_fields={"user_provider_credentials_user_id": "user-a", "user_provider_credentials": {}},
        )
    assert exc.value.type == _NOT_CONNECTED_TYPE


def test_e2e_responses_not_connected_raises_connect_401(per_user_credential):
    with pytest.raises(AuthenticationError, match=_CONNECT_MESSAGE) as exc:
        litellm.responses(
            model="github_copilot/gpt-5.3-codex",
            input=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields={"user_provider_credentials_user_id": "user-a", "user_provider_credentials": {}},
        )
    assert exc.value.type == _NOT_CONNECTED_TYPE


@pytest.mark.asyncio
async def test_e2e_anthropic_messages_not_connected_raises_connect_401(per_user_credential):
    with pytest.raises(AuthenticationError, match=_CONNECT_MESSAGE) as exc:
        await litellm.anthropic.messages.acreate(
            model="github_copilot/claude-haiku-4.5",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            litellm_credential_name="copilot-cred",
            secret_fields={"user_provider_credentials_user_id": "user-a", "user_provider_credentials": {}},
        )
    assert exc.value.type == _NOT_CONNECTED_TYPE


@pytest.mark.asyncio
async def test_a_fallback_past_an_unconnected_seat_reports_the_seat_failure_by_type(per_user_credential):
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "copilot-gpt",
                "litellm_params": {"model": "github_copilot/gpt-4o", "litellm_credential_name": "copilot-cred"},
            },
            {"model_name": "backup", "litellm_params": {"model": "openai/gpt-4o-mini", "mock_response": "pong"}},
        ],
        fallbacks=[{"copilot-gpt": ["backup"]}],
    )

    response: Final = await router.acompletion(
        model="copilot-gpt",
        messages=[{"role": "user", "content": "hi"}],
        include_fallback_errors=True,
        secret_fields={"user_provider_credentials_user_id": "user-a", "user_provider_credentials": {}},
    )

    assert response.choices[0].message.content == "pong"
    errors: Final = json.loads(response._hidden_params["additional_headers"]["x-litellm-fallback-errors"])
    assert [(error["type"], error["code"]) for error in errors] == [(_NOT_CONNECTED_TYPE, "401")]


def _shared_login(tmp_path, monkeypatch):
    (tmp_path / "access-token").write_text("shared-copilot-token")
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))


def test_e2e_completion_shared_mode_still_uses_authenticator(tmp_path, monkeypatch):
    _shared_login(tmp_path, monkeypatch)
    with (
        github_http(_user_responder()),
        patch(
            "litellm.main.openai_chat_completions.completion",
            return_value=_chat_completion_response(),
        ) as mock_completion,
    ):
        response = litellm.completion(
            model="github_copilot/gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert mock_completion.call_args.kwargs["api_key"] == "shared-copilot-token"
    assert response.usage.total_tokens > 0


def test_e2e_embedding_shared_mode_still_uses_authenticator(tmp_path, monkeypatch):
    _shared_login(tmp_path, monkeypatch)
    with github_http(_copilot_surface_responder(_embedding_response_payload())) as requests:
        response = litellm.embedding(
            model="github_copilot/text-embedding-3-small",
            input=["hi"],
        )
    upstream = [r for r in requests if r.url.host.endswith("githubcopilot.com")]
    assert upstream and upstream[0].headers["Authorization"] == "Bearer shared-copilot-token"
    assert response.usage.prompt_tokens == 4


def test_e2e_responses_shared_mode_still_uses_authenticator(tmp_path, monkeypatch):
    _shared_login(tmp_path, monkeypatch)
    with github_http(_copilot_surface_responder(_responses_payload())) as requests:
        response = litellm.responses(
            model="github_copilot/gpt-5.3-codex",
            input=[{"role": "user", "content": "hi"}],
        )
    upstream = [r for r in requests if r.url.host.endswith("githubcopilot.com")]
    assert upstream and upstream[0].headers["Authorization"] == "Bearer shared-copilot-token"
    assert response.usage.total_tokens == 6


@pytest.mark.asyncio
async def test_e2e_anthropic_messages_shared_mode_still_uses_authenticator():
    from litellm.llms.github_copilot.authenticator import Authenticator

    with (
        github_http(_copilot_surface_responder(_anthropic_messages_payload())) as requests,
        patch.object(Authenticator, "get_api_key", return_value="shared-copilot-token"),
        patch.object(Authenticator, "get_api_base", return_value="https://api.githubcopilot.com"),
    ):
        response = await litellm.anthropic.messages.acreate(
            model="github_copilot/claude-haiku-4.5",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
        )
    upstream = [r for r in requests if r.url.host.endswith("githubcopilot.com")]
    assert upstream and upstream[0].headers["Authorization"] == "Bearer shared-copilot-token"
    assert response["usage"]["input_tokens"] == 4


def test_sync_resolve_single_flight_one_http_call():
    import threading

    def slow_respond(request: httpx.Request) -> httpx.Response:
        time.sleep(0.05)
        return httpx.Response(200, json=_user_payload(), request=request)

    sessions: list[GithubCopilotUserSession] = []
    with github_http(slow_respond) as requests:
        threads = [
            threading.Thread(
                target=lambda: sessions.append(
                    resolve_copilot_user_session("user-a", "gh-token", "copilot-cred", _GITHUB_ENDPOINTS)
                )
            )
            for _ in range(6)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert len(requests) == 1
    assert len(sessions) == 6 and all(s.token == "gh-token" for s in sessions)


def test_two_users_same_github_token_do_not_share_session():
    with github_http(_user_responder()):
        s1: Final = resolve_copilot_user_session("user-a", "gh-same", "copilot-cred", _GITHUB_ENDPOINTS)
        s2: Final = resolve_copilot_user_session("user-b", "gh-same", "copilot-cred", _GITHUB_ENDPOINTS)
        user_a_key: Final = _session_cache_key("user-a", "copilot-cred", _GITHUB_ENDPOINTS.host)
        user_b_key: Final = _session_cache_key("user-b", "copilot-cred", _GITHUB_ENDPOINTS.host)
        other_credential_key: Final = _session_cache_key("user-a", "another-credential", _GITHUB_ENDPOINTS.host)
        other_host_key: Final = _session_cache_key("user-a", "copilot-cred", "octo.ghe.com")
        assert user_a_key != user_b_key
        assert user_a_key != other_credential_key
        assert user_a_key != other_host_key
        assert s1.token == s2.token == "gh-same"


def test_same_user_and_token_do_not_share_sessions_across_hosts():
    from litellm.llms.github_copilot.github_host import github_host_endpoints

    ghe_endpoints: Final = github_host_endpoints("octo.ghe.com")

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_user_payload(), request=request)

    with github_http(respond) as requests:
        github_session: Final = resolve_copilot_user_session("user-a", "gh-same", "copilot-cred", _GITHUB_ENDPOINTS)
        ghe_session: Final = resolve_copilot_user_session("user-a", "gh-same", "copilot-cred", ghe_endpoints)
    assert len(requests) == 2
    assert github_session.api_base == "https://api.githubcopilot.com"
    assert ghe_session.api_base == "https://copilot-api.octo.ghe.com"


def test_router_constructs_with_per_user_credential_deployment(per_user_credential):
    from litellm.llms.github_copilot.authenticator import Authenticator

    with patch.object(Authenticator, "get_api_key", side_effect=AssertionError("shared login")) as get_key:
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "copilot",
                    "litellm_params": {
                        "model": "github_copilot/gpt-4.1",
                        "litellm_credential_name": "copilot-cred",
                    },
                }
            ]
        )
    get_key.assert_not_called()
    deployments: Final = router.get_model_list()
    assert deployments is not None
    assert any(d["model_name"] == "copilot" for d in deployments)


def test_provider_info_per_user_without_session_returns_default_base_and_no_key(per_user_credential):
    from litellm.llms.github_copilot.authenticator import Authenticator
    from litellm.types.router import LiteLLM_Params

    params: Final = LiteLLM_Params(
        model="github_copilot/gpt-4.1",
        litellm_credential_name="copilot-cred",
    )
    with patch.object(Authenticator, "get_api_key", side_effect=AssertionError("shared login")) as get_key:
        _, _, dynamic_api_key, api_base = litellm.get_llm_provider(
            model="github_copilot/gpt-4.1", litellm_params=params
        )
    get_key.assert_not_called()
    assert api_base == "https://api.githubcopilot.com"
    assert dynamic_api_key is None


def test_provider_info_shared_github_copilot_still_uses_authenticator():
    from litellm.llms.github_copilot.authenticator import Authenticator
    from litellm.types.router import LiteLLM_Params

    params: Final = LiteLLM_Params(model="github_copilot/gpt-4.1")
    with (
        patch.object(Authenticator, "get_api_key", return_value="shared-token") as get_key,
        patch.object(Authenticator, "get_api_base", return_value="https://api.githubcopilot.com"),
    ):
        _, _, dynamic_api_key, _ = litellm.get_llm_provider(model="github_copilot/gpt-4.1", litellm_params=params)
    get_key.assert_called_once()
    assert dynamic_api_key == "shared-token"


@pytest.mark.asyncio
async def test_aresolve_cancelled_waiter_does_not_cancel_the_shared_session(per_user_credential):
    """Two waiters share one in-flight resolution; cancelling one must not cancel the
    underlying future the other is waiting on."""
    gate = asyncio.Event()

    class _GatedClient:
        async def get(self, url, headers=None):
            await gate.wait()
            return httpx.Response(200, json=_user_payload(), request=httpx.Request("GET", url))

    with patch(  # test-quality-ok: the gate holds the HTTP edge open so two waiters overlap
        "litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=_GatedClient()
    ):
        first = asyncio.ensure_future(
            aresolve_copilot_user_session("user-a", "gh-shared", "copilot-cred", _GITHUB_ENDPOINTS)
        )
        await asyncio.sleep(0)
        second = asyncio.ensure_future(
            aresolve_copilot_user_session("user-a", "gh-shared", "copilot-cred", _GITHUB_ENDPOINTS)
        )
        await asyncio.sleep(0)
        second.cancel()
        gate.set()
        session = await first
        assert session.token == "gh-shared" and session.api_base == "https://api.githubcopilot.com"
        with pytest.raises(asyncio.CancelledError):
            await second


@pytest.mark.asyncio
async def test_aresolve_does_not_share_an_in_flight_session_after_token_changes(per_user_credential):
    gate = asyncio.Event()
    auth_headers: asyncio.Queue[str] = asyncio.Queue()

    class _GatedClient:
        async def get(self, url, headers=None):
            await auth_headers.put(headers["authorization"])
            await gate.wait()
            return httpx.Response(
                200,
                json=_user_payload(),
                request=httpx.Request("GET", url),
            )

    with patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=_GatedClient()):
        first = asyncio.ensure_future(
            aresolve_copilot_user_session("user-a", "gh-a", "copilot-cred", _GITHUB_ENDPOINTS)
        )
        assert await asyncio.wait_for(auth_headers.get(), timeout=1) == "token gh-a"
        second = asyncio.ensure_future(
            aresolve_copilot_user_session("user-a", "gh-b", "copilot-cred", _GITHUB_ENDPOINTS)
        )
        assert await asyncio.wait_for(auth_headers.get(), timeout=1) == "token gh-b"
        gate.set()
        sessions = await asyncio.gather(first, second)

    assert [session.token for session in sessions] == ["gh-a", "gh-b"]


@pytest.mark.asyncio
async def test_aresolve_failure_with_a_single_caller_emits_no_unretrieved_warning(per_user_credential):
    """The leader removes the failed future before anyone awaits it; the stored
    exception must be consumed so the loop does not log 'never retrieved'."""
    import litellm.llms.github_copilot.per_user_auth as pua

    captured: list[tuple[object, object]] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: captured.append((_loop, context)))
    try:
        with (
            github_http(_user_responder(status=401)),
            pytest.raises(CallerCredentialAuthenticationError),
        ):
            await aresolve_copilot_user_session("user-a", "gh-fail", "copilot-cred", _GITHUB_ENDPOINTS)
        _IN_FLIGHT_KEYS = list(pua._IN_FLIGHT)
        import gc

        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)
    assert _IN_FLIGHT_KEYS == []
    assert not any(
        "never retrieved" in str(context.get("message", "")) for _, context in captured if isinstance(context, dict)
    )


@pytest.mark.asyncio
async def test_per_user_streaming_call_writes_nothing_to_the_response_cache(per_user_credential, monkeypatch):
    """Per-user streamed completions must never be written to the shared response
    cache: the handler built before the session attach would otherwise use a stale
    request_kwargs copy without the session marker."""
    from litellm.caching import Cache
    from litellm.caching.caching_handler import LLMCachingHandler

    monkeypatch.setattr(litellm, "cache", Cache())
    handler = LLMCachingHandler(
        original_function=litellm.acompletion,
        request_kwargs={"model": "github_copilot/gpt-4o"},
        start_time=datetime.datetime.now(),
    )
    kwargs = {
        "model": "github_copilot/gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        GITHUB_COPILOT_USER_SESSION_KWARG_KEY: GithubCopilotUserSession(
            token="gh-token", api_base="https://api.githubcopilot.com"
        ),
    }
    await handler.async_get_cache(
        model="github_copilot/gpt-4o",
        original_function=litellm.acompletion,
        logging_obj=MagicMock(),
        start_time=datetime.datetime.now(),
        call_type="acompletion",
        kwargs=kwargs,
    )
    assert (
        handler.should_store_result_in_cache(original_function=litellm.acompletion, kwargs=handler.request_kwargs)
        is False
    )


@pytest.mark.asyncio
async def test_shared_streaming_call_still_writes_response_cache(tmp_path, monkeypatch):
    """Control: shared device-login streaming keeps caching normally."""
    _shared_login(tmp_path, monkeypatch)
    from litellm.caching import Cache
    from litellm.caching.caching_handler import LLMCachingHandler

    monkeypatch.setattr(litellm, "cache", Cache())
    handler = LLMCachingHandler(
        original_function=litellm.acompletion,
        request_kwargs={"model": "github_copilot/gpt-4o"},
        start_time=datetime.datetime.now(),
    )
    kwargs = {
        "model": "github_copilot/gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
    }
    await handler.async_get_cache(
        model="github_copilot/gpt-4o",
        original_function=litellm.acompletion,
        logging_obj=MagicMock(),
        start_time=datetime.datetime.now(),
        call_type="acompletion",
        kwargs=kwargs,
    )
    assert (
        handler.should_store_result_in_cache(original_function=litellm.acompletion, kwargs=handler.request_kwargs)
        is True
    )


def _per_user_router():
    return litellm.Router(
        model_list=[
            {
                "model_name": "copilot",
                "litellm_params": {
                    "model": "github_copilot/gpt-4.1",
                    "litellm_credential_name": "copilot-cred",
                },
            }
        ]
    )


def _route_with_credential_name(router: litellm.Router, credential_name: str) -> ModelResponse:
    return router.completion(
        model="copilot",
        messages=[{"role": "user", "content": "hi"}],
        litellm_credential_name=credential_name,
        mock_response="ok",
    )


def test_per_user_deployment_rejects_a_caller_credential_override(per_user_credential):
    """Caller kwargs win the litellm_params merge downstream, so the deployment
    layer is the last place that still sees both names: a different name on a
    per-user deployment must be refused there even if discovery missed the hop."""
    router: Final = _per_user_router()
    with pytest.raises(BadRequestError, match="litellm_credential_name cannot be overridden"):
        _route_with_credential_name(router, "shared-cred")


def test_per_user_deployment_allows_the_configured_credential_name(per_user_credential):
    """The configured name passes the deployment layer and reaches the per-user login, which asks the
    caller to connect GitHub Copilot since no user token is stored."""
    router: Final = _per_user_router()
    with pytest.raises(CallerCredentialAuthenticationError, match="copilot-cred"):
        _route_with_credential_name(router, "copilot-cred")


def test_shared_deployment_keeps_caller_credential_override():
    from litellm.llms.github_copilot.authenticator import Authenticator

    with (
        patch.object(litellm, "credential_list", [_credential(auth_type="shared")]),
        patch.object(Authenticator, "get_api_key", return_value="shared-token"),
    ):
        router: Final = _per_user_router()
        response: Final = _route_with_credential_name(router, "other-cred")
        assert response.choices[0].message.content == "ok"
