"""Unit tests for dynamic GitHub Copilot model catalog discovery."""

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from typing import Final
from unittest.mock import patch

import httpx
import pytest
import respx

import litellm
from litellm import utils as litellm_utils
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.github_copilot.app_auth import AppConfig, AppTokenManager
from litellm.llms.github_copilot.authenticator import Authenticator
from litellm.llms.github_copilot.model_info import (
    _TIMED_OUT_HOSTS,
    LIST_MODELS_TIMEOUT_SECONDS,
    GithubCopilotListingCaller,
    GithubCopilotModelInfo,
    github_copilot_listing_caller,
)
from litellm.llms.github_copilot.per_user_auth import _SESSION_CACHE, GithubCopilotUserSession
from litellm.types.router import LiteLLM_Params
from litellm.types.utils import CredentialItem, LlmProviders
from litellm.utils import ProviderConfigManager, get_valid_models

DEFAULT_API_BASE: Final = "https://api.githubcopilot.com"
BUSINESS_API_BASE: Final = "https://api.business.githubcopilot.com"
COPILOT_USER_URL: Final = "https://api.github.com/copilot_internal/user"
GHE_COPILOT_USER_URL: Final = "https://api.acme.ghe.com/copilot_internal/user"
GHE_API_BASE: Final = "https://copilot-api.acme.ghe.com"


class _StubAuthenticator(Authenticator):
    """Points at a test token file and fails loudly if interactive device login is ever triggered."""

    def __init__(self, access_token_file: str, *, api_base: str | None = None) -> None:
        self.access_token_file = access_token_file
        self._stub_api_base: Final = api_base
        self.api_base_timeouts: list[float | None] = []

    def _login(self) -> str:
        raise AssertionError("device-code login must never run during model listing")

    def get_api_base(self, *, timeout: float | None = None) -> str | None:
        self.api_base_timeouts.append(timeout)
        return self._stub_api_base


class _StubAppTokenManager(AppTokenManager):
    def __init__(self, resolver: Callable[[AppConfig], GithubCopilotUserSession]) -> None:
        super().__init__()
        self._resolver: Final = resolver

    def resolve(self, config: AppConfig) -> GithubCopilotUserSession:
        return self._resolver(config)


def _per_user_cred(name: str = "copilot-cred", host: str | None = None) -> CredentialItem:
    values: Final[dict[str, object]] = {
        "github_copilot_auth_type": "per_user_oauth",
        **({"github_copilot_host": host} if host is not None else {}),
    }
    return CredentialItem(credential_name=name, credential_values=values, credential_info={})


def _caller(
    user_id: str,
    token: str = "user-a-token",
    *,
    cred: str = "copilot-cred",
    host: str = "github.com",
) -> GithubCopilotListingCaller:
    return GithubCopilotListingCaller(
        user_id=user_id,
        connections={cred: {"access_token": token, "github_host": host}},
    )


def _capi_client(
    models_by_token: Mapping[str, object] | Callable[[httpx.Request], httpx.Response],
    *,
    api_base: str = DEFAULT_API_BASE,
    user_url: str = COPILOT_USER_URL,
    requests: list[httpx.Request] | None = None,
) -> HTTPHandler:
    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        if str(request.url) == user_url:
            return httpx.Response(200, json={"endpoints": {"api": api_base}}, request=request)
        if str(request.url) == f"{api_base}/models":
            if callable(models_by_token):
                return models_by_token(request)
            token: Final = request.headers.get("authorization", "").removeprefix("Bearer ")
            return httpx.Response(200, json={"data": models_by_token[token]}, request=request)
        pytest.fail(f"unexpected request to {request.url}")

    return HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))


@contextmanager
def _per_user_env(client: HTTPHandler, creds: list[CredentialItem] | None = None):
    with (
        patch.object(litellm, "credential_list", creds if creds is not None else [_per_user_cred()]),
        patch.object(litellm, "module_level_client", client),
    ):
        yield


@pytest.fixture(autouse=True)
def _reset_caches():
    litellm_utils._model_cache.flush_cache()
    _SESSION_CACHE.flush_cache()
    _TIMED_OUT_HOSTS.flush_cache()
    yield
    litellm_utils._model_cache.flush_cache()
    _SESSION_CACHE.flush_cache()
    _TIMED_OUT_HOSTS.flush_cache()


def test_model_info_registration_and_non_blocking_static_accessors(monkeypatch: pytest.MonkeyPatch) -> None:
    model_info: Final = ProviderConfigManager.get_provider_model_info(model=None, provider=LlmProviders.GITHUB_COPILOT)
    assert isinstance(model_info, GithubCopilotModelInfo)

    monkeypatch.delenv("GITHUB_COPILOT_API_BASE", raising=False)
    assert GithubCopilotModelInfo.get_api_key() is None
    assert GithubCopilotModelInfo.get_api_key("explicit-key") == "explicit-key"
    assert GithubCopilotModelInfo.get_api_base() == DEFAULT_API_BASE
    assert GithubCopilotModelInfo.get_api_base("https://custom.githubcopilot.com") == "https://custom.githubcopilot.com"

    caller: Final = _caller("user-a", "caller-secret-token")
    assert "caller-secret-token" not in repr(caller)


def test_per_user_discovery_filters_utility_embeddings_and_malformed_entries_with_timeouts() -> None:
    seen: list[httpx.Request] = []
    client: Final = _capi_client(
        {
            "user-a-token": [
                {"id": "gpt-4.1", "model_picker_enabled": True, "capabilities": {"type": "chat"}},
                {
                    "id": "acme-corp/my-byok/claude-sonnet-4",
                    "model_picker_enabled": True,
                    "capabilities": {"type": "chat"},
                },
                {"id": "gpt-4o-mini-utility", "model_picker_enabled": False, "capabilities": {"type": "chat"}},
                {"id": "text-embedding-3-small", "model_picker_enabled": False, "capabilities": {"type": "embeddings"}},
                {"id": "text-embedding-3-large", "model_picker_enabled": True, "capabilities": {"type": "embeddings"}},
                {"id": "copilot-codex", "model_picker_enabled": True, "capabilities": {"type": "completion"}},
                {"unexpected": "missing-id"},
                "not-a-dict",
                {"id": "minimal-model-without-optional-fields"},
            ]
        },
        api_base=BUSINESS_API_BASE,
        requests=seen,
    )
    model_info: Final = GithubCopilotModelInfo(client=client)

    with _per_user_env(client), github_copilot_listing_caller(_caller("user-a")):
        models: Final = model_info.discover_models({"litellm_credential_name": "copilot-cred"})

    assert models == [
        "github_copilot/gpt-4.1",
        "github_copilot/acme-corp/my-byok/claude-sonnet-4",
        "github_copilot/minimal-model-without-optional-fields",
    ]
    assert len(seen) == 2
    assert seen[0].headers["authorization"] == "token user-a-token"
    assert (seen[0].extensions.get("timeout") or {}).get("read") == pytest.approx(LIST_MODELS_TIMEOUT_SECONDS)
    assert seen[1].headers["authorization"] == "Bearer user-a-token"
    assert seen[1].headers["copilot-integration-id"] == "vscode-chat"
    assert (seen[1].extensions.get("timeout") or {}).get("read") == pytest.approx(LIST_MODELS_TIMEOUT_SECONDS)


def test_per_user_isolation_and_caching_through_available_models_cache() -> None:
    seen: list[httpx.Request] = []
    client: Final = _capi_client(
        {
            "token-a": [
                {"id": "claude-opus-4", "model_picker_enabled": True, "capabilities": {"type": "chat"}},
                {"id": "enterprise-byok/custom-model", "model_picker_enabled": True, "capabilities": {"type": "chat"}},
            ],
            "token-b": [{"id": "gpt-4o", "model_picker_enabled": True, "capabilities": {"type": "chat"}}],
        },
        requests=seen,
    )
    params: Final = LiteLLM_Params(model="github_copilot/*", litellm_credential_name="copilot-cred")

    with _per_user_env(client):
        with github_copilot_listing_caller(_caller("user-a", "token-a")):
            models_a: Final = get_valid_models(
                check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params
            )
        with github_copilot_listing_caller(_caller("user-b", "token-b")):
            models_b: Final = get_valid_models(
                check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params
            )
        with github_copilot_listing_caller(_caller("user-a", "token-a")):
            models_a_cached: Final = get_valid_models(
                check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params
            )

    assert models_a == ["github_copilot/claude-opus-4", "github_copilot/enterprise-byok/custom-model"]
    assert models_b == ["github_copilot/gpt-4o"]
    assert models_a_cached == models_a
    models_requests: Final = [req for req in seen if req.url.path == "/models"]
    assert len(models_requests) == 2


def test_token_rotation_connect_disconnect_and_ghe_isolation_use_distinct_cache_keys() -> None:
    fetched: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == COPILOT_USER_URL:
            return httpx.Response(200, json={"endpoints": {"api": DEFAULT_API_BASE}}, request=request)
        if str(request.url) == GHE_COPILOT_USER_URL:
            return httpx.Response(200, json={"endpoints": {"api": GHE_API_BASE}}, request=request)
        token: Final = request.headers.get("authorization", "").removeprefix("Bearer ")
        fetched.append(f"{request.url.host}:{token}")
        return httpx.Response(200, json={"data": [{"id": f"m-{token}"}]}, request=request)

    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))
    creds: Final = [_per_user_cred("copilot-cred"), _per_user_cred("ghe-cred", host="acme.ghe.com")]
    dotcom_params: Final = LiteLLM_Params(model="github_copilot/*", litellm_credential_name="copilot-cred")
    ghe_params: Final = LiteLLM_Params(model="github_copilot/*", litellm_credential_name="ghe-cred")

    with _per_user_env(client, creds=creds):
        with github_copilot_listing_caller(GithubCopilotListingCaller(user_id="u1", connections={})):
            assert get_valid_models(
                check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=dotcom_params
            ) == []
        with github_copilot_listing_caller(_caller("u1", "old-tok")):
            assert get_valid_models(
                check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=dotcom_params
            ) == ["github_copilot/m-old-tok"]
        with github_copilot_listing_caller(_caller("u1", "new-tok")):
            assert get_valid_models(
                check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=dotcom_params
            ) == ["github_copilot/m-new-tok"]
        with github_copilot_listing_caller(_caller("u1", "ghe-tok", cred="ghe-cred", host="acme.ghe.com")):
            assert get_valid_models(
                check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=ghe_params
            ) == ["github_copilot/m-ghe-tok"]
        with github_copilot_listing_caller(GithubCopilotListingCaller(user_id="u1", connections={})):
            assert get_valid_models(
                check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=dotcom_params
            ) == []

    assert fetched == [
        "api.githubcopilot.com:old-tok",
        "api.githubcopilot.com:new-tok",
        "copilot-api.acme.ghe.com:ghe-tok",
    ]


def test_unauthenticated_and_unresolved_named_credentials_fail_closed(tmp_path) -> None:
    token_file: Final = tmp_path / "access-token"
    token_file.write_text("shared-host-token")
    seen: list[httpx.Request] = []
    client: Final = _capi_client({"shared-host-token": [{"id": "shared-model"}]}, requests=seen)
    model_info: Final = GithubCopilotModelInfo(
        authenticator=_StubAuthenticator(str(token_file), api_base=DEFAULT_API_BASE),
        client=client,
    )

    with _per_user_env(client):
        assert model_info.discover_models({"litellm_credential_name": "deleted-credential"}) == []
        assert model_info.discover_models({"litellm_credential_name": "copilot-cred"}) == []
        with github_copilot_listing_caller(GithubCopilotListingCaller(user_id="user-x", connections={})):
            assert model_info.discover_models({"litellm_credential_name": "copilot-cred"}) == []
        with github_copilot_listing_caller(_caller("user-x", "ghe-token", host="acme.ghe.com")):
            assert model_info.discover_models({"litellm_credential_name": "copilot-cred"}) == []

    assert seen == []


def test_deployment_api_key_lists_the_shared_login_that_chat_sends(tmp_path) -> None:
    token_file: Final = tmp_path / "access-token"
    token_file.write_text("shared-disk-token")
    seen: list[httpx.Request] = []
    client: Final = _capi_client({"shared-disk-token": [{"id": "shared-model"}]}, requests=seen)
    model_info: Final = GithubCopilotModelInfo(
        authenticator=_StubAuthenticator(str(token_file), api_base=DEFAULT_API_BASE),
        client=client,
    )

    assert model_info.get_models(api_key="deployment-token", api_base=DEFAULT_API_BASE) == [
        "github_copilot/shared-model"
    ]
    assert [request.headers["authorization"] for request in seen] == ["Bearer shared-disk-token"]


def test_header_override_in_another_letter_case_replaces_the_default_on_the_models_call(tmp_path) -> None:
    token_file: Final = tmp_path / "access-token"
    token_file.write_text("shared-disk-token")
    seen: list[httpx.Request] = []
    client: Final = _capi_client({"shared-disk-token": [{"id": "shared-model"}]}, requests=seen)
    model_info: Final = GithubCopilotModelInfo(
        authenticator=_StubAuthenticator(str(token_file), api_base=DEFAULT_API_BASE),
        client=client,
    )

    listed: Final = model_info.discover_models(
        litellm_params={"extra_headers": {"Copilot-Integration-Id": "copilot-developer-cli"}}
    )

    assert listed == ["github_copilot/shared-model"]
    assert seen[0].headers.get_list("copilot-integration-id") == ["copilot-developer-cli"]


@respx.mock
def test_shared_mode_omits_without_token_and_caches_before_api_base_lookup(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.delenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_API_BASE", raising=False)
    user_lookup: Final = respx.get(COPILOT_USER_URL).respond(200, json={"endpoints": {"api": DEFAULT_API_BASE}})
    catalog: Final = respx.get(f"{DEFAULT_API_BASE}/models").respond(
        200,
        json={
            "data": [
                {"id": "gpt-4.1", "model_picker_enabled": True, "capabilities": {"type": "chat"}},
                {"id": "gpt-4o-mini-utility", "model_picker_enabled": False, "capabilities": {"type": "chat"}},
            ]
        },
    )
    params: Final = LiteLLM_Params(model="github_copilot/*")

    without_login: Final = get_valid_models(
        check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params
    )
    calls_without_login: Final = (user_lookup.call_count, catalog.call_count)
    (tmp_path / "access-token").write_text("shared-login-for-the-listing-cache-test\n")
    first: Final = get_valid_models(
        check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params
    )
    second: Final = get_valid_models(
        check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params
    )

    assert (without_login, calls_without_login) == ([], (0, 0))
    assert first == ["github_copilot/gpt-4.1"]
    assert second == first
    assert (user_lookup.call_count, catalog.call_count) == (1, 1)
    assert user_lookup.calls.last.request.extensions["timeout"]["read"] == LIST_MODELS_TIMEOUT_SECONDS


@respx.mock
def test_a_github_timeout_skips_other_copilot_deployments_on_that_host_during_the_cooldown(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.delenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_API_BASE", raising=False)
    (tmp_path / "access-token").write_text("shared-login-for-the-timeout-cooldown-test\n")
    _ = respx.get(COPILOT_USER_URL).respond(200, json={"endpoints": {"api": DEFAULT_API_BASE}})
    catalog: Final = respx.get(f"{DEFAULT_API_BASE}/models").mock(side_effect=httpx.ReadTimeout("copilot hung"))
    deployments: Final = (
        LiteLLM_Params(model="github_copilot/*"),
        LiteLLM_Params(model="github_copilot/*", extra_headers={"Editor-Version": "vscode/1.99.0"}),
    )

    listings: Final = tuple(
        get_valid_models(check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params)
        for params in deployments
    )

    assert (listings, catalog.call_count) == (([], []), 1)


def test_github_app_mode_sends_cli_integration_id_and_lists_models() -> None:
    seen: list[httpx.Request] = []
    client: Final = _capi_client(
        {
            "app-install-token": [
                {"id": "claude-sonnet-4", "model_picker_enabled": True, "capabilities": {"type": "chat"}}
            ]
        },
        requests=seen,
    )
    app_cred: Final = CredentialItem(
        credential_name="copilot-app-cred",
        credential_values={
            "github_copilot_auth_type": "github_app",
            "github_copilot_app_id": "12345",
            "github_copilot_app_installation_id": 67890,
            "github_copilot_app_private_key_ref": "env/APP_KEY",
        },
        credential_info={},
    )
    app_manager: Final = _StubAppTokenManager(
        lambda cfg: GithubCopilotUserSession(token="app-install-token", api_base=cfg.api_base, is_app=True)
    )
    model_info: Final = GithubCopilotModelInfo(client=client, app_token_manager=app_manager)

    with _per_user_env(client, creds=[app_cred]):
        models: Final = model_info.discover_models({"litellm_credential_name": "copilot-app-cred"})

    assert models == ["github_copilot/claude-sonnet-4"]
    assert seen[0].headers["authorization"] == "Bearer app-install-token"
    assert seen[0].headers["copilot-integration-id"] == "copilot-developer-cli"


def test_timeout_triggers_available_models_cache_failure_cooldown() -> None:
    capi_calls: list[int] = []

    def timeout_models(_request: httpx.Request) -> httpx.Response:
        capi_calls.append(1)
        raise httpx.ReadTimeout("capi timed out")

    client: Final = _capi_client(timeout_models)
    params: Final = LiteLLM_Params(model="github_copilot/*", litellm_credential_name="copilot-cred")

    with _per_user_env(client), github_copilot_listing_caller(_caller("user-a")):
        assert (
            get_valid_models(check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params)
            == []
        )
        assert (
            get_valid_models(check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params)
            == []
        )

    assert len(capi_calls) == 1


def test_user_lookup_timeout_triggers_available_models_cache_failure_cooldown() -> None:
    lookup_calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == COPILOT_USER_URL:
            lookup_calls.append(1)
            raise httpx.ReadTimeout("user lookup timed out")
        pytest.fail(f"unexpected request to {request.url}")

    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))
    params: Final = LiteLLM_Params(model="github_copilot/*", litellm_credential_name="copilot-cred")

    with _per_user_env(client), github_copilot_listing_caller(_caller("user-a")):
        listings: Final = tuple(
            get_valid_models(check_provider_endpoint=True, custom_llm_provider="github_copilot", litellm_params=params)
            for _ in range(2)
        )

    assert listings == ([], [])
    assert len(lookup_calls) == 1


@pytest.mark.parametrize("status_code", [401, 403, 404])
def test_auth_rejection_returns_empty_and_evicts_user_session_without_device_login(status_code: int) -> None:
    client: Final = _capi_client(
        lambda request: httpx.Response(status_code, json={"error": "secret-upstream-detail"}, request=request)
    )
    model_info: Final = GithubCopilotModelInfo(client=client)

    with _per_user_env(client), github_copilot_listing_caller(_caller("user-a")):
        assert model_info.discover_models({"litellm_credential_name": "copilot-cred"}) == []
        assert _SESSION_CACHE.get_cache("user-a\x00copilot-cred\x00github.com") is None
