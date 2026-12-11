import asyncio
import io
import json
import sys
import threading
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx
from openai import DEFAULT_MAX_RETRIES as OPENAI_SDK_DEFAULT_MAX_RETRIES
from openai import APIStatusError, AsyncOpenAI, BadRequestError, OpenAI

import litellm
from litellm.containers import alist_container_files, aretrieve_container, list_container_files
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.llms.litellm_proxy.responses.transformation import LiteLLMProxyResponsesAPIConfig
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.llms.openai.common_utils import BaseOpenAILLM, OpenAIError
from litellm.llms.openai.containers.transformation import OpenAIContainerConfig
from litellm.llms.openai.evals.transformation import OpenAIEvalsConfig
from litellm.llms.openai.image_edit.transformation import OpenAIImageEditConfig
from litellm.llms.openai.openai import OpenAIChatCompletion
from litellm.llms.openai.responses.count_tokens.token_counter import OpenAITokenCounter
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.llms.openai.vector_store_files.transformation import OpenAIVectorStoreFilesConfig
from litellm.llms.openai.vector_stores.transformation import OpenAIVectorStoreConfig
from litellm.llms.openai.videos.transformation import OpenAIVideoConfig
from litellm.llms.openai.workload_identity import (
    FEDERATED_BATCH_CREATE_MESSAGE,
    OpenAIWorkloadIdentityConfig,
    _workload_identity_auth,
    build_async_openai_client,
    build_openai_client,
    get_workload_identity_bearer_token,
    resolve_openai_bearer_token,
    resolve_openai_workload_identity_config,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.workload_identity import OPENAI_WIF_KWARGS_KEYS

TOKEN_EXCHANGE_URL: Final = "https://auth.openai.com/oauth/token"
CHAT_COMPLETIONS_URL: Final = "https://api.openai.com/v1/chat/completions"
EMBEDDINGS_URL: Final = "https://api.openai.com/v1/embeddings"
MODELS_URL: Final = "https://api.openai.com/v1/models"
CHAT_COMPLETION_BODY: Final = {
    "id": "chatcmpl-wif",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture(autouse=True)
def mock_sdk_token_exchange_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    native_client_factory: Final = getattr(sys.modules.get("openai.auth._workload"), "DefaultHttpx2Client", None)
    if native_client_factory is not None:
        import httpx2

        def handle_exchange(request: httpx2.Request) -> httpx2.Response:
            response: Final = respx.mock.handler(
                httpx.Request(request.method, str(request.url), headers=dict(request.headers), content=request.content)
            )
            return httpx2.Response(response.status_code, headers=dict(response.headers), content=response.content)

        monkeypatch.setattr(
            "openai.auth._workload.DefaultHttpx2Client",
            partial(native_client_factory, transport=httpx2.MockTransport(handle_exchange), trust_env=False),
        )


@pytest.fixture
def wif_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OpenAIWorkloadIdentityConfig:
    token_file: Final = tmp_path / "subject_token.jwt"
    token_file.write_text("subject-token-from-file")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setenv("OPENAI_IDENTITY_PROVIDER_ID", "idp_test123")
    monkeypatch.setenv("OPENAI_SERVICE_ACCOUNT_ID", "user-test456")
    monkeypatch.setenv("OPENAI_IDENTITY_TOKEN_FILE", str(token_file))
    _workload_identity_auth.cache_clear()
    litellm.in_memory_llm_clients_cache.flush_cache()
    return OpenAIWorkloadIdentityConfig(
        identity_provider_id="idp_test123",
        service_account_id="user-test456",
        token_file=str(token_file),
    )


def mock_token_exchange(access_token: str = "exchanged-bearer-token") -> respx.Route:
    return respx.post(TOKEN_EXCHANGE_URL).mock(
        return_value=httpx.Response(200, json={"access_token": access_token, "expires_in": 3600})
    )


class TestResolveConfig:
    def test_resolves_from_env(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        assert resolve_openai_workload_identity_config(api_key=None, api_base=None) == wif_env

    def test_static_api_key_wins(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        assert resolve_openai_workload_identity_config(api_key="sk-static", api_base=None) is None

    def test_env_openai_api_key_wins(
        self, wif_env: OpenAIWorkloadIdentityConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        assert resolve_openai_workload_identity_config(api_key=None, api_base=None) is None

    @pytest.mark.parametrize("empty_key", ["", "   "])
    def test_empty_api_key_arg_does_not_disable_wif(
        self, wif_env: OpenAIWorkloadIdentityConfig, empty_key: str
    ) -> None:
        assert resolve_openai_workload_identity_config(api_key=empty_key, api_base=None) == wif_env

    @pytest.mark.parametrize("empty_key", ["", "   "])
    def test_empty_env_openai_api_key_does_not_disable_wif(
        self, wif_env: OpenAIWorkloadIdentityConfig, monkeypatch: pytest.MonkeyPatch, empty_key: str
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", empty_key)
        assert resolve_openai_workload_identity_config(api_key=None, api_base=None) == wif_env

    def test_foreign_api_base_disables(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        assert resolve_openai_workload_identity_config(api_key=None, api_base="https://my-vllm.internal/v1") is None

    def test_openai_api_base_allows(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        assert resolve_openai_workload_identity_config(api_key=None, api_base="https://api.openai.com/v1") == wif_env

    def test_plaintext_http_api_base_disables(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        assert resolve_openai_workload_identity_config(api_key=None, api_base="http://api.openai.com/v1") is None

    @pytest.mark.parametrize(
        "api_base",
        (
            "https://southcentralus.privatelink.api.openai.com/v1",
            "https://eu.api.openai.com/v1",
            "https://us.api.openai.com/v1",
        ),
    )
    def test_openai_backed_api_base_allows(self, wif_env: OpenAIWorkloadIdentityConfig, api_base: str) -> None:
        assert resolve_openai_workload_identity_config(api_key=None, api_base=api_base) == wif_env

    @pytest.mark.parametrize(
        "api_base",
        (
            "https://api.openai.com.evil.example/v1",
            "https://openai.com/v1",
            "https://euapi.openai.com/v1",
            "http://southcentralus.privatelink.api.openai.com/v1",
        ),
    )
    def test_lookalike_or_plaintext_api_base_disables(
        self, wif_env: OpenAIWorkloadIdentityConfig, api_base: str
    ) -> None:
        assert resolve_openai_workload_identity_config(api_key=None, api_base=api_base) is None

    def test_foreign_env_base_url_disables(
        self, wif_env: OpenAIWorkloadIdentityConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_BASE_URL", "https://my-vllm.internal/v1")
        assert resolve_openai_workload_identity_config(api_key=None, api_base=None) is None

    def test_openai_env_base_url_allows(
        self, wif_env: OpenAIWorkloadIdentityConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        assert resolve_openai_workload_identity_config(api_key=None, api_base=None) == wif_env

    def test_foreign_litellm_api_base_disables(
        self, wif_env: OpenAIWorkloadIdentityConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "api_base", "https://my-vllm.internal/v1")
        assert resolve_openai_workload_identity_config(api_key=None, api_base=None) is None

    @pytest.mark.parametrize(
        "missing_var",
        ["OPENAI_IDENTITY_PROVIDER_ID", "OPENAI_SERVICE_ACCOUNT_ID", "OPENAI_IDENTITY_TOKEN_FILE"],
    )
    def test_partial_env_disables(
        self, wif_env: OpenAIWorkloadIdentityConfig, monkeypatch: pytest.MonkeyPatch, missing_var: str
    ) -> None:
        monkeypatch.delenv(missing_var)
        assert resolve_openai_workload_identity_config(api_key=None, api_base=None) is None


class TestTokenExchange:
    @respx.mock
    def test_exchanges_subject_token_for_bearer(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        route: Final = mock_token_exchange()
        assert get_workload_identity_bearer_token(wif_env) == "exchanged-bearer-token"
        request_body: Final = json.loads(route.calls.last.request.content)
        assert request_body["grant_type"] == "urn:ietf:params:oauth:grant-type:token-exchange"
        assert request_body["subject_token"] == "subject-token-from-file"
        assert request_body["subject_token_type"] == "urn:ietf:params:oauth:token-type:jwt"
        assert request_body["identity_provider_id"] == "idp_test123"
        assert request_body["service_account_id"] == "user-test456"

    @respx.mock
    def test_token_cached_across_mints(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        route: Final = mock_token_exchange()
        first: Final = get_workload_identity_bearer_token(wif_env)
        second: Final = get_workload_identity_bearer_token(wif_env)
        assert first == second == "exchanged-bearer-token"
        assert route.call_count == 1

    @respx.mock
    def test_more_identities_than_the_old_cache_ceiling_stay_cached(
        self, wif_env: OpenAIWorkloadIdentityConfig
    ) -> None:
        route: Final = mock_token_exchange()
        identities: Final = tuple(
            OpenAIWorkloadIdentityConfig(
                identity_provider_id=wif_env.identity_provider_id,
                service_account_id=f"user-{index}",
                token_file=wif_env.token_file,
            )
            for index in range(24)
        )
        for identity in identities:
            assert get_workload_identity_bearer_token(identity) == "exchanged-bearer-token"
        for identity in identities:
            assert get_workload_identity_bearer_token(identity) == "exchanged-bearer-token"
        assert route.call_count == len(identities)

    def test_old_sdk_raises_upgrade_error(
        self, wif_env: OpenAIWorkloadIdentityConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import openai as openai_module

        monkeypatch.delattr(openai_module, "auth", raising=False)
        monkeypatch.setitem(sys.modules, "openai.auth", None)
        with pytest.raises(OpenAIError, match=r"openai>=2\.32\.0"):
            wif_env.to_sdk_workload_identity()


class TestClientConstruction:
    def test_sync_client_uses_workload_identity(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        client: Final = OpenAIChatCompletion().get_openai_client(is_async=False, api_key=None, api_base=None)
        assert isinstance(client, OpenAI)
        assert client.api_key == "workload-identity-auth"
        assert client._workload_identity_auth is not None

    def test_async_client_uses_workload_identity(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        client: Final = OpenAIChatCompletion().get_openai_client(is_async=True, api_key=None, api_base=None)
        assert isinstance(client, AsyncOpenAI)
        assert client.api_key == "workload-identity-auth"
        assert client._workload_identity_auth is not None

    def test_privatelink_client_uses_workload_identity(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        client: Final = OpenAIChatCompletion().get_openai_client(
            is_async=False, api_key=None, api_base="https://southcentralus.privatelink.api.openai.com/v1"
        )
        assert isinstance(client, OpenAI)
        assert client.api_key == "workload-identity-auth"
        assert client._workload_identity_auth is not None

    def test_static_key_client_unaffected(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        client: Final = OpenAIChatCompletion().get_openai_client(is_async=False, api_key="sk-static", api_base=None)
        assert isinstance(client, OpenAI)
        assert client.api_key == "sk-static"
        assert client._workload_identity_auth is None

    def test_cache_key_separates_wif_identities(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        other_config: Final = OpenAIWorkloadIdentityConfig(
            identity_provider_id="idp_other",
            service_account_id="user-other",
            token_file=wif_env.token_file,
        )
        keys: Final = tuple(
            BaseOpenAILLM.get_openai_client_cache_key(
                client_initialization_params={"api_key": None, "is_async": False, "workload_identity_config": config},
                client_type="openai",
            )
            for config in (wif_env, other_config, None)
        )
        assert len(set(keys)) == 3

    @respx.mock
    def test_request_carries_exchanged_bearer(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        mock_token_exchange()
        completion_route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-wif",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )
        )
        client = OpenAIChatCompletion().get_openai_client(is_async=False, api_key=None, api_base=None)
        assert isinstance(client, OpenAI)
        client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
        auth_header: Final = completion_route.calls.last.request.headers["Authorization"]
        assert auth_header == "Bearer exchanged-bearer-token"


class TestResponsesValidateEnvironment:
    @respx.mock
    def test_mints_bearer_when_wif_configured(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        mock_token_exchange()
        headers: Final = OpenAIResponsesAPIConfig().validate_environment(
            headers={}, model="gpt-4o-mini", litellm_params=GenericLiteLLMParams()
        )
        assert headers["Authorization"] == "Bearer exchanged-bearer-token"

    def test_static_key_wins(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        headers: Final = OpenAIResponsesAPIConfig().validate_environment(
            headers={}, model="gpt-4o-mini", litellm_params=GenericLiteLLMParams(api_key="sk-responses")
        )
        assert headers["Authorization"] == "Bearer sk-responses"

    def test_foreign_api_base_skips_wif(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        headers: Final = OpenAIResponsesAPIConfig().validate_environment(
            headers={},
            model="gpt-4o-mini",
            litellm_params=GenericLiteLLMParams(api_base="https://my-vllm.internal/v1"),
        )
        assert headers["Authorization"] == "Bearer None"

    @respx.mock
    def test_privatelink_api_base_mints_bearer(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        mock_token_exchange()
        headers: Final = OpenAIResponsesAPIConfig().validate_environment(
            headers={},
            model="gpt-4o-mini",
            litellm_params=GenericLiteLLMParams(api_base="https://southcentralus.privatelink.api.openai.com/v1"),
        )
        assert headers["Authorization"] == "Bearer exchanged-bearer-token"

    def test_litellm_proxy_subclass_never_mints_wif(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        headers: Final = LiteLLMProxyResponsesAPIConfig().validate_environment(
            headers={}, model="gpt-4o-mini", litellm_params=GenericLiteLLMParams()
        )
        assert headers["Authorization"] == "Bearer None"


@pytest.fixture
def deployment_wif(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, str]:
    token_file: Final = tmp_path / "deployment_subject_token.jwt"
    token_file.write_text("subject-token-from-deployment-file")
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_IDENTITY_PROVIDER_ID",
        "OPENAI_SERVICE_ACCOUNT_ID",
        "OPENAI_IDENTITY_TOKEN_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _workload_identity_auth.cache_clear()
    litellm.in_memory_llm_clients_cache.flush_cache()
    return {
        "openai_identity_provider_id": "idp_deployment",
        "openai_service_account_id": "user-deployment",
        "openai_identity_token_file": str(token_file),
    }


def deployment_config(deployment_wif: dict[str, str]) -> OpenAIWorkloadIdentityConfig:
    return OpenAIWorkloadIdentityConfig(
        identity_provider_id="idp_deployment",
        service_account_id="user-deployment",
        token_file=deployment_wif["openai_identity_token_file"],
    )


def mock_chat_completions() -> respx.Route:
    return respx.post(CHAT_COMPLETIONS_URL).mock(return_value=httpx.Response(200, json=CHAT_COMPLETION_BODY))


def mock_streaming_chat_completions() -> respx.Route:
    chunk: Final = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    events: Final = (
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    )
    body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return respx.post(CHAT_COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)
    )


class TestResolveConfigFromDeployment:
    def test_resolves_from_litellm_params_without_env(self, deployment_wif: dict[str, str]) -> None:
        assert resolve_openai_workload_identity_config(
            api_key=None, api_base=None, litellm_params=deployment_wif
        ) == deployment_config(deployment_wif)

    def test_env_alone_disables_nothing_when_params_are_absent(self, deployment_wif: dict[str, str]) -> None:
        assert resolve_openai_workload_identity_config(api_key=None, api_base=None, litellm_params=None) is None

    def test_unrelated_litellm_params_do_not_resolve(self, deployment_wif: dict[str, str]) -> None:
        assert (
            resolve_openai_workload_identity_config(api_key=None, api_base=None, litellm_params={"model": "gpt-4o"})
            is None
        )

    def test_litellm_params_beat_env(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        config: Final = resolve_openai_workload_identity_config(
            api_key=None,
            api_base=None,
            litellm_params={
                "openai_identity_provider_id": "idp_deployment",
                "openai_service_account_id": "user-deployment",
                "openai_identity_token_file": wif_env.token_file,
            },
        )
        assert config == OpenAIWorkloadIdentityConfig(
            identity_provider_id="idp_deployment",
            service_account_id="user-deployment",
            token_file=wif_env.token_file,
        )

    def test_partial_litellm_params_fill_from_env_per_field(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        config: Final = resolve_openai_workload_identity_config(
            api_key=None, api_base=None, litellm_params={"openai_identity_provider_id": "idp_deployment"}
        )
        assert config == OpenAIWorkloadIdentityConfig(
            identity_provider_id="idp_deployment",
            service_account_id=wif_env.service_account_id,
            token_file=wif_env.token_file,
        )

    @pytest.mark.parametrize("blank", ["", None, 7])
    def test_blank_or_non_string_param_falls_back_to_env(
        self, wif_env: OpenAIWorkloadIdentityConfig, blank: object
    ) -> None:
        config: Final = resolve_openai_workload_identity_config(
            api_key=None, api_base=None, litellm_params={"openai_identity_provider_id": blank}
        )
        assert config == wif_env

    @pytest.mark.parametrize("missing_key", sorted(OPENAI_WIF_KWARGS_KEYS))
    def test_partial_litellm_params_without_env_raise_naming_the_missing_field(
        self, deployment_wif: dict[str, str], missing_key: str
    ) -> None:
        subset: Final = {key: value for key, value in deployment_wif.items() if key != missing_key}
        with pytest.raises(OpenAIError) as error:
            resolve_openai_workload_identity_config(api_key=None, api_base=None, litellm_params=subset)
        assert error.value.status_code == 401
        assert f"missing {missing_key}." in error.value.message
        assert all(key not in error.value.message.split(".")[0] for key in subset)

    @respx.mock
    @pytest.mark.parametrize(
        "call",
        [
            partial(litellm.completion, model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]),
            partial(litellm.image_generation, model="openai/gpt-image-2", prompt="a cat"),
        ],
        ids=["chat", "image"],
    )
    def test_partial_deployment_identity_surfaces_as_an_auth_error_naming_the_gap(
        self, deployment_wif: dict[str, str], call: Callable[..., object]
    ) -> None:
        subset: Final = {key: value for key, value in deployment_wif.items() if key != "openai_service_account_id"}
        with pytest.raises(litellm.AuthenticationError) as error:
            call(**subset)
        assert error.value.status_code == 401
        assert "missing openai_service_account_id." in error.value.message

    def test_partial_litellm_params_fall_back_to_the_process_key(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        subset: Final = {key: value for key, value in deployment_wif.items() if key != "openai_identity_token_file"}
        assert (
            resolve_openai_workload_identity_config(api_key="sk-from-env", api_base=None, litellm_params=subset) is None
        )

    def test_deployment_key_equal_to_the_process_key_still_wins(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-shared")
        assert (
            resolve_openai_workload_identity_config(
                api_key="sk-shared", api_base=None, litellm_params={**deployment_wif, "api_key": "sk-shared"}
            )
            is None
        )

    def test_partial_litellm_params_yield_to_the_deployments_own_key(self, deployment_wif: dict[str, str]) -> None:
        subset: Final = {key: value for key, value in deployment_wif.items() if key != "openai_identity_token_file"}
        assert (
            resolve_openai_workload_identity_config(api_key="sk-static", api_base=None, litellm_params=subset) is None
        )

    def test_static_api_key_beats_litellm_params(self, deployment_wif: dict[str, str]) -> None:
        assert (
            resolve_openai_workload_identity_config(api_key="sk-static", api_base=None, litellm_params=deployment_wif)
            is None
        )

    def test_env_openai_api_key_beats_deployment_identity(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        assert (
            resolve_openai_workload_identity_config(api_key=None, api_base=None, litellm_params=deployment_wif) is None
        )

    @pytest.mark.parametrize("global_attr", ["api_key", "openai_key"])
    def test_litellm_module_key_beats_deployment_identity(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch, global_attr: str
    ) -> None:
        monkeypatch.setattr(litellm, global_attr, "sk-module-global")
        assert (
            resolve_openai_bearer_token(api_key=None, api_base=None, litellm_params=deployment_wif)
            == "sk-module-global"
        )

    def test_foreign_api_base_disables_deployment_wif(self, deployment_wif: dict[str, str]) -> None:
        assert (
            resolve_openai_workload_identity_config(
                api_key=None, api_base="https://my-vllm.internal/v1", litellm_params=deployment_wif
            )
            is None
        )


class TestDeploymentClientConstruction:
    def test_sync_client_from_deployment_params(self, deployment_wif: dict[str, str]) -> None:
        client: Final = OpenAIChatCompletion().get_openai_client(
            is_async=False, api_key=None, api_base=None, litellm_params=deployment_wif
        )
        assert isinstance(client, OpenAI)
        assert client.api_key == "workload-identity-auth"
        assert client._workload_identity_auth is not None

    def test_async_client_from_deployment_params(self, deployment_wif: dict[str, str]) -> None:
        client: Final = OpenAIChatCompletion().get_openai_client(
            is_async=True, api_key=None, api_base=None, litellm_params=deployment_wif
        )
        assert isinstance(client, AsyncOpenAI)
        assert client._workload_identity_auth is not None

    def test_distinct_deployments_get_distinct_cached_clients(self, deployment_wif: dict[str, str]) -> None:
        other_deployment: Final = {**deployment_wif, "openai_service_account_id": "user-other"}
        handler: Final = OpenAIChatCompletion()
        first: Final = handler.get_openai_client(
            is_async=False, api_key=None, api_base=None, litellm_params=deployment_wif
        )
        second: Final = handler.get_openai_client(
            is_async=False, api_key=None, api_base=None, litellm_params=other_deployment
        )
        again: Final = handler.get_openai_client(
            is_async=False, api_key=None, api_base=None, litellm_params=dict(deployment_wif)
        )
        assert first is not second
        assert again is first

    def test_builders_reuse_cached_client_per_identity(self, deployment_wif: dict[str, str]) -> None:
        other_deployment: Final = {**deployment_wif, "openai_service_account_id": "user-other"}
        first: Final = build_openai_client(api_key=None, api_base=None, litellm_params=deployment_wif)
        again: Final = build_openai_client(api_key=None, api_base=None, litellm_params=dict(deployment_wif))
        other: Final = build_openai_client(api_key=None, api_base=None, litellm_params=other_deployment)
        async_first: Final = build_async_openai_client(api_key=None, api_base=None, litellm_params=deployment_wif)
        async_again: Final = build_async_openai_client(api_key=None, api_base=None, litellm_params=deployment_wif)
        assert again is first
        assert other is not first
        assert async_again is async_first
        assert isinstance(async_first, AsyncOpenAI)

    @pytest.mark.parametrize("builder", [build_openai_client, build_async_openai_client])
    def test_unset_max_retries_keep_the_sdk_default_and_explicit_ones_stick(
        self, deployment_wif: dict[str, str], builder: Callable[..., OpenAI | AsyncOpenAI]
    ) -> None:
        assert (
            builder(api_key="sk-static", api_base=None, max_retries=None).max_retries == OPENAI_SDK_DEFAULT_MAX_RETRIES
        )
        assert builder(api_key=None, api_base=None, max_retries=None, litellm_params=deployment_wif).max_retries == (
            OPENAI_SDK_DEFAULT_MAX_RETRIES
        )
        assert builder(api_key=None, api_base=None, max_retries=0, litellm_params=deployment_wif).max_retries == 0

    def test_builders_never_cache_static_key_clients(self) -> None:
        first: Final = build_openai_client(api_key="sk-static", api_base=None, litellm_params=None)
        again: Final = build_openai_client(api_key="sk-static", api_base=None, litellm_params=None)
        assert again is not first

    @respx.mock
    def test_shared_workload_identity_client_never_borrows_the_callers_transport(
        self, deployment_wif: dict[str, str]
    ) -> None:
        mock_token_exchange("process-transport-bearer")
        models_route: Final = respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"object": "list", "data": []})
        )
        caller_transport: Final = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(418)))

        federated: Final = build_openai_client(
            api_key=None,
            api_base=None,
            litellm_params=deployment_wif,
            static_key_http_client_factory=lambda: caller_transport,
        )
        federated.models.list()
        static: Final = build_openai_client(
            api_key="sk-static",
            api_base=None,
            litellm_params=None,
            static_key_http_client_factory=lambda: caller_transport,
        )
        with pytest.raises(APIStatusError) as static_error:
            static.models.list()

        assert models_route.calls.last.request.headers["Authorization"] == "Bearer process-transport-bearer"
        assert static_error.value.status_code == 418

    def test_federated_builders_never_call_the_static_key_client_factory(self, deployment_wif: dict[str, str]) -> None:
        def factory_that_must_stay_cold() -> httpx.Client | None:
            raise AssertionError("static-key http client built on the federated path")

        async def async_factory_that_must_stay_cold() -> httpx.AsyncClient | None:
            raise AssertionError("static-key async http client built on the federated path")

        assert isinstance(
            build_openai_client(
                api_key=None,
                api_base=None,
                litellm_params=deployment_wif,
                static_key_http_client_factory=factory_that_must_stay_cold,
            ),
            OpenAI,
        )
        assert isinstance(
            build_async_openai_client(
                api_key=None,
                api_base=None,
                litellm_params=deployment_wif,
                static_key_http_client_factory=async_factory_that_must_stay_cold,
            ),
            AsyncOpenAI,
        )

    @respx.mock
    @pytest.mark.asyncio
    async def test_shared_workload_identity_client_rides_the_process_session(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_token_exchange("session-bearer")
        session_models: Final = {"object": "list", "data": [{"id": "model-from-process-session", "object": "model"}]}
        monkeypatch.setattr(
            litellm,
            "aclient_session",
            httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=session_models))),
        )

        federated: Final = build_async_openai_client(api_key=None, api_base=None, litellm_params=deployment_wif)
        listed: Final = await federated.models.list()

        assert [model.id for model in listed.data] == ["model-from-process-session"]

    @respx.mock
    def test_completion_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("deployment-bearer")
        completion_route: Final = mock_chat_completions()

        response: Final = litellm.completion(
            model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], **deployment_wif
        )

        assert response.choices[0].message.content == "ok"
        request: Final = completion_route.calls.last.request
        assert request.headers["Authorization"] == "Bearer deployment-bearer"
        assert not any(key.startswith("openai_") for key in json.loads(request.content))

    @respx.mock
    def test_streaming_completion_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("stream-bearer")
        stream_route: Final = mock_streaming_chat_completions()

        chunks: Final = tuple(
            litellm.completion(
                model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], stream=True, **deployment_wif
            )
        )

        assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "ok"
        assert stream_route.calls.last.request.headers["Authorization"] == "Bearer stream-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_streaming_completion_kwargs_carry_exchanged_bearer(
        self, deployment_wif: dict[str, str]
    ) -> None:
        mock_token_exchange("async-stream-bearer")
        stream_route: Final = mock_streaming_chat_completions()

        stream: Final = await litellm.acompletion(
            model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], stream=True, **deployment_wif
        )
        chunks: Final = tuple([chunk async for chunk in stream])

        assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "ok"
        assert stream_route.calls.last.request.headers["Authorization"] == "Bearer async-stream-bearer"

    @respx.mock
    def test_router_deployment_without_api_key_authenticates_via_token_exchange(
        self, deployment_wif: dict[str, str]
    ) -> None:
        exchange_route: Final = mock_token_exchange("router-bearer")
        completion_route: Final = mock_chat_completions()
        router: Final = litellm.Router(
            model_list=[{"model_name": "wif-gpt", "litellm_params": {"model": "openai/gpt-4o-mini", **deployment_wif}}]
        )

        response: Final = router.completion(model="wif-gpt", messages=[{"role": "user", "content": "hi"}])

        assert response.choices[0].message.content == "ok"
        assert exchange_route.called
        assert completion_route.calls.last.request.headers["Authorization"] == "Bearer router-bearer"

    @respx.mock
    def test_embedding_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("embedding-bearer")
        embeddings_route: Final = respx.post(EMBEDDINGS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                    "model": "text-embedding-3-small",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        )

        litellm.embedding(model="openai/text-embedding-3-small", input=["hi"], **deployment_wif)

        assert embeddings_route.calls.last.request.headers["Authorization"] == "Bearer embedding-bearer"


class TestResponsesValidateEnvironmentFromDeployment:
    @respx.mock
    def test_mints_bearer_from_litellm_params(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("responses-bearer")
        headers: Final = OpenAIResponsesAPIConfig().validate_environment(
            headers={}, model="gpt-4o-mini", litellm_params=GenericLiteLLMParams(**deployment_wif)
        )
        assert headers["Authorization"] == "Bearer responses-bearer"

    def test_static_key_in_litellm_params_wins(self, deployment_wif: dict[str, str]) -> None:
        headers: Final = OpenAIResponsesAPIConfig().validate_environment(
            headers={},
            model="gpt-4o-mini",
            litellm_params=GenericLiteLLMParams(api_key="sk-responses", **deployment_wif),
        )
        assert headers["Authorization"] == "Bearer sk-responses"

    def test_static_key_equal_to_the_process_key_wins(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-shared")
        assert (
            OpenAIResponsesAPIConfig().validate_environment(
                headers={},
                model="gpt-4o-mini",
                litellm_params=GenericLiteLLMParams(api_key="sk-shared", **deployment_wif),
            )["Authorization"]
            == "Bearer sk-shared"
        )


class TestResolveBearerToken:
    @respx.mock
    def test_keyless_deployment_mints_the_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        exchange: Final = mock_token_exchange("resolved-bearer")
        assert (
            resolve_openai_bearer_token(api_key=None, api_base=None, litellm_params=deployment_wif) == "resolved-bearer"
        )
        assert exchange.call_count == 1

    @respx.mock
    def test_deployment_key_wins_without_an_exchange(self, deployment_wif: dict[str, str]) -> None:
        exchange: Final = mock_token_exchange()
        assert (
            resolve_openai_bearer_token(api_key="sk-static", api_base=None, litellm_params=deployment_wif)
            == "sk-static"
        )
        assert exchange.call_count == 0

    @respx.mock
    def test_process_wide_key_beats_deployment_identity_without_an_exchange(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        exchange: Final = mock_token_exchange()
        assert resolve_openai_bearer_token(api_key=None, api_base=None, litellm_params=deployment_wif) == "sk-from-env"
        assert exchange.call_count == 0

    def test_process_wide_key_serves_deployments_without_identity(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        assert (
            resolve_openai_bearer_token(api_key=None, api_base=None, litellm_params={"model": "gpt-5.6"})
            == "sk-from-env"
        )

    def test_nothing_configured_resolves_to_none(self, deployment_wif: dict[str, str]) -> None:
        assert resolve_openai_bearer_token(api_key=None, api_base=None, litellm_params=None) is None


HeadersFromParams = Callable[[GenericLiteLLMParams], dict[str, str]]
HTTP_HANDLER_VALIDATORS: Final[tuple[tuple[str, HeadersFromParams], ...]] = (
    (
        "image_edit",
        lambda params: OpenAIImageEditConfig().validate_environment(
            headers={},
            model="gpt-image-2",
            api_key=params.api_key,
            litellm_params=dict(params),
            api_base=params.api_base,
        ),
    ),
    ("vector_stores", lambda params: OpenAIVectorStoreConfig().validate_environment(headers={}, litellm_params=params)),
    (
        "vector_store_files",
        lambda params: OpenAIVectorStoreFilesConfig().validate_environment(headers={}, litellm_params=params),
    ),
    (
        "videos",
        lambda params: OpenAIVideoConfig().validate_environment(
            headers={}, model="sora-2", api_key=params.api_key, litellm_params=params
        ),
    ),
    (
        "containers",
        lambda params: OpenAIContainerConfig().validate_environment(
            headers={}, api_key=params.api_key, litellm_params=params
        ),
    ),
    ("evals", lambda params: OpenAIEvalsConfig().validate_environment(headers={}, litellm_params=params)),
)


@pytest.mark.parametrize(
    ("surface", "headers_from"), HTTP_HANDLER_VALIDATORS, ids=[name for name, _ in HTTP_HANDLER_VALIDATORS]
)
class TestHttpHandlersHonorDeploymentIdentity:
    @respx.mock
    def test_keyless_deployment_mints_the_exchanged_bearer(
        self, deployment_wif: dict[str, str], surface: str, headers_from: HeadersFromParams
    ) -> None:
        exchange: Final = mock_token_exchange(f"{surface}-bearer")
        headers: Final = headers_from(GenericLiteLLMParams(**deployment_wif))
        assert headers["Authorization"] == f"Bearer {surface}-bearer"
        assert exchange.call_count == 1

    @respx.mock
    def test_deployment_key_wins_without_an_exchange(
        self, deployment_wif: dict[str, str], surface: str, headers_from: HeadersFromParams
    ) -> None:
        exchange: Final = mock_token_exchange()
        headers: Final = headers_from(GenericLiteLLMParams(api_key=f"sk-{surface}", **deployment_wif))
        assert headers["Authorization"] == f"Bearer sk-{surface}"
        assert exchange.call_count == 0

    @respx.mock
    def test_process_wide_key_beats_deployment_identity_without_an_exchange(
        self,
        deployment_wif: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
        surface: str,
        headers_from: HeadersFromParams,
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        exchange: Final = mock_token_exchange()
        headers: Final = headers_from(GenericLiteLLMParams(**deployment_wif))
        assert headers["Authorization"] == "Bearer sk-from-env"
        assert exchange.call_count == 0

    def test_process_wide_key_still_serves_deployments_without_identity(
        self,
        deployment_wif: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
        surface: str,
        headers_from: HeadersFromParams,
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        headers: Final = headers_from(GenericLiteLLMParams())
        assert headers["Authorization"] == "Bearer sk-from-env"

    def test_partial_deployment_identity_fails_loudly(
        self, deployment_wif: dict[str, str], surface: str, headers_from: HeadersFromParams
    ) -> None:
        subset: Final = {key: value for key, value in deployment_wif.items() if key != "openai_service_account_id"}
        with pytest.raises(OpenAIError, match="missing openai_service_account_id"):
            headers_from(GenericLiteLLMParams(**subset))


class TestDiscoverModels:
    @staticmethod
    def mock_models() -> respx.Route:
        return respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}, {"id": "gpt-4.1"}]})
        )

    @respx.mock
    def test_discovers_with_exchanged_bearer_from_litellm_params(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("discovery-bearer")
        models_route: Final = self.mock_models()

        assert OpenAIGPTConfig().discover_models(deployment_wif) == ["gpt-4o-mini", "gpt-4.1"]
        assert models_route.calls.last.request.headers["Authorization"] == "Bearer discovery-bearer"

    @respx.mock
    def test_discovery_sends_the_exchanged_token_over_a_static_authorization_and_the_key_headers_chat_sends(
        self, deployment_wif: dict[str, str]
    ) -> None:
        mock_token_exchange("discovery-bearer")
        models_route: Final = self.mock_models()
        completion_route: Final = mock_chat_completions()
        deployment: Final = {
            **deployment_wif,
            "headers": {"Authorization": "Bearer static-gateway-token", "X-Tenant": "t1"},
            "extra_headers": {"api-key": "static-api-key"},
        }

        OpenAIGPTConfig().discover_models(deployment)
        litellm.completion(model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], **deployment)

        sent_by_discovery, sent_by_chat = (
            route.calls.last.request.headers for route in (models_route, completion_route)
        )
        assert sent_by_discovery.get_list("authorization") == ["Bearer discovery-bearer"]
        assert {name: sent_by_discovery.get(name) for name in ("api-key", "x-tenant")} == {
            name: sent_by_chat.get(name) for name in ("api-key", "x-tenant")
        }

    @respx.mock
    def test_discovers_with_env_wif_when_params_carry_no_key(self, wif_env: OpenAIWorkloadIdentityConfig) -> None:
        mock_token_exchange("env-discovery-bearer")
        models_route: Final = self.mock_models()

        OpenAIGPTConfig().discover_models({})

        assert models_route.calls.last.request.headers["Authorization"] == "Bearer env-discovery-bearer"

    @respx.mock
    def test_static_api_key_in_params_skips_token_exchange(self, deployment_wif: dict[str, str]) -> None:
        exchange_route: Final = mock_token_exchange()
        models_route: Final = self.mock_models()

        OpenAIGPTConfig().discover_models({**deployment_wif, "api_key": "sk-discovery"})

        assert models_route.calls.last.request.headers["Authorization"] == "Bearer sk-discovery"
        assert not exchange_route.called

    @respx.mock
    def test_blank_api_base_in_params_discovers_from_openai(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("blank-base-bearer")
        models_route: Final = self.mock_models()

        assert OpenAIGPTConfig().discover_models({**deployment_wif, "api_base": ""}) == ["gpt-4o-mini", "gpt-4.1"]
        assert models_route.calls.last.request.headers["Authorization"] == "Bearer blank-base-bearer"

    @respx.mock
    def test_openai_compatible_subclass_never_mints_wif(self, deployment_wif: dict[str, str]) -> None:
        exchange_route: Final = mock_token_exchange()
        models_route: Final = self.mock_models()

        class CompatibleConfig(OpenAIGPTConfig):
            pass

        CompatibleConfig().discover_models(deployment_wif)

        assert models_route.calls.last.request.headers["Authorization"] == "Bearer None"
        assert not exchange_route.called

    @respx.mock
    def test_empty_static_key_never_borrows_the_env_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env-key-that-must-stay-home")
        foreign_models: Final = respx.get("https://third-party.example/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "other-model"}]})
        )

        assert OpenAIGPTConfig().get_models(api_key="", api_base="https://third-party.example") == ["other-model"]
        assert foreign_models.calls.last.request.headers["Authorization"] == "Bearer "


class TestClientsideBaseOverride:
    def test_client_api_base_override_clears_deployment_wif(self, deployment_wif: dict[str, str]) -> None:
        from litellm.litellm_core_utils.clientside_credential_handler import get_dynamic_litellm_params

        redirected: Final = get_dynamic_litellm_params(
            litellm_params={"model": "openai/gpt-4o-mini", **deployment_wif},
            request_kwargs={"api_base": "https://not-openai.example/v1"},
        )

        assert not any(key in redirected for key in deployment_wif)
        assert (
            resolve_openai_workload_identity_config(
                api_key=None, api_base=redirected["api_base"], litellm_params=redirected
            )
            is None
        )


IMAGES_URL: Final = "https://api.openai.com/v1/images/generations"
IMAGE_VARIATIONS_URL: Final = "https://api.openai.com/v1/images/variations"
SPEECH_URL: Final = "https://api.openai.com/v1/audio/speech"
TRANSCRIPTIONS_URL: Final = "https://api.openai.com/v1/audio/transcriptions"
MODERATIONS_URL: Final = "https://api.openai.com/v1/moderations"
COMPLETIONS_URL: Final = "https://api.openai.com/v1/completions"
FILES_URL: Final = "https://api.openai.com/v1/files"
BATCHES_URL: Final = "https://api.openai.com/v1/batches"
FINE_TUNING_JOBS_URL: Final = "https://api.openai.com/v1/fine_tuning/jobs"
ASSISTANTS_URL: Final = "https://api.openai.com/v1/assistants"
THREADS_URL: Final = "https://api.openai.com/v1/threads"
CONTAINERS_URL: Final = "https://api.openai.com/v1/containers"
IMAGE_BODY: Final = {"created": 1, "data": [{"b64_json": "aGk="}]}
MODERATION_BODY: Final = {
    "id": "modr-1",
    "model": "omni-moderation-latest",
    "results": [{"flagged": False, "categories": {}, "category_scores": {}}],
}
TEXT_COMPLETION_BODY: Final = {
    "id": "cmpl-1",
    "object": "text_completion",
    "created": 1,
    "model": "gpt-3.5-turbo-instruct",
    "choices": [{"text": "ok", "index": 0, "finish_reason": "stop", "logprobs": None}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
FILE_BODY: Final = {
    "id": "file-1",
    "object": "file",
    "bytes": 2,
    "created_at": 1,
    "filename": "in.jsonl",
    "purpose": "batch",
    "status": "processed",
}
FILE_DELETED_BODY: Final = {"id": "file-1", "object": "file", "deleted": True}
BATCH_BODY: Final = {
    "id": "batch-1",
    "object": "batch",
    "endpoint": "/v1/chat/completions",
    "input_file_id": "file-1",
    "completion_window": "24h",
    "status": "validating",
    "created_at": 1,
}
FINE_TUNING_JOB_BODY: Final = {
    "id": "ftjob-1",
    "object": "fine_tuning.job",
    "created_at": 1,
    "error": None,
    "fine_tuned_model": None,
    "finished_at": None,
    "hyperparameters": {"n_epochs": "auto"},
    "model": "gpt-5.4-nano",
    "organization_id": "org-1",
    "result_files": [],
    "seed": 0,
    "status": "queued",
    "trained_tokens": None,
    "training_file": "file-1",
    "validation_file": None,
}


ASSISTANT_BODY: Final = {
    "id": "asst-1",
    "object": "assistant",
    "created_at": 1,
    "name": "wif",
    "description": None,
    "model": "gpt-5.4-nano",
    "instructions": None,
    "tools": [],
    "metadata": {},
}
ASSISTANT_DELETED_BODY: Final = {"id": "asst-1", "object": "assistant.deleted", "deleted": True}
THREAD_BODY: Final = {"id": "thread-1", "object": "thread", "created_at": 1, "metadata": {}}
MESSAGE_BODY: Final = {
    "id": "msg-1",
    "object": "thread.message",
    "created_at": 1,
    "thread_id": "thread-1",
    "role": "user",
    "status": "completed",
    "content": [{"type": "text", "text": {"value": "hi", "annotations": []}}],
    "assistant_id": None,
    "run_id": None,
    "attachments": [],
    "metadata": {},
}
RUN_BODY: Final = {
    "id": "run-1",
    "object": "thread.run",
    "created_at": 1,
    "thread_id": "thread-1",
    "assistant_id": "asst-1",
    "status": "completed",
    "model": "gpt-5.4-nano",
    "instructions": "",
    "tools": [],
    "metadata": {},
    "parallel_tool_calls": False,
}


def mock_streaming_text_completions() -> respx.Route:
    events: Final = (
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"text": "ok", "index": 0, "finish_reason": None, "logprobs": None}],
        },
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"text": "", "index": 0, "finish_reason": "stop", "logprobs": None}],
        },
    )
    body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
    )


def bearer_of(route: respx.Route) -> str:
    return route.calls.last.request.headers["Authorization"]


class TestDeploymentNonChatSurfaces:
    @respx.mock
    def test_image_generation_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("image-bearer")
        route: Final = respx.post(IMAGES_URL).mock(return_value=httpx.Response(200, json=IMAGE_BODY))

        response: Final = litellm.image_generation(model="openai/gpt-image-2", prompt="a cat", **deployment_wif)

        assert response.data[0].b64_json == "aGk="
        assert bearer_of(route) == "Bearer image-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_image_generation_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("aimage-bearer")
        route: Final = respx.post(IMAGES_URL).mock(return_value=httpx.Response(200, json=IMAGE_BODY))

        response: Final = await litellm.aimage_generation(model="openai/gpt-image-2", prompt="a cat", **deployment_wif)

        assert response.data[0].b64_json == "aGk="
        assert bearer_of(route) == "Bearer aimage-bearer"

    @respx.mock
    def test_image_variation_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("variation-bearer")
        route: Final = respx.post(IMAGE_VARIATIONS_URL).mock(return_value=httpx.Response(200, json=IMAGE_BODY))

        response: Final = litellm.image_variation(
            model="openai/dall-e-2", image=b"png-bytes", custom_llm_provider="openai", **deployment_wif
        )

        assert response.data[0].b64_json == "aGk="
        assert bearer_of(route) == "Bearer variation-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_image_variation_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("avariation-bearer")
        route: Final = respx.post(IMAGE_VARIATIONS_URL).mock(return_value=httpx.Response(200, json=IMAGE_BODY))

        response: Final = await litellm.aimage_variation(
            model="openai/dall-e-2", image=b"png-bytes", custom_llm_provider="openai", **deployment_wif
        )

        assert response.data[0].b64_json == "aGk="
        assert bearer_of(route) == "Bearer avariation-bearer"

    @respx.mock
    def test_speech_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("speech-bearer")
        route: Final = respx.post(SPEECH_URL).mock(
            return_value=httpx.Response(200, content=b"audio", headers={"content-type": "audio/mpeg"})
        )

        response: Final = litellm.speech(model="openai/gpt-4o-mini-tts", input="hi", voice="alloy", **deployment_wif)

        assert response.content == b"audio"
        assert bearer_of(route) == "Bearer speech-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_speech_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("aspeech-bearer")
        route: Final = respx.post(SPEECH_URL).mock(
            return_value=httpx.Response(200, content=b"audio", headers={"content-type": "audio/mpeg"})
        )

        response: Final = await litellm.aspeech(
            model="openai/gpt-4o-mini-tts", input="hi", voice="alloy", **deployment_wif
        )

        assert response.content == b"audio"
        assert bearer_of(route) == "Bearer aspeech-bearer"

    @respx.mock
    def test_transcription_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str], tmp_path: Path) -> None:
        mock_token_exchange("transcribe-bearer")
        route: Final = respx.post(TRANSCRIPTIONS_URL).mock(return_value=httpx.Response(200, json={"text": "hi"}))
        audio: Final = tmp_path / "tone.wav"
        audio.write_bytes(b"RIFF....WAVE")

        with audio.open("rb") as audio_file:
            response: Final = litellm.transcription(
                model="openai/gpt-4o-mini-transcribe", file=audio_file, **deployment_wif
            )

        assert response.text == "hi"
        assert bearer_of(route) == "Bearer transcribe-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_transcription_kwargs_carry_exchanged_bearer(
        self, deployment_wif: dict[str, str], tmp_path: Path
    ) -> None:
        mock_token_exchange("atranscribe-bearer")
        route: Final = respx.post(TRANSCRIPTIONS_URL).mock(return_value=httpx.Response(200, json={"text": "hi"}))
        audio: Final = tmp_path / "tone.wav"
        audio.write_bytes(b"RIFF....WAVE")

        with audio.open("rb") as audio_file:
            response: Final = await litellm.atranscription(
                model="openai/gpt-4o-mini-transcribe", file=audio_file, **deployment_wif
            )

        assert response.text == "hi"
        assert bearer_of(route) == "Bearer atranscribe-bearer"

    @respx.mock
    def test_moderation_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("moderation-bearer")
        route: Final = respx.post(MODERATIONS_URL).mock(return_value=httpx.Response(200, json=MODERATION_BODY))

        response: Final = litellm.moderation(input="hi", model="omni-moderation-latest", **deployment_wif)

        assert response.results[0].flagged is False
        assert bearer_of(route) == "Bearer moderation-bearer"

    @respx.mock
    def test_moderation_ignores_unrelated_kwargs_it_never_validated(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("moderation-bearer")
        route: Final = respx.post(MODERATIONS_URL).mock(return_value=httpx.Response(200, json=MODERATION_BODY))

        response: Final = litellm.moderation(
            input="hi", model="omni-moderation-latest", api_version=20240101, **deployment_wif
        )

        assert response.results[0].flagged is False
        assert bearer_of(route) == "Bearer moderation-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_moderation_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("amoderation-bearer")
        route: Final = respx.post(MODERATIONS_URL).mock(return_value=httpx.Response(200, json=MODERATION_BODY))

        response: Final = await litellm.amoderation(input="hi", model="omni-moderation-latest", **deployment_wif)

        assert response.results[0].flagged is False
        assert bearer_of(route) == "Bearer amoderation-bearer"

    @respx.mock
    def test_text_completion_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("text-bearer")
        route: Final = respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(200, json=TEXT_COMPLETION_BODY))

        response: Final = litellm.text_completion(
            model="text-completion-openai/gpt-3.5-turbo-instruct", prompt="hi", **deployment_wif
        )

        assert response.choices[0].text == "ok"
        assert bearer_of(route) == "Bearer text-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_text_completion_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("atext-bearer")
        route: Final = respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(200, json=TEXT_COMPLETION_BODY))

        response: Final = await litellm.atext_completion(
            model="text-completion-openai/gpt-3.5-turbo-instruct", prompt="hi", **deployment_wif
        )

        assert response.choices[0].text == "ok"
        assert bearer_of(route) == "Bearer atext-bearer"

    @respx.mock
    def test_streaming_text_completion_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("text-stream-bearer")
        route: Final = mock_streaming_text_completions()

        chunks: Final = tuple(
            litellm.text_completion(
                model="text-completion-openai/gpt-3.5-turbo-instruct", prompt="hi", stream=True, **deployment_wif
            )
        )

        assert chunks[0].choices[0].text == "ok"
        assert bearer_of(route) == "Bearer text-stream-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_streaming_text_completion_kwargs_carry_exchanged_bearer(
        self, deployment_wif: dict[str, str]
    ) -> None:
        mock_token_exchange("atext-stream-bearer")
        route: Final = mock_streaming_text_completions()

        stream: Final = await litellm.atext_completion(
            model="text-completion-openai/gpt-3.5-turbo-instruct", prompt="hi", stream=True, **deployment_wif
        )
        chunks: Final = [chunk async for chunk in stream]

        assert chunks[0].choices[0].text == "ok"
        assert bearer_of(route) == "Bearer atext-stream-bearer"

    @respx.mock
    @pytest.mark.parametrize(
        ("method", "url", "response", "invoke"),
        [
            pytest.param(
                "POST",
                FILES_URL,
                httpx.Response(200, json=FILE_BODY),
                lambda p: litellm.create_file(file=("in.jsonl", b"{}"), purpose="batch", **p),
                id="create_file",
            ),
            pytest.param(
                "GET",
                f"{FILES_URL}/file-1",
                httpx.Response(200, json=FILE_BODY),
                lambda p: litellm.file_retrieve(file_id="file-1", **p),
                id="file_retrieve",
            ),
            pytest.param(
                "DELETE",
                f"{FILES_URL}/file-1",
                httpx.Response(200, json=FILE_DELETED_BODY),
                lambda p: litellm.file_delete(file_id="file-1", **p),
                id="file_delete",
            ),
            pytest.param(
                "GET",
                FILES_URL,
                httpx.Response(200, json={"object": "list", "data": [FILE_BODY]}),
                lambda p: litellm.file_list(**p),
                id="file_list",
            ),
            pytest.param(
                "GET",
                f"{FILES_URL}/file-1/content",
                httpx.Response(200, content=b"{}"),
                lambda p: litellm.file_content(file_id="file-1", **p),
                id="file_content",
            ),
            pytest.param(
                "GET",
                f"{BATCHES_URL}/batch-1",
                httpx.Response(200, json=BATCH_BODY),
                lambda p: litellm.retrieve_batch(batch_id="batch-1", **p),
                id="retrieve_batch",
            ),
            pytest.param(
                "POST",
                f"{BATCHES_URL}/batch-1/cancel",
                httpx.Response(200, json=BATCH_BODY),
                lambda p: litellm.cancel_batch(batch_id="batch-1", **p),
                id="cancel_batch",
            ),
            pytest.param(
                "GET",
                BATCHES_URL,
                httpx.Response(200, json={"object": "list", "data": [BATCH_BODY], "has_more": False}),
                lambda p: litellm.list_batches(**p),
                id="list_batches",
            ),
            pytest.param(
                "POST",
                FINE_TUNING_JOBS_URL,
                httpx.Response(200, json=FINE_TUNING_JOB_BODY),
                lambda p: litellm.create_fine_tuning_job(model="gpt-5.4-nano", training_file="file-1", **p),
                id="create_fine_tuning_job",
            ),
            pytest.param(
                "POST",
                f"{FINE_TUNING_JOBS_URL}/ftjob-1/cancel",
                httpx.Response(200, json=FINE_TUNING_JOB_BODY),
                lambda p: litellm.cancel_fine_tuning_job(fine_tuning_job_id="ftjob-1", **p),
                id="cancel_fine_tuning_job",
            ),
            pytest.param(
                "GET",
                FINE_TUNING_JOBS_URL,
                httpx.Response(200, json={"object": "list", "data": [FINE_TUNING_JOB_BODY], "has_more": False}),
                lambda p: litellm.list_fine_tuning_jobs(**p),
                id="list_fine_tuning_jobs",
            ),
            pytest.param(
                "GET",
                f"{FINE_TUNING_JOBS_URL}/ftjob-1",
                httpx.Response(200, json=FINE_TUNING_JOB_BODY),
                lambda p: litellm.retrieve_fine_tuning_job(fine_tuning_job_id="ftjob-1", **p),
                id="retrieve_fine_tuning_job",
            ),
            pytest.param(
                "GET",
                ASSISTANTS_URL,
                httpx.Response(200, json={"object": "list", "data": [ASSISTANT_BODY]}),
                lambda p: litellm.get_assistants(**p),
                id="get_assistants",
            ),
            pytest.param(
                "POST",
                ASSISTANTS_URL,
                httpx.Response(200, json=ASSISTANT_BODY),
                lambda p: litellm.create_assistants(model="gpt-5.4-nano", **p),
                id="create_assistants",
            ),
            pytest.param(
                "DELETE",
                f"{ASSISTANTS_URL}/asst-1",
                httpx.Response(200, json=ASSISTANT_DELETED_BODY),
                lambda p: litellm.delete_assistant(assistant_id="asst-1", **p),
                id="delete_assistant",
            ),
            pytest.param(
                "POST",
                THREADS_URL,
                httpx.Response(200, json=THREAD_BODY),
                lambda p: litellm.create_thread(**p),
                id="create_thread",
            ),
            pytest.param(
                "GET",
                f"{THREADS_URL}/thread-1",
                httpx.Response(200, json=THREAD_BODY),
                lambda p: litellm.get_thread(thread_id="thread-1", **p),
                id="get_thread",
            ),
            pytest.param(
                "POST",
                f"{THREADS_URL}/thread-1/messages",
                httpx.Response(200, json=MESSAGE_BODY),
                lambda p: litellm.add_message(thread_id="thread-1", role="user", content="hi", **p),
                id="add_message",
            ),
            pytest.param(
                "GET",
                f"{THREADS_URL}/thread-1/messages",
                httpx.Response(200, json={"object": "list", "data": [MESSAGE_BODY]}),
                lambda p: litellm.get_messages(thread_id="thread-1", **p),
                id="get_messages",
            ),
        ],
    )
    def test_managed_object_kwargs_carry_exchanged_bearer(
        self,
        deployment_wif: dict[str, str],
        method: str,
        url: str,
        response: httpx.Response,
        invoke: Callable[[dict[str, str]], object],
    ) -> None:
        mock_token_exchange("managed-bearer")
        route: Final = respx.route(method=method, url__startswith=url).mock(return_value=response)

        invoke({"custom_llm_provider": "openai", **deployment_wif})

        assert bearer_of(route) == "Bearer managed-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_managed_object_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("amanaged-bearer")
        files_route: Final = respx.get(url__startswith=FILES_URL).mock(
            return_value=httpx.Response(200, json={"object": "list", "data": [FILE_BODY]})
        )
        batches_route: Final = respx.get(url__startswith=BATCHES_URL).mock(
            return_value=httpx.Response(200, json={"object": "list", "data": [BATCH_BODY], "has_more": False})
        )
        jobs_route: Final = respx.get(url__startswith=FINE_TUNING_JOBS_URL).mock(
            return_value=httpx.Response(200, json={"object": "list", "data": [FINE_TUNING_JOB_BODY], "has_more": False})
        )

        await litellm.afile_list(custom_llm_provider="openai", **deployment_wif)
        await litellm.alist_batches(custom_llm_provider="openai", **deployment_wif)
        await litellm.alist_fine_tuning_jobs(custom_llm_provider="openai", **deployment_wif)

        assert bearer_of(files_route) == "Bearer amanaged-bearer"
        assert bearer_of(batches_route) == "Bearer amanaged-bearer"
        assert bearer_of(jobs_route) == "Bearer amanaged-bearer"

    @respx.mock
    @pytest.mark.asyncio
    @pytest.mark.parametrize("identity_source", ["deployment", "env"])
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_federated_batch_create_is_refused_before_reaching_openai(
        self,
        deployment_wif: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
        identity_source: str,
        is_async: bool,
    ) -> None:
        if identity_source == "env":
            monkeypatch.setenv("OPENAI_IDENTITY_PROVIDER_ID", deployment_wif["openai_identity_provider_id"])
            monkeypatch.setenv("OPENAI_SERVICE_ACCOUNT_ID", deployment_wif["openai_service_account_id"])
            monkeypatch.setenv("OPENAI_IDENTITY_TOKEN_FILE", deployment_wif["openai_identity_token_file"])
        identity_kwargs: Final = deployment_wif if identity_source == "deployment" else {}
        exchange_route: Final = mock_token_exchange("batch-bearer")
        batches_route: Final = respx.post(BATCHES_URL).mock(return_value=httpx.Response(200, json=BATCH_BODY))
        batch_kwargs: Final = {
            "completion_window": "24h",
            "endpoint": "/v1/chat/completions",
            "input_file_id": "file-1",
            "custom_llm_provider": "openai",
            **identity_kwargs,
        }

        async def create_batch() -> object:
            if is_async:
                return await litellm.acreate_batch(**batch_kwargs)
            return litellm.create_batch(**batch_kwargs)

        with pytest.raises(BadRequestError) as refusal:
            await create_batch()

        assert refusal.value.status_code == 400
        assert FEDERATED_BATCH_CREATE_MESSAGE in refusal.value.message
        assert (exchange_route.call_count, batches_route.call_count) == (0, 0)

    @respx.mock
    @pytest.mark.parametrize("static_key_source", ["deployment", "env"])
    def test_federated_deployment_creates_batches_with_its_static_key(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch, static_key_source: str
    ) -> None:
        if static_key_source == "env":
            monkeypatch.setenv("OPENAI_API_KEY", "sk-batch-project")
        static_key_kwargs: Final = {"api_key": "sk-batch-project"} if static_key_source == "deployment" else {}
        exchange_route: Final = mock_token_exchange("batch-bearer")
        batches_route: Final = respx.post(BATCHES_URL).mock(return_value=httpx.Response(200, json=BATCH_BODY))

        batch: Final = litellm.create_batch(
            completion_window="24h",
            endpoint="/v1/chat/completions",
            input_file_id="file-1",
            custom_llm_provider="openai",
            **deployment_wif,
            **static_key_kwargs,
        )

        assert batch.id == BATCH_BODY["id"]
        assert bearer_of(batches_route) == "Bearer sk-batch-project"
        assert exchange_route.call_count == 0

    @respx.mock
    @pytest.mark.asyncio
    async def test_repeated_managed_object_calls_exchange_the_token_once(self, deployment_wif: dict[str, str]) -> None:
        exchange_route: Final = mock_token_exchange("once-bearer")
        files_route: Final = respx.get(url__startswith=FILES_URL).mock(
            return_value=httpx.Response(200, json={"object": "list", "data": [FILE_BODY]})
        )

        for _ in range(3):
            await litellm.afile_list(custom_llm_provider="openai", **deployment_wif)

        assert files_route.call_count == 3
        assert exchange_route.call_count == 1
        assert bearer_of(files_route) == "Bearer once-bearer"

    @respx.mock
    def test_run_thread_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("run-bearer")
        create_route: Final = respx.post(f"{THREADS_URL}/thread-1/runs").mock(
            return_value=httpx.Response(200, json=RUN_BODY)
        )
        poll_route: Final = respx.get(url__startswith=f"{THREADS_URL}/thread-1/runs/run-1").mock(
            return_value=httpx.Response(200, json=RUN_BODY)
        )

        response: Final = litellm.run_thread(
            custom_llm_provider="openai", thread_id="thread-1", assistant_id="asst-1", **deployment_wif
        )

        assert response.status == "completed"
        assert bearer_of(create_route) == "Bearer run-bearer"
        assert bearer_of(poll_route) == "Bearer run-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_assistant_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("aassistant-bearer")
        assistants_route: Final = respx.get(url__startswith=ASSISTANTS_URL).mock(
            return_value=httpx.Response(200, json={"object": "list", "data": [ASSISTANT_BODY]})
        )
        threads_route: Final = respx.post(url__startswith=THREADS_URL).mock(
            return_value=httpx.Response(200, json=THREAD_BODY)
        )

        await litellm.aget_assistants(custom_llm_provider="openai", **deployment_wif)
        await litellm.acreate_thread(custom_llm_provider="openai", **deployment_wif)

        assert bearer_of(assistants_route) == "Bearer aassistant-bearer"
        assert bearer_of(threads_route) == "Bearer aassistant-bearer"

    @respx.mock
    def test_container_file_kwargs_carry_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("container-files-bearer")
        route: Final = respx.get(f"{CONTAINERS_URL}/cntr_1/files").mock(
            return_value=httpx.Response(200, json={"object": "list", "data": [], "has_more": False})
        )

        response: Final = list_container_files(container_id="cntr_1", custom_llm_provider="openai", **deployment_wif)

        assert response.has_more is False
        assert bearer_of(route) == "Bearer container-files-bearer"

    @respx.mock
    def test_repeated_moderation_calls_exchange_the_token_once(self, deployment_wif: dict[str, str]) -> None:
        exchange_route: Final = mock_token_exchange("once-bearer")
        moderation_route: Final = respx.post(MODERATIONS_URL).mock(
            return_value=httpx.Response(200, json=MODERATION_BODY)
        )

        for _ in range(3):
            litellm.moderation(input="hi", model="omni-moderation-latest", **deployment_wif)

        assert moderation_route.call_count == 3
        assert exchange_route.call_count == 1


EMBEDDING_BODY: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}
DECISIONS_URL: Final = "https://api.openai.com/v1/decisions"
DECISIONS_BODY: Final = {
    "model": "gpt-6-luna",
    "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
    "usage": {
        "input_tokens": 3,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 1,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 4,
    },
}
INPUT_TOKENS_URL: Final = "https://api.openai.com/v1/responses/input_tokens"
DEPLOYMENT_KEY_ROUTES: Final = (
    pytest.param(
        CHAT_COMPLETIONS_URL,
        httpx.Response(200, json=CHAT_COMPLETION_BODY),
        lambda p: litellm.completion(model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], **p),
        id="completion",
    ),
    pytest.param(
        EMBEDDINGS_URL,
        httpx.Response(200, json=EMBEDDING_BODY),
        lambda p: litellm.embedding(model="openai/text-embedding-3-small", input=["hi"], **p),
        id="embedding",
    ),
    pytest.param(
        IMAGES_URL,
        httpx.Response(200, json=IMAGE_BODY),
        lambda p: litellm.image_generation(model="openai/gpt-image-2", prompt="a cat", **p),
        id="image_generation",
    ),
    pytest.param(
        TRANSCRIPTIONS_URL,
        httpx.Response(200, json={"text": "hi"}),
        lambda p: litellm.transcription(model="openai/gpt-4o-mini-transcribe", file=("tone.wav", b"RIFF"), **p),
        id="transcription",
    ),
    pytest.param(
        MODERATIONS_URL,
        httpx.Response(200, json=MODERATION_BODY),
        lambda p: litellm.moderation(input="hi", model="omni-moderation-latest", **p),
        id="moderation",
    ),
    pytest.param(
        MODERATIONS_URL,
        httpx.Response(200, json=MODERATION_BODY),
        lambda p: asyncio.run(litellm.amoderation(input="hi", model="omni-moderation-latest", **p)),
        id="amoderation",
    ),
    pytest.param(
        ASSISTANTS_URL,
        httpx.Response(200, json={"object": "list", "data": [ASSISTANT_BODY]}),
        lambda p: litellm.get_assistants(custom_llm_provider="openai", **p),
        id="get_assistants",
    ),
    pytest.param(
        ASSISTANTS_URL,
        httpx.Response(200, json=ASSISTANT_BODY),
        lambda p: litellm.create_assistants(custom_llm_provider="openai", model="gpt-5.4-nano", **p),
        id="create_assistants",
    ),
    pytest.param(
        f"{ASSISTANTS_URL}/asst-1",
        httpx.Response(200, json=ASSISTANT_DELETED_BODY),
        lambda p: litellm.delete_assistant(custom_llm_provider="openai", assistant_id="asst-1", **p),
        id="delete_assistant",
    ),
    pytest.param(
        DECISIONS_URL,
        httpx.Response(200, json=DECISIONS_BODY),
        lambda p: litellm.decisions(
            model="openai/gpt-6-luna",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            **p,
        ),
        id="decisions",
    ),
)


@pytest.mark.parametrize(("url", "response", "invoke"), DEPLOYMENT_KEY_ROUTES)
class TestDeploymentKeyBesideIdentity:
    @respx.mock
    def test_deployment_key_equal_to_the_process_key_wins_without_an_exchange(
        self,
        deployment_wif: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
        url: str,
        response: httpx.Response,
        invoke: Callable[[dict[str, str]], object],
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-shared")
        exchange: Final = mock_token_exchange()
        route: Final = respx.route(url__startswith=url).mock(return_value=response)

        invoke({"api_key": "sk-shared", **deployment_wif})

        assert bearer_of(route) == "Bearer sk-shared"
        assert exchange.call_count == 0

    @respx.mock
    def test_process_key_beats_deployment_identity_without_an_exchange(
        self,
        deployment_wif: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
        url: str,
        response: httpx.Response,
        invoke: Callable[[dict[str, str]], object],
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-shared")
        exchange: Final = mock_token_exchange()
        route: Final = respx.route(url__startswith=url).mock(return_value=response)

        invoke(deployment_wif)

        assert bearer_of(route) == "Bearer sk-shared"
        assert exchange.call_count == 0

    @respx.mock
    def test_secret_manager_key_beats_deployment_identity_without_an_exchange(
        self,
        deployment_wif: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
        url: str,
        response: httpx.Response,
        invoke: Callable[[dict[str, str]], object],
    ) -> None:
        monkeypatch.setattr(litellm, "secret_manager_client", _VaultHoldingOpenAIKey())
        monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
        monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
        exchange: Final = mock_token_exchange()
        route: Final = respx.route(url__startswith=url).mock(return_value=response)

        invoke(deployment_wif)

        assert bearer_of(route) == "Bearer sk-from-vault"
        assert exchange.call_count == 0


class _VaultHoldingOpenAIKey(CustomSecretManager):
    def __init__(self) -> None:
        super().__init__(secret_manager_name="openai_key_vault")

    async def async_read_secret(
        self,
        secret_name: str,
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        return self.sync_read_secret(secret_name, optional_params, timeout)

    def sync_read_secret(
        self,
        secret_name: str,
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        return "sk-from-vault" if secret_name == "OPENAI_API_KEY" else None


class TestCountTokensFromDeployment:
    @staticmethod
    async def count(litellm_params: dict[str, str]) -> int | None:
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            contents=None,
            deployment={"litellm_params": litellm_params},
        )
        return None if result is None else result.total_tokens

    @respx.mock
    @pytest.mark.asyncio
    async def test_keyless_deployment_counts_with_the_exchanged_bearer(self, deployment_wif: dict[str, str]) -> None:
        mock_token_exchange("count-bearer")
        route: Final = respx.post(INPUT_TOKENS_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 7}))

        assert await self.count(deployment_wif) == 7
        assert bearer_of(route) == "Bearer count-bearer"

    @respx.mock
    @pytest.mark.asyncio
    async def test_process_key_beats_deployment_identity_without_an_exchange(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        exchange: Final = mock_token_exchange()
        route: Final = respx.post(INPUT_TOKENS_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 7}))

        await self.count(deployment_wif)

        assert bearer_of(route) == "Bearer sk-from-env"
        assert exchange.call_count == 0

    @respx.mock
    @pytest.mark.asyncio
    @pytest.mark.parametrize("module_key", ["api_key", "openai_key"])
    async def test_module_level_key_beats_deployment_identity_without_an_exchange(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch, module_key: str
    ) -> None:
        monkeypatch.setattr(litellm, module_key, "sk-module-level")
        exchange: Final = mock_token_exchange()
        route: Final = respx.post(INPUT_TOKENS_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 7}))

        await self.count(deployment_wif)

        assert bearer_of(route) == "Bearer sk-module-level"
        assert exchange.call_count == 0

    @respx.mock
    @pytest.mark.asyncio
    async def test_deployment_key_wins_without_an_exchange(self, deployment_wif: dict[str, str]) -> None:
        exchange: Final = mock_token_exchange()
        route: Final = respx.post(INPUT_TOKENS_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 7}))

        await self.count({"api_key": "sk-count", **deployment_wif})

        assert bearer_of(route) == "Bearer sk-count"
        assert exchange.call_count == 0

    @respx.mock
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "identity_keys",
        [tuple(OPENAI_WIF_KWARGS_KEYS), ("openai_identity_provider_id",)],
        ids=["complete_trio", "partial_trio"],
    )
    async def test_secret_manager_key_beats_deployment_identity_without_an_exchange(
        self, deployment_wif: dict[str, str], monkeypatch: pytest.MonkeyPatch, identity_keys: tuple[str, ...]
    ) -> None:
        monkeypatch.setattr(litellm, "secret_manager_client", _VaultHoldingOpenAIKey())
        monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
        monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
        exchange: Final = mock_token_exchange()
        route: Final = respx.post(INPUT_TOKENS_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 7}))

        assert await self.count({key: deployment_wif[key] for key in identity_keys}) == 7
        assert bearer_of(route) == "Bearer sk-from-vault"
        assert exchange.call_count == 0

    @respx.mock
    @pytest.mark.asyncio
    async def test_partial_deployment_identity_answers_a_401_naming_the_gap_without_a_count_call(self) -> None:
        exchange: Final = mock_token_exchange()
        route: Final = respx.post(INPUT_TOKENS_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 7}))

        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            contents=None,
            deployment={"litellm_params": {"openai_identity_provider_id": "idp-only"}},
        )

        assert result is not None
        assert (result.error, result.status_code, result.total_tokens) == (True, 401, 0)
        assert "openai_service_account_id" in (result.error_message or "")
        assert route.call_count == 0
        assert exchange.call_count == 0


VECTOR_STORES_URL: Final = "https://api.openai.com/v1/vector_stores"
LIST_PAGE_BODY: Final = {"object": "list", "data": [], "has_more": False}


def mock_token_exchange_naming_its_thread(event_loop_thread: int) -> respx.Route:
    def respond(request: httpx.Request) -> httpx.Response:
        minted_on: Final = "event-loop" if threading.get_ident() == event_loop_thread else "worker-thread"
        return httpx.Response(200, json={"access_token": f"minted-on-{minted_on}", "expires_in": 3600})

    return respx.post(TOKEN_EXCHANGE_URL).mock(side_effect=respond)


LOOP_BOUND_ROUTES: Final = (
    pytest.param(
        "POST",
        "https://api.openai.com/v1/images/edits",
        httpx.Response(200, json=IMAGE_BODY),
        lambda p: litellm.aimage_edit(
            model="openai/gpt-image-2", image=[io.BytesIO(b"png-bytes")], prompt="add a hat", **p
        ),
        id="image_edit",
    ),
    pytest.param(
        "GET",
        "https://api.openai.com/v1/videos/video_1",
        httpx.Response(
            200, json={"id": "video_1", "object": "video", "status": "completed", "created_at": 1, "model": "sora-2"}
        ),
        lambda p: litellm.avideo_status(video_id="video_1", custom_llm_provider="openai", **p),
        id="video_status",
    ),
    pytest.param(
        "GET",
        f"{CONTAINERS_URL}/cntr_1",
        httpx.Response(
            200,
            json={
                "id": "cntr_1",
                "object": "container",
                "created_at": 1,
                "status": "running",
                "expires_after": {"anchor": "last_active_at", "minutes": 20},
                "last_active_at": 1,
                "name": "sandbox",
            },
        ),
        lambda p: aretrieve_container(container_id="cntr_1", custom_llm_provider="openai", **p),
        id="retrieve_container",
    ),
    pytest.param(
        "GET",
        f"{CONTAINERS_URL}/cntr_1/files",
        httpx.Response(200, json=LIST_PAGE_BODY),
        lambda p: alist_container_files(container_id="cntr_1", custom_llm_provider="openai", **p),
        id="container_files",
    ),
    pytest.param(
        "POST",
        f"{VECTOR_STORES_URL}/vs_1/search",
        httpx.Response(200, json={"object": "vector_store.search_results.page", "search_query": "q", "data": []}),
        lambda p: litellm.vector_stores.asearch(vector_store_id="vs_1", query="q", custom_llm_provider="openai", **p),
        id="vector_store_search",
    ),
    pytest.param(
        "GET",
        f"{VECTOR_STORES_URL}/vs_1/files",
        httpx.Response(200, json=LIST_PAGE_BODY),
        lambda p: litellm.vector_store_files.alist(vector_store_id="vs_1", custom_llm_provider="openai", **p),
        id="vector_store_files",
    ),
    pytest.param(
        "POST",
        DECISIONS_URL,
        httpx.Response(200, json=DECISIONS_BODY),
        lambda p: litellm.adecisions(
            model="openai/gpt-6-luna",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            **p,
        ),
        id="decisions",
    ),
)


@pytest.mark.parametrize(("method", "url", "response", "invoke"), LOOP_BOUND_ROUTES)
class TestTokenExchangeLeavesTheEventLoopFree:
    @respx.mock
    @pytest.mark.asyncio
    async def test_token_exchange_runs_off_the_event_loop(
        self,
        deployment_wif: dict[str, str],
        method: str,
        url: str,
        response: httpx.Response,
        invoke: Callable[[dict[str, str]], Awaitable[object]],
    ) -> None:
        mock_token_exchange_naming_its_thread(threading.get_ident())
        upstream: Final = respx.route(method=method, url=url).mock(return_value=response)

        await invoke(deployment_wif)

        assert bearer_of(upstream) == "Bearer minted-on-worker-thread"


class TestCountTokens:
    @pytest.mark.asyncio
    @respx.mock
    async def test_count_authenticates_with_the_workload_identity_bearer(
        self, wif_env: OpenAIWorkloadIdentityConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.llms.openai.responses.count_tokens.token_counter import OpenAITokenCounter

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setattr(litellm, "api_key", None)
        monkeypatch.setattr(litellm, "openai_key", None)
        mock_token_exchange()
        count_route: Final = respx.post("https://api.openai.com/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 12})
        )
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            contents=None,
            deployment={"litellm_params": {}},
            request_model="openai/gpt-4o",
        )
        assert result is not None
        assert result.error is False
        assert result.total_tokens == 12
        assert count_route.calls.last.request.headers["authorization"] == "Bearer exchanged-bearer-token"

    @pytest.mark.asyncio
    @respx.mock
    async def test_failed_mint_becomes_a_count_error_response(
        self, wif_env: OpenAIWorkloadIdentityConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.llms.openai.responses.count_tokens.token_counter import OpenAITokenCounter

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setattr(litellm, "api_key", None)
        monkeypatch.setattr(litellm, "openai_key", None)
        respx.post(TOKEN_EXCHANGE_URL).mock(return_value=httpx.Response(400, json={"error": "invalid_grant"}))
        count_route: Final = respx.post("https://api.openai.com/v1/responses/input_tokens")
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            contents=None,
            deployment={"litellm_params": {}},
            request_model="openai/gpt-4o",
        )
        assert result is not None
        assert result.error is True
        assert result.status_code == 401
        assert result.total_tokens == 0
        assert not count_route.called
