import json
import re
from collections.abc import Mapping
from typing import Final, Literal

import pytest
import responses

import litellm
from litellm.litellm_core_utils.clientside_credential_handler import (
    DISABLE_WORKLOAD_IDENTITY_PARAM,
    get_dynamic_litellm_params,
)
from litellm.llms.anthropic_google_cloud.chat.transformation import AnthropicGoogleCloudConfig
from litellm.llms.anthropic_google_cloud.common_utils import AnthropicGoogleCloudAuth, GoogleAccessTokenSource
from litellm.llms.anthropic_google_cloud.count_tokens import AnthropicGoogleCloudCountUpstream
from litellm.llms.anthropic_google_cloud.messages.transformation import AnthropicGoogleCloudMessagesConfig
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from tests.unit.llms.anthropic_google_cloud.gateway import (
    GOOGLE_TOKEN,
    MINTED_TOKEN,
    PROJECT,
    WORKSPACE,
    GoogleTokens,
    NoGoogleTokens,
)
from tests.unit.test_router.core.fallbacks_helpers import complete
from tests.unit.test_router.core.scripted_host import ScriptedHost, rust_core

URL_TEMPLATE: Final = (
    "https://claude.googleapis.com/v1/projects/{project}/locations/global/workspaces/{workspace}/invoke/v1/messages"
)
ENV_NAMES: Final = (
    "ANTHROPIC_GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_PROJECT",
    "ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID",
    "ANTHROPIC_GOOGLE_CLOUD_BASE_URL",
)


def _url(monkeypatch: pytest.MonkeyPatch, params: Mapping[str, object], env: Mapping[str, str]) -> str:
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return AnthropicGoogleCloudConfig(token_source=GoogleTokens(credentials_project="creds-project")).get_complete_url(
        api_base=None, api_key=None, model="claude-opus-5-5", optional_params={}, litellm_params=params
    )


@pytest.mark.parametrize(
    ("params", "env", "project"),
    [
        (
            {"vertex_project": "param-project"},
            {"ANTHROPIC_GOOGLE_CLOUD_PROJECT": "claude-env-project", "GOOGLE_CLOUD_PROJECT": "gcloud-env-project"},
            "param-project",
        ),
        (
            {},
            {"ANTHROPIC_GOOGLE_CLOUD_PROJECT": "claude-env-project", "GOOGLE_CLOUD_PROJECT": "gcloud-env-project"},
            "claude-env-project",
        ),
        ({}, {"GOOGLE_CLOUD_PROJECT": "gcloud-env-project"}, "creds-project"),
        ({}, {}, "creds-project"),
    ],
    ids=["vertex_project", "claude-env", "host-gcloud-env-leaves-the-credentials-project", "credentials"],
)
def test_the_project_comes_from_the_first_place_that_sets_it(
    monkeypatch: pytest.MonkeyPatch, params: Mapping[str, object], env: Mapping[str, str], project: str
) -> None:
    url: Final = _url(monkeypatch, {**params, "workspace_id": "wrkspc_param"}, env)

    assert url == URL_TEMPLATE.format(project=project, workspace="wrkspc_param")


@pytest.mark.parametrize(
    ("params", "workspace"),
    [({"workspace_id": "wrkspc_param"}, "wrkspc_param"), ({}, "wrkspc_env")],
    ids=["workspace_id", "env"],
)
def test_the_workspace_comes_from_workspace_id_then_the_env(
    monkeypatch: pytest.MonkeyPatch, params: Mapping[str, object], workspace: str
) -> None:
    url: Final = _url(
        monkeypatch,
        {**params, "vertex_project": "param-project"},
        {"ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID": "wrkspc_env"},
    )

    assert url == URL_TEMPLATE.format(project="param-project", workspace=workspace)


def test_no_workspace_anywhere_is_an_authentication_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(litellm.AuthenticationError):
        _url(monkeypatch, {"vertex_project": "param-project"}, {})


def test_the_base_url_env_replaces_the_invoke_base_and_needs_no_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    url: Final = _url(
        monkeypatch, {}, {"ANTHROPIC_GOOGLE_CLOUD_BASE_URL": "https://claude-proxy.internal.example/invoke"}
    )

    assert url == "https://claude-proxy.internal.example/invoke/v1/messages"


def test_api_base_wins_over_the_base_url_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_GOOGLE_CLOUD_BASE_URL", "https://from-env.example/invoke")

    url: Final = AnthropicGoogleCloudConfig(token_source=GoogleTokens()).get_complete_url(
        api_base="https://from-param.example/invoke",
        api_key=None,
        model="claude-opus-5-5",
        optional_params={},
        litellm_params={},
    )

    assert url == "https://from-param.example/invoke/v1/messages"


@pytest.mark.parametrize(
    ("params", "project", "workspace"),
    [
        ({"vertex_project": "param-project", "workspace_id": "wrkspc_param"}, "param-project", "wrkspc_param"),
        ({"vertex_project": "param-project"}, "param-project", "wrkspc_env"),
        ({"workspace_id": "wrkspc_param"}, "creds-project", "wrkspc_param"),
    ],
    ids=["both", "vertex_project", "workspace_id"],
)
def test_a_deployment_that_names_its_target_ignores_the_base_url_env(
    monkeypatch: pytest.MonkeyPatch, params: Mapping[str, object], project: str, workspace: str
) -> None:
    url: Final = _url(
        monkeypatch,
        params,
        {
            "ANTHROPIC_GOOGLE_CLOUD_BASE_URL": URL_TEMPLATE.format(
                project="env-url-project", workspace="wrkspc_env_url"
            ).removesuffix("/v1/messages"),
            "ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID": "wrkspc_env",
        },
    )

    assert url == URL_TEMPLATE.format(project=project, workspace=workspace)


def test_the_base_url_env_alone_mints_a_token_when_nothing_names_a_project(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(
        "ANTHROPIC_GOOGLE_CLOUD_BASE_URL",
        URL_TEMPLATE.format(project="url-project", workspace="wrkspc_url").removesuffix("/v1/messages"),
    )
    config: Final = AnthropicGoogleCloudConfig(token_source=GoogleTokens(token=MINTED_TOKEN, credentials_project=None))

    headers: Final = config.validate_environment(
        headers={},
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
    )

    assert {name.lower(): value for name, value in headers.items()}["authorization"] == f"Bearer {MINTED_TOKEN}"


CLIENT_API_BASE: Final = "https://client-chosen.example/invoke"


@pytest.mark.asyncio
async def test_router_uses_only_the_saved_google_cloud_endpoint() -> None:
    host: Final = ScriptedHost()
    deployment: Final = {
        "model_name": "claude",
        "litellm_params": {
            "model": "anthropic_google_cloud/claude-opus-5-5",
            "api_base": URL_TEMPLATE.format(project=PROJECT, workspace=WORKSPACE).removesuffix("/v1/messages"),
        },
    }
    router: Final = rust_core(host, model_list=[deployment], num_retries=0)

    with pytest.raises(litellm.BadRequestError, match="use the endpoint configured on the deployment"):
        await complete(router, "claude", api_base=CLIENT_API_BASE)

    assert not host.calls_to("acompletion")


Surface = Literal["chat", "messages", "async-messages"]


async def _authorization(
    surface: Surface,
    token_source: GoogleAccessTokenSource,
    litellm_params: dict[str, object],  # mutable-ok: validate_environment takes the request params dict
    api_key: str | None,
    api_base: str | None,
) -> str:
    messages: Final = [{"role": "user", "content": "hi"}]
    if surface == "chat":
        chat_headers: Final = AnthropicGoogleCloudConfig(token_source=token_source).validate_environment(
            headers={},
            model="claude-opus-5-5",
            messages=messages,
            optional_params={},
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )
        return chat_headers["authorization"]
    config: Final = AnthropicGoogleCloudMessagesConfig(token_source=token_source)
    headers, _ = (
        config.validate_anthropic_messages_environment(
            headers={},
            model="claude-opus-5-5",
            messages=messages,
            optional_params={},
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )
        if surface == "messages"
        else await config.avalidate_anthropic_messages_environment(
            headers={},
            model="claude-opus-5-5",
            messages=messages,
            optional_params={},
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )
    )
    return str(headers["authorization"])


@pytest.mark.parametrize("endpoint_param", ["api_base", "base_url"])
@pytest.mark.parametrize(
    "deployment",
    [
        {"model": "anthropic_google_cloud/claude-opus-5-5"},
        {"model": "claude-opus-5-5", "custom_llm_provider": "anthropic_google_cloud"},
    ],
    ids=["qualified-model", "declared-provider"],
)
def test_google_cloud_deployments_keep_their_configured_endpoint(
    endpoint_param: str, deployment: Mapping[str, object]
) -> None:
    with pytest.raises(litellm.BadRequestError, match="use the endpoint configured on the deployment"):
        get_dynamic_litellm_params(
            litellm_params=dict(deployment),
            request_kwargs={endpoint_param: CLIENT_API_BASE, "api_key": GOOGLE_TOKEN},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat", "messages", "async-messages"])
async def test_a_client_chosen_api_base_never_gets_a_token_from_the_proxys_credentials(
    monkeypatch: pytest.MonkeyPatch, surface: Surface
) -> None:
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(litellm.AuthenticationError, match="Send your own Google access token as api_key"):
        await _authorization(surface, NoGoogleTokens(), {DISABLE_WORKLOAD_IDENTITY_PARAM: True}, None, CLIENT_API_BASE)


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat", "messages", "async-messages"])
async def test_a_custom_sdk_endpoint_can_use_an_explicit_google_token(
    monkeypatch: pytest.MonkeyPatch, surface: Surface
) -> None:
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

    authorization: Final = await _authorization(surface, NoGoogleTokens(), {}, GOOGLE_TOKEN, CLIENT_API_BASE)

    assert authorization == f"Bearer {GOOGLE_TOKEN}"


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat", "messages", "async-messages"])
@pytest.mark.parametrize(
    "api_base",
    [CLIENT_API_BASE, "http://claude.googleapis.com/invoke"],
    ids=["different-host", "wrong-scheme"],
)
async def test_google_token_minting_is_bound_to_the_https_google_endpoint(surface: Surface, api_base: str) -> None:
    with pytest.raises(litellm.AuthenticationError, match="mints tokens only for the Google Cloud Claude endpoint"):
        await _authorization(surface, NoGoogleTokens(), {}, None, api_base)


@pytest.mark.asyncio
async def test_count_tokens_binds_google_token_minting_to_the_google_endpoint() -> None:
    upstream: Final = AnthropicGoogleCloudCountUpstream(AnthropicGoogleCloudAuth(NoGoogleTokens()))

    with pytest.raises(litellm.AuthenticationError, match="mints tokens only for the Google Cloud Claude endpoint"):
        await upstream.auth_header_and_api_base({"api_base": CLIENT_API_BASE}, "claude-opus-5-5", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat", "messages", "async-messages"])
async def test_credentials_that_name_no_project_get_an_error_naming_where_to_set_one(
    monkeypatch: pytest.MonkeyPatch, surface: Surface
) -> None:
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    credentials: Final = json.dumps(
        {
            "type": "authorized_user",
            "client_id": "<CLIENT_ID>",
            "client_secret": "<CLIENT_SECRET>",
            "refresh_token": "<REFRESH_TOKEN>",
        }
    )

    with responses.RequestsMock(assert_all_requests_are_fired=False) as google_oauth:
        google_oauth.add(responses.POST, re.compile(r".*"), json={"access_token": MINTED_TOKEN, "expires_in": 3600})
        with pytest.raises(litellm.AuthenticationError) as raised:
            await _authorization(
                surface, VertexBase(), {"vertex_credentials": credentials, "workspace_id": WORKSPACE}, None, None
            )

    assert "vertex_project" in str(raised.value)
    assert "ANTHROPIC_GOOGLE_CLOUD_PROJECT" in str(raised.value)
