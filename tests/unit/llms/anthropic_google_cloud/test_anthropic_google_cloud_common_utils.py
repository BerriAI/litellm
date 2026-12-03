from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.llms.anthropic_google_cloud.chat.transformation import AnthropicGoogleCloudConfig
from litellm.llms.anthropic_google_cloud.common_utils import GoogleCloudDeployment
from litellm.llms.vertex_ai.credentials_source import VertexCredentialsJson, load_vertex_credentials_source
from tests.unit.llms.anthropic_google_cloud.gateway import GoogleTokens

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


def test_a_nested_credentials_dict_reaches_google_auth_whole() -> None:
    workload_identity_config: Final = {
        "type": "external_account",
        "audience": "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/pool/providers/aws",
        "credential_source": {"environment_id": "aws1", "regional_cred_verification_url": "https://sts.amazonaws.com"},
    }

    credentials: Final = GoogleCloudDeployment.from_params({"vertex_credentials": workload_identity_config}).credentials
    loaded: Final = load_vertex_credentials_source(credentials if isinstance(credentials, str) else "")

    assert isinstance(loaded, VertexCredentialsJson)
    assert loaded.value == workload_identity_config


def test_the_base_url_env_replaces_the_invoke_base_and_needs_no_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    url: Final = _url(monkeypatch, {}, {"ANTHROPIC_GOOGLE_CLOUD_BASE_URL": "https://claude-proxy.internal.example/invoke"})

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
    config: Final = AnthropicGoogleCloudConfig(token_source=GoogleTokens(token="ya29.minted", credentials_project=None))

    headers: Final = config.validate_environment(
        headers={},
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
    )

    assert {name.lower(): value for name, value in headers.items()}["authorization"] == "Bearer ya29.minted"
