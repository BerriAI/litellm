from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.llms.anthropic_google_cloud.chat.transformation import AnthropicGoogleCloudConfig
from tests.unit.llms.anthropic_google_cloud.gateway import GoogleTokens

URL_TEMPLATE: Final = (
    "https://claude.googleapis.com/v1/projects/{project}/locations/global/workspaces/{workspace}/invoke/v1/messages"
)
ENV_NAMES: Final = ("ANTHROPIC_GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_PROJECT", "ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID")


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
        ({}, {"GOOGLE_CLOUD_PROJECT": "gcloud-env-project"}, "gcloud-env-project"),
        ({}, {}, "creds-project"),
    ],
    ids=["vertex_project", "claude-env", "gcloud-env", "credentials"],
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
