from collections.abc import Mapping

import pytest

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.levanto.decisions.transformation import LevantoDecisionsConfig

_CONFIGS = (
    pytest.param(LevantoDecisionsConfig(), id="decisions"),
    pytest.param(LevantoDecisionsConfig().systemone_config(), id="systemone"),
)


@pytest.mark.parametrize("config", _CONFIGS)
@pytest.mark.parametrize(
    ("environment", "connection"),
    (
        ({}, ("https://api.levanto.ai", None)),
        (
            {"LEVANTO_BASE_URL": "https://gateway.example/v1", "LEVANTO_API_KEY": "environment-key"},
            ("https://gateway.example/v1", "environment-key"),
        ),
    ),
    ids=("public_api_without_a_key", "environment"),
)
def test_connection_comes_from_the_environment_before_the_public_api(
    config: BaseDecisionsConfig,
    environment: Mapping[str, str],
    connection: tuple[str, str | None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LEVANTO_BASE_URL", raising=False)
    monkeypatch.delenv("LEVANTO_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example/v1")
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert config.resolve_connection(None, None) == connection


@pytest.mark.parametrize(
    ("config", "path"),
    (
        pytest.param(LevantoDecisionsConfig(), "/v1/decisions", id="decisions"),
        pytest.param(LevantoDecisionsConfig().systemone_config(), "/v1/systemone", id="systemone"),
    ),
)
@pytest.mark.parametrize(
    "api_base",
    ("https://api.levanto.ai", "https://api.levanto.ai/v1", "https://api.levanto.ai/v1/"),
)
def test_each_format_goes_to_its_route_whether_or_not_the_base_ends_in_v1(
    config: BaseDecisionsConfig, path: str, api_base: str
) -> None:
    assert config.get_complete_url(api_base=api_base, model="levanto-sage-2") == f"https://api.levanto.ai{path}"
