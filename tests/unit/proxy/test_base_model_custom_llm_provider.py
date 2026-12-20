"""Tests for preserving custom_llm_provider when model_info.base_model is unprefixed.

Covers:
- proxy_server.get_litellm_model_info (/model/info)
- proxy_server.get_model_group_info (/model_group/info, HostModelInfo._core_get_deployment_model_info)
- create_model_info_response (/v1/models, HostModelInfo._core_get_model_listing_info)
- router.get_router_model_info (HostModelInfo._core_get_router_model_info)
"""

from typing import Final

import pytest

import litellm
from litellm.proxy import proxy_server
from litellm.proxy.utils import create_model_info_response
from litellm.router import Router


@pytest.mark.parametrize(
    ("model_name", "base_model", "mode"),
    [
        ("github_copilot/claude-opus-5.5", "claude-opus-5.5", "chat"),
        ("github_copilot/gpt-5.3-codex", "gpt-5.3-codex", "responses"),
        ("copilot-opus-alias", "claude-opus-5.5", "chat"),
        ("copilot-codex-alias", "gpt-5.3-codex", "responses"),
    ],
)
@pytest.mark.parametrize("explicit_provider", [True, False])
def test_unprefixed_base_model_uses_deployment_provider_across_model_info_surfaces(
    local_model_cost_map: None,
    model_name: str,
    base_model: str,
    mode: str,
    explicit_provider: bool,
) -> None:
    litellm_params: dict[str, object] = {"model": f"github_copilot/{base_model}"}
    if explicit_provider:
        litellm_params["custom_llm_provider"] = "github_copilot"

    deployment: Final = {
        "model_name": model_name,
        "litellm_params": litellm_params,
        "model_info": {
            "id": f"deploy-{mode}-{explicit_provider}",
            "db_model": True,
            "base_model": base_model,
            "mode": mode,
        },
    }
    router: Final = Router(model_list=[deployment])

    expected: Final = litellm.get_model_info(model=base_model, custom_llm_provider="github_copilot")

    model_info: Final = proxy_server.get_litellm_model_info(deployment)
    assert model_info.get("max_input_tokens") == expected["max_input_tokens"]
    assert model_info.get("max_output_tokens") == expected["max_output_tokens"]
    assert model_info.get("input_cost_per_token") == expected["input_cost_per_token"]

    group_info: Final = proxy_server.get_model_group_info(router, [model_name], None)[0]
    assert group_info.max_input_tokens == expected["max_input_tokens"]
    assert group_info.max_output_tokens == expected["max_output_tokens"]
    assert group_info.input_cost_per_token == expected["input_cost_per_token"]

    v1_models: Final = create_model_info_response(model_id=model_name, provider="openai", llm_router=router)
    assert v1_models.get("max_input_tokens") == expected["max_input_tokens"]
    assert v1_models.get("max_output_tokens") == expected["max_output_tokens"]

    router_info: Final = router.get_router_model_info(deployment=deployment, received_model_name=model_name)
    assert router_info.get("max_input_tokens") == expected["max_input_tokens"]
    assert router_info.get("max_output_tokens") == expected["max_output_tokens"]
    assert router_info.get("input_cost_per_token") == expected["input_cost_per_token"]


def test_unprefixed_model_with_explicit_custom_llm_provider_and_no_base_model(
    local_model_cost_map: None,
) -> None:
    deployment: Final = {
        "model_name": "copilot-codex",
        "litellm_params": {
            "model": "gpt-5.3-codex",
            "custom_llm_provider": "github_copilot",
        },
        "model_info": {
            "id": "deploy-unprefixed-model",
            "db_model": True,
            "mode": "responses",
        },
    }
    router: Final = Router(model_list=[deployment])
    expected: Final = litellm.get_model_info(model="gpt-5.3-codex", custom_llm_provider="github_copilot")

    model_info: Final = proxy_server.get_litellm_model_info(deployment)
    assert model_info.get("max_input_tokens") == expected["max_input_tokens"]
    assert model_info.get("max_output_tokens") == expected["max_output_tokens"]

    v1_models: Final = create_model_info_response(model_id="copilot-codex", provider="openai", llm_router=router)
    assert v1_models.get("max_input_tokens") == expected["max_input_tokens"]
    assert v1_models.get("max_output_tokens") == expected["max_output_tokens"]


def test_prefixed_base_model_keeps_its_explicit_provider(
    local_model_cost_map: None,
) -> None:
    deployment: Final = {
        "model_name": "copilot-explicit-openai-base",
        "litellm_params": {
            "model": "github_copilot/gpt-5.3-codex",
            "custom_llm_provider": "github_copilot",
        },
        "model_info": {
            "id": "deploy-explicit-prefixed-base",
            "db_model": True,
            "base_model": "openai/gpt-5.3-codex",
            "mode": "responses",
        },
    }
    expected_openai: Final = litellm.get_model_info(model="openai/gpt-5.3-codex")
    model_info: Final = proxy_server.get_litellm_model_info(deployment)
    assert model_info.get("max_input_tokens") == expected_openai["max_input_tokens"]
