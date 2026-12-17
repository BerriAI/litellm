"""Tests that deployment custom pricing is not shadowed when model_info.id matches a provider-prefixed catalog model."""

from __future__ import annotations

import pytest

import litellm
from litellm.cost.shared.model_resolution import foreign_deployment_model_info
from litellm.types.utils import ModelResponse, Usage


def test_deployment_custom_pricing_not_shadowed_by_provider_prefixed_catalog_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_input_cost = 1e-3
    prompt_tokens = 1000
    deployment_id = "gemini-decision-2"
    prefixed_key = f"vertex_ai/{deployment_id}"

    monkeypatch.setitem(
        litellm.model_cost,
        prefixed_key,
        {
            "input_cost_per_token": 1e-7,
            "output_cost_per_token": 0.0,
            "litellm_provider": "vertex_ai-language-models",
            "mode": "chat",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        deployment_id,
        {
            "input_cost_per_token": custom_input_cost,
            "output_cost_per_token": 0.0,
            "litellm_provider": "vertex_ai-language-models",
            "mode": "chat",
            "regional_endpoint_uplift_multiplier": 1.0,
        },
    )

    resolved = foreign_deployment_model_info(deployment_id, True, "vertex_ai")
    assert resolved is not None
    assert resolved["input_cost_per_token"] == custom_input_cost

    response = ModelResponse(
        model=deployment_id,
        usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=0, total_tokens=prompt_tokens),
    )
    cost = litellm.completion_cost(
        completion_response=response,
        model=deployment_id,
        custom_llm_provider="vertex_ai",
        router_model_id=deployment_id,
        custom_pricing=True,
    )
    assert cost == pytest.approx(custom_input_cost * prompt_tokens)
