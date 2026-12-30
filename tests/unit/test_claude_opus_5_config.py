"""
Validate Claude Opus 5 model configuration entries.

Opus 5.5 (``claude-opus-5-5``) and the Vertex AI Opus 5.6 rows are covered here too.

Opus 5 carries Opus 4.8's pricing ($5 / $25 per MTok) and the gen-5 adaptive
thinking profile, but differs from 4.8 in two ways that are behavior-bearing in
LiteLLM: the cacheable-prefix minimum drops to 512 tokens, and Bedrock's Opus 5
validator accepts the full effort ladder, so the entries must not carry the
``bedrock_output_config_effort_ceiling`` that silently clamps ``max`` to
``xhigh`` on 4.8. The cost-map entries are also what populate
``litellm.anthropic_models`` at import, which is what lets a bare
``claude-opus-5`` name resolve to the ``anthropic`` provider (and match an
``anthropic/*`` wildcard deployment).
"""

import json
import os

import pytest

from litellm.constants import BEDROCK_CONVERSE_MODELS
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap

REPO_ROOT = os.path.join(os.path.dirname(__file__), "../..")


def _load_root_cost_map() -> dict:
    json_path = os.path.join(REPO_ROOT, "model_prices_and_context_window.json")
    with open(json_path) as f:
        return json.load(f)


ALL_OPUS_5_VARIANTS = (
    "claude-opus-5",
    "anthropic.claude-opus-5",
    "global.anthropic.claude-opus-5",
    "us.anthropic.claude-opus-5",
    "eu.anthropic.claude-opus-5",
    "au.anthropic.claude-opus-5",
    "jp.anthropic.claude-opus-5",
    "vertex_ai/claude-opus-5",
    "vertex_ai/claude-opus-5@default",
    "vertex_ai/claude-opus-5-5",
    "vertex_ai/claude-opus-5-5@default",
    "azure_ai/claude-opus-5",
    "azure_ai/claude-opus-5-5",
)

BEDROCK_OPUS_5_VARIANTS = (
    "anthropic.claude-opus-5",
    "global.anthropic.claude-opus-5",
    "us.anthropic.claude-opus-5",
    "eu.anthropic.claude-opus-5",
    "au.anthropic.claude-opus-5",
    "jp.anthropic.claude-opus-5",
)


@pytest.mark.parametrize("model_name", BEDROCK_OPUS_5_VARIANTS)
def test_opus_5_bedrock_rejects_strict_tools(model_name, local_model_cost_map):
    """Bedrock Converse routes Opus through a validator that rejects
    ``toolSpec.strict`` (``tools.0.custom.strict: Extra inputs are not
    permitted``), same as Opus 4.7/4.8; verified against Bedrock on 2026-07-24.
    Without the flag LiteLLM forwards ``strict`` and every tool call 400s."""
    from litellm.llms.bedrock.common_utils import bedrock_converse_supports_strict_tools

    assert bedrock_converse_supports_strict_tools(model_name) is False


def test_opus_5_registered_for_bedrock_converse():
    assert "anthropic.claude-opus-5" in BEDROCK_CONVERSE_MODELS


OPUS_5_5_VARIANTS = (
    "claude-opus-5-5",
    "vertex_ai/claude-opus-5-5",
    "vertex_ai/claude-opus-5-5@default",
    "azure_ai/claude-opus-5-5",
    "vertex_ai/claude-opus-5-6",
    "vertex_ai/claude-opus-5-6@default",
)


@pytest.mark.parametrize("model_name", OPUS_5_5_VARIANTS)
def test_opus_5_5_present_in_bundled_backup(model_name):
    backup = GetModelCostMap.load_local_model_cost_map()
    root = _load_root_cost_map()
    assert model_name in backup
    assert model_name in root
    assert backup[model_name] == root[model_name]


@pytest.mark.parametrize("model", ["vertex_ai/claude-opus-5-5", "vertex_ai/claude-opus-5-5@default"])
def test_vertex_opus_5_5_batch_bills_half_the_online_rate(local_model_cost_map, model):
    """Vertex bills Claude batch at 50% of the online token rates (Cloud Billing Catalog
    SKUs "Claude Opus 5 5 Offline Batch Input/Output Tokens", checked 2026-12-30)."""
    import litellm
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.types.utils import Usage

    row = litellm.get_model_info(model=model, custom_llm_provider="vertex_ai")

    prompt_cost, completion_cost = batch_cost_calculator(
        usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
        model=model,
        custom_llm_provider="vertex_ai",
        vertex_location="global",
    )

    assert (prompt_cost, completion_cost) == (
        pytest.approx(1000 * row["input_cost_per_token"] * 0.5),
        pytest.approx(100 * row["output_cost_per_token"] * 0.5),
    )


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("claude-opus-5-5", "anthropic"),
        ("anthropic/claude-opus-5-5", "anthropic"),
        ("vertex_ai/claude-opus-5-5", "vertex_ai"),
        ("azure_ai/claude-opus-5-5", "azure_ai"),
        ("vertex_ai/claude-opus-5-6", "vertex_ai"),
    ],
)
def test_opus_5_5_thinking_profile(local_model_cost_map, model, provider):
    """Opus 5.5 has thinking always on with the adaptive thinking surface, and
    no forced tool use, same as Fable 5.1."""
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    assert AnthropicModelInfo.is_adaptive_thinking_model(model, provider) is True
    assert AnthropicModelInfo._is_always_on_thinking_model(model, provider) is True
    assert AnthropicModelInfo.forced_tool_use_unsupported(model.removeprefix("anthropic/")) is True
