"""
Regression tests for is_model_gpt_5_model() in both OpenAI and Azure GPT-5 config
classes.

Background
----------
In v1.82.3 a substring check was introduced::

    return "gpt-5" in model and "gpt-5-chat" not in model

This inadvertently treated versioned chat models like ``gpt-5.3-chat`` and
``gpt-5.1-chat`` as *non*-GPT-5 models, because the string ``"gpt-5-chat"`` is
a substring of ``"gpt-5.3-chat"``.  Those models were then routed through the
regular Azure chat path which does not suppress ``parallel_tool_calls``, causing
Azure to return ``finish_reason="stop"`` together with tool_calls and breaking
n8n AI-agent workflows.

There are two distinct families:

* **gpt-5-chat family** (``gpt-5-chat``, ``gpt-5-chat-latest``,
  ``gpt-5-chat-2025-08-07``, …) — regular chat models that support ``temperature``
  and ``tool_choice`` but NOT ``reasoning_effort``.  Must NOT be on the GPT-5
  reasoning path.

* **Versioned chat models** (``gpt-5.1-chat``, ``gpt-5.2-chat``,
  ``gpt-5.3-chat``, …) — ARE GPT-5 reasoning models and must stay on the GPT-5
  path.

The fix uses a substring check for ``gpt-5-chat`` on the normalised model
name (not a prefix check), which correctly distinguishes the two families.
"""

from collections.abc import Callable, Iterator, Mapping
from types import MappingProxyType
from typing import Final, TypeAlias

import pytest

import litellm
from litellm.litellm_core_utils.fallback_generalizations import match_capability_generalizations
from litellm.llms.azure.chat.gpt_reasoning_transformation import AzureOpenAIGPT5Config
from litellm.llms.azure_ai.chat.transformation import AzureAIGPT5Config
from litellm.llms.bedrock_mantle.common_utils import mantle_takes_gpt_reasoning_request_shape
from litellm.llms.openai.chat.gpt_reasoning_transformation import (
    GPT_REASONING_REQUEST_SHAPE_FLAG,
    DeclaredGPTReasoningRequestShape,
    ModelMapKey,
    OpenAIGPT5Config,
    declared_gpt_reasoning_request_shape,
    is_gpt_reasoning_series_model,
)
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

# ---------------------------------------------------------------------------
# Parametrized fixtures
# ---------------------------------------------------------------------------

# Models that MUST be classified as GPT-5 (routed through GPT-5 reasoning path)
GPT5_MODELS = [
    "gpt-6-astra",
    "openai/gpt-6-astra",
    "gpt-5",
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.3",
    "gpt-5.4",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-5.5-2026-04-23",  # dated variant
    "gpt-5.5-pro-2026-04-23",  # dated variant
    "gpt-5.6",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.1-chat",  # versioned chat — THE KEY REGRESSION CASE
    "gpt-5.2-chat",  # versioned chat — also a regression case
    "gpt-5.3-chat",  # versioned chat — THE KEY REGRESSION CASE
    "gpt-5.2-chat-latest",  # versioned chat with date suffix
    "gpt-5.1-codex",
    "gpt-5.1-codex-mini",
    "gpt-5.1-mini",
    "gpt-5-nano",
    "gpt-5-mini",
    "gpt-5-codex",
    "chat-latest",
    "openai/chat-latest",
    "gpt-chat-latest",
    "azure/chat-latest",
    "azure/us/gpt-chat-latest",
    "azure_ai/gpt-chat-latest",
    "gpt-chat-latest-gs",
]

# Models that must NOT be classified as GPT-5 (regular chat path)
NON_GPT5_MODELS = [
    "gpt-5-chat",  # gpt-5-chat family — regular chat path
    "gpt-5-chat-latest",  # gpt-5-chat family with alias suffix
    "gpt-5-chat-2025-08-07",  # gpt-5-chat family with date suffix
    "ft:gpt-5-chat-latest:org:abc",
    "my-custom-gpt-5-chat",
    "openai/ft:gpt-5-chat-latest:org:abc",
    "gpt-4",
    "gpt-4o",
    "gpt-4-turbo",
    "gpt-3.5-turbo",
    "o1",
    "o3",
    "o3-mini",
]


# ---------------------------------------------------------------------------
# OpenAIGPT5Config
# ---------------------------------------------------------------------------


class TestOpenAIGPT5ConfigIsModelGpt5Model:

    @pytest.mark.parametrize("model", GPT5_MODELS)
    def test_gpt5_models_are_classified_as_gpt5(self, model: str):
        assert OpenAIGPT5Config.is_model_gpt_5_model(
            model
        ), f"Expected '{model}' to be classified as a GPT-5 model"

    @pytest.mark.parametrize("model", NON_GPT5_MODELS)
    def test_non_gpt5_models_are_not_classified_as_gpt5(self, model: str):
        assert not OpenAIGPT5Config.is_model_gpt_5_model(
            model
        ), f"Expected '{model}' NOT to be classified as a GPT-5 model"

    def test_versioned_chat_models_are_not_excluded_by_prefix(self):
        """Core regression guard: gpt-5-chat prefix must not match versioned models."""
        versioned_chat_models = ["gpt-5.1-chat", "gpt-5.2-chat", "gpt-5.3-chat"]
        for model in versioned_chat_models:
            assert OpenAIGPT5Config.is_model_gpt_5_model(
                model
            ), f"Regression: '{model}' was incorrectly excluded from GPT-5 path"

    def test_gpt5_chat_family_is_excluded(self):
        """gpt-5-chat family should stay on the regular chat path."""
        for model in ["gpt-5-chat", "gpt-5-chat-latest", "gpt-5-chat-2025-08-07"]:
            assert not OpenAIGPT5Config.is_model_gpt_5_model(
                model
            ), f"Expected '{model}' (gpt-5-chat family) NOT to be on the GPT-5 path"

    def test_responses_api_gpt5_chat_aliases_are_not_gpt5(self):
        for model in ["ft:gpt-5-chat-latest:org:abc", "openai/my-custom-gpt-5-chat"]:
            assert not OpenAIResponsesAPIConfig._is_gpt_5_model(
                model
            ), f"Expected Responses API '{model}' NOT to be on the GPT-5 path"

    @pytest.mark.parametrize("model", ["ft:gpt-5-chat-latest:org:abc", "my-custom-gpt-5-chat"])
    def test_gpt5_chat_aliases_keep_non_default_temperature(self, model: str):
        chat_params: Final = litellm.get_optional_params(
            model=model, custom_llm_provider="openai", temperature=0.7
        )
        responses_params: Final = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"temperature": 0.7}, model=model, drop_params=False
        )
        assert chat_params["temperature"] == 0.7, (
            f"chat completions dropped or rejected temperature for '{model}'"
        )
        assert responses_params["temperature"] == 0.7, (
            f"responses dropped or rejected temperature for '{model}'"
        )


# Models that are gpt-5.4 or newer. main.py gates the automatic switch to the
# /v1/responses bridge (when reasoning_effort is set and tools are passed) on
# is_model_gpt_5_4_plus_model, so the gpt-5.6 family must land on the True side.
GPT5_4_PLUS_MODELS = [
    "gpt-6-astra",
    "openai/gpt-6-astra",
    "gpt-5.4",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-5.6",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "openai/gpt-5.6-sol",
]

GPT5_PRE_5_4_MODELS = [
    "gpt-5",
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.3",
    "gpt-5.3-chat",
    "gpt-4o",
    "chat-latest",
    "gpt-chat-latest",
]


class TestOpenAIGPT5ConfigIsModelGpt54PlusModel:

    @pytest.mark.parametrize("model", GPT5_4_PLUS_MODELS)
    def test_gpt5_4_plus_models_are_classified_as_5_4_plus(self, model: str):
        assert OpenAIGPT5Config.is_model_gpt_5_4_plus_model(
            model
        ), f"Expected '{model}' to be classified as gpt-5.4-or-newer"

    @pytest.mark.parametrize("model", GPT5_PRE_5_4_MODELS)
    def test_pre_5_4_models_are_not_classified_as_5_4_plus(self, model: str):
        assert not OpenAIGPT5Config.is_model_gpt_5_4_plus_model(
            model
        ), f"Expected '{model}' NOT to be classified as gpt-5.4-or-newer"


GPT5_6_PLUS_MODELS = [
    "gpt-6-astra",
    "openai/gpt-6-astra",
    "gpt-5.6",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.10-preview",
]

GPT5_PRE_5_6_MODELS = [
    "gpt-5",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-4o",
]

GPT6_PLUS_MODELS = [
    "gpt-6-astra",
    "openai/gpt-6-astra",
    "gpt-6",
    "gpt-6.1-preview",
]

GPT_PRE_6_MODELS = [
    "gpt-5.6-sol",
    "gpt-5.5",
    "gpt-5",
    "gpt-4o",
]


class TestOpenAIGPT5ConfigSeriesBoundaries:

    @pytest.mark.parametrize("model", GPT5_6_PLUS_MODELS)
    def test_gpt5_6_plus_models_are_classified_as_5_6_plus(self, model: str):
        assert OpenAIGPT5Config.is_model_gpt_5_6_plus_model(model)

    @pytest.mark.parametrize("model", GPT5_PRE_5_6_MODELS)
    def test_pre_5_6_models_are_not_classified_as_5_6_plus(self, model: str):
        assert not OpenAIGPT5Config.is_model_gpt_5_6_plus_model(model)

    @pytest.mark.parametrize("model", GPT6_PLUS_MODELS)
    def test_gpt6_plus_models_are_classified_as_6_plus(self, model: str):
        assert OpenAIGPT5Config.is_model_gpt_6_plus_model(model)

    @pytest.mark.parametrize("model", GPT_PRE_6_MODELS)
    def test_pre_6_models_are_not_classified_as_6_plus(self, model: str):
        assert not OpenAIGPT5Config.is_model_gpt_6_plus_model(model)


# ---------------------------------------------------------------------------
# AzureOpenAIGPT5Config
# ---------------------------------------------------------------------------


class TestAzureOpenAIGPT5ConfigIsModelGpt5Model:

    @pytest.mark.parametrize("model", GPT5_MODELS)
    def test_gpt5_models_are_classified_as_gpt5(self, model: str):
        assert AzureOpenAIGPT5Config.is_model_gpt_5_model(
            model
        ), f"Expected Azure '{model}' to be classified as a GPT-5 model"

    @pytest.mark.parametrize("model", NON_GPT5_MODELS)
    def test_non_gpt5_models_are_not_classified_as_gpt5(self, model: str):
        assert not AzureOpenAIGPT5Config.is_model_gpt_5_model(
            model
        ), f"Expected Azure '{model}' NOT to be classified as a GPT-5 model"

    def test_versioned_chat_models_are_not_excluded_by_prefix(self):
        """Core regression guard: gpt-5-chat prefix must not match versioned models."""
        versioned_chat_models = ["gpt-5.1-chat", "gpt-5.2-chat", "gpt-5.3-chat"]
        for model in versioned_chat_models:
            assert AzureOpenAIGPT5Config.is_model_gpt_5_model(
                model
            ), f"Regression: Azure '{model}' was incorrectly excluded from GPT-5 path"

    def test_gpt5_chat_family_is_excluded(self):
        """gpt-5-chat family should stay on the regular chat path."""
        for model in ["gpt-5-chat", "gpt-5-chat-latest", "gpt-5-chat-2025-08-07"]:
            assert not AzureOpenAIGPT5Config.is_model_gpt_5_model(
                model
            ), f"Expected Azure '{model}' (gpt-5-chat family) NOT to be on the GPT-5 path"

    def test_gpt5_series_routing_prefix_is_always_classified_as_gpt5(self):
        """Models using the gpt5_series/ manual-routing prefix must always match."""
        series_models = ["gpt5_series/my-deployment", "gpt5_series/prod"]
        for model in series_models:
            assert AzureOpenAIGPT5Config.is_model_gpt_5_model(
                model
            ), f"Azure '{model}' with gpt5_series/ prefix should be classified as GPT-5"


# ---------------------------------------------------------------------------
# The model list answers before the name
# ---------------------------------------------------------------------------

FamilyCheck: TypeAlias = Callable[[str, DeclaredGPTReasoningRequestShape], bool]

FAMILY_CHECKS: Final[Mapping[str, FamilyCheck]] = MappingProxyType(
    {
        "openai": lambda model, declared: OpenAIGPT5Config.is_model_gpt_5_model(model, declared=declared),
        "openai-direct": lambda model, declared: OpenAIGPT5Config.is_openai_gpt_5_model(model, declared=declared),
        "openai-responses": lambda model, declared: is_gpt_reasoning_series_model(model, declared=declared),
        "azure": lambda model, declared: AzureOpenAIGPT5Config.is_model_gpt_5_model(model, declared=declared),
        "azure_ai": lambda model, declared: AzureAIGPT5Config.is_model_gpt_5_model(model, declared=declared),
        "bedrock_mantle": lambda model, declared: mantle_takes_gpt_reasoning_request_shape(model, declared=declared),
    }
)

CHECKS_BY_ROW_PROVIDER: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "openai": ("openai", "openai-direct", "openai-responses"),
        "azure": ("azure",),
        "azure_ai": ("azure_ai",),
        "bedrock_mantle": ("bedrock_mantle",),
    }
)

DAYBREAK_BLUE_ON_MANTLE: Final = frozenset(
    {
        "bedrock_mantle/openai.gpt-daybreak-blue-5.6-sol",
        "bedrock_mantle/openai.gpt-daybreak-blue-6-sol",
        "bedrock_mantle/openai.gpt-daybreak-blue-6-luna",
    }
)


def _the_list_says(answer: bool | None) -> DeclaredGPTReasoningRequestShape:
    return lambda _key: answer


@pytest.mark.parametrize("check", FAMILY_CHECKS.values(), ids=FAMILY_CHECKS.keys())
@pytest.mark.parametrize("model", ["gpt-5.5", "openai.gpt-5.5", "azure/gpt-6-sol", "my-gpt-5-finetune"])
def test_a_row_that_says_no_keeps_a_gpt_named_model_off_the_reasoning_request_shape(check: FamilyCheck, model: str):
    assert check(model, _the_list_says(None)) is True
    assert check(model, _the_list_says(False)) is False


@pytest.mark.parametrize("check", FAMILY_CHECKS.values(), ids=FAMILY_CHECKS.keys())
@pytest.mark.parametrize("model", ["gpt-4o", "house-model", "openai.gpt-oss-120b"])
def test_a_row_that_says_yes_puts_any_model_name_on_the_reasoning_request_shape(check: FamilyCheck, model: str):
    assert check(model, _the_list_says(None)) is False
    assert check(model, _the_list_says(True)) is True


@pytest.mark.parametrize(
    ("model", "rows", "expected"),
    [
        pytest.param(
            "us-east-1/openai.gpt-5.5",
            {ModelMapKey("openai.gpt-5.5", "bedrock_mantle"): False, ModelMapKey("gpt-5.5", "openai"): True},
            False,
            id="its-own-row-outranks-the-openai-row",
        ),
        pytest.param(
            "openai.house-model", {ModelMapKey("house-model", "openai"): True}, True, id="borrows-the-openai-row"
        ),
        pytest.param(
            "mistral.house-model",
            {ModelMapKey("house-model", "openai"): True, ModelMapKey("mistral.house-model", "openai"): True},
            False,
            id="another-vendors-model-never-borrows-an-openai-row",
        ),
    ],
)
def test_a_mantle_model_reads_its_own_row_then_the_row_of_the_openai_model_it_serves(
    model: str, rows: Mapping[ModelMapKey, bool], expected: bool
):
    assert mantle_takes_gpt_reasoning_request_shape(model, declared=rows.get) is expected


@pytest.mark.parametrize(
    ("check", "model"),
    [
        ("openai", "gpt-7"),
        ("openai", "openai/gpt-7-mini"),
        ("openai", "gpt-9.2-pro"),
        ("openai", "ft:gpt-7:org:custom:id"),
        ("openai-direct", "gpt-7"),
        ("openai-direct", "gpt-7.1-chat-latest"),
        ("openai-responses", "gpt-7"),
        ("azure", "gpt-7"),
        ("azure", "azure/us/gpt-8-mini"),
        ("azure_ai", "azure_ai/gpt-7"),
        ("azure_ai", "gpt-7"),
        ("bedrock_mantle", "openai.gpt-7"),
        ("bedrock_mantle", "us-east-1/openai.gpt-7-mini"),
    ],
)
def test_a_gpt_generation_newer_than_any_row_takes_the_reasoning_request_shape(
    local_model_cost_map: None, check: str, model: str
):
    assert FAMILY_CHECKS[check](model, declared_gpt_reasoning_request_shape) is True
    assert FAMILY_CHECKS[check](model, _the_list_says(None)) is False


@pytest.mark.parametrize("check", FAMILY_CHECKS.values(), ids=FAMILY_CHECKS.keys())
@pytest.mark.parametrize("model", ["gpt-7-search-api", "openai.gpt-7-search-api", "gpt-10", "gpt-4.1"])
def test_the_family_rule_leaves_search_models_and_other_generations_to_the_name(
    local_model_cost_map: None, check: FamilyCheck, model: str
):
    assert check(model, declared_gpt_reasoning_request_shape) is False


def _listed_family_answers() -> Iterator[tuple[str, bool, bool]]:
    """Every row of the four providers, with the name-only answer and the list-first answer of each
    check its provider runs, for the row key and for the key without its provider prefix."""
    for row, entry in litellm.model_cost.items():
        provider: Final = entry.get("litellm_provider") if isinstance(entry, dict) else None
        for check in CHECKS_BY_ROW_PROVIDER.get(provider, ()):
            for model in (row, row.removeprefix(f"{provider}/")):
                yield (
                    row,
                    FAMILY_CHECKS[check](model, _the_list_says(None)),
                    FAMILY_CHECKS[check](model, declared_gpt_reasoning_request_shape),
                )


def test_no_listed_model_loses_the_reasoning_request_shape_its_name_gives_it(local_model_cost_map: None):
    lost: Final = sorted({row for row, by_name, by_list in _listed_family_answers() if by_name and not by_list})
    assert lost == []


def test_a_listed_model_gains_the_reasoning_request_shape_only_from_its_own_flag_or_the_family_rule(
    local_model_cost_map: None,
):
    gained: Final = frozenset(row for row, by_name, by_list in _listed_family_answers() if by_list and not by_name)
    unexplained: Final = sorted(
        row
        for row in gained
        if GPT_REASONING_REQUEST_SHAPE_FLAG
        not in {**(match_capability_generalizations(row) or {}), **litellm.model_cost[row]}
    )
    assert unexplained == []
    assert DAYBREAK_BLUE_ON_MANTLE <= gained
