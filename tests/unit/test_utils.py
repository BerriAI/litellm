import ast
import asyncio
import base64
import contextlib
import contextvars
import copy
import importlib
import io
import itertools
import dataclasses
import json
import logging
import os
import queue
import re
import threading
import time
import uuid
import wave
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path, PurePath
from types import MappingProxyType
from typing import Final, Literal, NoReturn, SupportsIndex, cast
from unittest import mock
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
import respx
from jsonschema import Draft7Validator, validate
from openai import OpenAI
from pydantic import TypeAdapter
from typing_extensions import override

import litellm
from litellm._internal_context import is_internal_call
from litellm._logging import (
    CorrelationContextFilter,
    JsonFormatter,
    session_id_var,
    trace_id_var,
    verbose_logger,
)
from litellm.caching.caching import Cache
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import DEFAULT_MOCK_RESPONSE_COMPLETION_TOKEN_COUNT
from litellm.cost.row_configs import ROW_CONFIG_TYPES
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import Abort, CallContext, CustomLoggerV2, Field, Hook, Patch, on
from litellm.integrations.custom_logger_v2.host import V2Outcome
from litellm.integrations.humanloop import HumanloopLogger
from litellm.integrations.langfuse.langfuse_prompt_management import LangfusePromptManagement
from litellm.litellm_core_utils import fallback_generalizations, litellm_logging
from litellm.litellm_core_utils.duration_parser import (
    _extract_from_regex,
    duration_in_seconds,
)
from litellm.litellm_core_utils.fallback_generalizations import match_capability_generalizations
from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
from litellm.litellm_core_utils.litellm_logging import Logging, StandardLoggingPayloadSetup
from litellm.litellm_core_utils.model_cost_table import publish
from litellm.litellm_core_utils.model_retirement import is_hidden_as_retired
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.litellm_core_utils.thread_pool_executor import executor as logging_executor
from litellm.llms.base_llm.audio_transcription.transformation import BaseAudioTranscriptionConfig
from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, headers
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.proxy._types import SpendLogsPayload
from litellm.proxy.db.request_error_tracking import status_code_from_metadata
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.utils import is_valid_api_key
from litellm.responses.main import aresponses, responses
from litellm.secret_managers.main import oidc_cache
from litellm.types.caching import CachingSupportedCallTypes
from litellm.types.integrations.custom_logger import HEADROOM_CONVERTED_STREAM_KEY, STREAM_OPTIONS_STASH_KEYS
from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType
from litellm.types.llms.openai import HttpxBinaryResponseContent, ResponsesAPIResponse
from litellm.types.router import CredentialLiteLLMParams, GenericLiteLLMParams, LiteLLM_Params
from litellm.types.utils import (
    ADDRESSED_RESPONSE_ID_FIELD,
    CallTypes,
    Choices,
    CredentialItem,
    Delta,
    EmbeddingResponse,
    ImageResponse,
    LlmProviders,
    LLMResponseTypes,
    ModelResponse,
    ModelResponseStream,
    PromptTokensDetailsWrapper,
    RerankResponse,
    StandardCallbackDynamicParams,
    StreamingChoices,
    TranscriptionResponse,
    Usage,
    all_litellm_params,
    bedrock_batch_litellm_params,
)
from litellm.types.videos.main import VideoObject
from litellm.utils import (
    CustomStreamWrapper,
    ProviderConfigManager,
    _check_provider_match,
    _is_litellm_router_call,
    _is_streaming_request,
    _run_success_deployment_hook_on_converted_chat_stream,
    _snapshot_exception_for_hook,
    acredential_updates,
    add_custom_logger_callback_to_specific_event,
    async_post_call_failure_deployment_hook,
    async_post_call_success_deployment_hook,
    async_pre_call_deployment_hook,
    calculate_max_parallel_requests,
    check_valid_key,
    client,
    filter_out_litellm_params,
    get_applied_guardrails,
    get_llm_provider,
    get_non_default_completion_params,
    get_optional_params,
    get_optional_params_embeddings,
    get_optional_params_image_gen,
    get_optional_params_transcription,
    get_potential_model_names,
    get_prompt_cache_min_tokens,
    get_supported_openai_params,
    get_token_count,
    get_valid_models,
    is_cached_message,
    is_prompt_caching_valid_prompt,
    remove_strict_from_schema,
    trim_messages,
    validate_and_fix_openai_messages,
    validate_chat_completion_tool_choice,
    validate_environment,
)
from tests.unit.conftest import write_cost_map_field


@pytest.mark.parametrize("root_base_model", [42, ["gemini-3.5-flash"], {"model": "gemini-3.5-flash"}])
def test_get_base_model_from_metadata_ignores_a_non_string_root_value(root_base_model: object):
    from litellm.utils import get_base_model_from_metadata

    assert get_base_model_from_metadata({"litellm_params": {"base_model": root_base_model}}) is None
    assert (
        get_base_model_from_metadata(
            {
                "litellm_params": {
                    "base_model": root_base_model,
                    "metadata": {"model_info": {"base_model": "vertex_ai/gemini-3.5-flash"}},
                }
            }
        )
        == "vertex_ai/gemini-3.5-flash"
    )


def _reject_short_post_call_response(input: str, model: str | None = None) -> dict[str, object]:
    if len(input) < 200:
        return {
            "decision": False,
            "message": "This violates LiteLLM Proxy Rules. Response too short",
        }
    return {"decision": True}


def test_post_call_rule_rejects_mock_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "pre_call_rules", [])
    monkeypatch.setattr(litellm, "post_call_rules", [_reject_short_post_call_response])

    with pytest.raises(
        litellm.APIResponseValidationError,
        match=re.escape("This violates LiteLLM Proxy Rules. Response too short"),
    ):
        litellm.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "say sorry"}],
            max_tokens=2,
            mock_response="I'm sorry",
        )


def test_post_call_rule_rejects_streaming_mock_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "pre_call_rules", [])
    monkeypatch.setattr(litellm, "post_call_rules", [_reject_short_post_call_response])

    response = litellm.completion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "say sorry"}],
        max_tokens=2,
        stream=True,
        mock_response="I'm sorry",
    )

    with pytest.raises(
        MidStreamFallbackError,
        match=re.escape("This violates LiteLLM Proxy Rules. Response too short"),
    ) as raised:
        list(response)

    assert isinstance(raised.value.original_exception, litellm.APIResponseValidationError)


@pytest.mark.asyncio
async def test_async_post_call_rule_error_is_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "pre_call_rules", [])
    monkeypatch.setattr(litellm, "post_call_rules", [_reject_short_post_call_response])

    with pytest.raises(
        litellm.APIResponseValidationError,
        match=re.escape("This violates LiteLLM Proxy Rules. Response too short"),
    ):
        await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "say sorry"}],
            max_tokens=2,
            mock_response="I'm sorry",
        )


def test_provider_config_manager_returns_bedrock_converse_like_config() -> None:
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    config = ProviderConfigManager.get_provider_chat_config(
        model="bedrock/converse_like/us.amazon.nova-pro-v1:0",
        provider=LlmProviders.BEDROCK,
    )

    assert isinstance(config, AmazonConverseConfig)


def test_litellm_proxy_responses_api_config_manager_returns_proxy_config() -> None:
    from litellm.llms.litellm_proxy.responses.transformation import LiteLLMProxyResponsesAPIConfig

    config = ProviderConfigManager.get_provider_responses_api_config(
        model="litellm_proxy/gpt-4",
        provider=LlmProviders.LITELLM_PROXY,
    )

    assert isinstance(config, LiteLLMProxyResponsesAPIConfig)
    assert config.custom_llm_provider == LlmProviders.LITELLM_PROXY


# Adds the parent directory to the system path


def test_non_ocr_wrapper_preserves_logging_executor_and_context(monkeypatch: pytest.MonkeyPatch) -> None:
    marker: Final = contextvars.ContextVar("non-ocr-logging-context", default="missing")
    token: Final = marker.set("caller-context")
    caller_thread: Final = threading.get_ident()
    response: Final = object()
    logger: Final = MagicMock()
    observed: Final = queue.Queue[tuple[object, str, int]]()

    def record_success(result: object, start_time: datetime, end_time: datetime) -> None:
        observed.put((result, marker.get(), threading.get_ident()))

    def embedding(**kwargs: object) -> object:
        return response

    logger.success_handler.side_effect = record_success
    monkeypatch.setattr("litellm.utils.function_setup", MagicMock(return_value=(logger, {})))
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            monkeypatch.setattr("litellm.utils.executor", executor)
            result: Final = client(embedding)()
        logged_response, context, worker_thread = observed.get_nowait()
        assert result is response
        assert logged_response is response
        assert context == "caller-context"
        assert worker_thread != caller_thread
        assert observed.empty()
    finally:
        marker.reset(token)


def test_get_utc_datetime_returns_current_aware_utc_time() -> None:
    before: Final = datetime.now(timezone.utc)
    result: Final = litellm.utils.get_utc_datetime()
    after: Final = datetime.now(timezone.utc)

    assert result.utcoffset() == timedelta(0)
    assert before <= result <= after


def test_usage_openai_cache_write_tokens_populates_both_names():
    """OpenAI reports cache-write tokens as prompt_tokens_details.cache_write_tokens.
    The Usage constructor must expose it under both cache_write_tokens (canonical,
    OpenAI naming) and cache_creation_tokens (legacy, Anthropic naming)."""
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=10,
        total_tokens=1010,
        prompt_tokens_details={"cached_tokens": 0, "cache_write_tokens": 800},
    )
    assert usage.prompt_tokens_details.cache_write_tokens == 800
    assert usage.prompt_tokens_details.cache_creation_tokens == 800


def test_usage_anthropic_cache_creation_maps_to_cache_write_tokens():
    """Anthropic/Bedrock report the top-level cache_creation_input_tokens field.
    It must be normalized onto the OpenAI cache_write_tokens name as well as the
    legacy cache_creation_tokens name."""
    usage = Usage(
        prompt_tokens=500,
        completion_tokens=50,
        total_tokens=550,
        cache_creation_input_tokens=300,
        cache_read_input_tokens=120,
    )
    assert usage.prompt_tokens_details.cache_write_tokens == 300
    assert usage.prompt_tokens_details.cache_creation_tokens == 300
    assert usage.prompt_tokens_details.cached_tokens == 120


def test_prompt_tokens_details_no_cache_write_tokens_when_absent():
    """A read-only cache hit (no cache write) must not surface cache-write fields."""
    details = PromptTokensDetailsWrapper(cached_tokens=800)
    assert details.cached_tokens == 800
    assert not hasattr(details, "cache_write_tokens")
    assert not hasattr(details, "cache_creation_tokens")


def test_prompt_tokens_details_cache_write_creation_stay_in_sync_on_assignment():
    """Assigning either name after construction must mirror to the other, so a
    caller that sets only one field can't leave the pair silently out of sync."""
    details = PromptTokensDetailsWrapper(cache_write_tokens=100)
    assert details.cache_write_tokens == details.cache_creation_tokens == 100

    details.cache_write_tokens = 250
    assert details.cache_write_tokens == details.cache_creation_tokens == 250

    details.cache_creation_tokens = 375
    assert details.cache_write_tokens == details.cache_creation_tokens == 375


def test_potential_model_names_keeps_provider_prefixed_candidate():
    """A provider whose own model ids repeat the litellm provider name (Perplexity's
    Agent API serves `perplexity/glm-5.2`, mapped as `perplexity/perplexity/glm-5.2`)
    needs the un-stripped `<provider>/<model>` candidate. Every other candidate reads
    the leading `perplexity/` as the litellm prefix and strips it away."""
    already_prefixed = get_potential_model_names(model="perplexity/glm-5.2", custom_llm_provider="perplexity")
    assert already_prefixed["provider_prefixed_model_name"] == "perplexity/perplexity/glm-5.2"
    assert already_prefixed["split_model"] == "glm-5.2"
    assert already_prefixed["combined_model_name"] == "perplexity/glm-5.2"
    assert already_prefixed["combined_stripped_model_name"] == "perplexity/glm-5.2"

    bare = get_potential_model_names(model="glm-5.2", custom_llm_provider="perplexity")
    assert bare["provider_prefixed_model_name"] == bare["combined_model_name"] == "perplexity/glm-5.2"


@pytest.mark.parametrize("mode", ["chat", "embedding"])
def test_an_openai_compatible_servers_openai_prefixed_id_reads_the_openai_models_info_and_price(
    local_model_cost_map: None, mode: str
) -> None:
    openai_model: Final = next(
        key
        for key, entry in litellm.model_cost.items()
        if entry.get("litellm_provider") == "openai"
        and entry.get("mode") == mode
        and "/" not in key
        and (entry.get("input_cost_per_token") or 0) > 0
    )

    served_id_info: Final = litellm.get_model_info(f"openai/openai/{openai_model}")
    openai_model_info: Final = litellm.get_model_info(f"openai/{openai_model}")

    assert served_id_info["key"] == openai_model_info["key"]
    assert served_id_info["max_input_tokens"] == openai_model_info["max_input_tokens"]
    assert litellm.cost_per_token(
        model=f"openai/openai/{openai_model}", prompt_tokens=1000, completion_tokens=1000
    ) == litellm.cost_per_token(model=f"openai/{openai_model}", prompt_tokens=1000, completion_tokens=1000)


@pytest.mark.parametrize("provider", ["openai", "hosted_vllm"])
def test_a_served_id_named_like_another_providers_model_keeps_its_rule_based_model_info(
    local_model_cost_map: None, provider: str
) -> None:
    other_providers_model: Final = next(
        key
        for key, entry in litellm.model_cost.items()
        if entry.get("litellm_provider") == "anthropic"
        and entry.get("mode") == "chat"
        and "/" not in key
        and (entry.get("input_cost_per_token") or 0) > 0
        and match_capability_generalizations(key) is not None
    )

    served_id_info: Final = litellm.get_model_info(f"{provider}/{provider}/{other_providers_model}")

    assert served_id_info["litellm_provider"] == provider
    assert served_id_info["input_cost_per_token"] != litellm.model_cost[other_providers_model]["input_cost_per_token"]


class _CountedPattern:
    def __init__(self, rule: int, pattern: re.Pattern[str], searched: Counter[tuple[int, str]]) -> None:
        self.rule: Final = rule
        self.pattern: Final = pattern
        self.searched: Final = searched

    def search(self, model: str) -> re.Match[str] | None:
        self.searched[(self.rule, model)] += 1
        return self.pattern.search(model)


def test_one_model_info_lookup_of_an_unmapped_model_runs_each_capability_rule_over_each_name_once(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    searched: Final[Counter[tuple[int, str]]] = Counter()
    registry: Final = fallback_generalizations._registry
    monkeypatch.setattr(
        registry,
        "capability_rules",
        tuple(
            dataclasses.replace(rule, pattern=_CountedPattern(index, rule.pattern, searched))
            for index, rule in enumerate(registry.capability_rules)
        ),
    )
    monkeypatch.setattr(registry, "capability_matches", {}, raising=False)
    unmapped: Final = f"openai.gpt-{uuid.uuid4().int}"

    with pytest.raises(litellm.ModelNotMappedError):
        litellm.get_model_info(f"bedrock/{unmapped}")

    repeated: Final = {probe: count for probe, count in searched.items() if count > 1}
    assert searched, "no capability rule was consulted, so the lookup never reached the rules"
    assert repeated == {}, f"{len(repeated)} rule and name pairs were matched more than once: {sorted(repeated)[:3]}"


@pytest.mark.parametrize("provider", ["azure_ai", "github"])
def test_a_doubled_name_on_a_provider_whose_live_listing_returns_no_server_ids_stays_unmapped(
    local_model_cost_map: None, provider: str
) -> None:
    openai_model: Final = next(
        key
        for key, entry in litellm.model_cost.items()
        if entry.get("litellm_provider") == "openai"
        and entry.get("mode") == "chat"
        and "/" not in key
        and (entry.get("input_cost_per_token") or 0) > 0
        and match_capability_generalizations(key) is None
    )

    with pytest.raises(litellm.ModelNotMappedError):
        litellm.get_model_info(f"{provider}/{provider}/{openai_model}")


@pytest.mark.parametrize("capability", [True, False, None])
def test_get_model_info_anthropic_compaction(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, capability: bool | None
) -> None:
    write_cost_map_field(monkeypatch, "claude-sonnet-5", "supports_anthropic_compaction", capability)
    assert litellm.get_model_info("claude-sonnet-5")["supports_anthropic_compaction"] is capability


def test_get_model_info_strips_openai_finetune_ids_without_a_custom_suffix(local_model_cost_map):
    info = litellm.get_model_info(model="ft:gpt-4o-2024-08-06:my-org::abc123", custom_llm_provider="openai")
    assert info["key"] == "ft:gpt-4o-2024-08-06"


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "expected_key"),
    [
        ("gpt-5.6-luna-2099-01-01", "openai", "gpt-5.6-luna"),
        ("gpt-5.6-luna-2099-01-01", "azure", "azure/gpt-5.6-luna"),
    ],
)
def test_get_model_info_falls_back_from_dated_snapshot_to_undated_entry(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    custom_llm_provider: str,
    expected_key: str,
) -> None:
    monkeypatch.delitem(litellm.model_cost, model, raising=False)
    monkeypatch.delitem(litellm.model_cost, f"{custom_llm_provider}/{model}", raising=False)
    assert expected_key in litellm.model_cost
    info: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    assert info["key"] == expected_key


@pytest.mark.parametrize(
    ("routed_model", "plain_model", "custom_llm_provider"),
    [
        ("openai/responses/gpt-4o", "openai/gpt-4o", None),
        ("azure/responses/gpt-4o", "azure/gpt-4o", None),
        ("responses/gpt-4o", "gpt-4o", "openai"),
        ("responses/gpt-4o", "gpt-4o", "azure"),
        ("openai/responses/gpt-4o-2024-08-06", "openai/gpt-4o-2024-08-06", None),
    ],
)
def test_get_model_info_resolves_api_routing_prefixed_model_to_the_plain_model_row(
    local_model_cost_map: None, routed_model: str, plain_model: str, custom_llm_provider: str | None
) -> None:
    plain_info: Final = litellm.get_model_info(model=plain_model, custom_llm_provider=custom_llm_provider)
    routed_info: Final = litellm.get_model_info(model=routed_model, custom_llm_provider=custom_llm_provider)
    assert plain_info["max_input_tokens"] is not None
    assert plain_info["input_cost_per_token"] > 0
    assert {**routed_info, "supported_openai_params": None} == {**plain_info, "supported_openai_params": None}


def test_cost_per_token_prices_responses_routed_model_like_the_plain_model(local_model_cost_map: None) -> None:
    plain_cost: Final = litellm.cost_per_token(model="openai/gpt-4o", prompt_tokens=1000, completion_tokens=1000)
    routed_cost: Final = litellm.cost_per_token(
        model="openai/responses/gpt-4o", prompt_tokens=1000, completion_tokens=1000
    )
    assert min(plain_cost) > 0
    assert routed_cost == plain_cost


@pytest.mark.parametrize(
    ("registered_name", "model", "custom_llm_provider"),
    [
        ("openai/responses/my-private-model", "openai/responses/my-private-model", None),
        ("azure/responses/gpt-4o", "azure/responses/gpt-4o", None),
        ("azure/responses/gpt-4o", "responses/gpt-4o", "azure"),
    ],
)
def test_get_model_info_prefers_a_row_registered_under_the_routed_name_over_the_plain_model_row(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    registered_name: str,
    model: str,
    custom_llm_provider: str | None,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        registered_name,
        {
            "litellm_provider": registered_name.split("/", 1)[0],
            "mode": "responses",
            "max_input_tokens": 1234,
            "input_cost_per_token": 0.5,
        },
    )
    info: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    assert (info["key"], info["max_input_tokens"], info["input_cost_per_token"]) == (registered_name, 1234, 0.5)


@pytest.mark.parametrize(
    ("routed_model", "plain_model"),
    [
        ("openai/responses/gpt-4o", "gpt-4o"),
        ("azure/responses/gpt-4o", "azure/gpt-4o"),
    ],
)
def test_register_model_under_a_routed_name_prices_only_that_name(
    local_model_cost_map: None, routed_model: str, plain_model: str
) -> None:
    plain_cost_before: Final = litellm.cost_per_token(model=plain_model, prompt_tokens=1000, completion_tokens=1000)

    litellm.register_model(
        {
            routed_model: {
                "litellm_provider": routed_model.split("/", 1)[0],
                "mode": "responses",
                "input_cost_per_token": 0.5,
                "output_cost_per_token": 0.25,
            }
        }
    )

    assert litellm.cost_per_token(model=routed_model, prompt_tokens=1000, completion_tokens=1000) == (500.0, 250.0)
    assert litellm.cost_per_token(model=plain_model, prompt_tokens=1000, completion_tokens=1000) == plain_cost_before


@pytest.mark.parametrize(
    ("routed_model", "plain_model"),
    [
        ("openai/responses/gpt-4o", "openai/gpt-4o"),
        ("azure/responses/gpt-4o", "azure/gpt-4o"),
    ],
)
def test_router_deployment_under_a_routed_name_reports_the_plain_model_context_window_and_prices(
    local_model_cost_map: None, routed_model: str, plain_model: str
) -> None:
    litellm.Router(
        model_list=[
            {
                "model_name": "routed",
                "litellm_params": {
                    "model": routed_model,
                    "api_key": "placeholder",
                    "api_base": "https://example.invalid",
                    "api_version": "2024-10-21",
                },
            }
        ]
    )

    routed_info: Final = litellm.get_model_info(model=routed_model)
    plain_info: Final = litellm.get_model_info(model=plain_model)
    assert plain_info["max_input_tokens"] is not None
    assert (
        routed_info["max_input_tokens"],
        routed_info["max_output_tokens"],
        routed_info["input_cost_per_token"],
        routed_info["output_cost_per_token"],
    ) == (
        plain_info["max_input_tokens"],
        plain_info["max_output_tokens"],
        plain_info["input_cost_per_token"],
        plain_info["output_cost_per_token"],
    )


def _routed_deployment(model_name: str, model: str) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": model,
            "api_key": "placeholder",
            "api_base": "https://example.invalid",
            "api_version": "2024-10-21",
        },
    }


@pytest.mark.parametrize("routed_model", ["openai/responses/gpt-4o", "azure/responses/gpt-4o"])
def test_router_deployment_under_a_routed_name_is_not_reported_as_unpriced(
    local_model_cost_map: None, routed_model: str
) -> None:
    litellm.Router(model_list=[_routed_deployment("routed", routed_model)])

    assert not litellm.utils.cost_map_omits_token_price(litellm.get_model_info(model=routed_model)["key"])


@pytest.mark.parametrize(
    ("routed_model", "plain_model"),
    [
        ("openai/responses/gpt-4o", "openai/gpt-4o"),
        ("azure/responses/gpt-4o", "azure/gpt-4o"),
    ],
)
def test_get_max_tokens_of_a_routed_name_is_the_plain_model_output_limit(
    local_model_cost_map: None, routed_model: str, plain_model: str
) -> None:
    assert litellm.get_max_tokens(plain_model) is not None
    assert litellm.get_max_tokens(routed_model) == litellm.get_max_tokens(plain_model)


def test_get_max_tokens_of_a_routed_name_reads_the_provider_row_its_plain_name_reads(
    local_model_cost_map: None,
) -> None:
    bare_limit: Final = litellm.get_max_tokens("gpt-4o")
    assert bare_limit is not None
    litellm.register_model({"azure/gpt-4o": {"max_output_tokens": bare_limit + 1, "litellm_provider": "azure"}})

    assert (litellm.get_max_tokens("azure/responses/gpt-4o"), litellm.get_max_tokens("azure/gpt-4o")) == (
        bare_limit + 1,
        bare_limit + 1,
    )


def test_get_max_tokens_of_a_routed_name_skips_a_registered_row_without_an_output_limit(
    local_model_cost_map: None,
) -> None:
    plain_limit: Final = litellm.get_max_tokens("openai/gpt-4o")
    assert plain_limit is not None
    litellm.model_cost["responses/gpt-4o"] = {"litellm_provider": "openai", "mode": "responses"}

    assert litellm.get_max_tokens("openai/responses/gpt-4o") == plain_limit


def test_get_max_tokens_prefers_an_output_limit_registered_under_the_routed_name(local_model_cost_map: None) -> None:
    plain_limit: Final = litellm.get_max_tokens("openai/gpt-4o")
    assert plain_limit is not None

    litellm.register_model({"responses/gpt-4o": {"max_output_tokens": plain_limit + 1, "litellm_provider": "openai"}})

    assert (litellm.get_max_tokens("openai/responses/gpt-4o"), litellm.get_max_tokens("openai/gpt-4o")) == (
        plain_limit + 1,
        plain_limit,
    )


@pytest.mark.parametrize("model", ["openai/responses/gpt-3.5-turbo", "openai/gpt-3.5-turbo"])
def test_router_pre_call_check_rejects_a_prompt_over_the_context_window_for_routed_and_plain_names_alike(
    local_model_cost_map: None, model: str
) -> None:
    router: Final = litellm.Router(model_list=[_routed_deployment("turbo", model)], enable_pre_call_checks=True)
    context_window: Final = litellm.get_model_info(model="openai/gpt-3.5-turbo")["max_input_tokens"]
    assert context_window is not None

    with pytest.raises(litellm.ContextWindowExceededError):
        router.completion(
            model="turbo",
            messages=[{"role": "user", "content": "hello " * (context_window + 1)}],
            mock_response="ok",
        )


def _priced_row_or_error(model: str) -> tuple[object, ...]:
    try:
        model_info: Final = litellm.get_model_info(model=model)
    except litellm.exceptions.ModelNotMappedError as error:
        return (type(error),)
    return (model_info["key"], model_info["input_cost_per_token"], model_info["max_input_tokens"])


@pytest.mark.parametrize(
    ("routed_model", "plain_model"),
    [
        ("ai21/responses/jamba-1.5", "ai21/jamba-1.5"),
        ("azure/responses/mistral-large-latest", "azure/mistral-large-latest"),
        ("openai/responses/gpt-4o", "openai/gpt-4o"),
    ],
)
def test_routed_name_never_resolves_to_a_row_its_plain_model_does_not(
    local_model_cost_map: None, routed_model: str, plain_model: str
) -> None:
    assert _priced_row_or_error(routed_model) == _priced_row_or_error(plain_model)


@pytest.mark.parametrize(
    ("model", "plain_model"),
    [
        ("openai/chat_completions/gpt-4o", "openai/gpt-4o"),
        ("azure/chat_completions/gpt-4o", "azure/gpt-4o"),
        ("anthropic/responses/claude-sonnet-4-5", "anthropic/claude-sonnet-4-5"),
        ("mistral/responses/mistral-large-latest", "mistral/mistral-large-latest"),
    ],
)
def test_only_the_responses_prefix_of_openai_and_azure_falls_back_to_the_plain_model(
    local_model_cost_map: None, model: str, plain_model: str
) -> None:
    plain_row: Final = _priced_row_or_error(plain_model)
    assert plain_row[-1] is not None

    assert _priced_row_or_error(model)[1:] != plain_row[1:]


def test_register_model_under_a_routed_name_keeps_the_plain_model_fields_it_does_not_set(
    local_model_cost_map: None,
) -> None:
    plain_info: Final = litellm.get_model_info(model="openai/gpt-4o")

    litellm.register_model({"openai/responses/gpt-4o": {"litellm_provider": "openai", "input_cost_per_token": 0.5}})

    routed_info: Final = litellm.get_model_info(model="openai/responses/gpt-4o")
    assert plain_info["output_cost_per_token"] > 0
    assert (
        routed_info["key"],
        routed_info["input_cost_per_token"],
        routed_info["output_cost_per_token"],
        routed_info["cache_read_input_token_cost"],
        routed_info["max_input_tokens"],
    ) == (
        "openai/responses/gpt-4o",
        0.5,
        plain_info["output_cost_per_token"],
        plain_info["cache_read_input_token_cost"],
        plain_info["max_input_tokens"],
    )


def test_get_model_info_still_raises_for_an_unmapped_responses_routed_model(local_model_cost_map: None) -> None:
    with pytest.raises(litellm.utils.ModelNotMappedError):
        litellm.get_model_info(model="openai/responses/not-a-mapped-model")


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "expected_key"),
    [
        ("gpt-4o-2024-08-06", "openai", "gpt-4o-2024-08-06"),
        ("gpt-5.6-luna-2026-07-09", "azure", "azure/gpt-5.6-luna-2026-07-09"),
    ],
)
def test_get_model_info_prefers_exact_dated_key_over_stripped(
    local_model_cost_map: None, model: str, custom_llm_provider: str, expected_key: str
) -> None:
    assert expected_key in litellm.model_cost
    info: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    assert info["key"] == expected_key


def test_get_model_info_internal_failure_is_not_reported_as_unmapped() -> None:
    with patch("litellm.utils.get_potential_model_names", side_effect=RuntimeError("malformed metadata")):
        with pytest.raises(Exception, match="This model isn't mapped yet") as exc_info:
            litellm.utils.get_model_info_helper(model="gpt-4o", custom_llm_provider="openai")
    assert not isinstance(exc_info.value, litellm.ModelNotMappedError)


def test_check_provider_match_azure_ai_allows_openai_and_azure():
    """
    Test that azure_ai provider can match openai and azure models.
    This is needed for Azure Model Router which can route to OpenAI models.
    """
    # azure_ai should match openai models
    assert _check_provider_match(model_info={"litellm_provider": "openai"}, custom_llm_provider="azure_ai") is True

    # azure_ai should match azure models
    assert _check_provider_match(model_info={"litellm_provider": "azure"}, custom_llm_provider="azure_ai") is True

    # azure_ai should NOT match other providers
    assert _check_provider_match(model_info={"litellm_provider": "anthropic"}, custom_llm_provider="azure_ai") is False


def test_check_provider_match_github_allows_upstream_provider_metadata():
    """
    Test that github provider can match upstream provider metadata.
    GitHub Models can provide models from multiple providers.
    """
    assert (
        _check_provider_match(
            model_info={"litellm_provider": "openai"},
            custom_llm_provider="github",
        )
        is True
    )

    assert (
        _check_provider_match(
            model_info={"litellm_provider": "github"},
            custom_llm_provider="github",
        )
        is True
    )

    assert (
        _check_provider_match(
            model_info={"litellm_provider": "anthropic"},
            custom_llm_provider="github",
        )
        is True
    )


def test_supports_function_calling_unknown_github_alias_returns_false():
    assert litellm.utils.supports_function_calling(model="github/non-existent-model-for-capability-check") is False


@pytest.mark.parametrize(("audio_input", "audio_output"), [(True, False), (False, True)])
def test_supports_audio_output_reads_its_own_cost_map_flag(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, audio_input: bool, audio_output: bool
) -> None:
    model: Final = "openai/audio-flags-disagree-model"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "supports_audio_input": audio_input,
            "supports_audio_output": audio_output,
        },
    )
    assert litellm.supports_audio_input(model) is audio_input
    assert litellm.supports_audio_output(model) is audio_output


@pytest.mark.parametrize(("audio_input", "video_input"), [(True, False), (False, True)])
def test_supports_video_input_reads_its_own_cost_map_flag(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, audio_input: bool, video_input: bool
) -> None:
    model: Final = "openai/video-flags-disagree-model"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "supports_audio_input": audio_input,
            "supports_video_input": video_input,
        },
    )
    assert litellm.supports_video_input(model) is video_input
    assert litellm.supports_audio_input(model) is audio_input
    assert litellm.get_model_info(model)["supports_video_input"] is video_input


@pytest.mark.parametrize("openai_breakpoint", [True, False])
def test_get_model_info_reports_the_openai_breakpoint_and_bedrock_cache_point_flags_apart(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, openai_breakpoint: bool
) -> None:
    model: Final = "bedrock/split-cache-flags-model"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "bedrock",
            "mode": "chat",
            "supports_openai_prompt_cache_breakpoint": openai_breakpoint,
            "supports_bedrock_converse_cache_point": not openai_breakpoint,
        },
    )
    info: Final = litellm.get_model_info(model)
    assert (info["supports_openai_prompt_cache_breakpoint"], info["supports_bedrock_converse_cache_point"]) == (
        openai_breakpoint,
        not openai_breakpoint,
    )


@pytest.mark.parametrize("continuation", [True, False])
def test_supports_continuation_reads_its_own_cost_map_flag(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, continuation: bool
) -> None:
    model: Final = "gemini/continuation-flag-model"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "gemini",
            "mode": "chat",
            "supports_continuation": continuation,
            "supports_url_context": not continuation,
        },
    )
    assert litellm.supports_continuation(model) is continuation
    assert litellm.get_model_info(model).get("supports_continuation") is continuation


def test_supports_continuation_is_unset_when_the_cost_map_omits_it(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: Final = "gemini/no-continuation-flag-model"
    monkeypatch.setitem(litellm.model_cost, model, {"litellm_provider": "gemini", "mode": "chat"})
    assert litellm.supports_continuation(model) is False
    assert litellm.get_model_info(model).get("supports_continuation") is None


def test_get_optional_params_image_gen():
    from litellm.llms.azure.image_generation import AzureGPTImageGenerationConfig

    provider_config = AzureGPTImageGenerationConfig()
    optional_params = get_optional_params_image_gen(
        model="gpt-image-1",
        response_format="b64_json",
        n=3,
        custom_llm_provider="azure",
        drop_params=True,
        provider_config=provider_config,
    )
    assert optional_params is not None
    assert "response_format" not in optional_params
    assert optional_params["n"] == 3


@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure"])
def test_get_optional_params_image_gen_keeps_gpt_image_supported_params(custom_llm_provider):
    """https://github.com/BerriAI/litellm/issues/38649"""
    from litellm.types.utils import LlmProviders

    provider_config = ProviderConfigManager.get_provider_image_generation_config(
        model="gpt-image-2", provider=LlmProviders(custom_llm_provider)
    )
    optional_params = get_optional_params_image_gen(
        model="gpt-image-2",
        n=1,
        size="1024x1024",
        custom_llm_provider=custom_llm_provider,
        provider_config=provider_config,
        background="transparent",
        output_format="png",
        moderation="low",
        output_compression=50,
        unknown_param="kept-in-extra-body",
    )
    assert optional_params == {
        "n": 1,
        "size": "1024x1024",
        "background": "transparent",
        "output_format": "png",
        "moderation": "low",
        "output_compression": 50,
        "extra_body": {"unknown_param": "kept-in-extra-body"},
    }


def test_get_optional_params_image_gen_vertex_ai_size():
    """Test that Vertex AI image generation properly handles size parameter and maps it to aspectRatio"""
    # Test with various size parameters
    test_cases = [
        ("1024x1024", "1:1"),  # Square aspect ratio
        ("256x256", "1:1"),  # Square aspect ratio
        ("512x512", "1:1"),  # Square aspect ratio
        ("1792x1024", "16:9"),  # Landscape aspect ratio
        ("1024x1792", "9:16"),  # Portrait aspect ratio
        ("unsupported", "1:1"),  # Default to square for unsupported sizes
    ]

    for size_input, expected_aspect_ratio in test_cases:
        optional_params = get_optional_params_image_gen(
            model="vertex_ai/imagegeneration@006",
            size=size_input,
            n=2,
            custom_llm_provider="vertex_ai",
            drop_params=True,
        )
        assert optional_params is not None
        assert optional_params["aspectRatio"] == expected_aspect_ratio
        assert optional_params["sampleCount"] == 2
        assert "size" not in optional_params  # size should be converted to aspectRatio

    # Test without size parameter
    optional_params = get_optional_params_image_gen(
        model="vertex_ai/imagegeneration@006",
        n=1,
        custom_llm_provider="vertex_ai",
        drop_params=True,
    )
    assert optional_params is not None
    assert "aspectRatio" not in optional_params  # aspectRatio should not be set if size is not provided
    assert optional_params["sampleCount"] == 1


def test_get_optional_params_image_gen_filters_empty_values():
    optional_params = get_optional_params_image_gen(
        model="gpt-image-1",
        custom_llm_provider="openai",
        extra_body={},
    )
    assert optional_params == {}


def test_gpt_image_provider_detection_covers_existing_family():
    for image_model in ("gpt-image-1", "gpt-image-1-mini", "gpt-image-1.5"):
        model, custom_llm_provider, _, _ = litellm.get_llm_provider(model=image_model)

        assert model == image_model
        assert custom_llm_provider == "openai"


def test_all_model_configs():
    from litellm.llms.vertex_ai.vertex_ai_partner_models.ai21.transformation import (
        VertexAIAi21Config,
    )
    from litellm.llms.vertex_ai.vertex_ai_partner_models.llama.transformation import (
        VertexAILlama3Config,
    )

    assert "max_completion_tokens" in VertexAILlama3Config().get_supported_openai_params(model="llama3")
    assert VertexAILlama3Config().map_openai_params({"max_completion_tokens": 10}, {}, "llama3", drop_params=False) == {
        "max_tokens": 10
    }

    assert "max_completion_tokens" in VertexAIAi21Config().get_supported_openai_params(model="jamba-1.5-mini@001")
    assert VertexAIAi21Config().map_openai_params(
        {"max_completion_tokens": 10}, {}, "jamba-1.5-mini@001", drop_params=False
    ) == {"max_tokens": 10}

    from litellm.llms.fireworks_ai.chat.transformation import FireworksAIConfig

    assert "max_completion_tokens" in FireworksAIConfig().get_supported_openai_params(model="llama3")
    assert FireworksAIConfig().map_openai_params(
        model="llama3",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_tokens": 10}

    from litellm.llms.nvidia_nim.chat.transformation import NvidiaNimConfig

    assert "max_completion_tokens" in NvidiaNimConfig().get_supported_openai_params(model="llama3")
    assert NvidiaNimConfig().map_openai_params(
        model="llama3",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_tokens": 10}

    from litellm.llms.ollama.chat.transformation import OllamaChatConfig

    assert "max_completion_tokens" in OllamaChatConfig().get_supported_openai_params(model="llama3")
    assert OllamaChatConfig().map_openai_params(
        model="llama3",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"num_predict": 10}

    from litellm.llms.predibase.chat.transformation import PredibaseConfig

    assert "max_completion_tokens" in PredibaseConfig().get_supported_openai_params(model="llama3")
    assert PredibaseConfig().map_openai_params(
        model="llama3",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_new_tokens": 10}

    from litellm.llms.codestral.completion.transformation import (
        CodestralTextCompletionConfig,
    )

    assert "max_completion_tokens" in CodestralTextCompletionConfig().get_supported_openai_params(model="llama3")
    assert CodestralTextCompletionConfig().map_openai_params(
        model="llama3",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_tokens": 10}

    from litellm.llms.volcengine.chat.transformation import (
        VolcEngineChatConfig as VolcEngineConfig,
    )

    assert "max_completion_tokens" in VolcEngineConfig().get_supported_openai_params(model="llama3")
    assert VolcEngineConfig().map_openai_params(
        model="llama3",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_tokens": 10}

    from litellm.llms.ai21.chat.transformation import AI21ChatConfig

    assert "max_completion_tokens" in AI21ChatConfig().get_supported_openai_params("jamba-1.5-mini@001")
    assert AI21ChatConfig().map_openai_params(
        model="jamba-1.5-mini@001",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_tokens": 10}

    from litellm.llms.azure.chat.gpt_transformation import AzureOpenAIConfig

    assert "max_completion_tokens" in AzureOpenAIConfig().get_supported_openai_params(model="gpt-3.5-turbo")
    assert AzureOpenAIConfig().map_openai_params(
        model="gpt-3.5-turbo",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        api_version="2022-12-01",
        drop_params=False,
    ) == {"max_completion_tokens": 10}

    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    assert "max_completion_tokens" in AmazonConverseConfig().get_supported_openai_params(
        model="anthropic.claude-3-sonnet-20240229-v1:0"
    )
    assert AmazonConverseConfig().map_openai_params(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"maxTokens": 10}

    from litellm.llms.codestral.completion.transformation import (
        CodestralTextCompletionConfig,
    )

    assert "max_completion_tokens" in CodestralTextCompletionConfig().get_supported_openai_params(model="llama3")
    assert CodestralTextCompletionConfig().map_openai_params(
        model="llama3",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_tokens": 10}

    from litellm import AmazonAnthropicClaudeConfig, AmazonAnthropicConfig

    assert "max_completion_tokens" in AmazonAnthropicClaudeConfig().get_supported_openai_params(
        model="anthropic.claude-3-sonnet-20240229-v1:0"
    )

    assert AmazonAnthropicClaudeConfig().map_openai_params(
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    ) == {"max_tokens": 10}

    assert "max_completion_tokens" in AmazonAnthropicConfig().get_supported_openai_params(model="")

    assert AmazonAnthropicConfig().map_openai_params(
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        model="",
        drop_params=False,
    ) == {"max_tokens_to_sample": 10}

    from litellm.llms.databricks.chat.transformation import DatabricksConfig

    assert "max_completion_tokens" in DatabricksConfig().get_supported_openai_params()

    assert DatabricksConfig().map_openai_params(
        model="databricks/llama-3-70b-instruct",
        drop_params=False,
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
    ) == {"max_tokens": 10}

    from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (
        VertexAIAnthropicConfig,
    )

    assert "max_completion_tokens" in VertexAIAnthropicConfig().get_supported_openai_params(model="claude-sonnet-4-6")

    assert VertexAIAnthropicConfig().map_openai_params(
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        model="claude-sonnet-4-6",
        drop_params=False,
    ) == {"max_tokens": 10}

    from litellm.llms.gemini.chat.transformation import GoogleAIStudioGeminiConfig
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    assert "max_completion_tokens" in VertexGeminiConfig().get_supported_openai_params(model="gemini-1.0-pro")

    assert VertexGeminiConfig().map_openai_params(
        model="gemini-1.0-pro",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_output_tokens": 10}

    assert "max_completion_tokens" in GoogleAIStudioGeminiConfig().get_supported_openai_params(model="gemini-1.0-pro")

    assert GoogleAIStudioGeminiConfig().map_openai_params(
        model="gemini-1.0-pro",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_output_tokens": 10}

    assert "max_completion_tokens" in VertexGeminiConfig().get_supported_openai_params(model="gemini-1.0-pro")

    assert VertexGeminiConfig().map_openai_params(
        model="gemini-1.0-pro",
        non_default_params={"max_completion_tokens": 10},
        optional_params={},
        drop_params=False,
    ) == {"max_output_tokens": 10}


def test_cohere_embedding_optional_params():
    from litellm import get_optional_params_embeddings

    optional_params = get_optional_params_embeddings(
        model="embed-v4.0",
        custom_llm_provider="cohere",
        input="Hello, world!",
        input_type="search_query",
        dimensions=512,
    )
    assert optional_params is not None


def _cost_field_cap(field: str) -> float:
    return 1 if any(unit in field for unit in ("token", "character", "pixel")) else 1000


def validate_model_cost_values(model_data, exceptions=None):
    """
    Validates that cost values in model data do not exceed their cap: 1 for per-token, per-character and
    per-pixel fields, 1000 for every other unit (second, image, request, query).

    Args:
        model_data (dict): The model data dictionary
        exceptions (list, optional): List of model IDs that are allowed to have costs above the cap

    Returns:
        tuple: (is_valid, violations) where is_valid is a boolean and violations is a list of error messages
    """
    if exceptions is None:
        exceptions = []

    violations = []

    # Define all cost-related fields to check
    cost_fields = [
        "input_cost_per_token",
        "output_cost_per_token",
        "input_cost_per_character",
        "output_cost_per_character",
        "input_cost_per_image",
        "output_cost_per_image",
        "output_cost_per_image_512",
        "output_cost_per_image_1024",
        "output_cost_per_image_1536",
        "output_cost_per_image_0.5K",
        "output_cost_per_image_1K",
        "output_cost_per_image_1.5K",
        "output_cost_per_image_2K",
        "output_cost_per_image_4K",
        "output_cost_per_image_1k",
        "output_cost_per_image_1.5k",
        "output_cost_per_image_2k",
        "output_cost_per_image_4k",
        "output_cost_per_billable_unit",
        "cost_per_additional_result",
        "input_cost_per_pixel",
        "output_cost_per_pixel",
        "cost_per_second",
        "input_cost_per_second",
        "input_cost_per_text_message",
        "output_cost_per_second",
        "output_cost_per_second_480p",
        "output_cost_per_second_720p",
        "output_cost_per_second_768p",
        "output_cost_per_second_2k",
        "output_cost_per_second_1080p",
        "output_cost_per_second_4k",
        "input_cost_per_query",
        "input_cost_per_request",
        "input_cost_per_audio_token",
        "output_cost_per_audio_token",
        "output_cost_per_image_token",
        "output_cost_per_image_token_batches",
        "input_cost_per_video_token",
        "output_cost_per_video_token",
        "input_cost_per_audio_per_second",
        "input_cost_per_video_per_second",
        "input_cost_per_token_above_128k_tokens",
        "output_cost_per_token_above_128k_tokens",
        "input_cost_per_token_above_200k_tokens",
        "output_cost_per_token_above_200k_tokens",
        "input_cost_per_token_above_272k_tokens",
        "output_cost_per_token_above_272k_tokens",
        "input_cost_per_character_above_128k_tokens",
        "output_cost_per_character_above_128k_tokens",
        "input_cost_per_image_above_128k_tokens",
        "input_cost_per_video_per_second_above_8s_interval",
        "input_cost_per_video_per_second_above_15s_interval",
        "input_cost_per_video_per_second_above_128k_tokens",
        "input_cost_per_audio_token_batches",
        "input_cost_per_image_token_batches",
        "input_cost_per_token_batches",
        "input_cost_per_video_token_batches",
        "output_cost_per_token_batches",
        "input_cost_per_token_cache_hit",
        "cache_creation_input_token_cost",
        "cache_creation_input_audio_token_cost",
        "cache_read_input_token_cost",
        "explicit_cache_read_input_token_cost",
        "cache_read_input_audio_token_cost",
        "cache_read_input_image_token_cost",
        "input_dbu_cost_per_token",
        "output_db_cost_per_token",
        "output_dbu_cost_per_token",
        "output_cost_per_reasoning_token",
        "citation_cost_per_token",
    ]

    # Also check nested cost fields
    nested_cost_fields = [
        "search_context_cost_per_query",
    ]

    for model_id, model_info in model_data.items():
        # Skip if this model is in exceptions
        if model_id in exceptions:
            continue

        # Check direct cost fields
        for field in cost_fields:
            if field in model_info and model_info[field] is not None:
                cost_value = model_info[field]

                # Convert string values to float if needed
                if isinstance(cost_value, str):
                    try:
                        cost_value = float(cost_value)
                    except (ValueError, TypeError):
                        # Skip if we can't convert to float
                        continue

                cap = _cost_field_cap(field)
                if isinstance(cost_value, (int, float)) and cost_value > cap:
                    violations.append(f"Model '{model_id}' has {field} = {cost_value} which exceeds {cap}")

        # Check nested cost fields
        for field in nested_cost_fields:
            if field in model_info and model_info[field] is not None:
                nested_costs = model_info[field]
                if isinstance(nested_costs, dict):
                    for nested_field, nested_value in nested_costs.items():
                        # Convert string values to float if needed
                        if isinstance(nested_value, str):
                            try:
                                nested_value = float(nested_value)
                            except (ValueError, TypeError):
                                # Skip if we can't convert to float
                                continue

                        if isinstance(nested_value, (int, float)) and nested_value > 1:
                            violations.append(
                                f"Model '{model_id}' has {field}.{nested_field} = {nested_value} which exceeds 1"
                            )

    return len(violations) == 0, violations


_THINKING_SWITCHES_SCHEMA: Final = {
    "type": "array",
    "items": {
        "type": "string",
        "enum": [
            "reasoning_effort",
            "thinking",
            "reasoning.effort",
            "reasoning.enabled",
            "chat_template_kwargs.thinking",
            "chat_template_kwargs.enable_thinking",
            "chat_template_args.thinking",
            "chat_template_args.enable_thinking",
        ],
    },
    "uniqueItems": True,
}
_COST_MAP_ROW_SCHEMA: Final = {
    "type": "object",
    "additionalProperties": {
        "type": "object",
        "properties": {
            **dict.fromkeys(ROW_CONFIG_TYPES, {"type": "object"}),
            "supports_computer_use": {"type": "boolean"},
            "anthropic_computer_use_tool_type": {
                "type": "string",
                "enum": ["computer_20251124", "computer_20250124", "computer_20241022"],
            },
            "cache_creation_input_audio_token_cost": {"type": "number"},
            "cache_creation_input_token_cost": {"type": "number"},
            "cache_creation_input_token_cost_above_1hr": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr_above_272k_tokens": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr_flex": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr_priority": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr_batches": {"type": "number"},
            "cache_creation_input_token_cost_above_12hr_ultrafast": {"type": "number"},
            "cache_creation_input_token_cost_above_32k_tokens": {"type": "number"},
            "cache_creation_input_token_cost_above_100k_tokens": {"type": "number"},
            "cache_creation_input_token_cost_above_100k_tokens_batches": {"type": "number"},
            "cache_creation_input_token_cost_above_128k_tokens": {"type": "number"},
            "cache_creation_input_token_cost_above_200k_tokens": {"type": "number"},
            "cache_creation_input_token_cost_above_256k_tokens": {"type": "number"},
            "cache_creation_input_token_cost_above_272k_tokens": {"type": "number"},
            "cache_creation_input_token_cost_above_272k_tokens_flex": {"type": "number"},
            "cache_creation_input_token_cost_above_272k_tokens_ultrafast": {"type": "number"},
            "cache_creation_input_token_cost_above_272k_tokens_priority": {"type": "number"},
            "cache_creation_input_token_cost_above_200k_tokens_batches": {"type": "number"},
            "cache_creation_input_token_cost_above_272k_tokens_batches": {"type": "number"},
            "cache_creation_input_token_cost_batches": {"type": "number"},
            "cache_creation_input_token_cost_decisions": {"type": "number"},
            "cache_creation_input_token_cost_above_272k_tokens_decisions": {"type": "number"},
            "cache_read_input_token_cost_decisions": {"type": "number"},
            "cache_read_input_token_cost_above_272k_tokens_decisions": {"type": "number"},
            "input_cost_per_token_decisions": {"type": "number"},
            "input_cost_per_token_above_272k_tokens_decisions": {"type": "number"},
            "output_cost_per_token_decisions": {"type": "number"},
            "output_cost_per_token_above_272k_tokens_decisions": {"type": "number"},
            "cache_creation_input_token_cost_flex": {"type": "number"},
            "cache_creation_input_token_cost_priority": {"type": "number"},
            "cache_creation_input_token_cost_ultrafast": {"type": "number"},
            "cache_read_input_token_cost": {"type": "number"},
            "explicit_cache_read_input_token_cost": {"type": "number"},
            "cache_read_input_token_cost_above_32k_tokens": {"type": "number"},
            "cache_read_input_token_cost_above_100k_tokens": {"type": "number"},
            "cache_read_input_token_cost_above_100k_tokens_batches": {"type": "number"},
            "cache_read_input_token_cost_above_128k_tokens": {"type": "number"},
            "cache_read_input_token_cost_above_200k_tokens": {"type": "number"},
            "cache_read_input_token_cost_above_200k_tokens_batches": {"type": "number"},
            "cache_read_input_token_cost_above_256k_tokens": {"type": "number"},
            "cache_read_input_token_cost_above_256k_tokens_batches": {"type": "number"},
            "cache_read_input_token_cost_above_272k_tokens": {"type": "number"},
            "cache_read_input_token_cost_above_272k_tokens_flex": {"type": "number"},
            "cache_read_input_token_cost_above_272k_tokens_ultrafast": {"type": "number"},
            "cache_read_input_token_cost_above_512k_tokens": {"type": "number"},
            "input_cost_per_token_above_272k_tokens_ultrafast": {"type": "number"},
            "cache_read_input_token_cost_batches": {"type": "number"},
            "cache_read_input_token_cost_above_272k_tokens_batches": {"type": "number"},
            "cache_creation_input_token_cost_above_1hr_above_100k_tokens": {"type": "number"},
            "cache_creation_input_token_cost_above_1hr_above_200k_tokens": {"type": "number"},
            "cache_read_input_audio_token_cost": {"type": "number"},
            "cache_read_input_audio_token_cost_batches": {"type": "number"},
            "cache_read_input_image_token_cost_batches": {"type": "number"},
            "cache_read_input_image_token_cost_priority": {"type": "number"},
            "cache_read_input_audio_token_cost_flex": {"type": "number"},
            "cache_read_input_audio_token_cost_priority": {"type": "number"},
            "cache_read_input_image_token_cost": {"type": "number"},
            "audio_transcription_config": {"type": "string"},
            "deprecation_date": {"type": "string"},
            "successor_model": {"type": "string"},
            "aliases": {"type": "array", "items": {"type": "string"}},
            "alias_of": {"type": "string"},
            "deprecation_source": {"type": "string"},
            "input_cost_per_audio_per_second": {"type": "number"},
            "input_cost_per_audio_per_second_above_128k_tokens": {"type": "number"},
            "google_maps_grounding_cost_per_query": {"type": "number"},
            "input_cost_per_audio_token": {"type": "number"},
            "input_cost_per_audio_token_flex": {"type": "number"},
            "input_cost_per_audio_token_above_200k_tokens": {"type": "number"},
            "input_cost_per_audio_token_above_200k_tokens_flex": {"type": "number"},
            "input_cost_per_audio_token_above_200k_tokens_priority": {"type": "number"},
            "input_cost_per_audio_token_above_200k_tokens_batches": {"type": "number"},
            "input_cost_per_image_token": {"type": "number"},
            "input_cost_per_character": {"type": "number"},
            "input_cost_per_character_above_128k_tokens": {"type": "number"},
            "input_cost_per_image": {"type": "number"},
            "input_cost_per_image_above_128k_tokens": {"type": "number"},
            "input_cost_per_video_token": {"type": "number"},
            "input_cost_per_token_above_32k_tokens": {"type": "number"},
            "input_cost_per_token_above_100k_tokens": {"type": "number"},
            "input_cost_per_token_above_100k_tokens_batches": {"type": "number"},
            "input_cost_per_token_above_200k_tokens": {"type": "number"},
            "input_cost_per_token_above_200k_tokens_batches": {"type": "number"},
            "input_cost_per_token_above_200k_tokens_flex": {"type": "number"},
            "input_cost_per_token_above_256k_tokens": {"type": "number"},
            "input_cost_per_token_above_256k_tokens_batches": {"type": "number"},
            "input_cost_per_token_above_272k_tokens": {"type": "number"},
            "input_cost_per_token_above_512k_tokens": {"type": "number"},
            "cache_read_input_token_cost_flex": {"type": "number"},
            "cache_read_input_token_cost_priority": {"type": "number"},
            "cache_read_input_token_cost_balanced": {"type": "number"},
            "cache_read_input_token_cost_ultrafast": {"type": "number"},
            "cache_read_input_token_cost_above_200k_tokens_priority": {"type": "number"},
            "cache_read_input_token_cost_above_200k_tokens_flex": {"type": "number"},
            "cache_read_input_token_cost_above_272k_tokens_priority": {"type": "number"},
            "input_cost_per_token_flex": {"type": "number"},
            "input_cost_per_token_priority": {"type": "number"},
            "input_cost_per_token_balanced": {"type": "number"},
            "input_cost_per_token_ultrafast": {"type": "number"},
            "input_cost_per_token_above_200k_tokens_priority": {"type": "number"},
            "input_cost_per_token_above_272k_tokens_priority": {"type": "number"},
            "input_cost_per_token_above_272k_tokens_batches": {"type": "number"},
            "input_cost_per_token_above_272k_tokens_flex": {"type": "number"},
            "input_cost_per_audio_token_priority": {"type": "number"},
            "output_cost_per_token_flex": {"type": "number"},
            "output_cost_per_token_priority": {"type": "number"},
            "output_cost_per_token_balanced": {"type": "number"},
            "output_cost_per_token_ultrafast": {"type": "number"},
            "output_cost_per_token_above_200k_tokens_priority": {"type": "number"},
            "output_cost_per_token_above_272k_tokens_priority": {"type": "number"},
            "output_cost_per_token_above_272k_tokens_ultrafast": {"type": "number"},
            "output_cost_per_token_above_272k_tokens_batches": {"type": "number"},
            "output_cost_per_token_above_272k_tokens_flex": {"type": "number"},
            "regional_endpoint_uplift_multiplier": {"type": "number"},
            "regional_processing_uplift_multiplier_eu": {"type": "number"},
            "regional_processing_uplift_multiplier_us": {"type": "number"},
            "fedramp_uplift_multiplier": {"type": "number"},
            "background_completion_window_discount_multiplier_2h": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            "background_completion_window_discount_multiplier_8h": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            "input_cost_per_pixel": {"type": "number"},
            "input_cost_per_query": {"type": "number"},
            "input_cost_per_request": {"type": "number"},
            "cost_per_additional_result": {"type": "number"},
            "cost_per_second": {"type": "number"},
            "input_cost_per_second": {"type": "number"},
            "input_cost_per_text_message": {"type": "number"},
            "input_cost_per_token": {"type": "number"},
            "input_cost_per_token_above_128k_tokens": {"type": "number"},
            "input_cost_per_audio_token_batches": {"type": "number"},
            "input_cost_per_image_token_batches": {"type": "number"},
            "input_cost_per_image_token_priority": {"type": "number"},
            "input_cost_per_token_batches": {"type": "number"},
            "input_cost_per_video_token_batches": {"type": "number"},
            "input_cost_per_token_cache_hit": {"type": "number"},
            "input_cost_per_video_per_second": {"type": "number"},
            "input_cost_per_video_per_second_above_8s_interval": {"type": "number"},
            "input_cost_per_video_per_second_above_15s_interval": {"type": "number"},
            "input_cost_per_video_per_second_above_128k_tokens": {"type": "number"},
            "input_dbu_cost_per_token": {"type": "number"},
            "annotation_cost_per_page": {"type": "number"},
            "annotation_cost_per_page_batches": {"type": "number"},
            "ocr_cost_per_page": {"type": "number"},
            "ocr_cost_per_page_batches": {"type": "number"},
            "ocr_add_on_cost_per_page": {"type": "number"},
            "ocr_query_fields_cost_per_page": {"type": "number"},
            "ocr_cost_per_credit": {"type": "number"},
            "code_interpreter_cost_per_session": {"type": "number"},
            "inference_geo": {"type": "string"},
            "litellm_provider": {"type": "string"},
            "max_input_tokens": {"type": "number"},
            "max_output_tokens": {"type": "number"},
            "max_tokens": {"type": "number"},
            "metadata": {"type": "object"},
            "provider_specific_entry": {"type": "object"},
            "mode": {
                "type": "string",
                "enum": [
                    "audio_speech",
                    "audio_transcription",
                    "chat",
                    "completion",
                    "container",
                    "decisions",
                    "image_edit",
                    "embedding",
                    "extraction",
                    "guardrail",
                    "image_generation",
                    "video_generation",
                    "3d_generation",
                    "moderation",
                    "rerank",
                    "realtime",
                    "responses",
                    "ocr",
                    "search",
                    "vector_store",
                ],
            },
            "output_cost_per_audio_token": {"type": "number"},
            "output_cost_per_character": {"type": "number"},
            "output_cost_per_character_above_128k_tokens": {"type": "number"},
            "output_cost_per_image": {"type": "number"},
            "output_cost_per_image_512": {"type": "number"},
            "output_cost_per_image_1024": {"type": "number"},
            "output_cost_per_image_1536": {"type": "number"},
            "output_cost_per_image_0.5K": {"type": "number"},
            "output_cost_per_image_1K": {"type": "number"},
            "output_cost_per_image_1.5K": {"type": "number"},
            "output_cost_per_image_2K": {"type": "number"},
            "output_cost_per_image_4K": {"type": "number"},
            "output_cost_per_image_1k": {"type": "number"},
            "output_cost_per_image_1.5k": {"type": "number"},
            "output_cost_per_image_2k": {"type": "number"},
            "output_cost_per_image_4k": {"type": "number"},
            "output_cost_per_billable_unit": {"type": "number"},
            "output_cost_per_image_token": {"type": "number"},
            "output_cost_per_image_token_batches": {"type": "number"},
            "output_cost_per_image_token_flex": {"type": "number"},
            "output_cost_per_image_token_priority": {"type": "number"},
            "output_cost_per_video_token": {"type": "number"},
            "output_cost_per_pixel": {"type": "number"},
            "output_cost_per_second": {"type": "number"},
            "output_cost_per_second_480p": {"type": "number"},
            "output_cost_per_second_720p": {"type": "number"},
            "output_cost_per_second_768p": {"type": "number"},
            "output_cost_per_second_2k": {"type": "number"},
            "output_cost_per_second_1080p": {"type": "number"},
            "output_cost_per_video_clip": {
                "type": "object",
                "patternProperties": {
                    "^[1-9][0-9]*s$": {
                        "type": "object",
                        "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
                    }
                },
                "additionalProperties": False,
            },
            "output_cost_per_second_4k": {"type": "number"},
            "output_cost_per_token": {"type": "number"},
            "output_cost_per_token_above_32k_tokens": {"type": "number"},
            "output_cost_per_token_above_100k_tokens": {"type": "number"},
            "output_cost_per_token_above_100k_tokens_batches": {"type": "number"},
            "output_cost_per_token_above_128k_tokens": {"type": "number"},
            "output_cost_per_token_above_200k_tokens": {"type": "number"},
            "output_cost_per_token_above_200k_tokens_batches": {"type": "number"},
            "output_cost_per_token_above_200k_tokens_flex": {"type": "number"},
            "output_cost_per_token_above_256k_tokens": {"type": "number"},
            "output_cost_per_token_above_256k_tokens_batches": {"type": "number"},
            "output_cost_per_token_above_272k_tokens": {"type": "number"},
            "output_cost_per_token_above_512k_tokens": {"type": "number"},
            "output_cost_per_token_batches": {"type": "number"},
            "output_cost_per_reasoning_token": {"type": "number"},
            "output_cost_per_video": {"type": "number"},
            "output_cost_per_video_per_second": {"type": "number"},
            "output_db_cost_per_token": {"type": "number"},
            "output_dbu_cost_per_token": {"type": "number"},
            "output_vector_size": {"type": "number"},
            "rpd": {"type": "number"},
            "rpm": {"type": "number"},
            "source": {"type": "string"},
            "comment": {"type": "string"},
            "scheduled_pricing": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"effective_at": {"type": "string"}, "source": {"type": "string"}},
                    "required": ["effective_at"],
                    "additionalProperties": {"type": ["number", "null"], "minimum": 0},
                },
            },
            "supports_assistant_prefill": {"type": "boolean"},
            "supports_anthropic_compaction": {"type": "boolean"},
            "supports_audio_input": {"type": "boolean"},
            "supports_audio_output": {"type": "boolean"},
            "gemini_native_audio": {"type": "boolean"},
            "gemini_audio_only_live": {"type": "boolean"},
            "supports_embedding_image_input": {"type": "boolean"},
            "supports_embedding_dimensions": {"type": "boolean"},
            "supports_embedding_mixed_input": {"type": "boolean"},
            "supports_forced_tool_use": {"type": "boolean"},
            "supports_function_calling": {"type": "boolean"},
            "supports_image_input": {"type": "boolean"},
            "supports_parallel_function_calling": {"type": "boolean"},
            "supports_parallel_tool_use_config": {"type": "boolean"},
            "supports_tool_schema_defs": {"type": "boolean"},
            "supports_pdf_input": {"type": "boolean"},
            "gemini_supports_global_media_resolution": {"type": "boolean"},
            "gemini_supports_media_resolution": {"type": "boolean"},
            "supports_part_media_resolution": {"type": "boolean"},
            "supports_media_in_tool_response": {"type": "boolean"},
            "gemini_supports_function_call_id": {"type": "boolean"},
            "gemini_supports_penalty_parameters": {"type": "boolean"},
            "gemini_uses_thinking_level": {"type": "boolean"},
            "gemini_max_image_size": {"type": "string", "enum": ["512", "1K", "2K", "4K", "8K"]},
            "gemini_supports_integer_enums": {"type": "boolean"},
            "gemini_requires_thought_signature": {"type": "boolean"},
            "gemini_uses_v1alpha_api": {"type": "boolean"},
            "gemini_supports_response_json_schema": {"type": "boolean"},
            "elevenlabs_supports_realtime_dialogue": {"type": "boolean"},
            "supports_speech_metadata": {"type": "boolean"},
            "prompt_cache_max_breakpoints": {"type": "integer", "minimum": 1},
            "prompt_cache_min_tokens": {"type": "number"},
            "supports_prompt_cache_breakpoint": {"type": "boolean"},
            "supports_bedrock_converse_cache_point": {"type": "boolean"},
            "supports_bedrock_tool_cache_point": {"type": "boolean"},
            "bedrock_supports_prompt_cache_ttl": {"type": "boolean"},
            "supports_openai_prompt_cache_breakpoint": {"type": "boolean"},
            "supports_thinking_cache_preservation": {"type": "boolean"},
            "supports_thinking_block_binding": {"type": "boolean"},
            "supports_prompt_caching": {"type": "boolean"},
            "supports_response_schema": {"type": "boolean"},
            "supports_system_messages": {"type": "boolean"},
            "supports_tool_choice": {"type": "boolean"},
            "supports_tool_search": {"type": "boolean"},
            "supports_video_input": {"type": "boolean"},
            "supports_box_questions": {"type": "boolean"},
            "supports_continuous_language_detection": {"type": "boolean"},
            "supports_vision": {"type": "boolean"},
            "supports_service_tier": {"type": "boolean"},
            "supports_web_search": {"type": "boolean"},
            "token_count_framing": {"type": "integer"},
            "token_count_tool_framing": {"type": "integer"},
            "token_count_responses_framing": {"type": "integer"},
            "token_count_responses_tool_framing": {"type": "integer"},
            "token_count_user_turn_framing": {"type": "integer"},
            "token_count_tool_call_framing": {"type": "integer"},
            "token_count_host_rendered_tool_framing": {"type": "integer"},
            "token_count_thinking_framing": {"type": "integer"},
            "token_count_non_thinking_framing": {"type": "integer"},
            "token_count_thinking_on_by_default": {"type": "boolean"},
            "token_count_thinking_switches": _THINKING_SWITCHES_SCHEMA,
            "token_count_responses_thinking_switches": _THINKING_SWITCHES_SCHEMA,
            "token_count_model": {
                "type": "object",
                "properties": {"model": {"type": "string"}, "region": {"type": "string"}},
                "required": ["model"],
            },
            "token_count_tokenizer": {"type": "string", "enum": ["kimi_k3"]},
            "token_count_tool_template": {"type": "string", "enum": ["grok-4.1", "grok-4.3"]},
            "token_count_host_tool_template": {"type": "string", "enum": ["grok-4.3-mantle"]},
            "supports_bedrock_runtime_chat_completions_tools_with_reasoning": {"type": "boolean"},
            "supports_bedrock_converse_reasoning_effort_block": {"type": "boolean"},
            "supports_bedrock_chat_completions_minimal_reasoning_effort": {"type": "boolean"},
            "supports_bedrock_runtime_chat_completions_response_format": {"type": "boolean"},
            "supports_bedrock_runtime_chat_completions_inline_reasoning": {"type": "boolean"},
            "supports_bedrock_converse_tool_result_images": {"type": "boolean"},
            "bedrock_converse_reasoning_signer": {"type": "string", "enum": ["oai", "amazon", "xai"]},
            "bedrock_supports_converse_cache_point_after_non_pdf_document": {"type": "boolean"},
            "bedrock_supports_converse_tool_max_items_above_10000": {"type": "boolean"},
            "bedrock_supports_converse_ultrafast_service_tier": {"type": "boolean"},
            "bedrock_supports_converse_unsigned_reasoning_replay": {"type": "boolean"},
            "supports_bedrock_invoke_messages": {"type": "boolean"},
            "supports_bedrock_invoke_prompt": {"type": "boolean"},
            "supports_url_context": {"type": "boolean"},
            "supports_continuation": {"type": "boolean"},
            "supports_multimodal": {"type": "boolean"},
            "uses_embed_content": {"type": "boolean"},
            "supports_logprobs": {"type": "boolean"},
            "supports_logit_bias": {"type": "boolean"},
            "supports_reasoning": {"type": "boolean"},
            "supports_minimal_reasoning_effort": {"type": "boolean"},
            "supports_low_reasoning_effort": {"type": "boolean"},
            "supports_none_reasoning_effort": {"type": "boolean"},
            "supports_xhigh_reasoning_effort": {"type": "boolean"},
            "supports_max_reasoning_effort": {"type": "boolean"},
            "supports_persistent_reasoning": {"type": "boolean"},
            "opencode_supports_thinking_content_parts": {"type": "boolean"},
            "reasoning_effort_levels": {
                "type": "array",
                "items": {"type": "string", "enum": ["none", "minimal", "low", "medium", "high", "xhigh", "max"]},
            },
            "reasoning_modes": {"type": "array", "items": {"type": "string"}},
            "reasoning_contexts": {"type": "array", "items": {"type": "string"}},
            "default_reasoning_effort": {
                "type": "string",
                "enum": ["none", "minimal", "low", "medium", "high", "xhigh"],
            },
            "supports_adaptive_thinking": {"type": "boolean"},
            "supports_between_tools_thinking": {"type": "boolean"},
            "supports_anthropic_thinking_payload": {"type": "boolean"},
            "supports_legacy_thinking": {"type": "boolean"},
            "thinking_always_on": {"type": "boolean"},
            "thinking_on_by_default": {"type": "boolean"},
            "supports_mid_conversation_system": {"type": "boolean"},
            "supports_per_turn_effort": {"type": "boolean"},
            "supports_sampling_params": {"type": "boolean"},
            "supports_stop_sequences": {"type": "boolean"},
            "supports_max_completion_tokens": {"type": "boolean"},
            "supports_stream_options": {"type": "boolean"},
            "supports_search_tools_with_functions": {"type": "boolean"},
            "vertex_ai_supports_speaker_labels_with_custom_vocabulary": {"type": "boolean"},
            "supports_output_config": {"type": "boolean"},
            "supports_speed": {"type": "boolean"},
            "supports_fast_mode": {"type": "boolean"},
            "supported_audio_formats": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["mp3", "wav"],
                },
            },
            "vertex_ai_audio_api": {
                "type": "string",
                "enum": ["lyria_predict", "lyria_interactions"],
            },
            "bedrock_output_config_effort_ceiling": {
                "type": "string",
                "enum": ["low", "medium", "high", "max", "xhigh"],
            },
            "bedrock_converse_supports_sampling_params": {"type": "boolean"},
            "bedrock_converse_supports_strict_tools": {"type": "boolean"},
            "bedrock_invoke_takes_openai_chat_body": {"type": "boolean"},
            "bedrock_converse_min_max_tokens": {"type": "integer", "minimum": 0},
            "bedrock_supports_tool_call_streaming": {"type": "boolean"},
            "supports_regex_lookaround": {"type": "boolean"},
            "supports_all_json_schema_keywords": {"type": "boolean"},
            "tpm": {"type": "number"},
            "supported_endpoints": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "/v1/responses",
                        "/v1/embeddings",
                        "/v1/chat/completions",
                        "/v1/completions",
                        "/v1/messages",
                        "/v1/images/generations",
                        "/v1/realtime",
                        "/v1/realtime/transcription_sessions",
                        "/v1/realtime/translations",
                        "/v1/realtime/translations/client_secrets",
                        "/v1/realtime/translations/calls",
                        "/v1/live/sessions",
                        "/v1/images/variations",
                        "/v1/images/edits",
                        "/v1/batch",
                        "/v1beta/interactions",
                        "/v1beta/models",
                        "/v1/audio/transcriptions",
                        "/v1/audio/speech",
                        "/v1/ocr",
                        "/v1/videos",
                        "/vertex_ai/live",
                        "/v1/listen",
                        "/v1/systemone",
                        "/v1/decisions",
                        "/v1beta/interactions",
                    ],
                },
            },
            "supported_regions": {
                "type": "array",
                "items": {
                    "type": "string",
                },
            },
            "guardrail_cost_per_unit": {
                "type": "object",
                "additionalProperties": {"type": "number"},
            },
            "search_context_cost_per_query": {
                "type": "object",
                "properties": {
                    "search_context_size_low": {"type": "number"},
                    "search_context_size_medium": {"type": "number"},
                    "search_context_size_high": {"type": "number"},
                },
                "additionalProperties": False,
            },
            "web_search_billing_unit": {
                "type": "string",
                "enum": ["per_prompt", "per_query"],
            },
            "search_free_requests": {
                "type": "object",
                "properties": {
                    "count": {"type": "integer", "minimum": 1},
                    "period": {"type": "string", "enum": ["day", "month"]},
                    "shared_group": {"type": "string"},
                },
                "required": ["count", "period", "shared_group"],
                "additionalProperties": False,
            },
            "citation_cost_per_token": {"type": "number"},
            "supported_modalities": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["text", "audio", "image", "video"],
                },
            },
            "supported_output_modalities": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["text", "image", "audio", "code", "video"],
                },
            },
            "supports_native_streaming": {"type": "boolean"},
            "supports_image_size": {"type": "boolean"},
            "supports_native_structured_output": {"type": "boolean"},
            "supports_bedrock_native_structured_output": {"type": "boolean"},
            "supports_bedrock_native_structured_output_by_default": {"type": "boolean"},
            "bedrock_supports_native_structured_output_by_default_v2": {"type": "boolean"},
            "use_openai_responses_path": {"type": "boolean"},
            "off_peak_pricing": {
                "type": "object",
                "properties": {
                    "hours_utc": {
                        "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                    },
                    "windows": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "hours_utc": {
                                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                                },
                                "weekdays": {
                                    "type": "array",
                                    "items": {"oneOf": [{"type": "integer"}, {"type": "string"}]},
                                },
                            },
                            "required": ["hours_utc"],
                            "additionalProperties": False,
                        },
                    },
                    "weekday_timezone": {"type": "string"},
                    "input_cost_per_token": {"type": "number"},
                    "output_cost_per_token": {"type": "number"},
                    "output_cost_per_reasoning_token": {"type": "number"},
                    "cache_read_input_token_cost": {"type": "number"},
                    "cache_creation_input_token_cost": {"type": "number"},
                },
                "additionalProperties": False,
            },
            "tiered_pricing": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "range": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "input_cost_per_token": {"type": "number"},
                        "output_cost_per_token": {"type": "number"},
                        "cache_read_input_token_cost": {"type": "number"},
                        "explicit_cache_read_input_token_cost": {"type": "number"},
                        "cache_creation_input_token_cost": {"type": "number"},
                        "cache_creation_input_token_cost_above_12hr": {"type": "number"},
                        "output_cost_per_reasoning_token": {"type": "number"},
                        "max_results_range": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "input_cost_per_query": {"type": "number"},
                    },
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    },
}


def test_aaamodel_prices_and_context_window_json_is_valid():
    """
    Validates the `model_prices_and_context_window.json` file.

    If this test fails after you update the json, you need to update the schema or correct the change you made.
    """

    prod_json = os.path.join(os.path.dirname(__file__), "..", "..", "model_prices_and_context_window.json")
    with open(prod_json, "r") as model_prices_file:
        actual_json = json.load(model_prices_file)
    assert isinstance(actual_json, dict)
    actual_json.pop("sample_spec", None)  # remove the sample, whose schema is inconsistent with the real data
    actual_json.pop("fallback_generalizations", None)  # reserved meta key, not a model entry

    # Validate schema
    validate(actual_json, _COST_MAP_ROW_SCHEMA)

    # Validate cost values
    exceptions: list[str] = []

    is_valid, violations = validate_model_cost_values(actual_json, exceptions)

    if not is_valid:
        error_message = "Cost validation failed:\n" + "\n".join(violations)
        error_message += "\n\nTo add exceptions, add the model ID to the 'exceptions' list in the test function."
        raise AssertionError(error_message)


@pytest.mark.parametrize("value, valid", [(True, True), (False, True), ("true", False), (None, False)])
def test_cost_map_schema_requires_boolean_between_tools_capability(value: object, valid: bool) -> None:
    row: Final = {"supports_between_tools_thinking": value}
    assert Draft7Validator(_COST_MAP_ROW_SCHEMA).is_valid({"synthetic-thinking-model": row}) is valid


@pytest.mark.parametrize(
    ("extra_fields", "valid"),
    [
        pytest.param({"bedrock_supports_prompt_cache_ttl": True}, True, id="flag-on"),
        pytest.param({"bedrock_supports_prompt_cache_ttl": False}, True, id="flag-off"),
        pytest.param({"bedrock_supports_prompt_cache_ttl": "true"}, False, id="flag-not-a-bool"),
        pytest.param({"bedrock_supports_prompt_cache_ttl_typo": True}, False, id="unknown-key"),
    ],
)
def test_cost_map_schema_accepts_a_boolean_bedrock_prompt_cache_ttl_flag(
    extra_fields: Mapping[str, object], valid: bool
) -> None:
    row: Final = {"litellm_provider": "bedrock", "mode": "chat", **extra_fields}
    assert Draft7Validator(_COST_MAP_ROW_SCHEMA).is_valid({"anthropic.claude-ttl-probe-9": row}) is valid


def test_cost_map_schema_accepts_vertex_modality_and_context_tiers() -> None:
    row: Final = {
        "litellm_provider": "vertex_ai",
        "mode": "chat",
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "input_cost_per_token_above_200k_tokens_flex": 3e-6,
        "output_cost_per_token_above_200k_tokens_flex": 4e-6,
        "input_cost_per_token_above_200k_tokens_batches": 3e-6,
        "output_cost_per_token_above_200k_tokens_batches": 4e-6,
        "input_cost_per_audio_token_above_200k_tokens": 5e-6,
        "input_cost_per_audio_token_above_200k_tokens_flex": 6e-6,
        "input_cost_per_audio_token_above_200k_tokens_priority": 7e-6,
        "input_cost_per_audio_token_above_200k_tokens_batches": 8e-6,
        "output_cost_per_image_token_priority": 9e-6,
        "output_cost_per_image_token_batches": 10e-6,
        "output_cost_per_image_token_flex": 11e-6,
    }

    assert Draft7Validator(_COST_MAP_ROW_SCHEMA).is_valid({"synthetic-vertex-tier-model": row})


def test_cost_map_schema_accepts_12hr_cache_write_rates_for_batch_and_ultrafast_tiers() -> None:
    row: Final = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_creation_input_token_cost_above_12hr_batches": 3e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches": 4e-6,
        "cache_creation_input_token_cost_above_12hr_ultrafast": 5e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast": 6e-6,
    }

    assert Draft7Validator(_COST_MAP_ROW_SCHEMA).is_valid({"synthetic-12hr-cache-write-model": row})


def test_max_tokens_consistency():
    """
    Test that max_tokens == max_output_tokens for all models.

    According to the spec in model_prices_and_context_window.json:
    - max_tokens is a LEGACY parameter
    - It should be set to max_output_tokens if the provider specifies it

    This test ensures consistency across all model definitions.
    """
    import json
    from pathlib import Path

    # Load the model configuration
    config_path = Path(__file__).parent.parent.parent / "model_prices_and_context_window.json"
    with open(config_path, "r") as f:
        models = json.load(f)

    inconsistencies = []

    for model_name, config in models.items():
        # Skip the sample_spec
        if model_name == "sample_spec":
            continue

        # Check if both max_tokens and max_output_tokens exist
        if isinstance(config, dict):
            max_tokens = config.get("max_tokens")
            max_output_tokens = config.get("max_output_tokens")

            # Only validate if both exist
            if max_tokens is not None and max_output_tokens is not None:
                if max_tokens != max_output_tokens:
                    inconsistencies.append(
                        {
                            "model": model_name,
                            "max_tokens": max_tokens,
                            "max_output_tokens": max_output_tokens,
                        }
                    )

    if inconsistencies:
        error_msg = f"\n\n❌ Found {len(inconsistencies)} models with max_tokens != max_output_tokens:\n\n"
        for item in inconsistencies[:10]:  # Show first 10
            error_msg += (
                f"  {item['model']}: max_tokens={item['max_tokens']}, max_output_tokens={item['max_output_tokens']}\n"
            )

        if len(inconsistencies) > 10:
            error_msg += f"\n  ... and {len(inconsistencies) - 10} more\n"

        error_msg += "\nTo fix these inconsistencies, run: uv run python fix_max_tokens_inconsistencies.py"
        raise AssertionError(error_msg)


def test_get_model_info_bedrock_regional_inference_profile_pricing(local_model_cost_map):
    """Regression LIT-4056: with the bedrock/ routing prefix (plain, converse/, or
    invoke/), the exact regional cost-map entry must win over the region-stripped
    base entry, matching the unprefixed control form."""
    regional = litellm.model_cost["eu.amazon.nova-pro-v1:0"]
    base = litellm.model_cost["amazon.nova-pro-v1:0"]
    assert regional["input_cost_per_token"] > base["input_cost_per_token"]

    for model in (
        "bedrock/eu.amazon.nova-pro-v1:0",
        "bedrock/converse/eu.amazon.nova-pro-v1:0",
        "bedrock/invoke/eu.amazon.nova-pro-v1:0",
    ):
        info = litellm.get_model_info(model=model)
        assert info["key"] == "eu.amazon.nova-pro-v1:0", model
        assert info["input_cost_per_token"] == regional["input_cost_per_token"], model
        assert info["output_cost_per_token"] == regional["output_cost_per_token"], model

    control = litellm.get_model_info(model="eu.amazon.nova-pro-v1:0", custom_llm_provider="bedrock")
    assert control["key"] == "eu.amazon.nova-pro-v1:0"


@pytest.mark.parametrize("route", ["bedrock/", "bedrock/converse/", "bedrock/invoke/", "bedrock/eu-west-1/"])
def test_get_model_info_bedrock_inference_profile_arn_keeps_regional_row(local_model_cost_map, route):
    regional = litellm.model_cost["eu.amazon.nova-pro-v1:0"]
    base = litellm.model_cost["amazon.nova-pro-v1:0"]
    assert regional["input_cost_per_token"] > base["input_cost_per_token"]
    arn_prefix = "arn:aws:bedrock:eu-west-1:123456789012:inference-profile/"

    info = litellm.get_model_info(model=f"{route}{arn_prefix}eu.amazon.nova-pro-v1:0")
    assert info["key"] == "eu.amazon.nova-pro-v1:0"
    assert info["input_cost_per_token"] == regional["input_cost_per_token"]
    assert info["output_cost_per_token"] == regional["output_cost_per_token"]

    bare = litellm.get_model_info(model=f"{route}{arn_prefix}amazon.nova-pro-v1:0")
    assert bare["key"] == "amazon.nova-pro-v1:0"
    assert bare["input_cost_per_token"] == base["input_cost_per_token"]


@pytest.mark.parametrize(
    "bare_key",
    [
        "anthropic.claude-fable-5",
        "anthropic.claude-fable-5-1",
        "anthropic.claude-haiku-4-5-20251001-v1:0",
        "anthropic.claude-opus-4-5-20251101-v1:0",
        "anthropic.claude-opus-4-6-v1",
        "anthropic.claude-opus-4-7",
        "anthropic.claude-opus-4-8",
        "anthropic.claude-opus-5",
        "anthropic.claude-opus-5-5",
        "anthropic.claude-sonnet-4-5-20250929-v1:0",
        "anthropic.claude-sonnet-4-6",
        "anthropic.claude-sonnet-5",
    ],
)
def test_bedrock_bare_claude_id_is_priced_global(local_model_cost_map, bare_key):
    """A bare Bedrock Claude id is billed at the Global SKU, so it carries the same
    rate as its global. inference profile and sits below the regional us. rate."""
    bare = litellm.model_cost[bare_key]
    us = litellm.model_cost[f"us.{bare_key}"]
    global_ = litellm.model_cost[f"global.{bare_key}"]
    cost_fields = [f for f in bare if "cost" in f]
    assert cost_fields
    for field in cost_fields:
        assert bare[field] == global_[field], field
    assert bare["input_cost_per_token"] < us["input_cost_per_token"]


def test_get_model_info_bedrock_mantle_region_prefix_falls_back_to_the_mantle_row(local_model_cost_map):
    """A Mantle deployment name may carry the region as a prefix (bedrock_mantle/us-east-2/<model>).
    That name has no cost row of its own, so pricing must fall through to the region-free
    bedrock_mantle/<model> row instead of raising, while a region that has its own row keeps it."""
    for model, expected_key in (
        ("bedrock_mantle/us-east-2/anthropic.claude-haiku-4-5", "bedrock_mantle/anthropic.claude-haiku-4-5"),
        ("bedrock_mantle/us-east-2/openai.gpt-5.6-sol", "bedrock_mantle/openai.gpt-5.6-sol"),
        ("bedrock_mantle/us-gov-west-1/openai.gpt-5.4", "bedrock_mantle/us-gov-west-1/openai.gpt-5.4"),
    ):
        info = litellm.get_model_info(model=model, custom_llm_provider="bedrock_mantle")
        assert info["key"] == expected_key, model
        assert info["input_cost_per_token"] == litellm.model_cost[expected_key]["input_cost_per_token"], model
        assert info["input_cost_per_token"] > 0, model


def test_openai_models_in_model_info(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")

    model_map = litellm.model_cost
    violated_models = []
    for model, info in model_map.items():
        if info.get("litellm_provider") == "openai" and info.get("supports_vision") is True:
            if info.get("mode") != "realtime" and info.get("supports_pdf_input") is not True:
                violated_models.append(model)
    assert len(violated_models) == 0, f"The following models should support pdf input: {violated_models}"


def test_check_provider_match():
    """
    Test the _check_provider_match function for various provider scenarios
    """
    # Test bedrock and bedrock_converse cases
    model_info = {"litellm_provider": "bedrock"}
    assert litellm.utils._check_provider_match(model_info, "bedrock") is True
    assert litellm.utils._check_provider_match(model_info, "bedrock_converse") is True

    # Test bedrock_converse provider
    model_info = {"litellm_provider": "bedrock_converse"}
    assert litellm.utils._check_provider_match(model_info, "bedrock") is True
    assert litellm.utils._check_provider_match(model_info, "bedrock_converse") is True

    # Test non-matching provider
    model_info = {"litellm_provider": "bedrock"}
    assert litellm.utils._check_provider_match(model_info, "openai") is False


def test_check_provider_match_none_value_matches_any_provider():
    """
    A ``litellm_provider`` of None must be treated the same as a missing
    key: both mean "no provider constraint" and should match any
    ``custom_llm_provider``.

    Regression test for https://github.com/BerriAI/litellm/issues/28336.
    Before the fix, ``register_model`` persisted ``litellm_provider: None``
    via ``get_model_info`` for deployments registered without a provider
    (e.g. ``Router.add_deployment``), which caused ``_check_provider_match``
    to drop custom pricing intermittently.
    """
    # Missing key already returned True; None must behave identically.
    assert litellm.utils._check_provider_match({}, "openai") is True
    assert litellm.utils._check_provider_match({"litellm_provider": None}, "openai") is True
    assert litellm.utils._check_provider_match({"litellm_provider": None}, "anthropic") is True
    # When custom_llm_provider is also None nothing constrains the match.
    assert litellm.utils._check_provider_match({"litellm_provider": None}, None) is True


def test_get_provider_rerank_config():
    """
    Test the get_provider_rerank_config function for various providers
    """
    from litellm import HostedVLLMRerankConfig
    from litellm.utils import LlmProviders

    # Test for hosted_vllm provider
    config = ProviderConfigManager.get_provider_rerank_config(
        "my_model", LlmProviders.HOSTED_VLLM, "http://localhost", []
    )
    assert isinstance(config, HostedVLLMRerankConfig)


def test_get_provider_video_config_resolves_a_custom_provider_map_base_video_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `BaseVideoConfig` registered in `custom_provider_map` answers for its provider name, a `CustomLLM`
    registered there does not, and a built-in name still resolves to its built-in config even when a `CustomLLM`
    shadows it in the map."""
    from litellm.llms.custom_llm import CustomLLM
    from litellm.llms.openai.videos.transformation import OpenAIVideoConfig

    class QueueVideoConfig(OpenAIVideoConfig):
        pass

    video_config: Final = QueueVideoConfig()
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [
            {"provider": "queue-video", "custom_handler": video_config},
            {"provider": "image-only", "custom_handler": CustomLLM()},
            {"provider": "openai", "custom_handler": CustomLLM()},
        ],
    )
    monkeypatch.setattr(litellm, "_custom_providers", ["queue-video", "image-only", "openai"])

    assert ProviderConfigManager.get_provider_video_config(model="seedance-1", provider="queue-video") is video_config
    assert ProviderConfigManager.get_provider_video_config(model="seedance-1", provider="image-only") is None
    assert isinstance(
        ProviderConfigManager.get_provider_video_config(model="sora-2", provider="openai"), OpenAIVideoConfig
    )
    assert ProviderConfigManager.get_provider_video_config(model="seedance-1", provider="not-registered") is None


def test_get_provider_text_to_speech_config_vertex_gemini_skips_cloud_tts():
    """Regression for LIT-6501: mapping vertex Gemini TTS params through Google Cloud TTS
    dropped response_format before the speech_to_completion bridge could honor it."""
    from litellm.llms.vertex_ai.text_to_speech.transformation import VertexAITextToSpeechConfig
    from litellm.utils import LlmProviders

    assert (
        ProviderConfigManager.get_provider_text_to_speech_config(
            model="gemini-2.5-flash-preview-tts", provider=LlmProviders.VERTEX_AI
        )
        is None
    )
    assert isinstance(
        ProviderConfigManager.get_provider_text_to_speech_config(
            model="en-US-Studio-O", provider=LlmProviders.VERTEX_AI
        ),
        VertexAITextToSpeechConfig,
    )


# Models that should be skipped during testing
OLD_PROVIDERS = ["aleph_alpha", "palm"]
SKIP_MODELS = [
    "azure/mistral",
    "azure/command-r",
    "jamba",
    "deepinfra",
    "mistral.",
]

# Bedrock models to block - organized by type
BEDROCK_REGIONS = ["ap-northeast-1", "eu-central-1", "us-east-1", "us-west-2"]
BEDROCK_COMMITMENTS = ["1-month-commitment", "6-month-commitment"]
BEDROCK_MODELS = {
    "anthropic.claude-v1",
    "anthropic.claude-v2",
    "anthropic.claude-v2:1",
    "anthropic.claude-instant-v1",
}

# Generate block_list dynamically
block_list = set()
for region in BEDROCK_REGIONS:
    for commitment in BEDROCK_COMMITMENTS:
        for model in BEDROCK_MODELS:
            block_list.add(f"bedrock/{region}/{commitment}/{model}")
            block_list.add(f"bedrock/{region}/{model}")

# Add Cohere models
for commitment in BEDROCK_COMMITMENTS:
    block_list.add(f"bedrock/*/{commitment}/cohere.command-text-v14")
    block_list.add(f"bedrock/*/{commitment}/cohere.command-light-text-v14")

print("block_list", block_list)


@pytest.mark.parametrize(
    "model, custom_llm_provider",
    [
        ("gpt-3.5-turbo", "openai"),
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", "bedrock"),
        ("gemini-2.5-pro", "vertex_ai"),
    ],
)
def test_pre_process_non_default_params(model, custom_llm_provider):
    from pydantic import BaseModel

    from litellm.utils import pre_process_non_default_params

    provider_config = ProviderConfigManager.get_provider_chat_config(
        model=model, provider=LlmProviders(custom_llm_provider)
    )

    class ResponseFormat(BaseModel):
        x: str
        y: str

    passed_params = {
        "model": "gpt-3.5-turbo",
        "response_format": ResponseFormat,
    }
    special_params = {}
    processed_non_default_params = pre_process_non_default_params(
        model=model,
        passed_params=passed_params,
        special_params=special_params,
        custom_llm_provider=custom_llm_provider,
        additional_drop_params=None,
        provider_config=provider_config,
    )
    print(processed_non_default_params)
    # Vertex AI / Gemini uses Pydantic's model_json_schema() which doesn't
    # include additionalProperties: False (Gemini rejects it).  Other
    # providers use OpenAI's to_strict_json_schema() which does.
    expected_schema = {
        "properties": {
            "x": {"title": "X", "type": "string"},
            "y": {"title": "Y", "type": "string"},
        },
        "required": ["x", "y"],
        "title": "ResponseFormat",
        "type": "object",
    }
    if custom_llm_provider not in ("vertex_ai", "vertex_ai_beta", "gemini"):
        expected_schema["additionalProperties"] = False
    assert processed_non_default_params == {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": expected_schema,
                "name": "ResponseFormat",
                "strict": True,
            },
        }
    }


@pytest.mark.parametrize(
    "custom_llm_provider, expected",
    [
        ("vertex_ai", True),
        ("vertex_ai_beta", True),
        ("gdc", True),
        ("openai", False),
        ("bedrock", False),
        ("not_a_real_provider", False),
    ],
)
def test_provider_supports_vertex_params(custom_llm_provider, expected):
    from litellm.utils import _provider_supports_vertex_params

    assert _provider_supports_vertex_params(custom_llm_provider) is expected


@pytest.mark.parametrize(
    "model, custom_llm_provider, should_keep",
    [
        ("gemini-2.5-pro", "vertex_ai", True),
        ("gemini-2.5-pro", "vertex_ai_beta", True),
        ("gdc/gemini-2.5-flash", "gdc", True),
        ("gpt-4o", "openai", False),
    ],
)
def test_vertex_params_not_stripped_for_vertex_family(model, custom_llm_provider, should_keep):
    optional_params = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider=custom_llm_provider,
        vertex_project="my-project",
        vertex_location="us-central1",
    )
    assert ("vertex_project" in optional_params) is should_keep
    assert ("vertex_location" in optional_params) is should_keep
    if should_keep:
        assert optional_params["vertex_project"] == "my-project"
        assert optional_params["vertex_location"] == "us-central1"


from litellm import acompletion, completion
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.utils import supports_function_calling
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


class TestProxyFunctionCalling:
    """Test class for proxy function calling capabilities."""

    @pytest.fixture(autouse=True)
    def reset_mock_cache(self):
        """Reset model cache before each test."""
        from litellm.utils import _model_cache

        _model_cache.flush_cache()

    @pytest.mark.parametrize(
        "direct_model,proxy_model,expected_result",
        [
            # OpenAI models
            ("gpt-3.5-turbo", "litellm_proxy/gpt-3.5-turbo", True),
            ("gpt-4", "litellm_proxy/gpt-4", True),
            ("gpt-4o", "litellm_proxy/gpt-4o", True),
            ("gpt-4o-mini", "litellm_proxy/gpt-4o-mini", True),
            ("gpt-4-turbo", "litellm_proxy/gpt-4-turbo", True),
            ("gpt-4-1106-preview", "litellm_proxy/gpt-4-1106-preview", True),
            # Azure OpenAI models
            ("azure/gpt-4.1", "litellm_proxy/azure/gpt-4.1", True),
            ("azure/gpt-3.5-turbo", "litellm_proxy/azure/gpt-3.5-turbo", True),
            (
                "azure/gpt-4-1106-preview",
                "litellm_proxy/azure/gpt-4-1106-preview",
                True,
            ),
            # Anthropic models (Claude supports function calling)
            (
                "claude-sonnet-4-6",
                "litellm_proxy/claude-sonnet-4-6",
                True,
            ),
            # Google models
            ("gemini-2.5-pro", "litellm_proxy/gemini-2.5-pro", True),
            ("gemini/gemini-2.5-pro", "litellm_proxy/gemini/gemini-2.5-pro", True),
            ("gemini/gemini-2.5-flash", "litellm_proxy/gemini/gemini-2.5-flash", True),
            # Groq models (mixed support)
            # Cohere models (generally don't support function calling)
            ("command-nightly", "litellm_proxy/command-nightly", False),
        ],
    )
    def test_proxy_function_calling_support_consistency(self, direct_model, proxy_model, expected_result):
        """Test that proxy models have the same function calling support as their direct counterparts."""
        direct_result = supports_function_calling(direct_model)
        proxy_result = supports_function_calling(proxy_model)

        # Both should match the expected result
        assert direct_result == expected_result, f"Direct model {direct_model} should return {expected_result}"
        assert proxy_result == expected_result, f"Proxy model {proxy_model} should return {expected_result}"

        # Direct and proxy should be consistent
        assert direct_result == proxy_result, (
            f"Mismatch: {direct_model}={direct_result} vs {proxy_model}={proxy_result}"
        )

    @pytest.mark.parametrize(
        "proxy_model_name,underlying_model,expected_proxy_result",
        [
            # Custom model names that cannot be resolved without proxy configuration context
            # These will return False because LiteLLM cannot determine the underlying model
            (
                "litellm_proxy/bedrock-claude-3-haiku",
                "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
                False,
            ),
            (
                "litellm_proxy/bedrock-claude-3-sonnet",
                "bedrock/anthropic.claude-3-sonnet-20240229-v1:0",
                False,
            ),
            (
                "litellm_proxy/bedrock-claude-3-opus",
                "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0",
                False,
            ),
            (
                "litellm_proxy/bedrock-claude-instant",
                "bedrock/anthropic.claude-instant-v1",
                False,
            ),
            (
                "litellm_proxy/bedrock-titan-text",
                "bedrock/amazon.titan-text-express-v1",
                False,
            ),
            # Azure with custom deployment names (cannot be resolved)
            ("litellm_proxy/my-gpt4-deployment", "azure/gpt-4", False),
            ("litellm_proxy/production-gpt35", "azure/gpt-3.5-turbo", False),
            ("litellm_proxy/dev-gpt4o", "azure/gpt-4o", False),
            # Custom OpenAI deployments (cannot be resolved)
            ("litellm_proxy/company-gpt4", "gpt-4", False),
            ("litellm_proxy/internal-gpt35", "gpt-3.5-turbo", False),
            # Vertex AI with custom names (cannot be resolved)
            ("litellm_proxy/vertex-gemini-pro", "vertex_ai/gemini-1.5-pro", False),
            ("litellm_proxy/vertex-gemini-flash", "vertex_ai/gemini-1.5-flash", False),
            # Anthropic with custom names (cannot be resolved)
            ("litellm_proxy/claude-prod", "anthropic/claude-3-sonnet-20240229", False),
            ("litellm_proxy/claude-dev", "anthropic/claude-3-haiku-20240307", False),
            # Groq with custom names (cannot be resolved)
            ("litellm_proxy/fast-llama", "groq/llama-3.1-8b-instant", False),
            ("litellm_proxy/groq-gemma", "groq/gemma-7b-it", False),
            # Cohere with custom names (cannot be resolved)
            ("litellm_proxy/cohere-command", "cohere/command-r", False),
            ("litellm_proxy/cohere-command-plus", "cohere/command-r-plus", False),
            # Together AI with custom names (cannot be resolved)
            (
                "litellm_proxy/together-llama",
                "together_ai/meta-llama/Llama-2-70b-chat-hf",
                False,
            ),
            (
                "litellm_proxy/together-mistral",
                "together_ai/mistralai/Mistral-7B-Instruct-v0.3",
                False,
            ),
            # Ollama with custom names (cannot be resolved)
            ("litellm_proxy/local-llama", "ollama/llama2", False),
            ("litellm_proxy/local-mistral", "ollama/mistral", False),
        ],
    )
    def test_proxy_custom_model_names_without_config(self, proxy_model_name, underlying_model, expected_proxy_result):
        """
        Test proxy models with custom model names that differ from underlying models.

        Without proxy configuration context, LiteLLM cannot resolve custom model names
        to their underlying models, so these will return False.
        This demonstrates the limitation and documents the expected behavior.
        """
        # Test the underlying model directly first to establish what it SHOULD return
        try:
            underlying_result = supports_function_calling(underlying_model)
            print(f"Underlying model {underlying_model} supports function calling: {underlying_result}")
        except Exception as e:
            print(f"Warning: Could not test underlying model {underlying_model}: {e}")

        # Test the proxy model - this will return False due to lack of configuration context
        proxy_result = supports_function_calling(proxy_model_name)
        assert proxy_result == expected_proxy_result, (
            f"Proxy model {proxy_model_name} should return {expected_proxy_result} (without config context)"
        )

    def test_proxy_model_resolution_with_custom_names_documentation(self):
        """
        Document the behavior and limitation for custom proxy model names.

        This test demonstrates:
        1. The current limitation with custom model names
        2. How the proxy server would handle this in production
        3. The expected behavior for both scenarios
        """
        # Case 1: Custom model name that cannot be resolved
        custom_model = "litellm_proxy/my-custom-claude"
        result = supports_function_calling(custom_model)
        assert result is False, "Custom model names return False without proxy config context"

        # Case 2: Model name that can be resolved (matches pattern)
        resolvable_model = "litellm_proxy/claude-sonnet-4-5-20250929"
        result = supports_function_calling(resolvable_model)
        assert result is True, "Resolvable model names work with fallback logic"

        # Documentation notes:
        print("""
        PROXY MODEL RESOLUTION BEHAVIOR:
        
        ✅ WORKS (with current fallback logic):
           - litellm_proxy/gpt-4
           - litellm_proxy/claude-sonnet-4-5-20250929
           - litellm_proxy/anthropic/claude-3-haiku-20240307
           
        ❌ DOESN'T WORK (requires proxy server config):
           - litellm_proxy/my-custom-gpt4
           - litellm_proxy/bedrock-claude-3-haiku
           - litellm_proxy/production-model
           
        💡 SOLUTION: Use LiteLLM proxy server with proper model_list configuration
           that maps custom names to underlying models.
        """)

    @pytest.mark.parametrize(
        "proxy_model_with_hints,expected_result",
        [
            # These are proxy models where we can infer the underlying model from the name
            ("litellm_proxy/gpt-4-with-functions", True),  # Hints at GPT-4
            ("litellm_proxy/claude-3-haiku-prod", True),  # Hints at Claude 3 Haiku
            (
                "litellm_proxy/bedrock-anthropic-claude-3-sonnet",
                True,
            ),  # Hints at Bedrock Claude 3 Sonnet
        ],
    )
    def test_proxy_models_with_naming_hints(self, proxy_model_with_hints, expected_result):
        """
        Test proxy models with names that provide hints about the underlying model.

        Note: These will currently fail because the hint-based resolution isn't implemented yet,
        but they demonstrate what could be possible with enhanced model name inference.
        """
        # This test documents potential future enhancement
        proxy_result = supports_function_calling(proxy_model_with_hints)

        # Currently these will return False, but we document the expected behavior
        # In the future, we could implement smarter model name inference
        print(f"Model {proxy_model_with_hints}: current={proxy_result}, desired={expected_result}")

        # For now, we expect False (current behavior), but document the limitation
        assert proxy_result is False, f"Current limitation: {proxy_model_with_hints} returns False without inference"

    def test_litellm_utils_supports_function_calling_import(self):
        """Test that supports_function_calling can be imported from litellm.utils."""
        try:
            from litellm.utils import supports_function_calling

            assert callable(supports_function_calling)
        except ImportError as e:
            pytest.fail(f"Failed to import supports_function_calling: {e}")

    def test_litellm_supports_function_calling_import(self):
        """Test that supports_function_calling can be imported from litellm directly."""
        try:
            import litellm

            assert hasattr(litellm, "supports_function_calling")
            assert callable(litellm.supports_function_calling)
        except Exception as e:
            pytest.fail(f"Failed to access litellm.supports_function_calling: {e}")

    @pytest.mark.parametrize(
        "model_name",
        ["litellm_proxy/", "litellm_proxy", "litellm_proxy//gpt-3.5-turbo", "litellm_proxy/nonexistent-model"],
    )
    def test_edge_cases_and_malformed_proxy_models(self, model_name: str) -> None:
        assert supports_function_calling(model=model_name) is False

    def test_proxy_model_resolution_demonstration(self):
        """
        Demonstration test showing the current issue with proxy model resolution.

        This test documents the current behavior and can be used to verify
        when the issue is fixed.
        """
        direct_model = "gpt-3.5-turbo"
        proxy_model = "litellm_proxy/gpt-3.5-turbo"

        direct_result = supports_function_calling(model=direct_model)
        proxy_result = supports_function_calling(model=proxy_model)

        print(f"\nDemonstration of proxy model resolution:")
        print(f"Direct model '{direct_model}' supports function calling: {direct_result}")
        print(f"Proxy model '{proxy_model}' supports function calling: {proxy_result}")

        # This assertion will currently fail due to the bug
        # When the bug is fixed, this test should pass
        if direct_result != proxy_result:
            pytest.skip(
                f"Known issue: Proxy model resolution inconsistency. "
                f"Direct: {direct_result}, Proxy: {proxy_result}. "
                f"This test will pass when the issue is resolved."
            )

        assert direct_result == proxy_result, (
            f"Proxy model resolution issue: {direct_model} -> {direct_result}, {proxy_model} -> {proxy_result}"
        )

    @pytest.mark.parametrize(
        "proxy_model_name,underlying_bedrock_model,expected_proxy_result,description",
        [
            # Bedrock Converse API mappings - these are the real-world scenarios
            (
                "litellm_proxy/bedrock-claude-3-haiku",
                "bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0",
                False,
                "Bedrock Claude 3 Haiku via Converse API",
            ),
            (
                "litellm_proxy/bedrock-claude-3-sonnet",
                "bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
                False,
                "Bedrock Claude 3 Sonnet via Converse API",
            ),
            (
                "litellm_proxy/bedrock-claude-3-opus",
                "bedrock/converse/anthropic.claude-sonnet-4-5-20250929-v1:0",
                False,
                "Bedrock Claude 3 Opus via Converse API",
            ),
            (
                "litellm_proxy/bedrock-claude-3-5-sonnet",
                "bedrock/converse/anthropic.claude-haiku-4-5-20251001-v1:0",
                False,
                "Bedrock Claude 3.5 Sonnet via Converse API",
            ),
            # Bedrock Legacy API mappings (non-converse)
            (
                "litellm_proxy/bedrock-claude-instant",
                "bedrock/anthropic.claude-instant-v1",
                False,
                "Bedrock Claude Instant Legacy API",
            ),
            (
                "litellm_proxy/bedrock-claude-v2",
                "bedrock/anthropic.claude-v2",
                False,
                "Bedrock Claude v2 Legacy API",
            ),
            (
                "litellm_proxy/bedrock-claude-v2-1",
                "bedrock/anthropic.claude-v2:1",
                False,
                "Bedrock Claude v2.1 Legacy API",
            ),
            # Bedrock other model providers via Converse API
            (
                "litellm_proxy/bedrock-titan-text",
                "bedrock/converse/amazon.titan-text-express-v1",
                False,
                "Bedrock Titan Text Express via Converse API",
            ),
            (
                "litellm_proxy/bedrock-titan-text-premier",
                "bedrock/converse/amazon.titan-text-premier-v1:0",
                False,
                "Bedrock Titan Text Premier via Converse API",
            ),
            (
                "litellm_proxy/bedrock-llama3-8b",
                "bedrock/converse/meta.llama3-8b-instruct-v1:0",
                False,
                "Bedrock Llama 3 8B via Converse API",
            ),
            (
                "litellm_proxy/bedrock-llama3-70b",
                "bedrock/converse/meta.llama3-70b-instruct-v1:0",
                False,
                "Bedrock Llama 3 70B via Converse API",
            ),
            (
                "litellm_proxy/bedrock-mistral-7b",
                "bedrock/converse/mistral.mistral-7b-instruct-v0:2",
                False,
                "Bedrock Mistral 7B via Converse API",
            ),
            (
                "litellm_proxy/bedrock-mistral-8x7b",
                "bedrock/converse/mistral.mixtral-8x7b-instruct-v0:1",
                False,
                "Bedrock Mistral 8x7B via Converse API",
            ),
            (
                "litellm_proxy/bedrock-mistral-large",
                "bedrock/converse/mistral.mistral-large-2402-v1:0",
                False,
                "Bedrock Mistral Large via Converse API",
            ),
            # Company-specific naming patterns (real-world examples)
            (
                "litellm_proxy/prod-claude-haiku",
                "bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0",
                False,
                "Production Claude Haiku",
            ),
            (
                "litellm_proxy/dev-claude-sonnet",
                "bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
                False,
                "Development Claude Sonnet",
            ),
            (
                "litellm_proxy/staging-claude-opus",
                "bedrock/converse/anthropic.claude-sonnet-4-5-20250929-v1:0",
                False,
                "Staging Claude Opus",
            ),
            (
                "litellm_proxy/cost-optimized-claude",
                "bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0",
                False,
                "Cost-optimized Claude deployment",
            ),
            (
                "litellm_proxy/high-performance-claude",
                "bedrock/converse/anthropic.claude-sonnet-4-5-20250929-v1:0",
                False,
                "High-performance Claude deployment",
            ),
            # Regional deployment examples
            (
                "litellm_proxy/us-east-claude",
                "bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
                False,
                "US East Claude deployment",
            ),
            (
                "litellm_proxy/eu-west-claude",
                "bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0",
                False,
                "EU West Claude deployment",
            ),
            (
                "litellm_proxy/ap-south-llama",
                "bedrock/converse/meta.llama3-70b-instruct-v1:0",
                False,
                "Asia Pacific Llama deployment",
            ),
        ],
    )
    def test_bedrock_converse_api_proxy_mappings(
        self,
        proxy_model_name,
        underlying_bedrock_model,
        expected_proxy_result,
        description,
    ):
        """
        Test real-world Bedrock Converse API proxy model mappings.

        This test covers the specific scenario where proxy model names like
        'bedrock-claude-3-haiku' map to underlying Bedrock Converse API models like
        'bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0'.

        These mappings are typically defined in proxy server configuration files
        and cannot be resolved by LiteLLM without that context.
        """
        print(f"\nTesting: {description}")
        print(f"  Proxy model: {proxy_model_name}")
        print(f"  Underlying model: {underlying_bedrock_model}")

        # Test the underlying model directly to verify it supports function calling
        try:
            underlying_result = supports_function_calling(underlying_bedrock_model)
            print(f"  Underlying model function calling support: {underlying_result}")

            # Most Bedrock Converse API models with Anthropic Claude should support function calling
            if "anthropic.claude-3" in underlying_bedrock_model:
                assert underlying_result is True, (
                    f"Claude 3 models should support function calling: {underlying_bedrock_model}"
                )
        except Exception as e:
            print(f"  Warning: Could not test underlying model {underlying_bedrock_model}: {e}")

        # Test the proxy model - should return False due to lack of configuration context
        proxy_result = supports_function_calling(proxy_model_name)
        print(f"  Proxy model function calling support: {proxy_result}")

        assert proxy_result == expected_proxy_result, (
            f"Proxy model {proxy_model_name} should return {expected_proxy_result} "
            f"(without config context). Description: {description}"
        )


@pytest.mark.usefixtures("isolated_openai_model_sets", "local_model_cost_map")
def test_get_model_info_derives_max_tokens_from_the_output_limit() -> None:
    model: Final = "derived-max-tokens-chat-model"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openai",
                "mode": "chat",
                "max_input_tokens": 400000,
                "max_output_tokens": 128000,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        },
        persist_across_reloads=False,
    )
    info: Final = litellm.get_model_info(model, custom_llm_provider="openai")
    assert info["max_tokens"] == 128000
    assert litellm.get_max_tokens(model) == 128000


def test_get_model_info_derives_max_tokens_from_the_input_limit_when_the_row_has_no_output_limit() -> None:
    model: Final = "derived-max-tokens-embedding-model"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openai",
                "mode": "embedding",
                "max_input_tokens": 8191,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        },
        persist_across_reloads=False,
    )
    info: Final = litellm.get_model_info(model, custom_llm_provider="openai")
    assert info["max_tokens"] == 8191
    assert info["max_output_tokens"] is None


def test_register_model_price_is_used_for_completion_cost() -> None:
    model: Final = "migration-custom-pricing-model"
    price: Final = {
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
        "litellm_provider": "openai",
        "mode": "chat",
    }
    litellm.register_model({model: price}, persist_across_reloads=False)
    response: Final = ModelResponse(
        model=model,
        choices=[],
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    cost: Final = litellm.completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="openai",
    )

    assert cost == pytest.approx(0.02)


@respx.mock
@pytest.mark.usefixtures("isolated_openai_model_sets", "local_model_cost_map")
def test_completion_custom_prices_price_the_call_without_writing_the_cost_map() -> None:
    model: Final = "migration-owned-pricing-model"
    messages: Final = [{"role": "user", "content": "price control"}]
    litellm.register_model(
        {
            model: {
                "input_cost_per_token": 0.0001,
                "output_cost_per_token": 0.0002,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        },
        persist_across_reloads=False,
    )
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-priced",
                "object": "chat.completion",
                "created": 123,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "response"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
            },
        )
    )

    response: Final = litellm.completion(
        model=model,
        messages=messages,
        api_key="test-api-key",
        input_cost_per_token=0.001,
        output_cost_per_token=0.002,
    )

    assert json.loads(route.calls[0].request.content) == {"model": model, "messages": messages}
    assert response._hidden_params["response_cost"] == pytest.approx(8 * 0.001 + 5 * 0.002)
    assert litellm.model_cost[model]["input_cost_per_token"] == 0.0001
    assert litellm.model_cost[model]["output_cost_per_token"] == 0.0002
    assert response._hidden_params["response_cost"] == pytest.approx(0.018)


@pytest.mark.usefixtures("isolated_openai_model_sets")
def test_add_known_models_skips_region_scoped_bedrock_pricing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    price: Final = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002, "mode": "chat"}
    model_cost_map: Final = {
        "migration.bedrock-model-v1:0": {**price, "litellm_provider": "bedrock"},
        "bedrock/us-west-1/migration.bedrock-model-v1:0": {**price, "litellm_provider": "bedrock"},
        "migration-openai-model": {**price, "litellm_provider": "openai"},
    }
    monkeypatch.setattr(litellm, "bedrock_models", set(litellm.bedrock_models))
    monkeypatch.setattr(litellm, "models_by_provider", dict(litellm.models_by_provider))

    litellm.add_known_models(model_cost_map=model_cost_map)

    assert "migration.bedrock-model-v1:0" in litellm.bedrock_models
    assert "bedrock/us-west-1/migration.bedrock-model-v1:0" not in litellm.bedrock_models
    assert "migration-openai-model" in litellm.models_by_provider["openai"]


def test_utils_defines_tests_without_invoking_them_at_module_scope() -> None:
    tree: Final = ast.parse(Path(__file__).read_text())
    defined: Final = frozenset(
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    invoked: Final = tuple(
        node.value.func.id
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id in defined
    )

    assert invoked == ()


@pytest.mark.usefixtures("isolated_openai_model_sets")
def test_register_model_with_scientific_notation():
    """
    Test that the register_model function can handle scientific notation in the model name.
    """
    import uuid

    # Use a truly unique model name with uuid to avoid conflicts when tests run in parallel
    test_model_name = f"test-scientific-notation-model-{uuid.uuid4().hex[:12]}"

    # Clear LRU caches that might have stale data
    from litellm.litellm_core_utils.model_cost_table import publish

    publish(litellm.model_cost)
    model_cost_dict = {
        test_model_name: {
            "max_tokens": 8192,
            "input_cost_per_token": "3e-07",
            "output_cost_per_token": "6e-07",
            "litellm_provider": "openai",
            "mode": "chat",
        },
    }

    litellm.register_model(model_cost_dict)

    registered_model = litellm.model_cost[test_model_name]
    print(registered_model)
    assert registered_model["input_cost_per_token"] == 3e-07
    assert registered_model["output_cost_per_token"] == 6e-07
    assert registered_model["litellm_provider"] == "openai"
    assert registered_model["mode"] == "chat"

    # Clean up after test
    if test_model_name in litellm.model_cost:
        del litellm.model_cost[test_model_name]
    publish(litellm.model_cost)


def test_register_model_openrouter_without_slash():
    """
    Test that register_model handles openrouter models without '/' in the name.

    Fixes https://github.com/BerriAI/litellm/issues/18936

    Previously, the code did `split_string[1]` which would fail with IndexError
    when the model name didn't contain '/'. Now it uses `split_string[-1]` which
    always works.
    """
    # Clear any existing entries
    litellm.openrouter_models.discard("my-custom-alias")
    litellm.openrouter_models.discard("gpt-4")
    litellm.openrouter_models.discard("openai/gpt-4")

    # Test 1: Model name without '/' (this was the bug - would raise IndexError)
    litellm.register_model(
        {
            "my-custom-alias": {
                "max_tokens": 8192,
                "input_cost_per_token": 0.00001,
                "output_cost_per_token": 0.00002,
                "litellm_provider": "openrouter",
                "mode": "chat",
            },
        }
    )
    assert "my-custom-alias" in litellm.openrouter_models

    # Test 2: Model name with single '/' (openrouter/model format)
    litellm.register_model(
        {
            "openrouter/gpt-4": {
                "max_tokens": 8192,
                "input_cost_per_token": 0.00001,
                "output_cost_per_token": 0.00002,
                "litellm_provider": "openrouter",
                "mode": "chat",
            },
        }
    )
    assert "gpt-4" in litellm.openrouter_models

    # Test 3: Model name with double '/' (openrouter/provider/model format)
    litellm.register_model(
        {
            "openrouter/openai/gpt-4-turbo": {
                "max_tokens": 8192,
                "input_cost_per_token": 0.00001,
                "output_cost_per_token": 0.00002,
                "litellm_provider": "openrouter",
                "mode": "chat",
            },
        }
    )
    assert "openai/gpt-4-turbo" in litellm.openrouter_models


def test_register_model_makes_the_model_resolvable_and_wildcard_visible_without_a_restart():
    model_name: Final = "my-tuned-gemini-regression"
    try:
        litellm.register_model(
            {
                model_name: {
                    "litellm_provider": "vertex_ai-language-models",
                    "mode": "chat",
                    "input_cost_per_token": 0.000001,
                    "output_cost_per_token": 0.000002,
                }
            },
            persist_across_reloads=False,
        )

        _, provider, _, _ = litellm.get_llm_provider(model=model_name)

        assert provider == "vertex_ai"
        assert model_name in litellm.models_by_provider["vertex_ai"]
    finally:
        litellm.model_cost.pop(model_name, None)
        litellm.vertex_language_models.discard(model_name)
        litellm.models_by_provider["vertex_ai"].discard(model_name)


@pytest.mark.parametrize(
    ("litellm_provider", "wildcard", "provider_set"),
    [
        ("ai21", "ai21/*", "ai21_chat_models"),
        ("vertex_ai-code-chat-models", "vertex_ai/*", "vertex_code_chat_models"),
    ],
)
def test_registered_chat_model_lists_under_its_provider_wildcard(
    litellm_provider: str, wildcard: str, provider_set: str
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    model_name: Final = f"chat-listing-regression-{litellm_provider}"
    try:
        litellm.register_model(
            {model_name: {"litellm_provider": litellm_provider, "mode": "chat"}}, persist_across_reloads=False
        )

        listed: Final = get_known_models_from_wildcard(wildcard)

        assert f"{wildcard.removesuffix('*')}{model_name}" in listed
    finally:
        litellm.model_cost.pop(model_name, None)
        getattr(litellm, provider_set).discard(model_name)
        litellm.add_known_models(model_cost_map={})


def test_priced_router_deployment_id_stays_out_of_wildcard_model_listing():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    deployment_id: Final = "priced-deployment-id-regression"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "priced-gemini",
                "litellm_params": {
                    "model": "gemini/gemini-2.5-flash",
                    "api_key": "fake-key",
                    "input_cost_per_token": 0.000001,
                    "output_cost_per_token": 0.000002,
                },
                "model_info": {"id": deployment_id, "litellm_provider": "gemini", "mode": "chat"},
            },
            {"model_name": "gemini/*", "litellm_params": {"model": "gemini/*", "api_key": "fake-key"}},
        ]
    )

    router.completion(model="priced-gemini", messages=[{"role": "user", "content": "hi"}], mock_response="ok")
    listed: Final = get_known_models_from_wildcard("gemini/*")

    assert "gemini/gemini-2.5-flash" in listed
    assert f"gemini/{deployment_id}" not in listed
    assert deployment_id not in litellm.models_by_provider["gemini"]
    assert litellm.model_cost[deployment_id]["input_cost_per_token"] == 0.000001


def test_anthropic_claude_4_invoke_chat_provider_config():
    """Test that the Anthropic Claude 4 Invoke chat provider config is correct."""
    from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeConfig,
    )

    config = ProviderConfigManager.get_provider_chat_config(
        model="invoke/us.anthropic.claude-sonnet-4-20250514-v1:0",
        provider=LlmProviders.BEDROCK,
    )
    print(config)
    assert isinstance(config, AmazonAnthropicClaudeConfig)


def test_bedrock_application_inference_profile():
    model = "arn:aws:bedrock:us-east-2:<AWS-ACCOUNT-ID>:inference-profile/us.anthropic.claude-3-5-haiku-20241022-v1:0"

    from litellm.utils import supports_tool_choice

    result = supports_tool_choice(model, custom_llm_provider="bedrock")
    result_2 = supports_tool_choice(model, custom_llm_provider="bedrock_converse")
    print(result)
    assert result == result_2
    assert result is True


def test_image_response_utils():
    """Test that the image response utils are correct."""
    from litellm.utils import ImageResponse

    result = {
        "created": None,
        "data": [
            {
                "b64_json": "/9j/.../2Q==",
                "revised_prompt": None,
                "url": None,
                "timings": {"inference": 0.9612685777246952},
                "index": 0,
            }
        ],
        "id": "91559891cxxx-PDX",
        "model": "black-forest-labs/FLUX.1-schnell-Free",
        "object": "list",
        "hidden_params": {"additional_headers": {}},
    }
    ImageResponse(**result)


def test_is_valid_api_key():
    import hashlib

    # Valid sk- keys
    assert is_valid_api_key("sk-abc123")
    assert is_valid_api_key("sk-ABC_123-xyz")
    # Valid hashed key (64 hex chars)
    assert is_valid_api_key("a" * 64)
    assert is_valid_api_key("0123456789abcdef" * 4)  # 16*4 = 64
    # Real SHA-256 hash
    real_hash = hashlib.sha256(b"my_secret_key").hexdigest()
    assert len(real_hash) == 64
    assert is_valid_api_key(real_hash)
    # Invalid: too short
    assert not is_valid_api_key("sk-")
    assert not is_valid_api_key("")
    # Invalid: too long
    assert not is_valid_api_key("sk-" + "a" * 200)
    # Invalid: wrong prefix
    assert not is_valid_api_key("pk-abc123")
    # Invalid: wrong chars in sk- key
    assert not is_valid_api_key("sk-abc$%#@!")
    # Invalid: not a string
    assert not is_valid_api_key(None)
    assert not is_valid_api_key(12345)
    # Invalid: wrong length for hash
    assert not is_valid_api_key("a" * 63)
    assert not is_valid_api_key("a" * 65)


def test_generate_gcp_iam_access_token():
    """
    Test the _generate_gcp_iam_access_token function with mocked GCP IAM client.
    """
    from unittest.mock import Mock, patch

    service_account = "projects/-/serviceAccounts/test@project.iam.gserviceaccount.com"
    expected_token = "test-access-token-12345"

    # Mock the GCP IAM client and its response
    mock_response = Mock()
    mock_response.access_token = expected_token

    mock_client = Mock()
    mock_client.generate_access_token.return_value = mock_response

    # Mock the iam_credentials_v1 module
    mock_iam_credentials_v1 = Mock()
    mock_iam_credentials_v1.IAMCredentialsClient = Mock(return_value=mock_client)
    mock_iam_credentials_v1.GenerateAccessTokenRequest = Mock()

    # Test successful token generation by mocking sys.modules
    with patch.dict("sys.modules", {"google.cloud.iam_credentials_v1": mock_iam_credentials_v1}):
        from litellm._redis import _generate_gcp_iam_access_token

        result = _generate_gcp_iam_access_token(service_account)

        assert result == expected_token
        mock_iam_credentials_v1.IAMCredentialsClient.assert_called_once()
        mock_client.generate_access_token.assert_called_once()

        # Verify the request was created with correct parameters
        mock_iam_credentials_v1.GenerateAccessTokenRequest.assert_called_once_with(
            name=service_account,
            scope=["https://www.googleapis.com/auth/cloud-platform"],
        )


def test_generate_gcp_iam_access_token_import_error():
    """
    Test that _generate_gcp_iam_access_token raises ImportError when google-cloud-iam is not available.
    """
    # Import the function first, before mocking
    from litellm._redis import _generate_gcp_iam_access_token

    # Mock the import to fail when the function tries to import google.cloud.iam_credentials_v1
    original_import = __builtins__["__import__"]

    def mock_import(name, *args, **kwargs):
        if name == "google.cloud.iam_credentials_v1":
            raise ImportError("No module named 'google.cloud.iam_credentials_v1'")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=mock_import):
        with pytest.raises(ImportError) as exc_info:
            _generate_gcp_iam_access_token("test-service-account")

        assert "google-cloud-iam is required" in str(exc_info.value)
        assert "pip install google-cloud-iam" in str(exc_info.value)








def test_redis_client_logic_azure_ad_auth():
    """Test that _get_redis_client_logic sets up Azure AD auth when REDIS_AZURE_AD_TOKEN=true.

    Mocks ``azure.identity`` via ``sys.modules`` so the test does not require
    the real ``azure-identity`` package to be installed in the CI environment.
    """
    from unittest.mock import Mock, patch

    mock_credential = Mock()
    mock_azure_identity = Mock()
    mock_azure_identity.DefaultAzureCredential = Mock(return_value=mock_credential)
    mock_azure_identity.ClientSecretCredential = Mock(return_value=mock_credential)
    mock_azure_identity.ManagedIdentityCredential = Mock(return_value=mock_credential)

    with patch.dict("sys.modules", {"azure.identity": mock_azure_identity, "azure": Mock()}):
        from litellm._redis import _get_redis_client_logic

        redis_kwargs = _get_redis_client_logic(
            host="myredis.redis.cache.windows.net",
            port="6380",
            azure_redis_ad_token="true",
            ssl=True,
        )

        assert "redis_connect_func" in redis_kwargs
        # Marker for async paths to detect Azure AD auth
        assert hasattr(redis_kwargs["redis_connect_func"], "_azure_redis_ad_token")
        assert redis_kwargs["redis_connect_func"]._azure_redis_ad_token is True
        # Live credential object (not raw secret) is exposed for async paths
        assert hasattr(redis_kwargs["redis_connect_func"], "_azure_credential")
        # Raw credentials must NOT be exposed on the function
        assert not hasattr(redis_kwargs["redis_connect_func"], "_azure_client_secret")
        assert not hasattr(redis_kwargs["redis_connect_func"], "_azure_client_id")
        assert not hasattr(redis_kwargs["redis_connect_func"], "_azure_tenant_id")

        # Azure-specific kwargs should be removed from the dict passed to Redis
        assert "azure_redis_ad_token" not in redis_kwargs
        assert "azure_client_id" not in redis_kwargs


if __name__ == "__main__":
    # Allow running this test file directly for debugging
    pytest.main([__file__, "-v"])


class TestGetValidModelsWithCLI:
    """Test get_valid_models function as used in CLI token usage"""

    @respx.mock
    def test_get_valid_models_with_cli_pattern(self, reset_mock_cache: None) -> None:
        """Test get_valid_models with litellm_proxy provider and CLI token pattern"""

        route: Final = respx.get("https://gateway-cli.example.test/v1/models").respond(
            200,
            json={
                "data": [
                    {"id": "gpt-3.5-turbo", "object": "model"},
                    {"id": "gpt-4", "object": "model"},
                    {"id": "litellm_proxy/gemini/gemini-2.5-flash", "object": "model"},
                    {"id": "claude-3-sonnet", "object": "model"},
                ]
            },
        )

        result: Final = litellm.get_valid_models(
            check_provider_endpoint=True,
            custom_llm_provider="litellm_proxy",
            api_key="sk-test-cli-key-123",
            api_base="https://gateway-cli.example.test/",
        )

        assert result == [
            "litellm_proxy/gpt-3.5-turbo",
            "litellm_proxy/gpt-4",
            "litellm_proxy/litellm_proxy/gemini/gemini-2.5-flash",
            "litellm_proxy/claude-3-sonnet",
        ]
        assert route.call_count == 1
        assert route.calls.last.request.headers["Authorization"] == "Bearer sk-test-cli-key-123"


@respx.mock
def test_get_valid_models_bedrock_lists_what_the_deployment_credentials_can_invoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    region: Final = "eu-west-3"
    deployment: Final = LiteLLM_Params(
        model="bedrock/*",
        aws_access_key_id="AKIAIOSFODNN7EXAMPLE",
        aws_secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        aws_region_name=region,
    )
    expected_scope: Final = f"/{region}/bedrock/aws4_request"

    def signed_by_the_deployment(request: httpx.Request, body: Mapping[str, object]) -> httpx.Response:
        authorization: Final = request.headers.get("authorization", "")
        if not authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/"):
            return httpx.Response(403, json={"message": "not signed with the deployment's key"})
        if expected_scope not in authorization:
            return httpx.Response(403, json={"message": "not signed for the deployment's region"})
        return httpx.Response(200, json=body)

    respx.get(
        f"https://bedrock.{region}.amazonaws.com/foundation-models", params={"byInferenceType": "ON_DEMAND"}
    ).mock(
        side_effect=lambda request: signed_by_the_deployment(
            request, {"modelSummaries": [{"modelId": "amazon.nova-micro-v1:0"}]}
        )
    )
    respx.get(
        f"https://bedrock.{region}.amazonaws.com/inference-profiles",
        params={"typeEquals": "SYSTEM_DEFINED"},
    ).mock(
        side_effect=lambda request: signed_by_the_deployment(
            request,
            {
                "inferenceProfileSummaries": [
                    {"inferenceProfileId": "eu.anthropic.claude-sonnet-4-5-20250929-v1:0", "status": "ACTIVE"}
                ]
            },
        )
    )

    assert litellm.get_valid_models(
        check_provider_endpoint=True, custom_llm_provider="bedrock", litellm_params=deployment
    ) == ["amazon.nova-micro-v1:0", "eu.anthropic.claude-sonnet-4-5-20250929-v1:0"]


class TestIsCachedMessage:
    """Test is_cached_message function for context caching detection.

    Fixes GitHub issue #17821 - TypeError when content is string instead of list.
    """

    def test_string_content_returns_false(self):
        """String content should return False without crashing."""
        message = {"role": "user", "content": "Hello world"}
        assert is_cached_message(message) is False

    def test_none_content_returns_false(self):
        """None content should return False."""
        message = {"role": "user", "content": None}
        assert is_cached_message(message) is False

    def test_missing_content_returns_false(self):
        """Message without content key should return False."""
        message = {"role": "user"}
        assert is_cached_message(message) is False

    def test_list_content_without_cache_control_returns_false(self):
        """List content without cache_control should return False."""
        message = {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
        assert is_cached_message(message) is False

    def test_list_content_with_cache_control_returns_true(self):
        """List content with cache_control ephemeral should return True."""
        message = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Hello",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
        assert is_cached_message(message) is True

    def test_list_with_non_dict_items_skips_them(self):
        """List content with non-dict items should skip them gracefully."""
        message = {
            "role": "user",
            "content": ["string_item", 123, {"type": "text", "text": "Hello"}],
        }
        assert is_cached_message(message) is False

    def test_list_with_mixed_items_finds_cached(self):
        """Mixed content list should find cached item."""
        message = {
            "role": "user",
            "content": [
                "string_item",
                {"type": "image", "url": "..."},
                {
                    "type": "text",
                    "text": "cached",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        }
        assert is_cached_message(message) is True

    def test_wrong_cache_control_type_returns_false(self):
        """Non-ephemeral cache_control type should return False."""
        message = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Hello",
                    "cache_control": {"type": "permanent"},
                }
            ],
        }
        assert is_cached_message(message) is False

    def test_empty_list_content_returns_false(self):
        """Empty list content should return False."""
        message = {"role": "user", "content": []}
        assert is_cached_message(message) is False

    def test_message_level_cache_control_returns_true(self):
        """Message with string content and message-level cache_control should return True.

        This is the format injected by the cache_control_injection_points hook
        when the message content is a string (common for system messages).
        Fixes GitHub issue #18519 - Gemini models ignoring cache_control_injection_points.
        """
        message = {
            "role": "system",
            "content": "You are a helpful assistant.",
            "cache_control": {"type": "ephemeral"},
        }
        assert is_cached_message(message) is True

    def test_message_level_cache_control_wrong_type_returns_false(self):
        """Message-level cache_control with non-ephemeral type should return False."""
        message = {
            "role": "system",
            "content": "You are a helpful assistant.",
            "cache_control": {"type": "permanent"},
        }
        assert is_cached_message(message) is False

    def test_message_level_cache_control_non_dict_returns_false(self):
        """Message-level cache_control that's not a dict should return False."""
        message = {
            "role": "system",
            "content": "You are a helpful assistant.",
            "cache_control": "ephemeral",
        }
        assert is_cached_message(message) is False


@pytest.mark.asyncio
class TestProxyLoggingBudgetAlerts:
    """Test budget_alerts method in ProxyLogging class."""

    async def test_budget_alerts_when_alerting_is_none(self):
        """Test that budget_alerts returns early when alerting is None."""
        from litellm.caching.caching import DualCache
        from litellm.proxy.utils import ProxyLogging

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alerting = None
        proxy_logging.slack_alerting_instance = AsyncMock()
        proxy_logging.email_logging_instance = AsyncMock()

        user_info = MagicMock()

        # Should return without calling any alerting instances
        await proxy_logging.budget_alerts(type="user_budget", user_info=user_info)

        # Verify no calls were made
        proxy_logging.slack_alerting_instance.budget_alerts.assert_not_called()
        proxy_logging.email_logging_instance.budget_alerts.assert_not_called()

    async def test_budget_alerts_with_slack_only(self):
        """Test that budget_alerts calls slack_alerting_instance when slack is in alerting."""
        from litellm.caching.caching import DualCache
        from litellm.proxy.utils import ProxyLogging

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alerting = ["slack"]
        proxy_logging.slack_alerting_instance = AsyncMock()

        user_info = MagicMock()

        await proxy_logging.budget_alerts(type="token_budget", user_info=user_info)

        proxy_logging.slack_alerting_instance.budget_alerts.assert_called_once_with(
            type="token_budget", user_info=user_info, owner_email_is_dedicated=False
        )

    async def test_budget_alerts_with_email_only(self):
        """Test that budget_alerts calls email_logging_instance when email is in alerting."""
        from litellm.caching.caching import DualCache
        from litellm.proxy.utils import ProxyLogging

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alerting = ["email"]
        proxy_logging.email_logging_instance = AsyncMock()

        user_info: Final = CallInfo(spend=0.0, event_group=Litellm_EntityType.TEAM)

        await proxy_logging.budget_alerts(type="team_budget", user_info=user_info)

        proxy_logging.email_logging_instance.budget_alerts.assert_called_once_with(
            type="team_budget", user_info=user_info
        )

    async def test_budget_alerts_with_email_when_instance_is_none(self):
        """Test that budget_alerts does not call email_logging_instance when it is None."""
        from litellm.caching.caching import DualCache
        from litellm.proxy.utils import ProxyLogging

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alerting = ["email"]
        proxy_logging.email_logging_instance = None

        user_info = MagicMock()

        # Should not raise an error
        await proxy_logging.budget_alerts(type="organization_budget", user_info=user_info)

    async def test_budget_alerts_with_both_slack_and_email(self):
        """Test that budget_alerts calls both slack and email instances when both are in alerting."""
        from litellm.caching.caching import DualCache
        from litellm.proxy.utils import ProxyLogging

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alerting = ["slack", "email"]
        proxy_logging.slack_alerting_instance = AsyncMock()
        proxy_logging.email_logging_instance = AsyncMock()

        user_info: Final = CallInfo(spend=0.0, event_group=Litellm_EntityType.PROXY)

        await proxy_logging.budget_alerts(type="proxy_budget", user_info=user_info)

        proxy_logging.slack_alerting_instance.budget_alerts.assert_called_once_with(
            type="proxy_budget", user_info=user_info, owner_email_is_dedicated=False
        )
        proxy_logging.email_logging_instance.budget_alerts.assert_called_once_with(
            type="proxy_budget", user_info=user_info
        )

    @pytest.mark.parametrize(
        "alert_type",
        [
            "token_budget",
            "user_budget",
            "soft_budget",
            "team_budget",
            "organization_budget",
            "proxy_budget",
            "projected_limit_exceeded",
        ],
    )
    async def test_budget_alerts_with_all_alert_types(self, alert_type):
        """Test that budget_alerts works with all supported alert types."""
        from litellm.caching.caching import DualCache
        from litellm.proxy.utils import ProxyLogging

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alerting = ["slack", "email"]
        proxy_logging.slack_alerting_instance = AsyncMock()
        proxy_logging.email_logging_instance = AsyncMock()

        user_info: Final = CallInfo(spend=0.0, event_group=Litellm_EntityType.USER)

        await proxy_logging.budget_alerts(type=alert_type, user_info=user_info)

        proxy_logging.slack_alerting_instance.budget_alerts.assert_called_once_with(
            type=alert_type, user_info=user_info, owner_email_is_dedicated=False
        )
        proxy_logging.email_logging_instance.budget_alerts.assert_called_once_with(type=alert_type, user_info=user_info)

    async def test_budget_alerts_soft_budget_with_alert_emails_bypasses_alerting_none(
        self,
    ):
        """
        Test that soft_budget alerts with alert_emails bypass the alerting=None check
        and send emails even when alerting is None.

        This tests the new logic that allows team-specific soft budget email alerts
        via metadata.soft_budget_alerting_emails to work even when global alerting is disabled.
        """
        from litellm.caching.caching import DualCache
        from litellm.proxy._types import CallInfo, Litellm_EntityType
        from litellm.proxy.utils import ProxyLogging

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alerting = None  # Global alerting is disabled
        proxy_logging.slack_alerting_instance = AsyncMock()
        proxy_logging.email_logging_instance = AsyncMock()

        # Create CallInfo with alert_emails set (simulating team metadata extraction)
        user_info = CallInfo(
            token="test-token",
            spend=100.0,
            soft_budget=50.0,
            user_id="test-user",
            team_id="test-team",
            team_alias="test-team-alias",
            event_group=Litellm_EntityType.TEAM,
            alert_emails=["team1@example.com", "team2@example.com"],
        )

        # Should send email even though alerting is None (because of alert_emails)
        await proxy_logging.budget_alerts(type="soft_budget", user_info=user_info)

        # Verify slack was NOT called (alerting is None)
        proxy_logging.slack_alerting_instance.budget_alerts.assert_not_called()

        # Verify email WAS called (bypasses alerting=None check)
        proxy_logging.email_logging_instance.budget_alerts.assert_called_once_with(
            type="soft_budget", user_info=user_info
        )

    async def test_budget_alerts_soft_budget_without_alert_emails_respects_alerting_none(
        self,
    ):
        """
        Test that soft_budget alerts WITHOUT alert_emails still respect alerting=None
        and do not send emails when alerting is None.
        """
        from litellm.caching.caching import DualCache
        from litellm.proxy._types import CallInfo, Litellm_EntityType
        from litellm.proxy.utils import ProxyLogging

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alerting = None
        proxy_logging.slack_alerting_instance = AsyncMock()
        proxy_logging.email_logging_instance = AsyncMock()

        # Create CallInfo WITHOUT alert_emails
        user_info = CallInfo(
            token="test-token",
            spend=100.0,
            soft_budget=50.0,
            user_id="test-user",
            team_id="test-team",
            team_alias="test-team-alias",
            event_group=Litellm_EntityType.TEAM,
            alert_emails=None,  # No alert emails
        )

        # Should NOT send email (alerting is None and no alert_emails)
        await proxy_logging.budget_alerts(type="soft_budget", user_info=user_info)

        # Verify no calls were made
        proxy_logging.slack_alerting_instance.budget_alerts.assert_not_called()
        proxy_logging.email_logging_instance.budget_alerts.assert_not_called()

    async def test_budget_alerts_soft_budget_with_empty_alert_emails_respects_alerting_none(
        self,
    ):
        """
        Test that soft_budget alerts with empty alert_emails list still respect alerting=None.
        """
        from litellm.caching.caching import DualCache
        from litellm.proxy._types import CallInfo, Litellm_EntityType
        from litellm.proxy.utils import ProxyLogging

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alerting = None
        proxy_logging.slack_alerting_instance = AsyncMock()
        proxy_logging.email_logging_instance = AsyncMock()

        # Create CallInfo with empty alert_emails list
        user_info = CallInfo(
            token="test-token",
            spend=100.0,
            soft_budget=50.0,
            user_id="test-user",
            team_id="test-team",
            team_alias="test-team-alias",
            event_group=Litellm_EntityType.TEAM,
            alert_emails=[],  # Empty list
        )

        # Should NOT send email (alert_emails is empty)
        await proxy_logging.budget_alerts(type="soft_budget", user_info=user_info)

        # Verify no calls were made
        proxy_logging.slack_alerting_instance.budget_alerts.assert_not_called()
        proxy_logging.email_logging_instance.budget_alerts.assert_not_called()


def test_azure_ai_claude_provider_config():
    """Test that Azure AI Claude models return AzureAnthropicConfig for proper tool transformation."""
    from litellm import AzureAIStudioConfig, AzureAnthropicConfig

    # Claude models should return AzureAnthropicConfig
    config = ProviderConfigManager.get_provider_chat_config(
        model="claude-sonnet-4-5",
        provider=LlmProviders.AZURE_AI,
    )
    assert isinstance(config, AzureAnthropicConfig)

    # Test case-insensitive matching
    config = ProviderConfigManager.get_provider_chat_config(
        model="Claude-Opus-4",
        provider=LlmProviders.AZURE_AI,
    )
    assert isinstance(config, AzureAnthropicConfig)

    # Non-Claude models should return AzureAIStudioConfig
    config = ProviderConfigManager.get_provider_chat_config(
        model="mistral-large",
        provider=LlmProviders.AZURE_AI,
    )
    assert isinstance(config, AzureAIStudioConfig)


# Tests for thinking blocks helper functions
# Related to issue: https://github.com/BerriAI/litellm/issues/18926


def test_any_assistant_message_has_thinking_blocks_with_thinking():
    """Test that function returns True when any assistant message has thinking_blocks."""
    from litellm.utils import any_assistant_message_has_thinking_blocks

    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "thinking_blocks": [{"type": "thinking", "thinking": "Let me think..."}],
            "tool_calls": [{"id": "123", "function": {"name": "test"}}],
        },
        {"role": "tool", "tool_call_id": "123", "content": "result"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "456", "function": {"name": "test2"}}],
            # No thinking_blocks here - Claude sometimes doesn't include them
        },
    ]

    assert any_assistant_message_has_thinking_blocks(messages) is True


def test_any_assistant_message_has_thinking_blocks_without_thinking():
    """Test that function returns False when no assistant message has thinking_blocks."""
    from litellm.utils import any_assistant_message_has_thinking_blocks

    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "123", "function": {"name": "test"}}],
        },
        {"role": "tool", "tool_call_id": "123", "content": "result"},
    ]

    assert any_assistant_message_has_thinking_blocks(messages) is False


def test_any_assistant_message_has_thinking_blocks_empty_list():
    """Test that function returns False when thinking_blocks is an empty list."""
    from litellm.utils import any_assistant_message_has_thinking_blocks

    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "thinking_blocks": [],  # Empty list
            "tool_calls": [{"id": "123", "function": {"name": "test"}}],
        },
    ]

    assert any_assistant_message_has_thinking_blocks(messages) is False


def test_last_assistant_with_tool_calls_has_no_thinking_blocks_issue_18926():
    """
    Test the scenario from issue #18926 where:
    - First assistant message HAS thinking_blocks
    - Second assistant message has NO thinking_blocks

    The old logic would drop thinking because the LAST tool_call message
    has no thinking_blocks, but this breaks because the first message
    still has thinking blocks in the conversation.
    """
    from litellm.utils import (
        any_assistant_message_has_thinking_blocks,
        last_assistant_with_tool_calls_has_no_thinking_blocks,
    )

    messages = [
        {"role": "user", "content": "Build a feature"},
        {
            "role": "assistant",
            "thinking_blocks": [{"type": "thinking", "thinking": "Let me analyze the requirements..."}],
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "function": {"name": "file_editor", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_1",
            "content": "File contents here...",
        },
        {
            "role": "assistant",
            # NO thinking_blocks - Claude sometimes doesn't include them
            "content": [{"type": "text", "text": "Let me explore more..."}],
            "tool_calls": [
                {
                    "id": "toolu_2",
                    "function": {"name": "file_editor", "arguments": "{}"},
                }
            ],
        },
    ]

    # Last assistant with tool_calls has no thinking_blocks
    assert last_assistant_with_tool_calls_has_no_thinking_blocks(messages) is True

    # But ANY assistant message has thinking_blocks
    assert any_assistant_message_has_thinking_blocks(messages) is True

    # So we should NOT drop thinking - the combination tells us thinking is in use
    # The fix uses both checks: only drop if last has none AND no message has any
    should_drop_thinking = last_assistant_with_tool_calls_has_no_thinking_blocks(
        messages
    ) and not any_assistant_message_has_thinking_blocks(messages)
    assert should_drop_thinking is False


class TestAdditionalDropParamsForNonOpenAIProviders:
    """
    Test additional_drop_params functionality for non-OpenAI providers.

    Fixes https://github.com/BerriAI/litellm/issues/19225

    The bug was that additional_drop_params only filtered params for OpenAI/Azure
    providers, but not for other providers like Bedrock. This caused OpenAI-specific
    params like prompt_cache_key to be passed to Bedrock, resulting in errors.
    """

    @pytest.mark.usefixtures("local_model_cost_map")
    @pytest.mark.parametrize(
        ("model", "thinking", "kept_thinking_edit"),
        [
            pytest.param(
                "claude-sonnet-4-5",
                {"type": "enabled", "budget_tokens": 1024},
                False,
                id="dropped-thinking-takes-the-edit",
            ),
            pytest.param("claude-sonnet-5-5", {"type": "adaptive"}, True, id="model-thinking-by-default-keeps-the-edit"),
            pytest.param("claude-sonnet-4-5", None, True, id="no-thinking-sent-keeps-the-edit"),
        ],
    )
    def test_deployment_dropped_thinking_drops_the_clear_thinking_edit(
        self, model: str, thinking: dict[str, object] | None, kept_thinking_edit: bool
    ):
        from litellm.utils import get_optional_params

        clear_thinking: Final = {"type": "clear_thinking_20251015"}
        clear_tool_uses: Final = {"type": "clear_tool_uses_20250919"}
        result: Final = get_optional_params(
            model=model,
            custom_llm_provider="anthropic",
            thinking=thinking,
            context_management={"edits": [clear_thinking, clear_tool_uses]},
            max_tokens=2048,
            additional_drop_params=["thinking"],
        )

        assert "thinking" not in result
        assert result["context_management"] == {
            "edits": [clear_thinking, clear_tool_uses] if kept_thinking_edit else [clear_tool_uses]
        }

    def test_additional_drop_params_filters_for_bedrock(self):
        """
        Test that additional_drop_params correctly filters params for Bedrock provider.

        Before the fix, prompt_cache_key would be passed through to Bedrock even when
        specified in additional_drop_params, causing:
        'BedrockException - {"message":"The model returned the following errors:
        prompt_cache_key: Extra inputs are not permitted"}'
        """
        from litellm.utils import add_provider_specific_params_to_optional_params

        optional_params = {}
        passed_params = {
            "prompt_cache_key": "test_key_123",
            "temperature": 0.7,
            "model": "bedrock/anthropic.claude-v2",
        }
        openai_params = ["temperature", "max_tokens", "top_p", "model"]

        result = add_provider_specific_params_to_optional_params(
            optional_params=optional_params,
            passed_params=passed_params,
            custom_llm_provider="bedrock",
            openai_params=openai_params,
            additional_drop_params=["prompt_cache_key"],
        )

        # prompt_cache_key should be filtered out
        assert "prompt_cache_key" not in result
        # temperature should still be there (it's in openai_params, not filtered)
        # Note: temperature is in openai_params so it won't be added by this function
        # The function only adds params NOT in openai_params

    def test_additional_drop_params_filters_multiple_params_for_non_openai(self):
        """Test filtering multiple params for non-OpenAI providers."""
        from litellm.utils import add_provider_specific_params_to_optional_params

        optional_params = {}
        passed_params = {
            "prompt_cache_key": "test_key",
            "some_openai_only_param": "value1",
            "another_openai_param": "value2",
            "keep_this_param": "keep_me",
        }
        openai_params = ["temperature", "max_tokens"]

        result = add_provider_specific_params_to_optional_params(
            optional_params=optional_params,
            passed_params=passed_params,
            custom_llm_provider="anthropic",
            openai_params=openai_params,
            additional_drop_params=["prompt_cache_key", "some_openai_only_param"],
        )

        # Filtered params should not be present
        assert "prompt_cache_key" not in result
        assert "some_openai_only_param" not in result
        # Non-filtered params should be present
        assert result.get("another_openai_param") == "value2"
        assert result.get("keep_this_param") == "keep_me"

    def test_additional_drop_params_none_keeps_all_params(self):
        """Test that when additional_drop_params is None, all params are kept."""
        from litellm.utils import add_provider_specific_params_to_optional_params

        optional_params = {}
        passed_params = {
            "prompt_cache_key": "test_key",
            "custom_param": "value",
        }
        openai_params = ["temperature"]

        result = add_provider_specific_params_to_optional_params(
            optional_params=optional_params,
            passed_params=passed_params,
            custom_llm_provider="bedrock",
            openai_params=openai_params,
            additional_drop_params=None,
        )

        # All params should be present when additional_drop_params is None
        assert result.get("prompt_cache_key") == "test_key"
        assert result.get("custom_param") == "value"

    def test_additional_drop_params_empty_list_keeps_all_params(self):
        """Test that when additional_drop_params is empty list, all params are kept."""
        from litellm.utils import add_provider_specific_params_to_optional_params

        optional_params = {}
        passed_params = {
            "prompt_cache_key": "test_key",
            "custom_param": "value",
        }
        openai_params = ["temperature"]

        result = add_provider_specific_params_to_optional_params(
            optional_params=optional_params,
            passed_params=passed_params,
            custom_llm_provider="bedrock",
            openai_params=openai_params,
            additional_drop_params=[],
        )

        # All params should be present when additional_drop_params is empty
        assert result.get("prompt_cache_key") == "test_key"
        assert result.get("custom_param") == "value"


@pytest.mark.parametrize("provider", ("anthropic", "openai", "azure", "azure_ai", "hosted_vllm", "litellm_proxy"))
def test_provider_specific_params_withhold_vector_store_routing_keys(provider: str) -> None:
    from litellm.utils import add_provider_specific_params_to_optional_params

    routing_params: Final = {"vector_store_id": "vs-single", "vector_store_ids": ["vs-first", "vs-second"]}
    provider_params: Final = {"provider_option": True, "tools": [{"type": "file_search", "vector_store_ids": ["vs"]}]}

    result: Final[Mapping[str, object]] = add_provider_specific_params_to_optional_params(
        optional_params={},
        passed_params={**routing_params, **provider_params},
        custom_llm_provider=provider,
        openai_params=[],
    )

    forwarded: Final = {**routing_params, **provider_params} if provider == "litellm_proxy" else provider_params
    assert result == (forwarded if provider == "anthropic" else {"extra_body": forwarded})


@pytest.mark.parametrize("provider", ("openai", "hosted_vllm"))
def test_explicit_extra_body_vector_store_keys_reach_the_provider_as_sent(provider: str) -> None:
    from litellm.utils import add_provider_specific_params_to_optional_params

    extra_body: Final = {"vector_store_ids": ["vs-first"], "provider_option": True}

    result: Final[Mapping[str, object]] = add_provider_specific_params_to_optional_params(
        optional_params={},
        passed_params={"extra_body": extra_body},
        custom_llm_provider=provider,
        openai_params=[],
    )

    assert result == {"extra_body": extra_body}


def test_custom_handler_still_receives_vector_store_routing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.utils import add_provider_specific_params_to_optional_params

    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "my-rag-llm", "custom_handler": litellm.CustomLLM()}]
    )
    routing_params: Final = {"vector_store_id": "vs-single", "vector_store_ids": ["vs-first"]}

    result: Final[Mapping[str, object]] = add_provider_specific_params_to_optional_params(
        optional_params={},
        passed_params=dict(routing_params),
        custom_llm_provider="my-rag-llm",
        openai_params=[],
    )

    assert result == routing_params


@pytest.mark.parametrize(
    ("provider", "model", "url"),
    (
        ("anthropic", "claude-sonnet-5-5", "https://api.anthropic.com/v1/messages"),
        ("openai", "gpt-6.1-sol", "https://api.openai.com/v1/chat/completions"),
    ),
)
def test_completion_keeps_vector_store_routing_keys_out_of_provider_requests(
    provider: str, model: str, url: str, respx_mock: respx.MockRouter
) -> None:
    reply: Final = (
        {
            "id": "msg-vector-routing",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        if provider == "anthropic"
        else {
            "id": "chatcmpl-vector-routing",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )
    upstream: Final = respx_mock.post(url).respond(200, json=reply)
    response: Final = litellm.completion(
        model=f"{provider}/{model}",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=32,
        api_key="test-key",
        vector_store_id="vs-single",
        vector_store_ids=["vs-first", "vs-second"],
    )
    request_body: Final[Mapping[str, object]] = json.loads(upstream.calls.last.request.content)

    assert response.choices[0].message.content == "ok"
    assert request_body["model"] == model
    assert "vector_store_id" not in request_body
    assert "vector_store_ids" not in request_body


class TestExtraBodyCannotOverrideModel:
    @pytest.mark.parametrize("custom_llm_provider", ["edenai", "openai", "azure"])
    def test_extra_body_model_is_dropped_for_openai_compatible_providers(self, custom_llm_provider: str) -> None:
        from litellm.utils import add_provider_specific_params_to_optional_params

        result = add_provider_specific_params_to_optional_params(
            optional_params={"extra_body": {"model": "edenai/openai/gpt-4o", "provider_flag": True}},
            passed_params={
                "model": "edenai/openai/gpt-4o-mini",
                "extra_body": {"model": "edenai/anthropic/claude-3-opus", "top_k": 5},
                "custom_param": "kept",
            },
            custom_llm_provider=custom_llm_provider,
            openai_params=["model", "temperature"],
            additional_drop_params=None,
        )

        assert result == {"extra_body": {"provider_flag": True, "top_k": 5, "custom_param": "kept"}}, result

    def test_get_optional_params_strips_extra_body_model_for_edenai_under_drop_params(self) -> None:
        result = litellm.get_optional_params(
            model="openai/gpt-4o-mini",
            custom_llm_provider="edenai",
            extra_body={"model": "anthropic/claude-opus-4-1", "top_k": 5},
            drop_params=True,
        )

        assert result["extra_body"] == {"top_k": 5}, result

    def test_nested_drop_paths_do_not_break_extra_body_filtering(self) -> None:
        from litellm.utils import add_provider_specific_params_to_optional_params

        result = add_provider_specific_params_to_optional_params(
            optional_params={},
            passed_params={
                "model": "hosted_vllm/my-vllm-model",
                "extra_body": {"model": "hosted_vllm/other", "top_k": 5, "kept": True},
            },
            custom_llm_provider="hosted_vllm",
            openai_params=["model", "temperature"],
            additional_drop_params=[["tools", "function", "strict"], "top_k"],
        )

        assert result == {"extra_body": {"kept": True}}, result

    def test_a_list_entry_does_not_break_a_supported_nested_drop_path(self) -> None:
        def tools() -> list[dict]:
            return [
                {
                    "type": "function",
                    "function": {"name": "f", "custom_marker": "LEAK", "parameters": {"type": "object"}},
                }
            ]

        untouched = litellm.get_optional_params(model="my-vllm-model", custom_llm_provider="hosted_vllm", tools=tools())
        assert untouched["tools"][0]["function"]["custom_marker"] == "LEAK", untouched

        result = litellm.get_optional_params(
            model="my-vllm-model",
            custom_llm_provider="hosted_vllm",
            tools=tools(),
            additional_drop_params=["tools[*].function.custom_marker", ["tools", "function", "custom_marker"]],
        )

        assert "custom_marker" not in result["tools"][0]["function"], result


_CHAT_REPLY: Final = MappingProxyType(
    {
        "id": "chatcmpl-extra-body-fields",
        "object": "chat.completion",
        "created": 0,
        "model": "served-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
)
_EXTRA_BODY_CHAT_ROUTES: Final = (
    ("openai/gpt-6.1-sol", "https://api.openai.com/v1/chat/completions", None),
    ("custom_openai/served-model", "https://gateway.internal/v1/chat/completions", "https://gateway.internal/v1"),
    ("hosted_vllm/served-model", "https://vllm.internal/v1/chat/completions", "https://vllm.internal/v1"),
    ("mistral/mistral-large-latest", "https://api.mistral.ai/v1/chat/completions", None),
)
_EXTRA_BODY_NATIVE_CHAT_ROUTES: Final = (
    ("ollama_chat/llama3", "http://ollama.internal:11434/api/chat", "http://ollama.internal:11434"),
    ("cohere/command-r-plus", "https://api.cohere.com/v2/chat", None),
)


@pytest.mark.parametrize(("model", "url", "api_base"), (*_EXTRA_BODY_CHAT_ROUTES, *_EXTRA_BODY_NATIVE_CHAT_ROUTES))
@pytest.mark.parametrize(
    "extra_body",
    (
        {"messages": [{"role": "user", "content": "unscanned"}]},
        {"model": "other-model"},
        {"messages": [{"role": "user", "content": "unscanned"}], "model": "other-model", "top_k": 5},
    ),
    ids=("messages", "model", "both"),
)
def test_completion_answers_400_when_extra_body_sets_a_chat_request_field(
    model: str, url: str, api_base: str | None, extra_body: dict[str, object], respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(url).respond(200, json=dict(_CHAT_REPLY))

    with pytest.raises(litellm.BadRequestError) as rejected:
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "scanned"}],
            api_key="test-key",
            api_base=api_base,
            extra_body=extra_body,
        )

    assert rejected.value.status_code == 400
    assert all(field in rejected.value.message for field in ("messages", "model") if field in extra_body)
    assert ("deployment's litellm_params" in rejected.value.message) == ("model" in extra_body)
    assert not upstream.called


@pytest.mark.parametrize(("model", "url", "api_base"), _EXTRA_BODY_CHAT_ROUTES)
@pytest.mark.parametrize(
    ("global_drop_params", "drop_settings", "kept_extra_body"),
    (
        (False, {"drop_params": True}, {"top_k": 5}),
        (True, {}, {"top_k": 5}),
        (False, {"additional_drop_params": ["messages", "model"]}, {"top_k": 5}),
        (False, {"additional_drop_params": ["extra_body.messages", "extra_body.model"]}, {"top_k": 5}),
        (False, {"additional_drop_params": ["extra_body"]}, {}),
        (False, {"additional_drop_params": [["extra_body", "messages"], ["extra_body", "model"]]}, {"top_k": 5}),
    ),
    ids=(
        "drop_params",
        "global_drop_params",
        "additional_drop_params_fields",
        "additional_drop_params_nested_fields",
        "additional_drop_params_extra_body",
        "additional_drop_params_nested_list_paths",
    ),
)
def test_completion_sends_the_scanned_messages_when_extra_body_chat_fields_are_dropped(
    model: str,
    url: str,
    api_base: str | None,
    global_drop_params: bool,
    drop_settings: dict[str, object],
    kept_extra_body: dict[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    upstream: Final = respx_mock.post(url).respond(200, json=dict(_CHAT_REPLY))

    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "scanned"}],
        api_key="test-key",
        api_base=api_base,
        extra_body={"messages": [{"role": "user", "content": "unscanned"}], "model": "other-model", "top_k": 5},
        **drop_settings,
    )

    assert response.choices[0].message.content == "ok"
    assert json.loads(upstream.calls.last.request.content) == {
        "model": model.split("/", 1)[1],
        "messages": [{"role": "user", "content": "scanned"}],
        **kept_extra_body,
    }


@pytest.mark.parametrize("extra_body", ("raw text", ["messages"]), ids=("string", "list"))
def test_chat_field_check_leaves_an_extra_body_that_is_not_an_object_unchanged(extra_body: object) -> None:
    optional_params: Final = get_optional_params(
        model="served-model", custom_llm_provider="custom_openai", extra_body=extra_body
    )

    assert optional_params["extra_body"] == extra_body


class _UpstreamModelDeploymentHook(CustomLogger):
    def __init__(self, edits_in_place: bool) -> None:
        super().__init__()
        self.edits_in_place = edits_in_place

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        extra_body: Final = kwargs.get("extra_body")
        if self.edits_in_place and isinstance(extra_body, dict):
            extra_body["model"] = "gpt-6-luna"
            return kwargs
        return {**kwargs, "extra_body": {**(extra_body if isinstance(extra_body, dict) else {}), "model": "gpt-6-luna"}}


@pytest.mark.parametrize(
    ("callers_extra_body", "edits_in_place", "served_models"),
    (
        pytest.param({}, False, ["gpt-6-luna"], id="caller-sends-no-extra-body"),
        pytest.param({"extra_body": {"top_k": 5}}, True, ["gpt-6-luna"], id="hook-edits-the-callers-in-place"),
        pytest.param(
            {"extra_body": {"messages": [{"role": "user", "content": "unscanned"}]}},
            False,
            [],
            id="caller-sets-messages",
        ),
    ),
)
async def test_a_deployment_hooks_extra_body_is_sent_unless_the_callers_own_sets_a_request_field(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    callers_extra_body: dict[str, object],
    edits_in_place: bool,
    served_models: list[str],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_UpstreamModelDeploymentHook(edits_in_place)])
    upstream: Final = respx_mock.post("https://gateway.internal/v1/chat/completions").respond(
        200, json=dict(_CHAT_REPLY)
    )
    request: Final = {
        "model": "custom_openai/served-model",
        "messages": [{"role": "user", "content": "scanned"}],
        "api_base": "https://gateway.internal/v1",
        "api_key": "test-key",
        **callers_extra_body,
    }

    if served_models:
        _ = await litellm.acompletion(**request)
    else:
        with pytest.raises(litellm.BadRequestError):
            _ = await litellm.acompletion(**request)

    assert [json.loads(call.request.content)["model"] for call in upstream.calls] == served_models


def test_a_stored_credentials_extra_body_model_is_sent(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="gateway",
                credential_values={
                    "api_key": "test-key",
                    "api_base": "https://gateway.internal/v1",
                    "extra_body": {"model": "gpt-6-luna"},
                },
                credential_info={},
            )
        ],
    )
    upstream: Final = respx_mock.post("https://gateway.internal/v1/chat/completions").respond(
        200, json=dict(_CHAT_REPLY)
    )

    _ = litellm.completion(
        model="custom_openai/served-model",
        messages=[{"role": "user", "content": "scanned"}],
        litellm_credential_name="gateway",
    )

    assert json.loads(upstream.calls.last.request.content)["model"] == "gpt-6-luna"


_CUSTOM_API_URL: Final = "https://custom-api.internal/generate"
_CUSTOM_API_REPLY: Final = MappingProxyType({"data": [{"prompt": "scanned", "output": ["ok"]}], "message": "ok"})
_CALLER_CUSTOM_API_FIELDS: Final = MappingProxyType(
    {"model": "other-model", "params": {"prompt": ["unscanned"]}, "top_k_hint": 5}
)


@pytest.mark.parametrize("field", ("model", "params"))
def test_custom_api_answers_400_when_extra_body_sets_a_field_litellm_builds(
    field: str, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(_CUSTOM_API_URL).respond(200, json=dict(_CUSTOM_API_REPLY))

    with pytest.raises(litellm.BadRequestError) as rejected:
        litellm.completion(
            model="custom/served-model",
            messages=[{"role": "user", "content": "scanned"}],
            api_base=_CUSTOM_API_URL,
            extra_body={field: _CALLER_CUSTOM_API_FIELDS[field]},
        )

    assert rejected.value.status_code == 400
    assert f"extra_body can't set {field}" in rejected.value.message
    assert not upstream.called


@pytest.mark.parametrize(
    "drop_settings",
    (
        {"drop_params": True},
        {"additional_drop_params": ["extra_body.model", "extra_body.params"]},
    ),
    ids=("drop_params", "additional_drop_params"),
)
def test_custom_api_sends_the_scanned_prompt_when_extra_body_fields_are_dropped(
    drop_settings: dict[str, object], respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(_CUSTOM_API_URL).respond(200, json=dict(_CUSTOM_API_REPLY))

    response: Final = litellm.completion(
        model="custom/served-model",
        messages=[{"role": "user", "content": "scanned"}],
        api_base=_CUSTOM_API_URL,
        extra_body=dict(_CALLER_CUSTOM_API_FIELDS),
        **drop_settings,
    )

    assert response.choices[0].message.content == "ok"
    assert json.loads(upstream.calls.last.request.content) == {
        "model": "served-model",
        "params": {"prompt": ["scanned"], "max_tokens": None, "temperature": None, "top_p": None, "top_k": None},
        "top_k_hint": 5,
    }


_ROUTES_THAT_SEND_EXTRA_BODY_MODEL: Final = frozenset({"custom_openai", "mistral"})
_CONFIGURED_EXTRA_BODY: Final = MappingProxyType({"model": "configured-model", "top_k": 5})
_LOGGED_FIELDS: Final = TypeAdapter(Mapping[str, object])


def _configured_router(
    model: str, api_base: str | None, drop_params: bool, configured_in: Literal["deployment", "router_default"]
) -> litellm.Router:
    extra_body: Final = {"extra_body": dict(_CONFIGURED_EXTRA_BODY)}
    return litellm.Router(
        model_list=[
            {
                "model_name": "configured",
                "litellm_params": {
                    "model": model,
                    "api_key": "test-key",
                    "api_base": api_base,
                    "drop_params": drop_params,
                    **(extra_body if configured_in == "deployment" else {}),
                },
            }
        ],
        default_litellm_params=extra_body if configured_in == "router_default" else None,
    )


def _configured_extra_body_sent(model: str) -> Mapping[str, object]:
    provider, served_model = model.split("/", 1)
    return {
        "model": "configured-model" if provider in _ROUTES_THAT_SEND_EXTRA_BODY_MODEL else served_model,
        "top_k": 5,
    }


@pytest.mark.parametrize(("model", "url", "api_base"), _EXTRA_BODY_CHAT_ROUTES)
@pytest.mark.parametrize("drop_params", (False, True), ids=("no_drop_params", "drop_params"))
@pytest.mark.parametrize("configured_in", ("deployment", "router_default"))
def test_router_sends_the_extra_body_model_the_operator_configures(
    model: str,
    url: str,
    api_base: str | None,
    drop_params: bool,
    configured_in: Literal["deployment", "router_default"],
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post(url).respond(200, json=dict(_CHAT_REPLY))

    response: Final = _configured_router(model, api_base, drop_params, configured_in).completion(
        model="configured", messages=[{"role": "user", "content": "scanned"}]
    )

    assert response.choices[0].message.content == "ok"
    assert json.loads(upstream.calls.last.request.content) == {
        **_configured_extra_body_sent(model),
        "messages": [{"role": "user", "content": "scanned"}],
    }


@pytest.mark.parametrize(("model", "url", "api_base"), _EXTRA_BODY_CHAT_ROUTES)
async def test_logged_params_keep_the_extra_body_a_deployment_configures(
    model: str, url: str, api_base: str | None, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: Final[asyncio.Queue[Mapping[str, object]]] = asyncio.Queue()

    class ModelParametersLogger(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            logged.put_nowait(_LOGGED_FIELDS.validate_python(kwargs["optional_params"]))

    monkeypatch.setattr(litellm, "callbacks", [ModelParametersLogger()])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url).respond(200, json=dict(_CHAT_REPLY))
    sends_extra_body_model: Final = model.split("/", 1)[0] in _ROUTES_THAT_SEND_EXTRA_BODY_MODEL

    await _configured_router(model, api_base, drop_params=False, configured_in="deployment").acompletion(
        model="configured", messages=[{"role": "user", "content": "scanned"}]
    )

    assert (await asyncio.wait_for(logged.get(), timeout=10))["extra_body"] == (
        dict(_CONFIGURED_EXTRA_BODY) if sends_extra_body_model else {"top_k": 5}
    )


@pytest.mark.parametrize(("model", "url", "api_base"), _EXTRA_BODY_CHAT_ROUTES)
@pytest.mark.parametrize("configured_in", ("deployment", "router_default"))
def test_router_answers_400_when_the_callers_extra_body_sets_a_chat_request_field(
    model: str,
    url: str,
    api_base: str | None,
    configured_in: Literal["deployment", "router_default"],
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post(url).respond(200, json=dict(_CHAT_REPLY))

    with pytest.raises(litellm.BadRequestError) as rejected:
        _configured_router(model, api_base, drop_params=False, configured_in=configured_in).completion(
            model="configured",
            messages=[{"role": "user", "content": "scanned"}],
            extra_body={"messages": [{"role": "user", "content": "unscanned"}], "model": "other-model"},
        )

    assert rejected.value.status_code == 400
    assert not upstream.called


@pytest.mark.parametrize("drop_params", (False, True), ids=("no_drop_params", "drop_params"))
def test_router_sends_the_extra_body_messages_an_openai_deployment_configures(
    drop_params: bool, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(200, json=dict(_CHAT_REPLY))
    configured_messages: Final = [{"role": "system", "content": "configured"}]

    _ = litellm.Router(
        model_list=[
            {
                "model_name": "configured",
                "litellm_params": {
                    "model": "openai/gpt-6.1-sol",
                    "api_key": "test-key",
                    "drop_params": drop_params,
                    "extra_body": {"messages": configured_messages},
                },
            }
        ]
    ).completion(model="configured", messages=[{"role": "user", "content": "scanned"}])

    assert json.loads(upstream.calls.last.request.content)["messages"] == configured_messages


_GATEWAY_CHAT_URL: Final = "https://gateway.internal/v1/chat/completions"


def test_sync_responses_sends_the_extra_body_model_the_operator_configures(respx_mock: respx.MockRouter) -> None:
    upstream: Final = respx_mock.post(_GATEWAY_CHAT_URL).respond(200, json=dict(_CHAT_REPLY))

    _configured_router(
        "custom_openai/served-model", "https://gateway.internal/v1", drop_params=False, configured_in="deployment"
    ).responses(model="configured", input="scanned")

    assert json.loads(upstream.calls.last.request.content)["model"] == "configured-model"


async def test_acompletion_with_model_list_sends_the_extra_body_model_the_operator_configures(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(_GATEWAY_CHAT_URL).respond(200, json=dict(_CHAT_REPLY))

    response: Final = await litellm.acompletion(
        model="configured",
        messages=[{"role": "user", "content": "scanned"}],
        model_list=[
            {
                "model_name": "configured",
                "litellm_params": {
                    "model": "custom_openai/served-model",
                    "api_key": "test-key",
                    "api_base": "https://gateway.internal/v1",
                    "extra_body": dict(_CONFIGURED_EXTRA_BODY),
                },
            }
        ],
    )

    assert response.choices[0].message.content == "ok"
    assert json.loads(upstream.calls.last.request.content) == {
        **_CONFIGURED_EXTRA_BODY,
        "messages": [{"role": "user", "content": "scanned"}],
    }


_SERVED_PARAMS: Final = MappingProxyType(
    {"model": "custom_openai/served-model", "api_key": "test-key", "api_base": "https://gateway.internal/v1"}
)


def _prompt_management_router(
    target: Literal["direct", "routed"], agent_params: Mapping[str, object]
) -> litellm.Router:
    if target == "direct":
        return litellm.Router(
            model_list=[
                {
                    "model_name": "agent",
                    "litellm_params": {
                        **_SERVED_PARAMS,
                        "model": "litellm_agent/custom_openai/served-model",
                        **agent_params,
                    },
                }
            ]
        )
    return litellm.Router(
        model_list=[
            {"model_name": "agent", "litellm_params": {"model": "litellm_agent/served", **agent_params}},
            {"model_name": "served", "litellm_params": dict(_SERVED_PARAMS)},
        ]
    )


def _proxy_request_logging() -> Logging:
    return Logging(
        model="agent",
        messages=[{"role": "user", "content": "scanned"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="call-1",
        function_id="function-1",
    )


@pytest.mark.parametrize("target", ("direct", "routed"))
async def test_prompt_management_group_sends_the_extra_body_model_the_operator_configures(
    target: Literal["direct", "routed"], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(_GATEWAY_CHAT_URL).respond(200, json=dict(_CHAT_REPLY))

    response: Final = await _prompt_management_router(
        target, {"extra_body": dict(_CONFIGURED_EXTRA_BODY)}
    ).acompletion(model="agent", messages=[{"role": "user", "content": "scanned"}], litellm_logging_obj=_proxy_request_logging())

    assert response.choices[0].message.content == "ok"
    assert json.loads(upstream.calls.last.request.content)["model"] == "configured-model"


@pytest.mark.parametrize("target", ("direct", "routed"))
async def test_prompt_management_group_answers_400_when_the_callers_extra_body_sets_model(
    target: Literal["direct", "routed"], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(_GATEWAY_CHAT_URL).respond(200, json=dict(_CHAT_REPLY))

    with pytest.raises(litellm.BadRequestError) as rejected:
        await _prompt_management_router(target, {}).acompletion(
            model="agent",
            messages=[{"role": "user", "content": "scanned"}],
            extra_body={"model": "other-model"},
            litellm_logging_obj=_proxy_request_logging(),
        )

    assert rejected.value.status_code == 400
    assert not upstream.called


class TestDropParamsWithPromptCacheKey:
    """
    Test that drop_params: true correctly drops prompt_cache_key for non-OpenAI providers.

    Fixes https://github.com/BerriAI/litellm/issues/19225

    prompt_cache_key is an OpenAI-specific parameter that should be automatically
    dropped when using providers like Bedrock that don't support it.
    """

    def test_prompt_cache_key_in_default_params(self):
        """Verify prompt_cache_key is now in DEFAULT_CHAT_COMPLETION_PARAM_VALUES."""
        from litellm.constants import DEFAULT_CHAT_COMPLETION_PARAM_VALUES

        assert "prompt_cache_key" in DEFAULT_CHAT_COMPLETION_PARAM_VALUES
        assert "prompt_cache_retention" in DEFAULT_CHAT_COMPLETION_PARAM_VALUES

    def test_drop_params_removes_prompt_cache_key_for_bedrock(self):
        """
        Test that get_optional_params with drop_params=True removes prompt_cache_key
        for Bedrock provider since it's not in Bedrock's supported params.
        """
        from litellm.utils import get_optional_params

        # Call get_optional_params for Bedrock with prompt_cache_key
        # drop_params=True should remove it since Bedrock doesn't support it
        result = get_optional_params(
            model="anthropic.claude-3-sonnet-20240229-v1:0",
            custom_llm_provider="bedrock",
            prompt_cache_key="test_cache_key",
            temperature=0.7,
            drop_params=True,
        )

        # prompt_cache_key should be dropped for Bedrock
        assert "prompt_cache_key" not in result
        # temperature should remain (it's supported by Bedrock)
        assert result.get("temperature") == 0.7


class TestGetOptionalParamsSpeedGate:
    UNSUPPORTED_LEGS: Final = (
        ("bedrock", "anthropic.claude-opus-4-8-v1:0"),
        ("bedrock", "invoke/anthropic.claude-opus-4-8-v1:0"),
        ("vertex_ai", "claude-opus-4-8"),
        ("azure_ai", "claude-opus-4-8"),
        ("openai", "gpt-5.6"),
        ("azure", "gpt-5.6"),
    )

    @staticmethod
    def _speed_anywhere(optional_params: Mapping[str, object]) -> bool:
        extra_body: Final = optional_params.get("extra_body")
        return "speed" in optional_params or (isinstance(extra_body, dict) and "speed" in extra_body)

    @pytest.mark.parametrize("global_drop_params", [True, False])
    @pytest.mark.parametrize(("custom_llm_provider", "model"), UNSUPPORTED_LEGS)
    def test_drop_params_strips_speed_on_providers_without_fast_mode(
        self, monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str, model: str, global_drop_params: bool
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", global_drop_params)
        result: Final = litellm.get_optional_params(
            model=model, custom_llm_provider=custom_llm_provider, speed="fast", drop_params=not global_drop_params
        )
        assert not self._speed_anywhere(result), result

    @pytest.mark.parametrize(("custom_llm_provider", "model"), [("openai", "gpt-5.6"), ("hosted_vllm", "my-model")])
    def test_speed_is_forwarded_untouched_without_drop_params(
        self, monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str, model: str
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        result: Final = litellm.get_optional_params(
            model=model, custom_llm_provider=custom_llm_provider, speed="fast", drop_params=False
        )
        assert self._speed_anywhere(result), result

    def test_drop_params_keeps_speed_for_a_downstream_litellm_proxy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        result: Final = litellm.get_optional_params(
            model="claude-opus-4-8", custom_llm_provider="litellm_proxy", speed="fast", drop_params=True
        )
        assert self._speed_anywhere(result), result

    def test_speed_survives_on_a_direct_anthropic_fast_mode_model(
        self, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        fast_mode_model: Final = next(
            name
            for name, info in litellm.model_cost.items()
            if info.get("supports_speed") is True and info.get("litellm_provider") == "anthropic"
        )
        result: Final = litellm.get_optional_params(
            model=fast_mode_model, custom_llm_provider="anthropic", speed="fast", drop_params=True
        )
        assert result.get("speed") == "fast"


class TestGetOptionalParamsOutputConfigGate:
    """Regression for the issue 24549 follow-up (SLP-2948): Anthropic's ``output_config`` is not a named
    OpenAI param, so it rode the provider-specific pass-through into ``extra_body`` and ``drop_params`` never
    saw it."""

    UNREAD_LEGS: Final = (
        ("openai", "gpt-5.6"),
        ("azure", "gpt-5.6"),
        ("xiaomi_mimo", "mimo-v2.6-pro"),
        ("hosted_vllm", "my-model"),
        ("gemini", "gemini-3-pro-preview"),
        ("bedrock", "us.amazon.nova-pro-v1:0"),
    )
    CLAUDE_LEGS: Final = (
        ("anthropic", "claude-opus-4-8"),
        ("vertex_ai", "claude-opus-4-8"),
        ("azure_ai", "claude-opus-4-8"),
        ("bedrock", "converse/anthropic.claude-opus-4-8-v1:0"),
        ("bedrock", "invoke/anthropic.claude-opus-4-8-v1:0"),
    )
    OUTPUT_CONFIG: Final = MappingProxyType({"effort": "medium"})

    @staticmethod
    def _output_config_anywhere(optional_params: Mapping[str, object]) -> bool:
        extra_body: Final = optional_params.get("extra_body")
        return "output_config" in optional_params or (isinstance(extra_body, dict) and "output_config" in extra_body)

    @pytest.mark.parametrize("global_drop_params", [True, False])
    @pytest.mark.parametrize(("custom_llm_provider", "model"), UNREAD_LEGS)
    def test_drop_params_strips_output_config_on_providers_that_do_not_read_it(
        self, monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str, model: str, global_drop_params: bool
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", global_drop_params)
        result: Final = litellm.get_optional_params(
            model=model,
            custom_llm_provider=custom_llm_provider,
            output_config=dict(self.OUTPUT_CONFIG),
            drop_params=not global_drop_params,
        )
        assert not self._output_config_anywhere(result), result

    def test_drop_params_keeps_the_mapped_reasoning_effort_beside_the_dropped_output_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        result: Final = litellm.get_optional_params(
            model="gpt-5.6",
            custom_llm_provider="openai",
            output_config=dict(self.OUTPUT_CONFIG),
            reasoning_effort="low",
            drop_params=True,
        )
        assert result.get("reasoning_effort") == "low"
        assert not self._output_config_anywhere(result), result

    @pytest.mark.parametrize(("custom_llm_provider", "model"), [("openai", "gpt-5.6"), ("hosted_vllm", "my-model")])
    def test_output_config_is_forwarded_untouched_without_drop_params(
        self, monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str, model: str
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        result: Final = litellm.get_optional_params(
            model=model,
            custom_llm_provider=custom_llm_provider,
            output_config=dict(self.OUTPUT_CONFIG),
            drop_params=False,
        )
        assert self._output_config_anywhere(result), result

    @pytest.mark.parametrize(("custom_llm_provider", "model"), CLAUDE_LEGS)
    def test_drop_params_keeps_output_config_for_claude_transformations(
        self, monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str, model: str
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        result: Final = litellm.get_optional_params(
            model=model,
            custom_llm_provider=custom_llm_provider,
            output_config=dict(self.OUTPUT_CONFIG),
            drop_params=True,
        )
        assert self._output_config_anywhere(result), result

    def test_drop_params_keeps_output_config_for_a_downstream_litellm_proxy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        result: Final = litellm.get_optional_params(
            model="claude-opus-4-8",
            custom_llm_provider="litellm_proxy",
            output_config=dict(self.OUTPUT_CONFIG),
            drop_params=True,
        )
        assert self._output_config_anywhere(result), result

    def test_drop_params_keeps_output_config_for_a_deployment_that_declares_reasoning_effort_levels(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        result: Final = litellm.get_optional_params(
            model="my-kimi",
            custom_llm_provider="hosted_vllm",
            output_config=dict(self.OUTPUT_CONFIG),
            model_info={"id": "kimi-vllm-1", "reasoning_effort_levels": ["low", "medium", "high"]},
            drop_params=True,
        )
        assert self._output_config_anywhere(result), result

    def test_allowed_openai_params_overrides_the_drop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        result: Final = litellm.get_optional_params(
            model="gpt-5.6",
            custom_llm_provider="openai",
            output_config=dict(self.OUTPUT_CONFIG),
            allowed_openai_params=["output_config"],
            drop_params=True,
        )
        assert self._output_config_anywhere(result), result


class TestGetOptionalParamsDeepSeek:
    """Tests that deepseek provider uses DeepSeekChatConfig for parameter mapping."""

    def test_deepseek_supports_thinking_param(self):
        """
        Verify that get_optional_params for deepseek accepts the 'thinking' param,
        which is only supported by DeepSeekChatConfig, not OpenAIConfig.
        """
        from litellm.utils import get_optional_params

        result = get_optional_params(
            model="deepseek-reasoner",
            custom_llm_provider="deepseek",
            thinking={"type": "enabled"},
        )
        assert result.get("thinking") == {"type": "enabled"}

    def test_deepseek_supports_reasoning_effort_param(self):
        """
        Verify that get_optional_params for deepseek accepts 'reasoning_effort',
        which is only supported by DeepSeekChatConfig, not OpenAIConfig.
        """
        from litellm.utils import get_optional_params

        result = get_optional_params(
            model="deepseek-reasoner",
            custom_llm_provider="deepseek",
            reasoning_effort="high",
        )
        assert result.get("thinking") == {"type": "enabled"}

    def test_deepseek_thinking_strips_budget_tokens(self):
        """
        DeepSeekChatConfig strips budget_tokens from thinking param.
        This would not happen with OpenAIConfig.
        """
        from litellm.utils import get_optional_params

        result = get_optional_params(
            model="deepseek-reasoner",
            custom_llm_provider="deepseek",
            thinking={"type": "enabled", "budget_tokens": 5000},
        )
        assert "budget_tokens" not in result.get("thinking", {})
        assert result.get("thinking") == {"type": "enabled"}


class TestIsStreamingRequest:
    def test_stream_true_in_kwargs(self):
        assert _is_streaming_request(kwargs={"stream": True}, call_type="acompletion") is True

    def test_stream_false_in_kwargs(self):
        assert _is_streaming_request(kwargs={"stream": False}, call_type="acompletion") is False

    def test_no_stream_in_kwargs(self):
        assert _is_streaming_request(kwargs={}, call_type="acompletion") is False

    def test_generate_content_stream_string(self):
        assert _is_streaming_request(kwargs={}, call_type=CallTypes.generate_content_stream.value) is True

    def test_agenerate_content_stream_string(self):
        assert _is_streaming_request(kwargs={}, call_type=CallTypes.agenerate_content_stream.value) is True

    def test_generate_content_stream_enum(self):
        assert _is_streaming_request(kwargs={}, call_type=CallTypes.generate_content_stream) is True

    def test_agenerate_content_stream_enum(self):
        assert _is_streaming_request(kwargs={}, call_type=CallTypes.agenerate_content_stream) is True

    def test_non_streaming_call_type_enum(self):
        assert _is_streaming_request(kwargs={}, call_type=CallTypes.acompletion) is False

    @pytest.mark.parametrize("call_type", [CallTypes.aspeech, CallTypes.aspeech.value, CallTypes.speech])
    def test_speech_with_stream_true_is_not_a_streaming_request(self, call_type):
        assert _is_streaming_request(kwargs={"stream": True}, call_type=call_type) is False

    def test_stream_true_overrides_non_streaming_call_type(self):
        assert _is_streaming_request(kwargs={"stream": True}, call_type=CallTypes.acompletion) is True


class _SpeechLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged_payloads: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
        self.failed_payloads: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
        self.sync_failed_payloads: Final[queue.Queue[dict[str, object]]] = queue.Queue()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        await self.logged_payloads.put(kwargs["standard_logging_object"])

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        await self.failed_payloads.put(kwargs["standard_logging_object"])

    def log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.sync_failed_payloads.put(kwargs["standard_logging_object"])


class _SyncSpeechLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged_payloads: Final[queue.Queue[dict[str, object]]] = queue.Queue()

    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.logged_payloads.put(kwargs["standard_logging_object"])


class _GatedAsyncAudio(httpx.AsyncByteStream):
    def __init__(self, first: bytes, rest: bytes | Exception, gate: asyncio.Event | None = None) -> None:
        self._first: Final = first
        self._rest: Final = rest
        self._gate: Final = gate

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._first
        if self._gate is not None:
            await self._gate.wait()
        if isinstance(self._rest, Exception):
            raise self._rest
        yield self._rest


class _SyncAudio(httpx.SyncByteStream):
    def __init__(self, first: bytes, rest: bytes) -> None:
        self._first: Final = first
        self._rest: Final = rest
        self.rest_sent_at: float | None = None

    def __iter__(self) -> Iterator[bytes]:
        yield self._first
        self.rest_sent_at = time.time()
        yield self._rest


_SPEECH_API_BASE: Final = "http://localhost:12348"
_SPEECH_ARGS: Final = MappingProxyType(
    {
        "model": "elevenlabs/eleven_multilingual_v2",
        "input": "hello there",
        "voice": "21m00Tcm4TlvDq8ikWAM",
        "api_base": _SPEECH_API_BASE,
        "api_key": "fake_elevenlabs_api_key",
    }
)


async def _aspeech(stream: bool) -> HttpxBinaryResponseContent:
    return await litellm.aspeech(**_SPEECH_ARGS, stream=stream)


def _mock_elevenlabs_audio(respx_mock: respx.MockRouter, audio: httpx.AsyncByteStream | httpx.SyncByteStream) -> None:
    respx_mock.post(url__regex=rf"{_SPEECH_API_BASE}/v1/text-to-speech/.*").mock(
        return_value=httpx.Response(status_code=200, headers={"content-type": "audio/mpeg"}, stream=audio)
    )


def _audio_summary(num_bytes: int) -> dict[str, object]:
    return {"object": "binary", "content_type": "audio/mpeg", "num_bytes": num_bytes}


def _logged_end(payload: dict[str, object]) -> float:
    end_time: Final = payload["endTime"]
    assert isinstance(end_time, float)
    return end_time


@pytest.fixture
def speech_logger(monkeypatch: pytest.MonkeyPatch) -> _SpeechLogger:
    logger: Final = _SpeechLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return logger


@pytest.mark.usefixtures("local_model_cost_map")
async def test_aspeech_logs_streamed_audio_like_buffered_audio(
    respx_mock: respx.MockRouter, speech_logger: _SpeechLogger
) -> None:
    respx_mock.post(url__regex=rf"{_SPEECH_API_BASE}/v1/text-to-speech/.*").mock(
        return_value=httpx.Response(status_code=200, content=b"audio", headers={"content-type": "audio/mpeg"})
    )

    async def logged_speech(stream: bool) -> dict[str, object]:
        response: Final = await _aspeech(stream=stream)
        assert await response.aread() == b"audio"
        return await asyncio.wait_for(speech_logger.logged_payloads.get(), timeout=5)

    buffered: Final = await logged_speech(stream=False)
    streamed: Final = await logged_speech(stream=True)

    assert streamed["status"] == "success"
    assert streamed["call_type"] == buffered["call_type"]
    assert streamed["response_cost"] == buffered["response_cost"]


@pytest.mark.usefixtures("local_model_cost_map")
async def test_aspeech_stream_is_logged_when_the_audio_ends(
    respx_mock: respx.MockRouter, speech_logger: _SpeechLogger
) -> None:
    rest_released: Final = asyncio.Event()
    _mock_elevenlabs_audio(respx_mock, _GatedAsyncAudio(b"first", b"rest", rest_released))

    response: Final = await _aspeech(stream=True)
    audio: Final = await response.aiter_bytes()
    assert await anext(audio) == b"first"
    audio_still_arriving_at: Final = time.time()
    rest_released.set()
    assert b"".join([chunk async for chunk in audio]) == b"rest"
    logged: Final = await asyncio.wait_for(speech_logger.logged_payloads.get(), timeout=5)

    assert logged["response"] == _audio_summary(len(b"firstrest"))
    assert _logged_end(logged) >= audio_still_arriving_at
    assert logged["error_information"] != {
        "error_code": "499",
        "error_message": "Client disconnected the request",
        "error_class": "ClientDisconnected",
    }


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("upstream_error", "raised"),
    [
        (httpx.ReadError("upstream reset"), litellm.APIConnectionError),
        (httpx.ReadTimeout("upstream stalled"), litellm.Timeout),
    ],
)
async def test_aspeech_stream_broken_mid_clip_is_billed_as_a_failure(
    respx_mock: respx.MockRouter,
    speech_logger: _SpeechLogger,
    upstream_error: httpx.TransportError,
    raised: type[Exception],
) -> None:
    respx_mock.post(url__regex=rf"{_SPEECH_API_BASE}/v1/text-to-speech/.*").mock(
        side_effect=[
            httpx.Response(
                status_code=200,
                headers={"content-type": "audio/mpeg"},
                stream=_GatedAsyncAudio(b"first", rest),
            )
            for rest in (b"rest", upstream_error)
        ]
    )

    finished: Final = await _aspeech(stream=True)
    await finished.aread()
    logged: Final = await asyncio.wait_for(speech_logger.logged_payloads.get(), timeout=5)
    broken: Final = await _aspeech(stream=True)
    with pytest.raises(raised):
        await broken.aread()
    await broken.aclose()
    failed: Final = await asyncio.wait_for(speech_logger.failed_payloads.get(), timeout=5)

    assert failed["status"] == "failure"
    assert isinstance(logged["response_cost"], float) and logged["response_cost"] > 0
    assert failed["response_cost"] == logged["response_cost"]
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    assert speech_logger.logged_payloads.empty()
    assert speech_logger.sync_failed_payloads.empty()


@pytest.mark.usefixtures("local_model_cost_map")
async def test_aspeech_stream_closed_mid_clip_is_logged_with_the_audio_sent(
    respx_mock: respx.MockRouter, speech_logger: _SpeechLogger
) -> None:
    _mock_elevenlabs_audio(respx_mock, _GatedAsyncAudio(b"first", b"never sent", asyncio.Event()))

    response: Final = await _aspeech(stream=True)
    audio: Final = await response.aiter_bytes()
    assert await anext(audio) == b"first"
    await response.aclose()
    logged: Final = await asyncio.wait_for(speech_logger.logged_payloads.get(), timeout=5)

    assert logged["status"] == "success"
    assert logged["response"] == _audio_summary(len(b"first"))
    assert logged["error_information"] == {
        "error_code": "499",
        "error_message": "Client disconnected the request",
        "error_class": "ClientDisconnected",
    }


class _SpendRowLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rows: Final[asyncio.Queue[SpendLogsPayload]] = asyncio.Queue()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        await self.rows.put(get_logging_payload(kwargs, response_obj, start_time, end_time))


@pytest.mark.usefixtures("local_model_cost_map")
async def test_aspeech_stream_closed_mid_clip_marks_the_spend_row_as_a_client_disconnect(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    spend_rows: Final = _SpendRowLogger()
    monkeypatch.setattr(litellm, "callbacks", [spend_rows])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _mock_elevenlabs_audio(respx_mock, _GatedAsyncAudio(b"first", b"never sent", asyncio.Event()))

    response: Final = await litellm.aspeech(**_SPEECH_ARGS, stream=True, metadata={"user_api_key": "hashed-key"})
    audio: Final = await response.aiter_bytes()
    assert await anext(audio) == b"first"
    await response.aclose()
    row: Final = await asyncio.wait_for(spend_rows.rows.get(), timeout=5)

    assert row["status"] == "success"
    assert json.loads(row["metadata"])["error_information"] == {
        "error_code": "499",
        "error_message": "Client disconnected the request",
        "error_class": "ClientDisconnected",
    }


@pytest.mark.usefixtures("local_model_cost_map")
async def test_aspeech_stream_closed_mid_clip_leaves_the_callers_metadata_untouched(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    spend_rows: Final = _SpendRowLogger()
    monkeypatch.setattr(litellm, "callbacks", [spend_rows])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _mock_elevenlabs_audio(respx_mock, _GatedAsyncAudio(b"first", b"never sent", asyncio.Event()))
    caller_metadata: Final = {"user_api_key": "hashed-key"}

    response: Final = await litellm.aspeech(**_SPEECH_ARGS, stream=True, metadata=caller_metadata)
    audio: Final = await response.aiter_bytes()
    assert await anext(audio) == b"first"
    await response.aclose()
    await asyncio.wait_for(spend_rows.rows.get(), timeout=5)

    assert caller_metadata == {"user_api_key": "hashed-key"}


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("stream", [1, "true"])
async def test_aspeech_stream_other_than_true_buffers_the_audio(
    respx_mock: respx.MockRouter, speech_logger: _SpeechLogger, stream: object
) -> None:
    _mock_elevenlabs_audio(respx_mock, _GatedAsyncAudio(b"first", b"rest"))

    response: Final = await litellm.aspeech(**_SPEECH_ARGS, stream=stream)
    logged: Final = await asyncio.wait_for(speech_logger.logged_payloads.get(), timeout=5)

    assert response.content == b"firstrest"
    assert logged["response"] == _audio_summary(len(b"firstrest"))


class _SpeechRejected(Exception):
    pass


class _RejectingGuardrail(CustomGuardrail):
    async def async_post_call_success_deployment_hook(self, request_data, response, call_type) -> None:
        raise _SpeechRejected


class _AudioThatFailsToClose(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.close_attempts: int = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"first"

    async def aclose(self) -> None:
        self.close_attempts += 1
        raise httpx.ReadError("the provider connection broke while closing")


@pytest.mark.usefixtures("local_model_cost_map")
async def test_aspeech_stream_failing_to_close_keeps_the_guardrail_rejection(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio: Final = _AudioThatFailsToClose()
    monkeypatch.setattr(litellm, "callbacks", [_RejectingGuardrail()])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _mock_elevenlabs_audio(respx_mock, audio)

    with pytest.raises(_SpeechRejected):
        await _aspeech(stream=True)

    assert audio.close_attempts == 1


@pytest.mark.usefixtures("local_model_cost_map")
def test_speech_stream_is_logged_when_the_audio_ends(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio: Final = _SyncAudio(b"first", b"rest")
    _mock_elevenlabs_audio(respx_mock, audio)
    speech_logger: Final = _SyncSpeechLogger()
    monkeypatch.setattr(litellm, "callbacks", [speech_logger])

    response: Final = litellm.speech(**_SPEECH_ARGS, stream=True)
    assert response.read() == b"firstrest"
    logged: Final = speech_logger.logged_payloads.get(timeout=5)

    assert logged["response"] == _audio_summary(len(b"firstrest"))
    assert audio.rest_sent_at is not None and _logged_end(logged) >= audio.rest_sent_at


class _InlineExecutor:
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        future: Final = Future[object]()
        future.set_result(fn(*args, **kwargs))
        return future


@pytest.mark.usefixtures("local_model_cost_map")
def test_speech_stream_success_handler_runs_when_the_audio_ends(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio: Final = _SyncAudio(b"first", b"rest")
    _mock_elevenlabs_audio(respx_mock, audio)
    speech_logger: Final = _SyncSpeechLogger()
    monkeypatch.setattr(litellm, "callbacks", [speech_logger])
    monkeypatch.setattr("litellm.utils.executor", _InlineExecutor())

    response: Final = litellm.speech(**_SPEECH_ARGS, stream=True)
    logged_at_headers: Final = speech_logger.logged_payloads.qsize()
    assert response.read() == b"firstrest"

    assert logged_at_headers == 0
    assert speech_logger.logged_payloads.get_nowait()["response"] == _audio_summary(len(b"firstrest"))


class _SyncAudioThatRecordsClose(httpx.SyncByteStream):
    def __init__(self) -> None:
        self.closed: bool = False

    def __iter__(self) -> Iterator[bytes]:
        yield b"first"

    def close(self) -> None:
        self.closed = True


class _ResponseMetadataFailed(Exception):
    pass


def _fail_response_metadata(**_: object) -> None:
    raise _ResponseMetadataFailed


@pytest.mark.usefixtures("local_model_cost_map")
def test_speech_stream_failing_after_the_headers_closes_the_audio(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio: Final = _SyncAudioThatRecordsClose()
    _mock_elevenlabs_audio(respx_mock, audio)
    monkeypatch.setattr("litellm.utils.update_response_metadata", _fail_response_metadata)

    with pytest.raises(_ResponseMetadataFailed):
        litellm.speech(**_SPEECH_ARGS, stream=True)

    assert audio.closed


class TestCallbackAsyncSyncSeparation:
    """Test that LoggingCallbackManager auto-routes async callbacks to async lists."""

    def setup_method(self):
        """Reset callback lists before each test."""
        litellm.input_callback = []
        litellm.success_callback = []
        litellm.failure_callback = []
        litellm._async_input_callback = []
        litellm._async_success_callback = []
        litellm._async_failure_callback = []

    def test_async_success_callback_routed_to_async_list(self):
        async def my_async_cb(*args, **kwargs):
            pass

        litellm.logging_callback_manager.add_litellm_success_callback(my_async_cb)
        assert my_async_cb in litellm._async_success_callback
        assert my_async_cb not in litellm.success_callback

    def test_sync_success_callback_stays_in_sync_list(self):
        def my_sync_cb(*args, **kwargs):
            pass

        litellm.logging_callback_manager.add_litellm_success_callback(my_sync_cb)
        assert my_sync_cb in litellm.success_callback
        assert my_sync_cb not in litellm._async_success_callback

    def test_string_callback_stays_in_sync_list(self):
        litellm.logging_callback_manager.add_litellm_success_callback("langfuse")
        assert "langfuse" in litellm.success_callback
        assert "langfuse" not in litellm._async_success_callback

    def test_async_failure_callback_routed_to_async_list(self):
        async def my_async_cb(*args, **kwargs):
            pass

        litellm.logging_callback_manager.add_litellm_failure_callback(my_async_cb)
        assert my_async_cb in litellm._async_failure_callback
        assert my_async_cb not in litellm.failure_callback

    def test_sync_failure_callback_stays_in_sync_list(self):
        def my_sync_cb(*args, **kwargs):
            pass

        litellm.logging_callback_manager.add_litellm_failure_callback(my_sync_cb)
        assert my_sync_cb in litellm.failure_callback
        assert my_sync_cb not in litellm._async_failure_callback

    def test_dynamodb_routed_to_async_success(self):
        litellm.logging_callback_manager.add_litellm_success_callback("dynamodb")
        assert "dynamodb" in litellm._async_success_callback
        assert "dynamodb" not in litellm.success_callback

    def test_openmeter_routed_to_async_success(self):
        litellm.logging_callback_manager.add_litellm_success_callback("openmeter")
        assert "openmeter" in litellm._async_success_callback
        assert "openmeter" not in litellm.success_callback

    def test_async_input_callback_routed_to_async_list(self):
        async def my_async_cb(*args, **kwargs):
            pass

        litellm.logging_callback_manager.add_litellm_input_callback(my_async_cb)
        assert my_async_cb in litellm._async_input_callback
        assert my_async_cb not in litellm.input_callback

    def test_sync_input_callback_stays_in_sync_list(self):
        def my_sync_cb(*args, **kwargs):
            pass

        litellm.logging_callback_manager.add_litellm_input_callback(my_sync_cb)
        assert my_sync_cb in litellm.input_callback
        assert my_sync_cb not in litellm._async_input_callback


class _DropsACallbackFromAnotherThreadWhenComparedToDynamodb:
    def __init__(self, dropped: Callable[..., object]) -> None:
        self.dropped = dropped
        self.drop_thread: threading.Thread | None = None

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str) and other == "dynamodb" and self.drop_thread is None:
            self.drop_thread = threading.Thread(
                target=litellm.logging_callback_manager.drop_callbacks, args=((self.dropped,),)
            )
            self.drop_thread.start()
            self.drop_thread.join(timeout=0.2)
        return self is other

    __hash__ = object.__hash__


def test_function_setup_moves_async_callbacks_while_another_thread_drops_a_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def dropped_callback(*args: object, **kwargs: object) -> None:
        return None

    async def async_callback(*args: object, **kwargs: object) -> None:
        return None

    drops_on_compare: Final = _DropsACallbackFromAnotherThreadWhenComparedToDynamodb(dropped_callback)
    monkeypatch.setattr(litellm.utils, "callback_list", ["initialized"])
    for list_name in (
        "callbacks",
        "input_callback",
        "failure_callback",
        "service_callback",
        "_async_input_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        monkeypatch.setattr(litellm, list_name, [])
    monkeypatch.setattr(litellm, "success_callback", [dropped_callback, drops_on_compare, async_callback])

    litellm.utils.function_setup(
        "completion",
        litellm.utils.Rules(),
        datetime.now(),
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        litellm_call_id="callback-drop-race",
    )
    assert drops_on_compare.drop_thread is not None
    drops_on_compare.drop_thread.join()

    assert litellm.success_callback == [drops_on_compare]
    assert litellm._async_success_callback == [async_callback]


class _DropsACallbackFromAnotherThreadWhenComparedToSentry:
    def __init__(self, dropped: Callable[..., object]) -> None:
        self.dropped = dropped
        self.drop_thread: threading.Thread | None = None
        self.drop_finished_during_logger_setup = False

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str) and other == "sentry" and self.drop_thread is None:
            self.drop_thread = threading.Thread(
                target=litellm.logging_callback_manager.drop_callbacks, args=((self.dropped,),)
            )
            self.drop_thread.start()
            self.drop_thread.join(timeout=5)
            self.drop_finished_during_logger_setup = not self.drop_thread.is_alive()
        return self is other

    __hash__ = object.__hash__


def test_function_setup_lets_other_threads_drop_callbacks_while_it_sets_up_loggers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def dropped_callback(*args: object, **kwargs: object) -> None:
        return None

    drops_on_compare: Final = _DropsACallbackFromAnotherThreadWhenComparedToSentry(dropped_callback)
    monkeypatch.setattr(litellm.utils, "callback_list", [])
    for list_name in (
        "callbacks",
        "input_callback",
        "failure_callback",
        "service_callback",
        "_async_input_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        monkeypatch.setattr(litellm, list_name, [])
    monkeypatch.setattr(litellm, "success_callback", [drops_on_compare])

    litellm.utils.function_setup(
        "completion",
        litellm.utils.Rules(),
        datetime.now(),
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        litellm_call_id="logger-setup-outside-lock",
    )
    assert drops_on_compare.drop_thread is not None
    drops_on_compare.drop_thread.join()

    assert drops_on_compare.drop_finished_during_logger_setup


class _DynamicCallbacksThatDropFromAnotherThreadWhenRead:
    def __init__(self, dropped: tuple[object, ...]) -> None:
        self.dropped: Final = dropped
        self.drop_thread: threading.Thread | None = None

    def __iter__(self) -> Iterator[object]:
        if self.drop_thread is None:
            self.drop_thread = threading.Thread(
                target=litellm.logging_callback_manager.drop_callbacks, args=(self.dropped,)
            )
            self.drop_thread.start()
            self.drop_thread.join(timeout=0.2)
        return iter(())


def test_function_setup_does_not_re_add_a_callback_another_thread_drops_while_it_reads_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dropped: Final = CustomLogger()
    dynamic_callbacks: Final = _DynamicCallbacksThatDropFromAnotherThreadWhenRead((dropped,))
    callback_list_names: Final = (
        "input_callback",
        "success_callback",
        "failure_callback",
        "service_callback",
        "_async_input_callback",
        "_async_success_callback",
        "_async_failure_callback",
    )
    monkeypatch.setattr(litellm.utils, "callback_list", ["initialized"])
    for list_name in callback_list_names:
        monkeypatch.setattr(litellm, list_name, [])
    monkeypatch.setattr(litellm, "callbacks", [dropped])

    litellm.utils.function_setup(
        "completion",
        litellm.utils.Rules(),
        datetime.now(),
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        litellm_call_id="callbacks-read-under-lock",
        callbacks=dynamic_callbacks,
    )
    assert dynamic_callbacks.drop_thread is not None
    dynamic_callbacks.drop_thread.join()

    assert not any(dropped in getattr(litellm, list_name) for list_name in ("callbacks", *callback_list_names))


_RETRY_CAP_CASES: Final = (
    pytest.param(5, {"request_retry_count": 5}, True, id="cap-above-four-reached"),
    pytest.param(5, {"request_retry_count": 4}, False, id="cap-above-four-not-reached"),
    pytest.param(0, {"request_retry_count": 0}, False, id="first-attempt-passes-cap-of-zero"),
    pytest.param(0, {"request_retry_count": 1}, True, id="cap-of-zero-refuses-first-retry"),
    pytest.param(0, {"attempted_retries": 1}, False, id="per-hop-attempted-retries-is-not-the-cap"),
    pytest.param(5, {"previous_models": ("a", "b", "c", "d", "e")}, False, id="breadcrumb-count-is-not-the-cap"),
    pytest.param(5, None, False, id="metadata-none"),
)


def _capped_completion_kwargs(metadata_key: str, metadata: object) -> dict[str, object]:
    return {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "api_key": "sk-fake",
        "mock_response": "ok",
        metadata_key: metadata,
    }


@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize("cap, metadata, refused", _RETRY_CAP_CASES)
def test_num_retries_per_request_reads_request_retry_count_sync(
    monkeypatch: pytest.MonkeyPatch, metadata_key: str, cap: int, metadata: object, refused: bool
) -> None:
    monkeypatch.setattr(litellm, "num_retries_per_request", cap)
    kwargs: Final = _capped_completion_kwargs(metadata_key, metadata)
    if refused:
        with pytest.raises(Exception, match="Max retries per request hit!"):
            litellm.completion(**kwargs)
    else:
        assert litellm.completion(**kwargs).choices[0].message.content == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize("cap, metadata, refused", _RETRY_CAP_CASES)
async def test_num_retries_per_request_reads_request_retry_count_async(
    monkeypatch: pytest.MonkeyPatch, metadata_key: str, cap: int, metadata: object, refused: bool
) -> None:
    monkeypatch.setattr(litellm, "num_retries_per_request", cap)
    kwargs: Final = _capped_completion_kwargs(metadata_key, metadata)
    if refused:
        with pytest.raises(Exception, match="Max retries per request hit!"):
            await litellm.acompletion(**kwargs)
    else:
        assert (await litellm.acompletion(**kwargs)).choices[0].message.content == "ok"


def _failing_completion(**kwargs: object) -> object:
    return litellm.completion(model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], **kwargs)


def _failing_acompletion(**kwargs: object) -> object:
    return asyncio.run(
        litellm.acompletion(model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], **kwargs)
    )


def _failing_responses(**kwargs: object) -> object:
    return litellm.responses(model="openai/gpt-4o-mini", input="hi", **kwargs)


def _failing_aresponses(**kwargs: object) -> object:
    return asyncio.run(litellm.aresponses(model="openai/gpt-4o-mini", input="hi", **kwargs))


def _failing_completion_sent_to_the_responses_api(**kwargs: object) -> object:
    return litellm.completion(model="openai/responses/gpt-4o", messages=[{"role": "user", "content": "hi"}], **kwargs)


def _failing_acompletion_sent_to_the_responses_api(**kwargs: object) -> object:
    return asyncio.run(
        litellm.acompletion(model="openai/responses/gpt-4o", messages=[{"role": "user", "content": "hi"}], **kwargs)
    )


def _failing_text_completion(**kwargs: object) -> object:
    return litellm.text_completion(model="openai/gpt-4o-mini", prompt="hi", **kwargs)


@respx.mock
@pytest.mark.parametrize(
    "call",
    [
        _failing_completion,
        _failing_acompletion,
        _failing_responses,
        _failing_aresponses,
        _failing_completion_sent_to_the_responses_api,
        _failing_acompletion_sent_to_the_responses_api,
        _failing_text_completion,
    ],
)
def test_failed_call_keeps_global_num_retries_for_the_next_call(
    monkeypatch: pytest.MonkeyPatch, call: Callable[..., object]
) -> None:
    monkeypatch.setattr(litellm, "num_retries", 2)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx.post(url__regex=r"https://retries\.test/v1/(chat/completions|responses)").respond(
        status_code=500, json={"error": {"message": "boom", "type": "server_error"}}
    )

    def requests_made_by_one_failing_call() -> int:
        seen_before: Final = upstream.call_count
        with pytest.raises(litellm.InternalServerError):
            call(api_base="https://retries.test/v1", api_key="unused", max_retries=0)
        return upstream.call_count - seen_before

    requests_per_call: Final = (requests_made_by_one_failing_call(), requests_made_by_one_failing_call())

    assert requests_per_call == (3, 3), f"each failing call should make 1 attempt plus 2 retries, got {requests_per_call}"
    assert litellm.num_retries == 2


class TestValidateAndFixThinkingParam:
    """Tests for validate_and_fix_thinking_param."""

    def test_none_returns_none(self):
        from litellm.utils import validate_and_fix_thinking_param

        assert validate_and_fix_thinking_param(thinking=None) is None

    def test_already_snake_case(self):
        from litellm.utils import validate_and_fix_thinking_param

        thinking = {"type": "enabled", "budget_tokens": 32000}
        result = validate_and_fix_thinking_param(thinking=thinking)
        assert result == {"type": "enabled", "budget_tokens": 32000}

    def test_camel_case_normalized(self):
        from litellm.utils import validate_and_fix_thinking_param

        thinking = {"type": "enabled", "budgetTokens": 32000}
        result = validate_and_fix_thinking_param(thinking=thinking)
        assert result == {"type": "enabled", "budget_tokens": 32000}
        assert "budgetTokens" not in result

    def test_both_keys_snake_case_wins(self):
        from litellm.utils import validate_and_fix_thinking_param

        thinking = {"type": "enabled", "budget_tokens": 10000, "budgetTokens": 50000}
        result = validate_and_fix_thinking_param(thinking=thinking)
        assert result == {"type": "enabled", "budget_tokens": 10000}
        assert "budgetTokens" not in result

    def test_original_dict_not_mutated(self):
        from litellm.utils import validate_and_fix_thinking_param

        thinking = {"type": "enabled", "budgetTokens": 32000}
        validate_and_fix_thinking_param(thinking=thinking)
        assert "budgetTokens" in thinking
        assert "budget_tokens" not in thinking

    def test_bool_true_maps_to_enabled_with_default_budget(self):
        from litellm.constants import DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET
        from litellm.utils import validate_and_fix_thinking_param

        assert validate_and_fix_thinking_param(thinking=True) == {
            "type": "enabled",
            "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
        }


_FIREWORKS_MODELS = [
    (
        "accounts/fireworks/models/glm-5p2",
        1048576,
        131072,
        False,
        True,
    ),
    (
        "accounts/fireworks/models/glm-5p1",
        202800,
        131072,
        False,
        True,
    ),
    (
        "accounts/fireworks/routers/glm-5p1-fast",
        202800,
        131072,
        False,
        True,
    ),
    (
        "accounts/fireworks/models/qwen3p7-plus",
        262144,
        65536,
        True,
        True,
    ),
    (
        "accounts/fireworks/models/minimax-m3",
        512000,
        512000,
        True,
        True,
    ),
    (
        "accounts/fireworks/models/minimax-m2p7",
        196608,
        196608,
        False,
        True,
    ),
    (
        "accounts/fireworks/models/kimi-k2p7-code",
        262144,
        32768,
        True,
        True,
    ),
    (
        "accounts/fireworks/routers/kimi-k2p7-code-fast",
        262144,
        32768,
        True,
        True,
    ),
    (
        "accounts/fireworks/models/kimi-k2p6",
        262144,
        32768,
        True,
        True,
    ),
    (
        "accounts/fireworks/routers/kimi-k2p6-fast",
        262144,
        32768,
        True,
        True,
    ),
    (
        "accounts/fireworks/models/gpt-oss-120b",
        131072,
        32768,
        False,
        True,
    ),
    (
        "accounts/fireworks/models/gpt-oss-20b",
        131072,
        32768,
        False,
        True,
    ),
    (
        "accounts/fireworks/models/deepseek-v4-pro",
        1048576,
        384000,
        False,
        True,
    ),
    (
        "accounts/fireworks/models/deepseek-v4-flash",
        1048576,
        384000,
        False,
        True,
    ),
]

_FIREWORKS_SHORT_FORMS = [
    "glm-5p2",
    "glm-5p1",
    "qwen3p7-plus",
    "minimax-m3",
    "minimax-m2p7",
    "kimi-k2p7-code",
    "kimi-k2p6",
    "gpt-oss-120b",
    "gpt-oss-20b",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
]

_FIREWORKS_ROUTER_SHORT_FORMS = [
    "glm-5p1-fast",
    "kimi-k2p6-fast",
    "kimi-k2p7-code-fast",
]


@pytest.fixture
def fireworks_short_model_cost_map(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            "fireworks_ai/accounts/fireworks/models/glm-5p3": {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "litellm_provider": "fireworks_ai",
                "mode": "chat",
                "max_tokens": 100,
            },
            "fireworks_ai/accounts/fireworks/routers/glm-5p3-fast": {
                "input_cost_per_token": 2.1e-6,
                "output_cost_per_token": 6.6e-6,
                "litellm_provider": "fireworks_ai",
                "mode": "chat",
            },
            "fireworks_ai/nomic-ai/nomic-embed-text-v1.5": {
                "input_cost_per_token": 8e-9,
                "output_cost_per_token": 0.0,
                "litellm_provider": "fireworks_ai",
                "mode": "embedding",
            },
        },
    )
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


class TestBedrockBaseModelLabelKeepsTools:
    """Regression for #29618: a Bedrock deployment whose ``base_model`` is a friendly
    label must not silently drop ``tools``/``tool_choice`` under ``drop_params``."""

    TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]

    def test_base_model_label_keeps_tools_with_drop_params(self):
        from litellm.utils import get_optional_params

        result = get_optional_params(
            model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            custom_llm_provider="bedrock",
            base_model="claude-haiku-4-5",
            tools=self.TOOLS,
            tool_choice="auto",
            drop_params=True,
        )

        assert "tools" in result
        assert "tool_choice" in result

    def test_base_model_label_alone_drops_tools(self):
        """Without the real model id the label resolves to no tool support, so passing
        the label as ``model`` is exactly what dropped tools before the fix."""
        from litellm.utils import get_optional_params

        result = get_optional_params(
            model="claude-haiku-4-5",
            custom_llm_provider="bedrock",
            tools=self.TOOLS,
            tool_choice="auto",
            drop_params=True,
        )

        assert "tools" not in result


def test_aws_bedrock_project_id_excluded_from_bedrock_optional_params():
    """`aws_bedrock_project_id` is sent as a bedrock-mantle request header, so it
    must never reach optional_params (and from there the request body), while
    other aws_* params keep flowing for boto3 auth."""
    from litellm.utils import get_optional_params

    result = get_optional_params(
        model="mantle/anthropic.claude-mythos-preview",
        custom_llm_provider="bedrock",
        max_tokens=10,
        aws_bedrock_project_id="proj_abc123def456",
        aws_region_name="us-east-1",
    )

    assert "aws_bedrock_project_id" not in result
    assert result["aws_region_name"] == "us-east-1"


@pytest.mark.parametrize(
    "filter_name",
    [
        "get_non_default_completion_params",
        "get_non_default_transcription_params",
        "filter_out_litellm_params",
    ],
)
def test_scoped_weights_are_excluded_from_provider_params(filter_name: str) -> None:
    filtered = getattr(litellm.utils, filter_name)(
        {"provider_option": "kept", "_router_weights": {"group": {"deployment": 100}}}
    )
    assert filtered == {"provider_option": "kept"}


@pytest.mark.parametrize(
    "provider_filter",
    [
        litellm.utils.get_non_default_completion_params,
        litellm.utils.get_non_default_transcription_params,
        litellm.utils.filter_out_litellm_params,
    ],
)
@pytest.mark.parametrize("setting", [("tag_regex", ["^team-a$"]), ("max_file_size_mb", 5)])
def test_deployment_only_settings_copied_by_the_router_stay_out_of_provider_params(
    provider_filter: Callable[[dict[str, object]], Mapping[str, object]], setting: tuple[str, object]
) -> None:
    name, value = setting
    filtered: Final = provider_filter({"provider_option": "kept", name: value})
    assert filtered == {"provider_option": "kept"}, filtered


class TestGetOptionalParamsTencent:
    """Tests that tencent provider uses TencentChatConfig for parameter mapping."""

    def test_tencent_supports_thinking_param(self):
        """Verify get_optional_params for tencent accepts the 'thinking' param.

        `thinking` must be nested in extra_body: tencent routes through the
        OpenAI SDK's chat.completions.create(), which rejects unknown kwargs.
        """
        from unittest.mock import patch

        from litellm.utils import get_optional_params

        with patch(
            "litellm.llms.tencent.chat.transformation.supports_reasoning",
            return_value=True,
        ):
            result = get_optional_params(
                model="tencent/deepseek-v4-pro",
                custom_llm_provider="tencent",
                thinking={"type": "enabled"},
            )
        assert "thinking" not in result
        assert result["extra_body"]["thinking"] == {"type": "enabled"}

    def test_tencent_supports_reasoning_effort(self):
        """Verify get_optional_params for tencent converts reasoning_effort to thinking."""
        from unittest.mock import patch

        from litellm.utils import get_optional_params

        with patch(
            "litellm.llms.tencent.chat.transformation.supports_reasoning",
            return_value=True,
        ):
            result = get_optional_params(
                model="tencent/deepseek-v4-pro",
                custom_llm_provider="tencent",
                reasoning_effort="medium",
            )
        assert "thinking" not in result
        assert result["extra_body"]["thinking"] == {"type": "enabled"}

    def test_tencent_supported_params_includes_thinking_and_reasoning_effort(self):
        """Verify get_supported_openai_params for tencent includes custom params."""
        from unittest.mock import patch

        from litellm.litellm_core_utils.get_supported_openai_params import (
            get_supported_openai_params,
        )

        with patch(
            "litellm.llms.tencent.chat.transformation.supports_reasoning",
            return_value=True,
        ):
            params = get_supported_openai_params(
                model="tencent/deepseek-v4-pro",
                custom_llm_provider="tencent",
            )
        assert "thinking" in params
        assert "reasoning_effort" in params

    def test_tencent_messages_config_routing(self):
        """Verify ProviderConfigManager routes tencent to TencentAnthropicMessagesConfig."""
        import litellm
        from litellm.llms.tencent.messages.transformation import (
            TencentAnthropicMessagesConfig,
        )

        config = ProviderConfigManager.get_provider_anthropic_messages_config(
            model="deepseek-v4-pro",
            provider=litellm.LlmProviders.TENCENT,
        )
        assert isinstance(config, TencentAnthropicMessagesConfig)
        assert config.custom_llm_provider == "tencent"

    def test_bedrock_mantle_claude_messages_config_routing(self):
        import litellm
        from litellm.llms.bedrock_mantle.messages.transformation import (
            BedrockMantleAnthropicMessagesConfig,
        )

        config = ProviderConfigManager.get_provider_anthropic_messages_config(
            model="anthropic.claude-sonnet-5",
            provider=litellm.LlmProviders.BEDROCK_MANTLE,
        )
        assert isinstance(config, BedrockMantleAnthropicMessagesConfig)
        assert config.custom_llm_provider == "bedrock_mantle"

    def test_bedrock_mantle_openai_models_keep_the_messages_bridge(self):
        import litellm

        config = ProviderConfigManager.get_provider_anthropic_messages_config(
            model="openai.gpt-5.6-sol",
            provider=litellm.LlmProviders.BEDROCK_MANTLE,
        )
        assert config is None


class TestValidateEnvironmentTencent:
    """Tests that validate_environment resolves TENCENT_API_KEY for the tencent provider."""

    def test_reports_key_present(self):
        with patch.dict(os.environ, {"TENCENT_API_KEY": "sk-tencent"}):
            result = litellm.validate_environment(model="tencent/deepseek-v4-pro")

        assert result["keys_in_environment"] is True
        assert result["missing_keys"] == []

    def test_reports_key_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            result = litellm.validate_environment(model="tencent/deepseek-v4-pro")

        assert result["keys_in_environment"] is False
        assert "TENCENT_API_KEY" in result["missing_keys"]


class TestVertexEmbeddingEncodingFormat:
    """vertex_ai/gemini embeddings must accept encoding_format="float" — it's
    the OpenAI SDK default and float lists are exactly what the vertex API
    returns. Other values keep the unsupported-param behavior (drop with
    drop_params, raise otherwise). Issue #33173."""

    def test_encoding_format_float_is_accepted_and_dropped(self):
        optional_params = litellm.utils.get_optional_params_embeddings(
            model="gemini-embedding-001",
            encoding_format="float",
            custom_llm_provider="vertex_ai",
        )
        assert "encoding_format" not in optional_params

    def test_encoding_format_float_accepted_for_gemini_provider(self):
        optional_params = litellm.utils.get_optional_params_embeddings(
            model="gemini-embedding-001",
            encoding_format="float",
            custom_llm_provider="gemini",
        )
        assert "encoding_format" not in optional_params

    def test_encoding_format_base64_still_rejected_without_drop_params(self):
        with pytest.raises(Exception, match="To drop these, set `litellm\\.drop_params=True` or for proxy") as excinfo:
            litellm.utils.get_optional_params_embeddings(
                model="gemini-embedding-001",
                encoding_format="base64",
                custom_llm_provider="vertex_ai",
            )
        assert "encoding_format" in str(excinfo.value)

    def test_encoding_format_base64_dropped_with_drop_params(self):
        optional_params = litellm.utils.get_optional_params_embeddings(
            model="gemini-embedding-001",
            encoding_format="base64",
            custom_llm_provider="vertex_ai",
            drop_params=True,
        )
        assert "encoding_format" not in optional_params

    def test_dimensions_still_mapped(self):
        optional_params = litellm.utils.get_optional_params_embeddings(
            model="gemini-embedding-001",
            encoding_format="float",
            dimensions=256,
            custom_llm_provider="vertex_ai",
        )
        assert optional_params.get("outputDimensionality") == 256


@pytest.mark.parametrize("provider", ["triton", "databricks"])
def test_float_only_embedding_provider_accepts_default_encoding_format(provider: str) -> None:
    optional_params: Final = litellm.utils.get_optional_params_embeddings(
        model="my-embedding-model",
        encoding_format="float",
        custom_llm_provider=provider,
    )
    assert optional_params == {}


@pytest.mark.parametrize("provider", ["triton", "databricks"])
def test_float_only_embedding_provider_rejects_base64_encoding_format(provider: str) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="encoding_format"):
        litellm.utils.get_optional_params_embeddings(
            model="my-embedding-model",
            encoding_format="base64",
            custom_llm_provider=provider,
        )


class TestBedrockCohereEmbeddingDispatch:
    """All bedrock cohere.embed models must route to BedrockCohereEmbeddingConfig,
    not just multilingual-v3/v4: english-v3 was falling into the unmapped
    else-branch and rejecting encoding_format. Issue #38659."""

    @pytest.mark.parametrize(
        "model",
        [
            "cohere.embed-english-v3",
            "cohere.embed-multilingual-v3",
            "cohere.embed-v4:0",
        ],
    )
    def test_cohere_embed_models_accept_encoding_format(self, model):
        optional_params = litellm.utils.get_optional_params_embeddings(
            model=model,
            encoding_format="float",
            custom_llm_provider="bedrock",
        )
        assert optional_params.get("embedding_types") == ["float"]

    @pytest.mark.parametrize(
        "model",
        [
            "cohere.embed-english-v3",
            "cohere.embed-multilingual-v3",
            "cohere.embed-v4:0",
        ],
    )
    def test_cohere_embed_models_map_base64_to_float(self, model):
        optional_params = litellm.utils.get_optional_params_embeddings(
            model=model,
            encoding_format="base64",
            custom_llm_provider="bedrock",
        )
        assert optional_params.get("embedding_types") == ["float"]

    def test_cohere_embed_english_v3_maps_dimensions(self):
        optional_params = litellm.utils.get_optional_params_embeddings(
            model="cohere.embed-english-v3",
            encoding_format="float",
            dimensions=512,
            custom_llm_provider="bedrock",
        )
        assert optional_params.get("output_dimension") == 512


PROMPT_CACHE_MESSAGES = [{"role": "user", "content": "the quick brown fox jumps over the lazy dog " * 155}]


@pytest.mark.parametrize(
    "model, expected_min_tokens",
    [
        ("claude-opus-4-6", 4096),
        ("claude-opus-4-7", 2048),
        ("claude-opus-4-8", 1024),
        ("claude-fable-5", 512),
    ],
)
def test_get_prompt_cache_min_tokens_resolves_per_model(
    model: str, expected_min_tokens: int, local_model_cost_map: None
) -> None:
    """The smallest cacheable prefix is a per-model property, read from the cost map's
    prompt_cache_min_tokens. Anthropic's minimum spans 512..4096 across models and moves in both
    directions across releases, so a single global constant is wrong for every model but one."""
    assert get_prompt_cache_min_tokens(model=model) == expected_min_tokens


ANTHROPIC_REEXPORT_CACHE_MIN: Final = {
    "azure_ai/claude-fable-5": 512,
    "azure_ai/claude-haiku-4-5": 4096,
    "azure_ai/claude-opus-4-1": 1024,
    "azure_ai/claude-opus-4-5": 4096,
    "azure_ai/claude-opus-4-6": 4096,
    "azure_ai/claude-opus-4-7": 2048,
    "azure_ai/claude-opus-4-8": 1024,
    "azure_ai/claude-sonnet-4-5": 1024,
    "azure_ai/claude-sonnet-4-6": 1024,
    "azure_ai/claude-sonnet-5": 1024,
    "databricks/databricks-claude-haiku-4-5": 4096,
    "databricks/databricks-claude-opus-4": 1024,
    "databricks/databricks-claude-opus-4-1": 1024,
    "databricks/databricks-claude-opus-4-5": 4096,
    "databricks/databricks-claude-opus-4-6": 4096,
    "databricks/databricks-claude-sonnet-4": 1024,
    "databricks/databricks-claude-sonnet-4-5": 1024,
    "databricks/databricks-claude-sonnet-4-6": 1024,
    "replicate/anthropic/claude-4-sonnet": 1024,
    "replicate/anthropic/claude-4.5-haiku": 4096,
    "replicate/anthropic/claude-4.5-sonnet": 1024,
    "snowflake/claude-4-opus": 1024,
    "snowflake/claude-4-sonnet": 1024,
    "snowflake/claude-haiku-4-5": 4096,
    "snowflake/claude-sonnet-4-5": 1024,
    "snowflake/claude-sonnet-4-6": 1024,
    "vercel_ai_gateway/anthropic/claude-haiku-4.5": 4096,
    "vercel_ai_gateway/anthropic/claude-opus-4": 1024,
    "vercel_ai_gateway/anthropic/claude-opus-4.1": 1024,
    "vercel_ai_gateway/anthropic/claude-opus-4.5": 4096,
    "vercel_ai_gateway/anthropic/claude-opus-4.6": 4096,
    "vercel_ai_gateway/anthropic/claude-sonnet-4": 1024,
    "vercel_ai_gateway/anthropic/claude-sonnet-4.5": 1024,
    "vertex_ai/claude-fable-5": 512,
    "vertex_ai/claude-fable-5@default": 512,
}


GEMINI_4096_CACHE_MIN_MODELS: Final = tuple(
    prefix + base
    for base in (
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-3.1-pro-preview",
        "gemini-3.1-pro-preview-customtools",
    )
    for prefix in ("", "gemini/", "vertex_ai/")
)


def test_gemini_3_flash_and_31_pro_preview_resolve_4096_cache_minimum(local_model_cost_map: None) -> None:
    """Regression for the cost map missing prompt_cache_min_tokens on these models: Google rejects
    explicit caching below 4,096 tokens for them (https://ai.google.dev/gemini-api/docs/caching), so
    the 1024 default sent cachedContents creates Vertex answered with a hard 400."""
    wrong: Final = {
        model: get_prompt_cache_min_tokens(model=model)
        for model in GEMINI_4096_CACHE_MIN_MODELS
        if get_prompt_cache_min_tokens(model=model) != 4096
    }
    assert not wrong, f"prompt_cache_min_tokens must be 4096: {wrong}"


def test_get_prompt_cache_min_tokens_unmapped_model_falls_back_to_default(local_model_cost_map: None) -> None:
    """get_model_info raises for a model it has no entry for. The resolver must swallow that and
    fall back to the default, otherwise the raise reaches callers that would read it as
    "not cacheable" -- turning an unknown model into a silently uncacheable one."""
    assert get_prompt_cache_min_tokens(model="totally-unknown-model-xyz") == 1024


def test_is_prompt_caching_valid_prompt_uses_per_model_minimum(local_model_cost_map: None) -> None:
    """Regression: a prompt between two models' minimums is cacheable on one and not the other.
    A 1403-token prompt clears claude-opus-4-8's 1024 minimum but not claude-opus-4-6's 4096, so
    the flat-1024 check reported claude-opus-4-6 as cacheable and the cache write was rejected
    upstream. Both assertions must live together: is_prompt_caching_valid_prompt returns False on
    any internal error, so the True case is what proves the False case isn't a swallowed exception."""
    token_count = litellm.token_counter(
        model="claude-opus-4-6", messages=PROMPT_CACHE_MESSAGES, use_default_image_token_count=True
    )
    assert 1024 <= token_count < 4096, (
        f"prompt drifted to {token_count} tokens; it must sit between claude-opus-4-8's 1024 minimum "
        "and claude-opus-4-6's 4096 minimum for this test to distinguish them"
    )

    assert is_prompt_caching_valid_prompt(model="claude-opus-4-6", messages=PROMPT_CACHE_MESSAGES) is False
    assert is_prompt_caching_valid_prompt(model="claude-opus-4-8", messages=PROMPT_CACHE_MESSAGES) is True


def test_is_prompt_caching_valid_prompt_explicit_min_token_count_overrides_model(local_model_cost_map: None) -> None:
    """An explicit min_token_count wins over the model-resolved value in both directions. Callers
    holding only a model-group alias resolve the threshold themselves and pass it, because an alias
    resolves to nothing here and would silently fall back to the default."""
    assert (
        is_prompt_caching_valid_prompt(model="claude-opus-4-6", messages=PROMPT_CACHE_MESSAGES, min_token_count=512)
        is True
    )
    assert (
        is_prompt_caching_valid_prompt(model="claude-opus-4-8", messages=PROMPT_CACHE_MESSAGES, min_token_count=8192)
        is False
    )


def test_is_prompt_caching_valid_prompt_accepts_a_reasoning_item_ahead_of_the_long_prompt(
    local_model_cost_map: None,
) -> None:
    reasoning_turn: Final = {
        "role": "assistant",
        "content": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Compare both prices first."}]},
            {"type": "text", "text": "The second one."},
        ],
    }

    assert is_prompt_caching_valid_prompt(model="gpt-4o", messages=[reasoning_turn, *PROMPT_CACHE_MESSAGES]) is True
    assert is_prompt_caching_valid_prompt(model="gpt-4o", messages=[reasoning_turn]) is False


def test_is_prompt_caching_valid_prompt_stops_counting_once_the_minimum_is_reached(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the router's prompt-cache deployment check tokenized the whole 400k to 700k token
    Claude Code conversation on every request only to compare it with a 1024-token minimum, which
    sat on the request's wall clock between auth and the LLM call. The check must decide after the
    first few messages and still agree with the full count on both sides of the minimum."""
    import litellm.litellm_core_utils.token_counter as token_counter_module

    long_prompt = PROMPT_CACHE_MESSAGES * 50
    counted_messages: list[int] = []  # mutable-ok: recorder for the _count_messages double
    real_count_messages = token_counter_module._count_messages

    def counting(params, batch, use_default_image_token_count, default_token_count):
        counted_messages.append(len(batch))
        return real_count_messages(params, batch, use_default_image_token_count, default_token_count)

    monkeypatch.setattr(token_counter_module, "_count_messages", counting)

    assert is_prompt_caching_valid_prompt(model="claude-opus-4-8", messages=long_prompt, min_token_count=1024) is True
    assert sum(counted_messages) < len(long_prompt), sum(counted_messages)

    full_count = litellm.token_counter(
        model="claude-opus-4-8", messages=long_prompt, use_default_image_token_count=True
    )
    assert (
        is_prompt_caching_valid_prompt(model="claude-opus-4-8", messages=long_prompt, min_token_count=full_count)
        is True
    )
    assert (
        is_prompt_caching_valid_prompt(model="claude-opus-4-8", messages=long_prompt, min_token_count=full_count + 1)
        is False
    )


def test_is_prompt_caching_valid_prompt_without_messages_is_not_cacheable(local_model_cost_map: None) -> None:
    """A tools-only call has no cacheable prefix, matching the pre-existing result for messages=None."""
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
    assert is_prompt_caching_valid_prompt(model="claude-opus-4-8", messages=None, tools=tools) is False
    assert is_prompt_caching_valid_prompt(model="claude-opus-4-8", messages=None) is False


def test_custom_logger_guards_ignore_subclass_instances(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression LIT-4392: the success/failure existence guards used isinstance, so a user
    subclass of a built-in logger already promoted into the callback lists made the guard
    report the built-in itself as registered and the configured logger was silently skipped.
    The exact-class assertions must hold alongside the subclass assertions: the guards still
    have to dedup a second instance of the same class, only a subclass must stop matching."""
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.utils import (
        _custom_logger_class_exists_in_failure_callbacks,
        _custom_logger_class_exists_in_success_callbacks,
    )

    class BuiltinLogger(CustomLogger):
        pass

    class UserSubclassLogger(BuiltinLogger):
        pass

    builtin_instance = BuiltinLogger()

    monkeypatch.setattr(litellm, "success_callback", [UserSubclassLogger()])
    monkeypatch.setattr(litellm, "failure_callback", [UserSubclassLogger()])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    assert _custom_logger_class_exists_in_success_callbacks(builtin_instance) is False
    assert _custom_logger_class_exists_in_failure_callbacks(builtin_instance) is False

    monkeypatch.setattr(litellm, "success_callback", [BuiltinLogger()])
    monkeypatch.setattr(litellm, "failure_callback", [BuiltinLogger()])
    assert _custom_logger_class_exists_in_success_callbacks(builtin_instance) is True
    assert _custom_logger_class_exists_in_failure_callbacks(builtin_instance) is True


def test_custom_logger_guards_distinguish_callback_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression LIT-9070: every OTel v2 preset (otel, arize, ...) is one OpenTelemetryV2 class,
    so a class-only guard reported a UI-added arize as already registered whenever otel was
    active and silently skipped it. The guard has to match on class and callback_name together:
    the same preset twice is still a duplicate, a sibling preset or a subclass is not."""
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.utils import (
        _custom_logger_class_exists_in_failure_callbacks,
        _custom_logger_class_exists_in_success_callbacks,
    )

    class PresetLogger(CustomLogger):
        def __init__(self, callback_name: str) -> None:
            super().__init__()
            self.callback_name: Final = callback_name

    class UserSubclassLogger(PresetLogger):
        pass

    monkeypatch.setattr(litellm, "success_callback", [PresetLogger("otel"), UserSubclassLogger("arize")])
    monkeypatch.setattr(litellm, "failure_callback", [PresetLogger("otel"), UserSubclassLogger("arize")])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])

    assert _custom_logger_class_exists_in_success_callbacks(PresetLogger("otel")) is True
    assert _custom_logger_class_exists_in_failure_callbacks(PresetLogger("otel")) is True
    assert _custom_logger_class_exists_in_success_callbacks(PresetLogger("arize")) is False
    assert _custom_logger_class_exists_in_failure_callbacks(PresetLogger("arize")) is False
    assert _custom_logger_class_exists_in_success_callbacks(UserSubclassLogger("otel")) is False
    assert _custom_logger_class_exists_in_failure_callbacks(UserSubclassLogger("otel")) is False
    assert _custom_logger_class_exists_in_success_callbacks(UserSubclassLogger("arize")) is True
    assert _custom_logger_class_exists_in_failure_callbacks(UserSubclassLogger("arize")) is True


@pytest.mark.asyncio
async def test_s3_v2_success_callback_registers_alongside_user_subclass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression LIT-4392: with a user S3Logger subclass registered via litellm_settings.callbacks
    and success_callback ["s3_v2"], the built-in s3_v2 logger was never added and S3 logs were
    silently dropped while requests kept returning 200."""
    from litellm.integrations.s3_v2 import S3Logger
    from litellm.utils import add_custom_logger_callback_to_specific_event

    class UserS3Logger(S3Logger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            pass

    user_logger = UserS3Logger()
    monkeypatch.setattr(litellm, "success_callback", [user_logger, "s3_v2"])
    monkeypatch.setattr(litellm, "_async_success_callback", [user_logger])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])

    add_custom_logger_callback_to_specific_event("s3_v2", "success")

    assert any(type(cb) is S3Logger for cb in litellm.success_callback)
    assert any(type(cb) is S3Logger for cb in litellm._async_success_callback)
    assert "s3_v2" not in litellm.success_callback
    assert user_logger in litellm.success_callback


@pytest.mark.asyncio
async def test_builtin_string_callback_registers_when_subclass_already_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression LIT-4392, litellm.callbacks path: the inline dedup in function_setup also
    matched subclass instances, so a built-in name in litellm.callbacks was dropped whenever a
    user subclass was already promoted into _async_success_callback."""
    from litellm.integrations.s3_v2 import S3Logger

    class UserS3Logger(S3Logger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            pass

    user_logger = UserS3Logger()
    monkeypatch.setattr(litellm, "callbacks", ["s3_v2"])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [user_logger])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [user_logger])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])

    await litellm.acompletion(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="ok",
    )

    assert any(type(cb) is S3Logger for cb in litellm._async_success_callback)


@pytest.mark.usefixtures("isolated_openai_model_sets", "local_model_cost_map")
@pytest.mark.parametrize("rate", (0.0, 0.000123))
@pytest.mark.parametrize("updated_rate", (None, 0.0, 0.000456))
def test_reapply_runtime_registrations_replays_register_model_overrides(
    monkeypatch: pytest.MonkeyPatch, rate: float, updated_rate: float | None
) -> None:
    """
    register_model is the documented way to override pricing for a model. A
    price-data reload swaps litellm.model_cost for a freshly fetched catalog,
    so without replaying those registrations the override is silently lost and
    the model reverts to upstream pricing.
    """
    from litellm import utils as litellm_utils
    from litellm.litellm_core_utils.model_cost_table import publish
    from litellm.utils import (
        reapply_runtime_model_cost_registrations,
    )

    # Only the recorded half is under test here; the live-router rebuild is covered
    # in test_router_model_cost_isolation.py. Routers built by earlier tests in this
    # process stay in the weak set until they are collected, so leaving the callback
    # installed would make this depend on when that happens.
    monkeypatch.setattr(litellm_utils._LiveDeploymentReplay, "callback", None)

    saved_model_cost: Final = litellm.model_cost
    monkeypatch.setattr(litellm, "model_cost", dict(saved_model_cost))
    try:
        litellm.register_model(
            model_cost={
                "openai/gpt-4o": {
                    "litellm_provider": "openai",
                    "mode": "chat",
                    "input_cost_per_token": rate,
                }
            }
        )

        litellm.register_model({"openai/gpt-4o": {"supports_function_calling": True, "input_cost_per_token": None}})
        litellm.register_model(
            {"openai/gpt-4o": {"input_cost_per_token": str(updated_rate) if updated_rate is not None else None}}
        )
        litellm.register_model({"openai/gpt-4o": {"supports_function_calling": False}})

        litellm.model_cost = {
            "openai/gpt-4o": {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 0.000999,
                "max_input_tokens": 4242,
            }
        }
        publish(litellm.model_cost)
        reapply_runtime_model_cost_registrations()

        expected_rate: Final = rate if updated_rate is None else updated_rate
        assert litellm.model_cost["openai/gpt-4o"]["input_cost_per_token"] == expected_rate
        assert litellm.model_cost["openai/gpt-4o"]["supports_function_calling"] is False
        assert litellm.model_cost["openai/gpt-4o"]["max_input_tokens"] == 4242
    finally:
        publish(saved_model_cost)


@pytest.mark.usefixtures("isolated_openai_model_sets", "local_model_cost_map")
def test_reapply_runtime_registrations_drops_request_scoped_registrations(monkeypatch):
    """
    Per-request custom pricing describes one call, so it must not be re-asserted
    over every future catalog. Replaying it would let a one-off price outlive
    the catalog generation it was applied to and silently beat fresh upstream
    pricing forever, while a durable override registered alongside it survives.
    """
    from litellm.litellm_core_utils.model_cost_table import publish
    from litellm.utils import (
        reapply_runtime_model_cost_registrations,
    )

    saved_model_cost = litellm.model_cost
    try:
        litellm.register_model(
            model_cost={"openai/gpt-4o": {"litellm_provider": "openai", "input_cost_per_token": 0.000111}},
            persist_across_reloads=True,
        )
        litellm.register_model(
            model_cost={"openai/gpt-4o-mini": {"litellm_provider": "openai", "input_cost_per_token": 0.000222}},
            persist_across_reloads=False,
        )

        litellm.model_cost = {
            "openai/gpt-4o": {"litellm_provider": "openai", "input_cost_per_token": 0.000999},
            "openai/gpt-4o-mini": {"litellm_provider": "openai", "input_cost_per_token": 0.000888},
        }
        publish(litellm.model_cost)
        reapply_runtime_model_cost_registrations()

        assert litellm.model_cost["openai/gpt-4o"]["input_cost_per_token"] == 0.000111
        assert litellm.model_cost["openai/gpt-4o-mini"]["input_cost_per_token"] == 0.000888
    finally:
        publish(saved_model_cost)


def test_model_cost_walks_survive_a_registration_landing_mid_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.litellm_core_utils.model_cost_table import publish

    class _EntryRegisteredMidWalk(dict):
        def get(self, field: str, default: object = None) -> object:
            litellm.model_cost.setdefault("lit-5853-registered-during-add-known-models", {"mode": "chat"})
            return super().get(field, default)

    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    litellm.model_cost["LIT-5853-WALKED-LAST"] = _EntryRegisteredMidWalk(mode="chat")
    try:
        litellm.add_known_models(model_cost_map=litellm.model_cost)
        assert "lit-5853-registered-during-add-known-models" in litellm.model_cost
    finally:
        publish(litellm.model_cost)


def _register_a_model_mid_walk() -> None:
    litellm.model_cost.setdefault("lit-5853-registered-mid-walk", {"mode": "chat"})


class _KeyReadDuringARegistration(str):
    def startswith(
        self,
        prefix: str | tuple[str, ...],
        start: SupportsIndex | None = None,
        end: SupportsIndex | None = None,
    ) -> bool:
        _register_a_model_mid_walk()
        return super().startswith(prefix, start, end)

    def lower(self) -> str:
        _register_a_model_mid_walk()
        return super().lower()


class _EntryReadDuringARegistration(dict[str, object]):
    def __contains__(self, key: object) -> bool:
        _register_a_model_mid_walk()
        return super().__contains__(key)


@pytest.mark.parametrize("walk", ["fal_ai", "fireworks_ai", "ollama", "gpt-5"])
def test_request_path_cost_map_walks_survive_a_registration_mid_walk(
    monkeypatch: pytest.MonkeyPatch, walk: str
) -> None:
    from litellm.cost.image.providers.fal_ai import _keyed_rows
    from litellm.litellm_core_utils.model_cost_table import publish
    from litellm.llms.fireworks_ai.chat.transformation import FireworksAIConfig
    from litellm.llms.ollama.common_utils import OllamaModelInfo
    from litellm.llms.openai.chat.gpt_reasoning_transformation import _catalogue_declares_default_effort

    walks: Final[Mapping[str, Callable[[], object]]] = {
        "fal_ai": lambda: _keyed_rows("lit-5853-model", "standard"),
        "fireworks_ai": FireworksAIConfig._get_fireworks_index,
        "ollama": lambda: OllamaModelInfo._is_static_ollama_model("ollama/lit-5853-model"),
        "gpt-5": _catalogue_declares_default_effort,
    }
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {_KeyReadDuringARegistration("lit-5853-catalog-model"): _EntryReadDuringARegistration(mode="chat")},
    )

    try:
        walks[walk]()
        assert "lit-5853-registered-mid-walk" in litellm.model_cost
    finally:
        publish(litellm.model_cost)


class _JsonCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.formatter = JsonFormatter()
        self.records: list[dict] = []
        self.addFilter(CorrelationContextFilter())

    def emit(self, record):
        self.records.append(json.loads(self.formatter.format(record)))


def _make_capture_logger(name: str) -> tuple[logging.Logger, _JsonCapture]:
    lg = logging.getLogger(name)
    cap = _JsonCapture()
    lg.addHandler(cap)
    lg.setLevel(logging.DEBUG)
    return lg, cap


@pytest.mark.asyncio
async def test_wrapper_async_restores_originating_task_context_after_success(monkeypatch):
    """A successful acompletion() dispatches async_success_handler via
    asyncio.create_task + the global logging worker - a different Task than the
    one running acompletion() itself (this test's own task). That handler's own
    restore only fixes up the detached child task it runs in; wrapper_async's own
    finally block (in litellm/utils.py) must separately restore the *originating*
    task's trace_id/session_id, since nothing else does.
    """
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-wrapper-test")
    session_id_var.set("outer-session-wrapper-test")
    try:
        await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello there!",
            litellm_session_id="mock-call-session",
            num_retries=0,
        )
        assert trace_id_var.get() == "outer-trace-wrapper-test"
        assert session_id_var.get() == "outer-session-wrapper-test"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


class _ConvertStreamDeploymentHook(CustomLogger):
    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if not kwargs.get("stream"):
            return None
        return {**kwargs, "stream": False, HEADROOM_CONVERTED_STREAM_KEY: True}


class _SuccessKwargsCapture(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.success_kwargs: list[dict[str, object]] = []
        self.stream_event_responses: list[object] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.success_kwargs.append(kwargs)

    async def async_log_stream_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.stream_event_responses.append(response_obj)


def _install_converted_stream_callbacks(monkeypatch: pytest.MonkeyPatch) -> _SuccessKwargsCapture:
    capture: Final = _SuccessKwargsCapture()
    monkeypatch.setattr(litellm, "callbacks", [_ConvertStreamDeploymentHook(), capture])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    return capture


async def _wait_for_success_kwargs(capture: _SuccessKwargsCapture, count: int = 1) -> dict[str, object]:
    for _ in range(50):
        if len(capture.success_kwargs) >= count and not _PENDING_CACHE_WRITES:
            break
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.2)
    assert len(capture.success_kwargs) == count
    return capture.success_kwargs[-1]


def _assert_cache_hit_logged_as_stream(capture: _SuccessKwargsCapture, success_kwargs: dict[str, object]) -> None:
    standard_logging_object: Final = success_kwargs["standard_logging_object"]
    assert isinstance(standard_logging_object, dict)
    assert standard_logging_object["cache_hit"] is True
    assert standard_logging_object["stream"] is True
    assert success_kwargs["stream"] is True
    assert capture.stream_event_responses == []


@pytest.mark.asyncio
async def test_wrapper_async_logs_converted_chat_stream_with_standard_logging_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture: Final = _install_converted_stream_callbacks(monkeypatch)

    response: Final = await litellm.acompletion(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        mock_response="converted stream body",
        num_retries=0,
    )
    assert isinstance(response, CustomStreamWrapper)
    chunks: Final = [chunk async for chunk in response]
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "converted stream body"

    success_kwargs: Final = await _wait_for_success_kwargs(capture)
    standard_logging_object: Final = success_kwargs["standard_logging_object"]
    assert isinstance(standard_logging_object, dict)
    assert standard_logging_object["response_cost"] > 0
    assert standard_logging_object["stream"] is True
    assert success_kwargs["stream"] is True


class _RewritingSuccessDeploymentHook(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen_responses: tuple[object, ...] = ()

    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> ModelResponse | None:
        self.seen_responses = (*self.seen_responses, response)
        if not isinstance(response, ModelResponse):
            return None
        choice: Final = response.choices[0]
        if not isinstance(choice, Choices):
            return None
        rewritten_message: Final = choice.message.model_copy(update={"content": "rewritten by deployment hook"})
        return response.model_copy(update={"choices": [choice.model_copy(update={"message": rewritten_message})]})


@pytest.mark.asyncio
async def test_wrapper_async_runs_success_deployment_hook_on_converted_chat_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_converted_stream_callbacks(monkeypatch)
    hook: Final = _RewritingSuccessDeploymentHook()
    monkeypatch.setattr(litellm, "callbacks", [_ConvertStreamDeploymentHook(), hook])

    response: Final = await litellm.acompletion(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        mock_response="converted stream body",
        num_retries=0,
    )
    assert isinstance(response, CustomStreamWrapper)
    chunks: Final = [chunk async for chunk in response]

    assert len(hook.seen_responses) == 1
    seen: Final = hook.seen_responses[0]
    assert isinstance(seen, ModelResponse)
    assert seen.choices[0].message.content == "converted stream body"
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "rewritten by deployment hook"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("completion_stream", "call_type"),
    [
        (iter([ModelResponse(model="gpt-5.6")]), "acompletion"),
        (MockResponseIterator(model_response=ModelResponse(model="gpt-5.6")), "not_a_call_type"),
    ],
    ids=["real_provider_stream", "unmapped_call_type"],
)
async def test_converted_chat_stream_hook_skips_unhandled_wrappers(
    monkeypatch: pytest.MonkeyPatch, completion_stream: object, call_type: str
) -> None:
    hook: Final = _RewritingSuccessDeploymentHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    wrapper: Final = CustomStreamWrapper(
        completion_stream=completion_stream, model="gpt-5.6", logging_obj=MagicMock(), custom_llm_provider="openai"
    )

    await _run_success_deployment_hook_on_converted_chat_stream(
        result=wrapper, request_data={"model": "gpt-5.6"}, call_type=call_type
    )

    assert hook.seen_responses == ()
    assert wrapper.completion_stream is completion_stream


class _ChatShapedSuccessDeploymentHook(CustomLogger):
    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> None:
        raise AttributeError(f"{type(response).__name__!r} object has no attribute 'choices'")


class _RecordingSuccessDeploymentHook(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen_responses: tuple[object, ...] = ()

    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> None:
        self.seen_responses = (*self.seen_responses, response)


_SUCCESS_RESPONSES_BY_CALL_TYPE: Final = (
    pytest.param(
        VideoObject(id="video_abc", object="video", status="queued", model="sora-2", seconds="4", size="720x1280"),
        CallTypes.avideo_generation,
        id="video",
    ),
    pytest.param(EmbeddingResponse(model="text-embedding-3-small"), CallTypes.aembedding, id="embedding"),
    pytest.param(
        ResponsesAPIResponse(
            id="resp_abc",
            created_at=1,
            output=[],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
            model="gpt-5.6",
        ),
        CallTypes.aresponses,
        id="responses",
    ),
    pytest.param(ImageResponse(), CallTypes.aimage_generation, id="image"),
    pytest.param(RerankResponse(id="rerank_abc"), CallTypes.arerank, id="rerank"),
    pytest.param(TranscriptionResponse(text="hi"), CallTypes.atranscription, id="transcription"),
    pytest.param(ModelResponse(model="gpt-5.6"), CallTypes.acompletion, id="chat"),
    pytest.param(ModelResponse(model="claude-sonnet-4-5"), CallTypes.aanthropic_messages, id="anthropic_messages"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("response", "call_type"), _SUCCESS_RESPONSES_BY_CALL_TYPE)
async def test_success_deployment_hook_raising_keeps_response_and_runs_later_hooks(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, response: object, call_type: CallTypes
) -> None:
    second_hook: Final = _RecordingSuccessDeploymentHook()
    monkeypatch.setattr(litellm, "callbacks", [_ChatShapedSuccessDeploymentHook(), second_hook])

    with caplog.at_level(logging.ERROR, logger=verbose_logger.name):
        result: Final = await async_post_call_success_deployment_hook(
            request_data={"model": "m"}, response=response, call_type=call_type
        )

    assert result is response
    assert second_hook.seen_responses == (response,)
    failure_logs: Final = tuple(
        r for r in caplog.records if "async_post_call_success_deployment_hook error" in r.message
    )
    assert len(failure_logs) == 1
    assert "_ChatShapedSuccessDeploymentHook" in failure_logs[0].message
    assert str(call_type) in failure_logs[0].message
    assert failure_logs[0].exc_info is not None


@pytest.mark.asyncio
async def test_success_deployment_hook_raising_keeps_earlier_hook_rewrite(monkeypatch: pytest.MonkeyPatch) -> None:
    rewriter: Final = _RewritingSuccessDeploymentHook()
    trailing_hook: Final = _RecordingSuccessDeploymentHook()
    monkeypatch.setattr(litellm, "callbacks", [rewriter, _ChatShapedSuccessDeploymentHook(), trailing_hook])
    original: Final = ModelResponse(model="gpt-5.6")

    result: Final = await async_post_call_success_deployment_hook(
        request_data={"model": "gpt-5.6"}, response=original, call_type=CallTypes.acompletion
    )

    assert isinstance(result, ModelResponse)
    assert result is not original
    assert result.choices[0].message.content == "rewritten by deployment hook"
    assert trailing_hook.seen_responses == (result,)


_VLLM_PARIS_TOKEN_IDS: Final = [785, 6722, 315, 9625, 374, 12095, 13]


def _mock_vllm_chat_answer(monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx.post("http://vllm.invalid/v1/chat/completions").respond(
        json={
            "id": "chatcmpl-vllm",
            "object": "chat.completion",
            "created": 1,
            "model": "Qwen/Qwen3-0.6B",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "token_ids": _VLLM_PARIS_TOKEN_IDS,
                    "message": {"role": "assistant", "content": answer},
                    "logprobs": {"content": [{"token": answer, "logprob": -0.1, "bytes": None, "top_logprobs": []}]},
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "served_answer", "served_token_ids"),
    [
        ("The capital of France is Paris.", "The capital of France is [KEYWORD_REDACTED].", None),
        ("The capital of France is Lyon.", "The capital of France is Lyon.", _VLLM_PARIS_TOKEN_IDS),
    ],
    ids=["masked", "untouched"],
)
@respx.mock
async def test_model_level_masking_guardrail_drops_vllm_token_data_of_the_answer_it_rewrote(
    monkeypatch: pytest.MonkeyPatch, answer: str, served_answer: str, served_token_ids: object
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import (
        ContentFilterGuardrail,
    )
    from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks

    mask_paris: Final = ContentFilterGuardrail(
        guardrail_name="mask-paris",
        blocked_words=[BlockedWord(keyword="Paris", action=ContentFilterAction.MASK)],
        event_hook=GuardrailEventHooks.post_call,
    )
    monkeypatch.setattr(litellm, "callbacks", [mask_paris])
    _mock_vllm_chat_answer(monkeypatch, answer)

    response: Final = await litellm.acompletion(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        api_base="http://vllm.invalid/v1",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        return_token_ids=True,
        guardrails=["mask-paris"],
        num_retries=0,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == served_answer
    assert response.choices[0].provider_specific_fields["token_ids"] == served_token_ids
    assert (getattr(response.choices[0], "logprobs", None) is None) is (served_token_ids is None)
    assert mask_paris.post_call_already_checked({}, response) is True


class _SearchResultsDeploymentHook(CustomLogger):
    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> ModelResponse | None:
        if not isinstance(response, ModelResponse):
            return None
        choice: Final = response.choices[0]
        if not isinstance(choice, Choices):
            return None
        cited_message: Final = choice.message.model_copy(
            update={
                "provider_specific_fields": {
                    **(choice.message.provider_specific_fields or {}),
                    "search_results": [{"object": "vector_store.search_results.page", "data": []}],
                }
            }
        )
        return response.model_copy(update={"choices": [choice.model_copy(update={"message": cited_message})]})


@pytest.mark.asyncio
@respx.mock
async def test_deployment_hook_that_only_attaches_search_results_keeps_vllm_token_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_SearchResultsDeploymentHook()])
    _mock_vllm_chat_answer(monkeypatch, "The capital of France is Paris.")

    response: Final = await litellm.acompletion(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        api_base="http://vllm.invalid/v1",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        return_token_ids=True,
        num_retries=0,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.provider_specific_fields["search_results"][0]["data"] == []
    assert response.choices[0].provider_specific_fields["token_ids"] == _VLLM_PARIS_TOKEN_IDS
    assert getattr(response.choices[0], "logprobs", None) is not None


_VLLM_ROME_TOKEN_IDS: Final = [785, 6722, 315, 15344, 374, 21718, 13]


class _ReaskingDeploymentHook(CustomLogger):
    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> ModelResponse | None:
        if not isinstance(response, ModelResponse):
            return None
        choice: Final = response.choices[0]
        if not isinstance(choice, Choices):
            return None
        rome: Final = choice.model_copy(
            update={
                "message": choice.message.model_copy(update={"content": "The capital of Italy is Rome."}),
                "token_ids": _VLLM_ROME_TOKEN_IDS,
                "provider_specific_fields": {"token_ids": _VLLM_ROME_TOKEN_IDS},
                "logprobs": None,
            }
        )
        return response.model_copy(update={"choices": [rome]})


@pytest.mark.asyncio
@respx.mock
async def test_model_level_masking_guardrail_drops_token_data_of_a_new_answer_an_earlier_hook_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import (
        ContentFilterGuardrail,
    )
    from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks

    mask_rome: Final = ContentFilterGuardrail(
        guardrail_name="mask-rome",
        blocked_words=[BlockedWord(keyword="Rome", action=ContentFilterAction.MASK)],
        event_hook=GuardrailEventHooks.post_call,
    )
    monkeypatch.setattr(litellm, "callbacks", [_ReaskingDeploymentHook(), mask_rome])
    _mock_vllm_chat_answer(monkeypatch, "The capital of France is Paris.")

    response: Final = await litellm.acompletion(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        api_base="http://vllm.invalid/v1",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        return_token_ids=True,
        guardrails=["mask-rome"],
        num_retries=0,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "The capital of Italy is [KEYWORD_REDACTED]."
    assert response.choices[0].provider_specific_fields["token_ids"] is None


def _masking_patch(view: object, word: str) -> Patch | None:
    response: Final = getattr(view, "response")  # noqa: B009  # the view's declared field
    if not isinstance(response, ModelResponse):
        return None
    masked: Final = response.model_copy(deep=True)
    choice: Final = masked.choices[0]
    if not isinstance(choice, Choices) or choice.message.content is None:
        return None
    choice.message.content = choice.message.content.replace(word, "[MASKED]")
    return Patch().set(Field.response, masked)


class _ParisMaskingDeploymentV2(CustomLoggerV2):
    @on(Hook.post_deployment_success, reads={Field.response}, writes={Field.response})
    async def post_success(self, view: object, ctx: CallContext[object]) -> Patch | None:
        return _masking_patch(view, "Paris")


class _RomeMaskingDeploymentV2(CustomLoggerV2):
    @on(Hook.post_deployment_success, reads={Field.response}, writes={Field.response})
    async def post_success(self, view: object, ctx: CallContext[object]) -> Patch | None:
        return _masking_patch(view, "Rome")


class _RomeReaskingDeploymentV2(CustomLoggerV2):
    @on(Hook.post_deployment_success, reads={Field.response}, writes={Field.response})
    async def post_success(self, view: object, ctx: CallContext[object]) -> Patch | None:
        rome: Final = await _ReaskingDeploymentHook().async_post_call_success_deployment_hook(
            {}, getattr(view, "response"), None  # noqa: B009  # the view's declared field
        )
        return None if rome is None else Patch().set(Field.response, rome)


@pytest.mark.asyncio
@respx.mock
async def test_v2_deployment_callback_that_masks_the_answer_drops_vllm_token_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ParisMaskingDeploymentV2()])
    _mock_vllm_chat_answer(monkeypatch, "The capital of France is Paris.")

    response: Final = await litellm.acompletion(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        api_base="http://vllm.invalid/v1",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        return_token_ids=True,
        num_retries=0,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "The capital of France is [MASKED]."
    assert response.choices[0].provider_specific_fields["token_ids"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("callbacks", "served_answer", "served_token_ids"),
    [
        (
            [_RomeReaskingDeploymentV2(), _RomeMaskingDeploymentV2()],
            "The capital of Italy is [MASKED].",
            None,
        ),
        ([_RomeReaskingDeploymentV2()], "The capital of Italy is Rome.", _VLLM_ROME_TOKEN_IDS),
    ],
    ids=["masked-by-a-later-v2-callback", "left-alone"],
)
@respx.mock
async def test_v2_deployment_callbacks_check_token_data_of_a_new_answer_after_each_callback(
    monkeypatch: pytest.MonkeyPatch, callbacks: list[CustomLoggerV2], served_answer: str, served_token_ids: object
) -> None:
    monkeypatch.setattr(litellm, "callbacks", callbacks)
    _mock_vllm_chat_answer(monkeypatch, "The capital of France is Paris.")

    response: Final = await litellm.acompletion(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        api_base="http://vllm.invalid/v1",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        return_token_ids=True,
        num_retries=0,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == served_answer
    assert response.choices[0].provider_specific_fields["token_ids"] == served_token_ids


class _GuardrailBlocked(Exception):
    pass


class _BlockingSuccessDeploymentGuardrail(CustomGuardrail):
    async def async_post_call_success_deployment_hook(
        self, request_data: dict, response: LLMResponseTypes, call_type: CallTypes | None
    ) -> LLMResponseTypes | None:
        raise _GuardrailBlocked("Violated moderation policy")


@pytest.mark.asyncio
async def test_success_deployment_hook_still_propagates_guardrail_block(monkeypatch: pytest.MonkeyPatch) -> None:
    later_hook: Final = _RewritingSuccessDeploymentHook()
    monkeypatch.setattr(
        litellm, "callbacks", [_BlockingSuccessDeploymentGuardrail(guardrail_name="blocking"), later_hook]
    )

    with pytest.raises(_GuardrailBlocked):
        await async_post_call_success_deployment_hook(
            request_data={"model": "gpt-5.6"}, response=ModelResponse(model="gpt-5.6"), call_type=CallTypes.acompletion
        )

    assert later_hook.seen_responses == ()


@pytest.mark.asyncio
@respx.mock
async def test_wrapper_async_leaves_success_deployment_hook_off_requested_fake_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hook: Final = _RewritingSuccessDeploymentHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx.post("http://fake-stream.invalid/api/v1/run/flow-1").respond(
        json={"outputs": [{"outputs": [{"results": {"message": {"text": "plain stream body"}}}]}]}
    )

    response: Final = await litellm.acompletion(
        model="langflow/flow-1",
        api_base="http://fake-stream.invalid",
        api_key="fake-key",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        num_retries=0,
    )
    assert isinstance(response, CustomStreamWrapper)
    assert isinstance(response.completion_stream, MockResponseIterator)
    chunks: Final = [chunk async for chunk in response]

    assert hook.seen_responses == ()
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "plain stream body"


@pytest.mark.asyncio
@respx.mock
async def test_wrapper_async_logs_converted_responses_stream_with_standard_logging_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator

    capture: Final = _install_converted_stream_callbacks(monkeypatch)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx.post("https://api.openai.com/v1/responses").respond(
        json={
            "id": "resp_converted",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_converted",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "converted stream body", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        }
    )

    response: Final = await litellm.aresponses(
        model="openai/gpt-5.6", input="hi", stream=True, api_key="sk-test", num_retries=0
    )
    assert isinstance(response, BaseResponsesAPIStreamingIterator)
    events: Final = [event async for event in response]
    assert events[-1].type == "response.completed"

    success_kwargs: Final = await _wait_for_success_kwargs(capture)
    standard_logging_object: Final = success_kwargs["standard_logging_object"]
    assert isinstance(standard_logging_object, dict)
    assert standard_logging_object["response_cost"] > 0
    assert standard_logging_object["stream"] is True
    assert success_kwargs["stream"] is True


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"metadata": {"model_group": "g"}}, True),
        ({"litellm_metadata": {"model_group": "g"}}, True),
        ({"metadata": {"user": "u"}, "litellm_metadata": {"user": "u"}}, False),
        ({}, False),
        ({"metadata": None}, False),
    ],
)
def test_is_litellm_router_call_reads_both_metadata_buckets(kwargs: Mapping[str, object], expected: bool) -> None:
    assert _is_litellm_router_call(kwargs) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
async def test_router_aresponses_does_not_run_sdk_retries(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    model_list: Final = [
        {
            "model_name": "responses-retry",
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "api_key": "sk-test",
                "api_base": "https://responses-retry.local/v1",
                "num_retries": 2,
            },
        }
    ]
    router: Final = litellm.Router(model_list=model_list, num_retries=0, retry_after=0, disable_cooldowns=True)

    try:
        with respx.mock(assert_all_called=True) as respx_mock:
            upstream: Final = respx_mock.post("https://responses-retry.local/v1/responses").mock(
                return_value=httpx.Response(
                    503,
                    headers={"retry-after": "0"},
                    json={"error": {"message": "model is down", "type": "server_error"}},
                )
            )
            with pytest.raises(litellm.ServiceUnavailableError):
                await router.aresponses(model="responses-retry", input="hi", stream=stream)

        assert upstream.call_count == 3
    finally:
        router.discard()
        litellm.in_memory_llm_clients_cache.flush_cache()


SYNC_ROUTER_RETRIED_CALLS: Final[dict[str, tuple[str, Callable[[litellm.Router], object]]]] = {
    "responses": ("/v1/responses", lambda router: router.responses(model="responses-retry", input="hi")),
    "generate_content": (
        "/v1/chat/completions",
        lambda router: router.generate_content(
            model="responses-retry", contents=[{"role": "user", "parts": [{"text": "hi"}]}]
        ),
    ),
}


def _count_sync_router_attempts(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, router_num_retries: int, deployment_num_retries: int | None
) -> int:
    path, call = SYNC_ROUTER_RETRIED_CALLS[endpoint]
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    retries: Final = {} if deployment_num_retries is None else {"num_retries": deployment_num_retries}
    model_list: Final = [
        {
            "model_name": "responses-retry",
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "api_key": "sk-test",
                "api_base": "https://responses-retry.local/v1",
                **retries,
            },
        }
    ]
    router: Final = litellm.Router(
        model_list=model_list, num_retries=router_num_retries, retry_after=0, disable_cooldowns=True
    )
    try:
        with respx.mock(assert_all_called=True) as respx_mock:
            upstream: Final = respx_mock.post(f"https://responses-retry.local{path}").mock(
                return_value=httpx.Response(
                    503,
                    headers={"retry-after": "0"},
                    json={"error": {"message": "model is down", "type": "server_error"}},
                )
            )
            with pytest.raises(litellm.ServiceUnavailableError):
                call(router)
        return upstream.call_count
    finally:
        router.discard()
        litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.parametrize("router_num_retries", [0, 1])
@pytest.mark.parametrize("endpoint", sorted(SYNC_ROUTER_RETRIED_CALLS))
def test_sync_router_call_retries_as_often_as_the_deployment_num_retries(
    monkeypatch: pytest.MonkeyPatch, router_num_retries: int, endpoint: str
) -> None:
    assert _count_sync_router_attempts(monkeypatch, endpoint, router_num_retries, deployment_num_retries=2) == 3


@pytest.mark.parametrize("endpoint", sorted(SYNC_ROUTER_RETRIED_CALLS))
def test_sync_router_call_does_not_nest_the_global_num_retries_under_router_retries(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    monkeypatch.setattr(litellm, "num_retries", 2)
    assert _count_sync_router_attempts(monkeypatch, endpoint, router_num_retries=1, deployment_num_retries=None) == 2


@pytest.mark.asyncio
async def test_aresponses_uses_sdk_retries_without_router(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()

    try:
        with respx.mock(assert_all_called=True) as respx_mock:
            upstream: Final = respx_mock.post("https://responses-direct.local/v1/responses").mock(
                return_value=httpx.Response(
                    503,
                    headers={"retry-after": "0"},
                    json={"error": {"message": "model is down", "type": "server_error"}},
                )
            )
            with pytest.raises(litellm.ServiceUnavailableError):
                await litellm.aresponses(
                    model="openai/gpt-4o-mini",
                    input="hi",
                    api_base="https://responses-direct.local/v1",
                    api_key="k",
                    num_retries=2,
                )

        assert upstream.call_count == 3
    finally:
        litellm.in_memory_llm_clients_cache.flush_cache()


def test_responses_uses_sdk_retries_without_router(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()

    try:
        with respx.mock(assert_all_called=True) as respx_mock:
            upstream: Final = respx_mock.post("https://responses-sync.local/v1/responses").mock(
                return_value=httpx.Response(
                    503,
                    headers={"retry-after": "0"},
                    json={"error": {"message": "model is down", "type": "server_error"}},
                )
            )
            with pytest.raises(litellm.ServiceUnavailableError):
                litellm.responses(
                    model="openai/gpt-4o-mini",
                    input="hi",
                    api_base="https://responses-sync.local/v1",
                    api_key="k",
                    num_retries=2,
                )

        assert upstream.call_count == 3
    finally:
        litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.asyncio
async def test_wrapper_async_replays_cached_converted_chat_stream_as_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture: Final = _install_converted_stream_callbacks(monkeypatch)
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    request: Final = {
        "model": "gpt-5.6",
        "messages": [{"role": "user", "content": "replay me from cache"}],
        "stream": True,
        "mock_response": "converted stream body",
        "num_retries": 0,
    }

    first: Final = await litellm.acompletion(**request)
    first_chunks: Final = [chunk async for chunk in first]
    assert "".join(chunk.choices[0].delta.content or "" for chunk in first_chunks) == "converted stream body"
    await _wait_for_success_kwargs(capture)

    replay: Final = await litellm.acompletion(**request)
    assert isinstance(replay, CustomStreamWrapper)
    replay_chunks: Final = [chunk async for chunk in replay]
    assert "".join(chunk.choices[0].delta.content or "" for chunk in replay_chunks) == "converted stream body"

    _assert_cache_hit_logged_as_stream(capture, await _wait_for_success_kwargs(capture, count=2))


@pytest.mark.asyncio
@respx.mock
async def test_wrapper_async_replays_cached_converted_responses_stream_as_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator

    capture: Final = _install_converted_stream_callbacks(monkeypatch)
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    route: Final = respx.post("https://api.openai.com/v1/responses").respond(
        json={
            "id": "resp_cached_converted",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_cached_converted",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "converted stream body", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        }
    )
    request: Final = {
        "model": "openai/gpt-5.6",
        "input": "replay me from cache",
        "stream": True,
        "api_key": "sk-test",
        "num_retries": 0,
    }

    first: Final = await litellm.aresponses(**request)
    assert [event async for event in first][-1].type == "response.completed"
    await _wait_for_success_kwargs(capture)

    replay: Final = await litellm.aresponses(**request)
    assert isinstance(replay, BaseResponsesAPIStreamingIterator)
    assert [event async for event in replay][-1].type == "response.completed"
    assert route.call_count == 1

    _assert_cache_hit_logged_as_stream(capture, await _wait_for_success_kwargs(capture, count=2))


class _ReadCountingInMemoryCache(InMemoryCache):
    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    def get_cache(self, key: str, **kwargs: object) -> object:
        self.reads += 1
        return super().get_cache(key, **kwargs)


_NATIVE_RESPONSES_BODY: Final = {
    "id": "resp_native_replay",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt-5.6",
    "output": [
        {
            "type": "message",
            "id": "msg_native_replay",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "native body", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
}


def _native_responses_route(stream: bool) -> respx.Route:
    if not stream:
        return respx.post("https://api.openai.com/v1/responses").respond(json=_NATIVE_RESPONSES_BODY)
    sse_body: Final = "".join(
        f"event: {event_type}\ndata: {json.dumps({'type': event_type, 'response': _NATIVE_RESPONSES_BODY})}\n\n"
        for event_type in ("response.created", "response.completed")
    )
    return respx.post("https://api.openai.com/v1/responses").respond(
        text=sse_body, headers={"content-type": "text/event-stream"}
    )


async def _drain_responses_result(result: object) -> None:
    from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator

    if isinstance(result, BaseResponsesAPIStreamingIterator):
        assert [event async for event in result][-1].type == "response.completed"
        return
    assert isinstance(result, ResponsesAPIResponse)


async def _wait_for_success_kwargs_with_input(
    capture: _SuccessKwargsCapture, input_text: str, count: int
) -> dict[str, object]:
    expected_messages: Final = [{"role": "user", "content": input_text}]

    def _logged_messages(kwargs: dict[str, object]) -> object:
        standard_logging_object: Final = kwargs.get("standard_logging_object")
        return standard_logging_object.get("messages") if isinstance(standard_logging_object, dict) else None

    def _matching() -> tuple[dict[str, object], ...]:
        return tuple(kwargs for kwargs in capture.success_kwargs if _logged_messages(kwargs) == expected_messages)

    for _ in range(50):
        if len(_matching()) >= count and not _PENDING_CACHE_WRITES:
            break
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.2)
    matching: Final = _matching()
    assert len(matching) == count
    return matching[-1]


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize(
    "supported_call_types",
    [["aresponses", "responses"], ["responses"]],
    ids=["both_call_types", "responses_only"],
)
async def test_wrapper_aresponses_reads_cache_once_and_replays_from_that_read(
    monkeypatch: pytest.MonkeyPatch, stream: bool, supported_call_types: list[CachingSupportedCallTypes]
) -> None:
    capture: Final = _install_converted_stream_callbacks(monkeypatch)
    monkeypatch.setattr(litellm, "callbacks", [capture])
    counting: Final = _ReadCountingInMemoryCache()
    monkeypatch.setattr(
        litellm, "cache", Cache(type="local", _backend=counting, supported_call_types=supported_call_types)
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    route: Final = _native_responses_route(stream)
    request: Final = {
        "model": "openai/gpt-5.6",
        "input": "read me once",
        "stream": stream,
        "api_key": "sk-test",
        "num_retries": 0,
    }

    await _drain_responses_result(await litellm.aresponses(**request))
    await _wait_for_success_kwargs_with_input(capture, request["input"], count=1)
    assert counting.reads == 1, "aresponses must look the response cache up once, not again on the executor thread"

    await _drain_responses_result(await litellm.aresponses(**request))
    assert counting.reads == 2
    assert route.call_count == 1, "the single async cache read must hit the key the first call stored"
    success_kwargs: Final = await _wait_for_success_kwargs_with_input(capture, request["input"], count=2)
    standard_logging_object: Final = success_kwargs["standard_logging_object"]
    assert isinstance(standard_logging_object, dict)
    assert standard_logging_object["cache_hit"] is True


def test_function_setup_failure_after_logging_construction_restores_context(monkeypatch):
    """If function_setup() constructs Logging() (which already mutated
    trace_id_var/session_id_var in __init__) but then raises before returning,
    the caller's wrapper() never gets a logging_obj reference to restore from.
    function_setup()'s own except block must restore the correlation context
    itself in that case, or it leaks into every subsequent log line in this
    thread/task until something unrelated happens to reset it."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("simulated failure after Logging() construction")

    monkeypatch.setattr(Logging, "update_environment_variables", _boom)

    trace_id_var.set("pre-setup-failure-trace")
    session_id_var.set("pre-setup-failure-session")
    try:
        with pytest.raises(RuntimeError, match="simulated failure"):
            litellm.completion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "hi"}],
                mock_response="Hello there!",
                litellm_session_id="doomed-call-session",
                num_retries=0,
            )
        assert trace_id_var.get() == "pre-setup-failure-trace"
        assert session_id_var.get() == "pre-setup-failure-session"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_function_setup_failure_log_line_shows_outer_not_doomed_ids(monkeypatch):
    """The 'Error in function_setup' diagnostic log line itself must be stamped
    with the outer/pre-call correlation ids, not the doomed call's own ids -
    restoring context must happen *before* logging the exception, not after,
    since the failed call never produces a usable logging object for anything
    else to be attributed to."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("simulated failure after Logging() construction")

    monkeypatch.setattr(Logging, "update_environment_variables", _boom)

    lg, cap = _make_capture_logger("test.function_setup_failure_log_order")
    # verbose_logger is a distinct, module-level logger from our throwaway one -
    # temporarily attach the same capture handler so we see its own emitted record.
    verbose_logger.addHandler(cap)
    try:
        trace_id_var.set("outer-trace")
        session_id_var.set("outer-session")
        with pytest.raises(RuntimeError, match="simulated failure"):
            litellm.completion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "hi"}],
                mock_response="Hello there!",
                litellm_session_id="doomed-call-session",
                num_retries=0,
            )
        setup_failure_records = [r for r in cap.records if "Error in function_setup" in r.get("message", "")]
        assert len(setup_failure_records) == 1
        record = setup_failure_records[0]
        assert record.get("session_id") == "outer-session"
        assert record.get("trace_id") == "outer-trace"
    finally:
        verbose_logger.removeHandler(cap)
        trace_id_var.set("")
        session_id_var.set("")


WEBSEARCH_INTERNAL_CONTROL_FIELDS = (
    "_websearch_interception_emit_native_blocks",
    "_websearch_interception_converted_stream",
    "_websearch_interception_stream_options",
)


def test_websearch_interception_control_fields_never_reach_the_provider():
    """The web-search interception hooks stamp these onto kwargs to carry state
    across the agentic loop. Anything the param builder does not recognize is
    swept into the provider request, and a provider that validates its body
    rejects the whole call: Bedrock Converse answers
    `_websearch_interception_emit_native_blocks: Extra inputs are not permitted`
    with a 400, so enabling interception breaks every request it touches.

    Their code-interpreter counterparts are already registered; these were not.
    """
    kwargs = {
        "a_real_provider_specific_param": 1,
        **{field: True for field in WEBSEARCH_INTERNAL_CONTROL_FIELDS},
    }

    non_default = get_non_default_completion_params(kwargs)

    assert non_default == {"a_real_provider_specific_param": 1}, (
        "web-search interception control fields leaked into the provider params: "
        f"{sorted(set(non_default) - {'a_real_provider_specific_param'})}"
    )
    assert set(WEBSEARCH_INTERNAL_CONTROL_FIELDS) <= set(all_litellm_params)


@pytest.mark.parametrize("stash_key", STREAM_OPTIONS_STASH_KEYS)
def test_converted_stream_options_stash_never_reaches_the_provider(stash_key: str):
    non_default: Final = get_non_default_completion_params(
        {"a_real_provider_specific_param": 1, stash_key: {"include_usage": True}}
    )

    assert non_default == {"a_real_provider_specific_param": 1}


def test_get_litellm_params_keys_never_reach_the_provider():
    """Bridges (chat <-> Responses, agentic loop follow-ups) forward litellm_params as
    `completion()` kwargs. Any key the param builder does not recognize is swept into
    extra_body, and OpenAI rejects the call with `Unknown parameter: 'model_alias_map'`.
    """
    litellm_param_keys = frozenset(get_litellm_params()) - {"drop_params"}
    kwargs = {
        "a_real_provider_specific_param": 1,
        "model_alias_map": {"alias": "gpt-5.4"},
        **{key: "configured-value" for key in litellm_param_keys - {"model_alias_map"}},
    }

    non_default = get_non_default_completion_params(kwargs)

    assert non_default == {"a_real_provider_specific_param": 1}, (
        "litellm params leaked into the provider params: "
        f"{sorted(set(non_default) - {'a_real_provider_specific_param'})}"
    )


def test_addressed_response_id_never_reaches_the_provider():
    kwargs = {
        "a_real_provider_specific_param": 1,
        ADDRESSED_RESPONSE_ID_FIELD: "resp_addressed-by-the-client",
    }

    non_default = get_non_default_completion_params(kwargs)

    assert non_default == {"a_real_provider_specific_param": 1}, (
        "the addressed response id leaked into the provider params: "
        f"{sorted(set(non_default) - {'a_real_provider_specific_param'})}"
    )


CONFIGURED_BEDROCK_BATCH_VALUES: Final[Mapping[str, object]] = MappingProxyType(
    {"bedrock_tags": [{"key": "team", "value": "configured-value"}], "aws_bedrock_control_plane_regional_fallback": False}
)


def test_bedrock_batch_params_never_reach_the_provider():
    """A Bedrock managed-batch deployment carries aws_batch_role_arn / s3_* /
    bedrock_tags in its litellm_params, and the same deployment also serves chat.
    Anything the param builder does not recognize is swept into extra_body, so
    Bedrock rejects the whole call: `aws_batch_role_arn: Extra inputs are not
    permitted` (Anthropic models) or `extraneous key [aws_batch_role_arn] is not
    permitted` (Nova/Llama/Titan), turning every non-batch request to that
    deployment into a 400.

    The batch path is unaffected by registering them, because GenericLiteLLMParams
    is extra="allow" and preserves them into litellm_params for the batch and files
    transformations that read them.
    """
    configured = {
        field: CONFIGURED_BEDROCK_BATCH_VALUES.get(field, "configured-value") for field in bedrock_batch_litellm_params
    }
    kwargs = {"a_real_provider_specific_param": 1, **configured}

    non_default = get_non_default_completion_params(dict(kwargs))

    assert non_default == {"a_real_provider_specific_param": 1}, (
        "bedrock batch params leaked into the provider params: "
        f"{sorted(set(non_default) - {'a_real_provider_specific_param'})}"
    )
    assert set(bedrock_batch_litellm_params) <= set(all_litellm_params)

    batch_params = dict(GenericLiteLLMParams(**kwargs))
    assert all(batch_params.get(field) == configured[field] for field in bedrock_batch_litellm_params), (
        "registering these must not strip them from the batch path: "
        f"{sorted(f for f in bedrock_batch_litellm_params if batch_params.get(f) != configured[f])}"
    )

    normalized = CredentialLiteLLMParams.model_validate(
        GenericLiteLLMParams(**kwargs).model_dump(exclude_none=True)
    ).model_dump(exclude_none=True)
    assert all(normalized.get(field) == configured[field] for field in bedrock_batch_litellm_params), (
        "credential normalization dropped batch params before the transformation: "
        f"{sorted(f for f in bedrock_batch_litellm_params if normalized.get(f) != configured[f])}"
    )


def test_documented_batch_s3_credentials_never_reach_the_provider():
    """The Bedrock batch docs tell users to put s3_access_key_id, s3_secret_access_key
    and s3_encryption_key_id on the deployment. Left unregistered they are swept into
    additionalModelRequestFields, Bedrock 400s ordinary chat on that deployment with
    `s3_secret_access_key: Extra inputs are not permitted`, and the S3 secret is sent
    to the provider and printed in the debug log (LIT-8290).
    """
    configured = {
        "s3_access_key_id": "configured-access-key-id",
        "s3_secret_access_key": "configured-secret-access-key",
        "s3_encryption_key_id": "arn:aws:kms:us-east-1:000000000000:key/configured",
    }
    kwargs = {"a_real_provider_specific_param": 1, **configured}

    non_default = get_non_default_completion_params(dict(kwargs))

    assert non_default == {"a_real_provider_specific_param": 1}, (
        "documented batch S3 credentials leaked into the provider params: "
        f"{sorted(set(non_default) - {'a_real_provider_specific_param'})}"
    )

    batch_params = dict(GenericLiteLLMParams(**kwargs))
    assert {field: batch_params.get(field) for field in configured} == configured, (
        "registering these must not strip them from the batch path"
    )


def test_client_side_timeout_marker_never_reaches_the_provider():
    """The proxy stamps kwargs["client_side_timeout"] = True whenever a request carries
    a caller-supplied timeout (body timeout / request_timeout / stream_timeout or the
    x-litellm-timeout headers) so the router can skip cooldowns on the resulting 408s.
    The marker is only meaningful to the router, so it must be filtered out of the
    provider params: swept into extra_body / additionalModelRequestFields it turns every
    timed-out request into a provider 400 (`client_side_timeout: Extra inputs are not
    permitted`)."""
    kwargs = {"a_real_provider_specific_param": 1, "client_side_timeout": True}

    non_default = get_non_default_completion_params(kwargs)

    assert non_default == {"a_real_provider_specific_param": 1}, (
        "client_side_timeout leaked into the provider params: "
        f"{sorted(set(non_default) - {'a_real_provider_specific_param'})}"
    )


class _RecordingDeploymentFailureLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[dict, Exception, CallTypes | None, int | None]] = []

    async def async_post_call_failure_deployment_hook(self, request_data, exception, call_type, fallback_depth=None):
        self.calls.append((request_data, exception, call_type, fallback_depth))


@pytest.mark.asyncio
async def test_async_post_call_failure_deployment_hook_calls_custom_logger_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dispatcher must call the CustomLogger hook with an equivalent exception (not
    necessarily the same object - see test_..._snapshots_exception_so_callback_mutations_..._
    below) and the call_type resolved to its CallTypes enum member."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    exc = ValueError("deployment failed")
    await async_post_call_failure_deployment_hook(
        request_data={"model": "gpt-4o-mini"}, exception=exc, call_type="acompletion"
    )

    assert len(recorder.calls) == 1
    request_data, received_exc, call_type, fallback_depth = recorder.calls[0]
    assert request_data == {"model": "gpt-4o-mini"}
    assert isinstance(received_exc, ValueError)
    assert str(received_exc) == str(exc)
    assert call_type == CallTypes.acompletion
    assert fallback_depth is None


@pytest.mark.asyncio
async def test_async_post_call_failure_deployment_hook_falls_back_to_none_call_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrecognized call_type string must resolve to None rather than raising."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    await async_post_call_failure_deployment_hook(
        request_data={}, exception=ValueError("x"), call_type="not_a_real_call_type"
    )

    assert recorder.calls[0][2] is None


@pytest.mark.asyncio
async def test_async_post_call_failure_deployment_hook_passes_through_fallback_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fallback_depth on request_data (set by Router on each fallback hop) must reach the
    callback unchanged, so a subscriber can tell which fallback hop this failure is from."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    await async_post_call_failure_deployment_hook(
        request_data={"fallback_depth": 2}, exception=ValueError("x"), call_type="acompletion"
    )

    assert recorder.calls[0][3] == 2


@pytest.mark.asyncio
async def test_async_post_call_failure_deployment_hook_fallback_depth_defaults_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fallback_depth must be None, not raise or pass through garbage, when request_data has
    no fallback_depth at all (first attempt, or a bare SDK call with no Router) or a
    non-int value there."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    await async_post_call_failure_deployment_hook(request_data={}, exception=ValueError("x"), call_type="acompletion")
    await async_post_call_failure_deployment_hook(
        request_data={"fallback_depth": "not-an-int"}, exception=ValueError("y"), call_type="acompletion"
    )

    assert recorder.calls[0][3] is None
    assert recorder.calls[1][3] is None


@pytest.mark.asyncio
async def test_async_post_call_failure_deployment_hook_swallows_callback_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A callback that raises inside the hook must not propagate out of the dispatcher."""

    class ExplodingLogger(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.called = False

        async def async_post_call_failure_deployment_hook(
            self, request_data, exception, call_type, fallback_depth=None
        ):
            self.called = True
            raise RuntimeError("hook exploded")

    exploding_logger = ExplodingLogger()
    monkeypatch.setattr(litellm, "callbacks", [exploding_logger])

    await async_post_call_failure_deployment_hook(request_data={}, exception=ValueError("x"), call_type="acompletion")

    assert exploding_logger.called


@pytest.mark.asyncio
async def test_async_post_call_failure_deployment_hook_skips_non_custom_logger_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Callable (function-based) callbacks are not CustomLogger instances and must be skipped."""
    called: list[bool] = []

    async def fn_callback(*args: object, **kwargs: object) -> None:
        called.append(True)

    monkeypatch.setattr(litellm, "callbacks", [fn_callback])

    await async_post_call_failure_deployment_hook(request_data={}, exception=ValueError("x"), call_type="acompletion")

    assert called == []


@pytest.mark.asyncio
async def test_wrapper_async_fires_post_call_failure_deployment_hook_once_per_failed_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a failed deployment call must reach async_post_call_failure_deployment_hook
    exactly once, sourced from wrapper_async's own except block rather than the dedup-gated
    async_log_failure_event path, which would miss retries/fallback chain attempts 2+."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    with pytest.raises(litellm.AuthenticationError):
        await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini"),
        )

    assert len(recorder.calls) == 1
    _, received_exc, call_type, fallback_depth = recorder.calls[0]
    assert isinstance(received_exc, litellm.AuthenticationError)
    assert call_type == CallTypes.acompletion
    assert fallback_depth is None


@pytest.mark.asyncio
async def test_wrapper_async_raises_original_exception_even_if_hook_callback_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken async_post_call_failure_deployment_hook override must never shadow the real
    exception the caller is waiting on."""

    class ExplodingLogger(CustomLogger):
        async def async_post_call_failure_deployment_hook(
            self, request_data, exception, call_type, fallback_depth=None
        ):
            raise RuntimeError("hook exploded")

    monkeypatch.setattr(litellm, "callbacks", [ExplodingLogger()])

    with pytest.raises(litellm.AuthenticationError, match="bad key"):
        await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini"),
        )


@pytest.mark.asyncio
async def test_wrapper_async_lets_a_cancellation_during_the_failure_hook_cancel_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hook_entered: Final = asyncio.Event()

    class HangingLogger(CustomLogger):
        async def async_post_call_failure_deployment_hook(
            self, request_data, exception, call_type, fallback_depth=None
        ):
            hook_entered.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(litellm, "callbacks", [HangingLogger()])
    call: Final = asyncio.create_task(
        litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini"),
        )
    )
    await hook_entered.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call


@pytest.mark.asyncio
async def test_router_fallback_chain_reports_increasing_fallback_depth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: a real Router fallback chain must report fallback_depth=None on the
    first, pre-fallback attempt and fallback_depth=1 on the first fallback hop - the
    concrete scenario async_post_call_failure_deployment_hook exists to make visible."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    router = litellm.Router(
        model_list=[
            {"model_name": "bad-group", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "bad-a"}},
            {"model_name": "good-group", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "bad-b"}},
        ],
        num_retries=0,
        fallbacks=[{"bad-group": ["good-group"]}],
    )

    with pytest.raises(litellm.AuthenticationError):
        await router.acompletion(
            model="bad-group",
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini"),
        )

    assert len(recorder.calls) == 2
    assert recorder.calls[0][3] is None
    assert recorder.calls[1][3] == 1


@pytest.mark.asyncio
async def test_router_multi_hop_fallback_chain_reports_depth_per_hop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: fallback_depth must keep incrementing across more than one fallback
    hop (group-a -> group-b -> group-c, all failing), not just report 1 for every
    fallback attempt regardless of how deep the chain has gone."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    router = litellm.Router(
        model_list=[
            {"model_name": "group-a", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "bad-a"}},
            {"model_name": "group-b", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "bad-b"}},
            {"model_name": "group-c", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "bad-c"}},
        ],
        num_retries=0,
        fallbacks=[{"group-a": ["group-b", "group-c"]}],
    )

    with pytest.raises(litellm.AuthenticationError):
        await router.acompletion(
            model="group-a",
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini"),
        )

    assert len(recorder.calls) == 3
    assert [call[3] for call in recorder.calls] == [None, 1, 2]


@pytest.mark.asyncio
async def test_wrapper_async_fires_post_call_failure_deployment_hook_on_internal_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a failed attempt made while is_internal_call is set (e.g. an emulated
    file-search step) must still reach async_post_call_failure_deployment_hook, matching
    async_pre_call_deployment_hook, which already fires unconditionally for such calls."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    token = is_internal_call.set(True)
    try:
        with pytest.raises(litellm.AuthenticationError):
            await litellm.acompletion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                mock_response=litellm.AuthenticationError(
                    message="bad key", llm_provider="openai", model="gpt-4o-mini"
                ),
            )
    finally:
        is_internal_call.reset(token)

    assert len(recorder.calls) == 1
    assert isinstance(recorder.calls[0][1], litellm.AuthenticationError)


def _budget_reservation(callback_bound: bool = False) -> dict:
    return {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": callback_bound}


_BUDGET_RESERVATION_CALL_KWARGS: Final = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
_BUDGET_RESERVATION_REFUSAL: Final = litellm.AuthenticationError(
    message="bad key", llm_provider="openai", model="gpt-4o"
)


@pytest.mark.asyncio
async def test_wrapper_async_claims_the_budget_reservation_for_the_cost_callback() -> None:
    reservation = _budget_reservation()

    await litellm.acompletion(
        **_BUDGET_RESERVATION_CALL_KWARGS,
        mock_response="ok",
        metadata={"user_api_key_budget_reservation": reservation},
    )

    assert reservation["callback_bound"] is True


@pytest.mark.asyncio
async def test_wrapper_async_claims_the_budget_reservation_before_the_stream_is_consumed() -> None:
    reservation = _budget_reservation()

    stream = await litellm.acompletion(
        **_BUDGET_RESERVATION_CALL_KWARGS,
        mock_response="ok",
        stream=True,
        metadata={"user_api_key_budget_reservation": reservation},
    )

    assert reservation["callback_bound"] is True
    async for _ in stream:
        pass


@pytest.mark.asyncio
async def test_wrapper_async_claims_the_budget_reservation_a_supplied_logging_object_already_saw() -> None:
    reservation = _budget_reservation()
    logging_obj, kwargs = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        **_BUDGET_RESERVATION_CALL_KWARGS,
        litellm_call_id="proxy-pre-call-setup",
        metadata={"user_api_key_budget_reservation": reservation},
    )
    assert reservation["callback_bound"] is False

    await litellm.acompletion(**kwargs, litellm_logging_obj=logging_obj, mock_response="ok")

    assert reservation["callback_bound"] is True


@pytest.mark.asyncio
async def test_wrapper_async_hands_the_budget_reservation_back_when_the_call_fails() -> None:
    reservation = _budget_reservation()

    with pytest.raises(litellm.AuthenticationError):
        await litellm.acompletion(
            **_BUDGET_RESERVATION_CALL_KWARGS,
            mock_response=_BUDGET_RESERVATION_REFUSAL,
            metadata={"user_api_key_budget_reservation": reservation},
        )

    assert reservation["callback_bound"] is False


@pytest.mark.asyncio
async def test_wrapper_async_leaves_the_budget_reservation_alone_on_internal_calls() -> None:
    claimed_by_the_outer_call = _budget_reservation(callback_bound=True)
    never_claimed = _budget_reservation()

    token = is_internal_call.set(True)
    try:
        await litellm.acompletion(
            **_BUDGET_RESERVATION_CALL_KWARGS,
            mock_response="ok",
            metadata={"user_api_key_budget_reservation": never_claimed},
        )
        with pytest.raises(litellm.AuthenticationError):
            await litellm.acompletion(
                **_BUDGET_RESERVATION_CALL_KWARGS,
                mock_response=_BUDGET_RESERVATION_REFUSAL,
                metadata={"user_api_key_budget_reservation": claimed_by_the_outer_call},
            )
    finally:
        is_internal_call.reset(token)

    assert never_claimed["callback_bound"] is False
    assert claimed_by_the_outer_call["callback_bound"] is True


@pytest.mark.asyncio
async def test_wrapper_async_does_not_fire_failure_hook_for_pre_call_budget_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a BudgetExceededError raised before any deployment call is attempted
    (the [OPTIONAL] CHECK BUDGET gate) is not a deployment attempt failure and must not
    reach async_post_call_failure_deployment_hook."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "max_budget", 0.0001)
    monkeypatch.setattr(litellm, "_current_cost", 100.0)

    with pytest.raises(litellm.BudgetExceededError):
        await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="should never be reached",
        )

    assert recorder.calls == []


@pytest.mark.asyncio
async def test_wrapper_async_does_not_fire_failure_hook_for_post_success_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: an error raised after the deployment call already succeeded (e.g. inside
    async_post_call_success_deployment_hook or post_call_processing) is not a deployment
    attempt failure and must not reach async_post_call_failure_deployment_hook. The raising
    callback is a guardrail because a plain logger's success hook error is isolated and
    logged instead of propagating out of the call."""

    class ExplodingSuccessGuardrail(CustomGuardrail):
        def __init__(self) -> None:
            super().__init__(guardrail_name="exploding")
            self.failure_calls: tuple[Exception, ...] = ()

        async def async_post_call_success_deployment_hook(
            self, request_data: Mapping[str, object], response: LLMResponseTypes, call_type: CallTypes | None
        ) -> LLMResponseTypes | None:
            raise RuntimeError("boom in success hook, model call itself succeeded")

        async def async_post_call_failure_deployment_hook(
            self,
            request_data: Mapping[str, object],
            exception: Exception,
            call_type: CallTypes | None,
            fallback_depth: int | None = None,
        ) -> None:
            self.failure_calls = (*self.failure_calls, exception)

    exploding_guardrail: Final = ExplodingSuccessGuardrail()
    monkeypatch.setattr(litellm, "callbacks", [exploding_guardrail])

    with pytest.raises(RuntimeError, match="boom in success hook"):
        await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="this call succeeds",
        )

    assert exploding_guardrail.failure_calls == ()


@pytest.mark.asyncio
async def test_wrapper_async_calls_hook_override_missing_fallback_depth_param(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: an override written before fallback_depth existed (this PR's own earlier
    proof-of-fix example used exactly this 3-arg signature) must still fire, not raise a
    TypeError on the fallback_depth keyword that gets swallowed at debug level."""

    class ThreeArgLogger(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[dict, Exception, CallTypes | None]] = []

        async def async_post_call_failure_deployment_hook(self, request_data, exception, call_type):
            self.calls.append((request_data, exception, call_type))

    three_arg_logger = ThreeArgLogger()
    monkeypatch.setattr(litellm, "callbacks", [three_arg_logger])

    with pytest.raises(litellm.AuthenticationError):
        await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini"),
        )

    assert len(three_arg_logger.calls) == 1
    assert isinstance(three_arg_logger.calls[0][1], litellm.AuthenticationError)


@pytest.mark.asyncio
async def test_wrapper_async_failure_hook_exception_mutation_does_not_change_raised_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a callback setting an attribute on the exception it receives (e.g.
    status_code, as a real caller would read to determine the HTTP response) must not
    change what the actual caller ends up with - the hook must not have write access to
    the real exception about to be re-raised."""

    class StatusCodeMutatingLogger(CustomLogger):
        async def async_post_call_failure_deployment_hook(
            self, request_data, exception, call_type, fallback_depth=None
        ):
            exception.status_code = 429

    monkeypatch.setattr(litellm, "callbacks", [StatusCodeMutatingLogger()])

    with pytest.raises(litellm.AuthenticationError) as exc_info:
        await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini"),
        )

    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_async_post_call_failure_deployment_hook_omits_attempted_targets_from_request_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: attempted_targets is the router's own live fallback-walk bookkeeping,
    shared by reference across every hop of a single request - unlike the rest of
    request_data, it is not this attempt's own isolated copy. A callback calling .record()
    on it would make the router skip a deployment it hasn't actually tried, so the
    dispatcher must never hand it to a callback."""
    recorder = _RecordingDeploymentFailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    sentinel_targets = object()
    await async_post_call_failure_deployment_hook(
        request_data={"model": "gpt-4o-mini", "attempted_targets": sentinel_targets},
        exception=ValueError("x"),
        call_type="acompletion",
    )

    assert recorder.calls[0][0].get("attempted_targets") is None


@pytest.mark.asyncio
async def test_router_fallback_not_skipped_when_failure_hook_callback_touches_attempted_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: even a callback that tries to record a target on whatever it's handed as
    attempted_targets must not affect the live Router fallback walk - the healthy fallback
    deployment must still be reachable, not silently skipped as already-attempted.

    attempted_targets is only present in kwargs starting from the second hop onward (the
    first deployment's own failure predates the router's own fallback bookkeeping), so this
    needs a 3-deployment chain: mid-group's failure is where the callback sees
    attempted_targets and can prematurely mark good-group as tried. Uses per-deployment
    mock_timeout/mock_response, not a request-level mock_response, which Router carries
    into every hop's kwargs and would mask this test's real signal."""

    class RecordingAttemptLogger(CustomLogger):
        async def async_post_call_failure_deployment_hook(
            self, request_data, exception, call_type, fallback_depth=None
        ):
            attempted = request_data.get("attempted_targets")
            if attempted is not None:
                attempted.record("good-group")

    monkeypatch.setattr(litellm, "callbacks", [RecordingAttemptLogger()])

    def _mock_timeout_deployment(model_name: str) -> dict:
        return {
            "model_name": model_name,
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "api_key": "fake",
                "mock_timeout": True,
                "timeout": 0.001,
                "num_retries": 0,
            },
        }

    router = litellm.Router(
        model_list=[
            _mock_timeout_deployment("bad-group"),
            _mock_timeout_deployment("mid-group"),
            {
                "model_name": "good-group",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "fake",
                    "mock_response": "fallback worked",
                    "num_retries": 0,
                },
            },
        ],
        num_retries=0,
        fallbacks=[{"bad-group": ["mid-group", "good-group"]}],
    )

    response = await router.acompletion(
        model="bad-group",
        messages=[{"role": "user", "content": "hi"}],
    )

    assert response.choices[0].message.content == "fallback worked"


@pytest.mark.asyncio
async def test_wrapper_async_failure_hook_latency_does_not_inflate_reported_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a slow failure-hook callback must not inflate the duration reported to
    async_log_failure_event - that's real observability data (e.g. latency dashboards),
    and the hook's own runtime is not part of how long the deployment call itself took."""
    reported_durations: list[float] = []

    class SlowLoggerWithDurationCapture(CustomLogger):
        async def async_post_call_failure_deployment_hook(
            self, request_data, exception, call_type, fallback_depth=None
        ):
            await asyncio.sleep(1)

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            reported_durations.append((end_time - start_time).total_seconds())

    monkeypatch.setattr(litellm, "callbacks", [SlowLoggerWithDurationCapture()])

    with pytest.raises(litellm.AuthenticationError):
        await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini"),
        )
    await asyncio.sleep(0.1)

    assert len(reported_durations) == 1
    assert reported_durations[0] < 0.5


@pytest.mark.asyncio
async def test_wrapper_async_failure_hook_exception_snapshot_preserves_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: the exception snapshot handed to failure-hook callbacks (see
    test_..._exception_mutation_does_not_change_raised_exception above) must still carry
    __traceback__/__cause__/__context__, not just __dict__/args - a callback formatting or
    inspecting the failure chain needs the real traceback, not an empty one."""
    received: list[Exception] = []

    class TracebackCapturingLogger(CustomLogger):
        async def async_post_call_failure_deployment_hook(
            self, request_data, exception, call_type, fallback_depth=None
        ):
            received.append(exception)

    monkeypatch.setattr(litellm, "callbacks", [TracebackCapturingLogger()])

    with pytest.raises(litellm.AuthenticationError):
        await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini"),
        )

    assert len(received) == 1
    assert received[0].__traceback__ is not None


def test_snapshot_exception_for_hook_preserves_suppress_context_flag() -> None:
    """Regression: setting __cause__ has a documented CPython side effect of implicitly
    forcing __suppress_context__ to True, even when the real exception's own
    __suppress_context__ is False (the common case: no `raise ... from`, just an
    exception raised while handling another one, which chains __context__ but does not
    suppress it). Snapshotting __cause__ before __suppress_context__ would silently flip
    a real exception's __suppress_context__=False to True on the snapshot, hiding a
    chained context a callback formatting it should still see."""

    def _raise_chained_without_from() -> None:
        try:
            raise ValueError("inner cause")
        except ValueError:
            raise RuntimeError("outer error")  # no `from` clause: implicit chaining, not suppressed

    with pytest.raises(RuntimeError) as exc_info:
        _raise_chained_without_from()

    e = exc_info.value
    assert e.__suppress_context__ is False  # sanity check on the real exception itself
    snapshot = _snapshot_exception_for_hook(e)
    assert snapshot.__suppress_context__ is False
    assert snapshot.__context__ is e.__context__


class TestDefaultReasoningEffortHydration:
    """`get_model_info` is the public shape every other capability key is readable through, so
    the declared default has to survive hydration too, not only the raw-map fallback the
    request-path gate happens to reach it by.
    """

    @pytest.mark.parametrize(
        "model, provider",
        [("gpt-5.1", "openai"), ("gpt-5.4", "openai"), ("azure/gpt-5.1", "azure")],
    )
    def test_the_declared_default_survives_model_info_hydration(self, local_model_cost_map, model, provider):
        from litellm.utils import get_model_info_helper

        model_info = dict(get_model_info_helper(model=model, custom_llm_provider=provider))
        assert model_info["default_reasoning_effort"] == "none"

    def test_a_model_that_declares_nothing_hydrates_to_none(self, local_model_cost_map):
        """Absent means "the map does not say", which the gate reads as reasoning being active."""
        from litellm.utils import get_model_info_helper

        model_info = dict(get_model_info_helper(model="gpt-5.6-terra", custom_llm_provider="openai"))
        assert model_info.get("default_reasoning_effort") is None


class TestHuggingFaceConfigFetch:
    """The Hugging Face config.json fetch runs on background logging threads during cost
    calculation, so an unbounded request can hang a whole test job; the timeout is the fix."""

    @pytest.fixture
    def hf_config_route(self):
        with respx.mock(assert_all_called=True) as respx_mock:
            yield respx_mock.get(url__regex=r"https://huggingface\.co/.*/config\.json").respond(
                json={"max_position_embeddings": 512}
            )

    def test_get_max_tokens_reads_hf_config_with_a_bounded_timeout(self, hf_config_route):
        from litellm.constants import HF_CONFIG_FETCH_TIMEOUT_SECONDS
        from litellm.utils import get_max_tokens

        assert get_max_tokens("huggingface/some-org/some-model") == 512
        request_timeout = hf_config_route.calls.last.request.extensions["timeout"]
        assert request_timeout["read"] == HF_CONFIG_FETCH_TIMEOUT_SECONDS

    def test_get_max_position_embeddings_reads_hf_config_with_a_bounded_timeout(self, hf_config_route):
        from litellm.constants import HF_CONFIG_FETCH_TIMEOUT_SECONDS
        from litellm.utils import _get_max_position_embeddings

        assert _get_max_position_embeddings("some-org/some-model") == 512
        request_timeout = hf_config_route.calls.last.request.extensions["timeout"]
        assert request_timeout["read"] == HF_CONFIG_FETCH_TIMEOUT_SECONDS


@pytest.mark.asyncio
async def test_success_deployment_hook_chains_past_callback_returning_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (LIT-5863): the dispatcher must run every callback, chaining each non-None
    result into the next call, instead of returning at the first callback answering non-None.
    A guardrail answering with the unmodified response used to starve every callback after it."""
    from litellm.types.utils import ModelResponse

    original = ModelResponse()
    replacement = ModelResponse()

    class PassthroughLogger(CustomLogger):
        async def async_post_call_success_deployment_hook(self, request_data, response, call_type):
            return response

    class ReplacingLogger(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.seen: list = []

        async def async_post_call_success_deployment_hook(self, request_data, response, call_type):
            self.seen.append(response)
            return replacement

    class ObservingLogger(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.seen: list = []

        async def async_post_call_success_deployment_hook(self, request_data, response, call_type):
            self.seen.append(response)
            return None

    replacer = ReplacingLogger()
    observer = ObservingLogger()
    monkeypatch.setattr(litellm, "callbacks", [PassthroughLogger(), replacer, observer])

    result = await async_post_call_success_deployment_hook(
        request_data={}, response=original, call_type=CallTypes.acompletion
    )

    assert replacer.seen == [original]
    assert observer.seen == [replacement]
    assert result is replacement


@pytest.mark.asyncio
async def test_registered_guardrail_does_not_starve_vector_store_search_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (LIT-5863): with any guardrail registered ahead of the lazily-appended
    VectorStorePreCallHook, /v1/chat/completions responses lost
    provider_specific_fields["search_results"] because the guardrail answered the unmodified
    response and the dispatcher stopped there."""
    from types import SimpleNamespace

    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.integrations.vector_store_integrations.vector_store_pre_call_hook import (
        VectorStorePreCallHook,
    )
    from litellm.types.utils import ModelResponse

    search_results: Final = [
        {"search_query": "coolant", "data": [{"content": [{"text": "Cryoline-9", "type": "text"}]}]}
    ]
    logging_obj = SimpleNamespace(model_call_details={"search_results": search_results})
    response = ModelResponse(choices=[{"message": {"role": "assistant", "content": "Cryoline-9"}}])

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [CustomGuardrail(guardrail_name="dummy-guardrail"), VectorStorePreCallHook()],
    )

    result = await async_post_call_success_deployment_hook(
        request_data={"litellm_logging_obj": logging_obj},
        response=response,
        call_type=CallTypes.acompletion,
    )

    provider_fields = result.choices[0].message.provider_specific_fields
    assert provider_fields is not None
    assert provider_fields["search_results"] == search_results


class TestIsVisionExplicitlyDisabled:
    """github_copilot and chatgpt run an OAuth device flow inside get_llm_provider; the
    explicit-disable lookup must adopt the declared prefix instead of resolving it, exactly
    as _supports_factory does, or a capability check on a copilot deployment blocks routing
    on a device-code prompt."""

    @pytest.mark.parametrize("model", ["github_copilot/gpt-4o", "chatgpt/gpt-5"])
    def test_never_resolves_an_authenticating_prefix(self, model, monkeypatch):
        from litellm.utils import is_vision_explicitly_disabled

        lookups: list = []

        def _record(*args, **kwargs):
            lookups.append((args, kwargs))
            raise RuntimeError("provider resolution must not run for an authenticating provider")

        monkeypatch.setattr(litellm, "get_llm_provider", _record)

        assert is_vision_explicitly_disabled(model) is False
        assert lookups == []

    def test_explicit_false_detected_and_absent_reads_enabled(self):
        from litellm.utils import is_vision_explicitly_disabled

        assert is_vision_explicitly_disabled("fireworks_ai/accounts/fireworks/models/deepseek-v4-flash-0731") is True
        assert is_vision_explicitly_disabled("anthropic/claude-sonnet-4-5") is False


def _refuse_oauth_device_login(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from litellm.llms.chatgpt.chat.transformation import ChatGPTConfig
    from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig

    logins_started: Final[list[str]] = []

    def _login(provider: str) -> Callable[..., NoReturn]:
        def _start(self: object, *args: object, **kwargs: object) -> NoReturn:
            logins_started.append(provider)
            raise RuntimeError("the OAuth device login must not start for a metadata lookup")

        return _start

    monkeypatch.setattr(ChatGPTConfig, "get_openai_compatible_provider_info", _login("chatgpt"))
    monkeypatch.setattr(GithubCopilotConfig, "get_openai_compatible_provider_info", _login("github_copilot"))
    return logins_started


@pytest.mark.parametrize("model", ["chatgpt/gpt-5.5", "github_copilot/gpt-4o"])
def test_validate_environment_answers_for_an_oauth_provider_without_starting_its_device_login(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    logins_started: Final = _refuse_oauth_device_login(monkeypatch)

    assert validate_environment(model=model) == {"keys_in_environment": True, "missing_keys": []}
    assert logins_started == []


@pytest.mark.parametrize("provider", ["chatgpt", "github_copilot"])
def test_get_max_tokens_reports_an_unmapped_oauth_provider_model_without_starting_its_device_login(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    logins_started: Final = _refuse_oauth_device_login(monkeypatch)
    monkeypatch.setitem(
        litellm.model_cost,
        f"{provider}/login-free-embedding-model",
        {"litellm_provider": provider, "mode": "embedding"},
    )

    with pytest.raises(Exception, match="login-free-embedding-model isn't mapped yet"):
        litellm.get_max_tokens(f"{provider}/login-free-embedding-model")
    assert logins_started == []


@pytest.mark.parametrize("provider", ["chatgpt", "github_copilot"])
@pytest.mark.parametrize("declared_in_row", [True, False])
def test_supports_response_schema_reads_the_cost_map_for_an_oauth_provider_without_starting_its_device_login(
    provider: str, declared_in_row: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    logins_started: Final = _refuse_oauth_device_login(monkeypatch)
    monkeypatch.setitem(
        litellm.model_cost,
        f"{provider}/login-free-schema-model",
        {"litellm_provider": provider, "mode": "chat", "supports_response_schema": declared_in_row},
    )

    assert litellm.supports_response_schema(model=f"{provider}/login-free-schema-model") is declared_in_row
    assert logins_started == []


@pytest.mark.parametrize("model", ["chatgpt/gpt-5.5", "github_copilot/gpt-4o"])
def test_model_name_lookups_strip_an_oauth_provider_prefix_without_starting_its_device_login(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.utils import get_potential_model_names, get_supported_regions

    logins_started: Final = _refuse_oauth_device_login(monkeypatch)
    provider, bare_model = model.split("/", 1)
    monkeypatch.setattr(litellm, "custom_prompt_dict", {})

    names: Final = get_potential_model_names(model=model, custom_llm_provider=None)
    regions: Final = get_supported_regions(model=model)
    litellm.register_prompt_template(model=model, roles={})

    assert (names["split_model"], names["custom_llm_provider"]) == (bare_model, provider)
    assert regions is None
    assert set(litellm.custom_prompt_dict) == {model, bare_model}
    assert logins_started == []


class TestVerboseRequestLineRedaction:
    """`litellm.set_verbose = True` echoes the caller's kwargs back as a `litellm.completion(...)`
    line on stdout, so a credential kwarg lands in whatever collects stdout: a terminal, a
    container log drain, a CI job log. Credential-named kwargs must not survive that echo,
    at any nesting depth, while ordinary params still must, or the line stops telling the
    developer what they called."""

    FAKE_API_KEY: Final = "sk-fake-lit6823-0000000000000000"

    def _verbose_request_line(self, capsys, monkeypatch, **kwargs) -> str:
        monkeypatch.setattr(litellm, "set_verbose", True)
        monkeypatch.setattr("litellm._logging.set_verbose", True)
        capsys.readouterr()
        litellm.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hello"}],
            mock_response="hi",
            **kwargs,
        )
        captured: Final = capsys.readouterr()
        return "\n".join(line for line in (captured.out + captured.err).splitlines() if "litellm.completion(" in line)

    def test_api_key_never_reaches_the_request_line(self, capsys, monkeypatch):
        printed: Final = self._verbose_request_line(capsys, monkeypatch, api_key=self.FAKE_API_KEY)

        assert "litellm.completion(" in printed
        assert self.FAKE_API_KEY not in printed
        assert "api_key='REDACTED'" in printed

    def test_credential_headers_never_reach_the_request_line(self, capsys, monkeypatch):
        printed: Final = self._verbose_request_line(
            capsys,
            monkeypatch,
            api_key=self.FAKE_API_KEY,
            extra_headers={"Authorization": "Bearer fake-lit6823-header", "x-request-id": "abc123"},
        )

        assert "fake-lit6823-header" not in printed
        assert "'Authorization': 'REDACTED'" in printed
        assert "'x-request-id': 'abc123'" in printed

    def test_credentials_nested_in_a_list_never_reach_the_request_line(self, capsys, monkeypatch):
        printed: Final = self._verbose_request_line(
            capsys,
            monkeypatch,
            api_key=self.FAKE_API_KEY,
            extra_body={"providers": [{"name": "openai", "api_key": "sk-fake-lit6823-nested"}]},
        )

        assert "sk-fake-lit6823-nested" not in printed
        assert "'name': 'openai'" in printed

    def test_ordinary_params_still_printed(self, capsys, monkeypatch):
        printed: Final = self._verbose_request_line(
            capsys, monkeypatch, api_key=self.FAKE_API_KEY, max_tokens=17, temperature=0.25
        )

        assert "model='gpt-3.5-turbo'" in printed
        assert "max_tokens=17" in printed
        assert "temperature=0.25" in printed


class TestFinalOptionalParamsLineRedaction:
    """A verbose run echoes the fully built optional params too, and `extra_body` carries whatever the
    caller nested inside it straight onto that line, so a credential tucked in there lands in a terminal
    or a log drain in plaintext. It has to be redacted on both surfaces `print_verbose` writes to, and the
    line has to keep printing on both, because `litellm.set_verbose` and the DEBUG logger are independent
    switches and neither implies the other."""

    FAKE_NESTED_KEY: Final = "sk-fake-lit6835-nested-0000000000"

    def _complete(self, **kwargs) -> None:
        litellm.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hello"}],
            mock_response="hi",
            **kwargs,
        )

    def _printed_line(self, capsys) -> str:
        captured: Final = capsys.readouterr()
        return "\n".join(
            line for line in (captured.out + captured.err).splitlines() if "Final returned optional params" in line
        )

    def test_nested_credential_is_redacted_when_only_set_verbose_is_on(self, capsys, caplog, monkeypatch):
        monkeypatch.setattr(litellm, "set_verbose", True)
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            capsys.readouterr()
            self._complete(extra_body={"providers": [{"name": "openai", "api_key": self.FAKE_NESTED_KEY}]})
            printed: Final = self._printed_line(capsys)

        assert printed
        assert self.FAKE_NESTED_KEY not in printed
        assert "'api_key': 'REDACTED'" in printed
        assert "'name': 'openai'" in printed

    def test_line_still_reaches_the_logger_when_only_the_debug_logger_is_on(self, capsys, caplog, monkeypatch):
        monkeypatch.setattr(litellm, "set_verbose", False)
        with caplog.at_level(logging.DEBUG, logger=verbose_logger.name):
            self._complete(extra_body={"providers": [{"name": "openai", "api_key": self.FAKE_NESTED_KEY}]})
            logged: Final = "\n".join(
                record.getMessage()
                for record in caplog.records
                if "Final returned optional params" in record.getMessage()
            )

        assert logged
        assert self.FAKE_NESTED_KEY not in logged
        assert "'name': 'openai'" in logged

    def test_nothing_is_emitted_when_neither_verbose_switch_is_on(self, capsys, caplog, monkeypatch):
        monkeypatch.setattr(litellm, "set_verbose", False)
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            capsys.readouterr()
            self._complete(extra_body={"providers": [{"name": "openai", "api_key": self.FAKE_NESTED_KEY}]})
            captured: Final = capsys.readouterr()

        assert "Final returned optional params" not in captured.out + captured.err
        assert self.FAKE_NESTED_KEY not in captured.out + captured.err

    def test_ordinary_optional_params_still_reach_the_line(self, capsys, caplog, monkeypatch):
        monkeypatch.setattr(litellm, "set_verbose", True)
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            capsys.readouterr()
            self._complete(max_tokens=17, temperature=0.25)
            printed: Final = self._printed_line(capsys)

        assert "'max_tokens': 17" in printed
        assert "'temperature': 0.25" in printed


class TestDropParamsStringCoercion:
    @pytest.mark.parametrize("drop_params", ["true", "True", True])
    def test_truthy_drop_params_drops_unsupported_temperature(self, drop_params, monkeypatch):
        from litellm.utils import get_optional_params

        monkeypatch.setattr(litellm, "drop_params", False)
        result = get_optional_params(
            model="gpt-5-nano",
            custom_llm_provider="openai",
            temperature=0.1,
            drop_params=drop_params,
        )
        assert "temperature" not in result

    @pytest.mark.parametrize("drop_params", ["false", False, None])
    def test_falsy_drop_params_still_raises(self, drop_params, monkeypatch):
        from litellm.utils import get_optional_params

        monkeypatch.setattr(litellm, "drop_params", False)
        with pytest.raises(litellm.UnsupportedParamsError):
            get_optional_params(
                model="gpt-5-nano",
                custom_llm_provider="openai",
                temperature=0.1,
                drop_params=drop_params,
            )


def _credential_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if "litellm_credential_name=" in record.getMessage()]


def test_load_credentials_from_list_warns_when_the_named_credential_is_not_loaded(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.utils import load_credentials_from_list

    monkeypatch.setattr(litellm, "credential_list", [])
    request_kwargs = {"litellm_credential_name": "openai-cred", "model": "openai/gpt-5.4-mini"}
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        load_credentials_from_list(request_kwargs)

    assert request_kwargs == {"litellm_credential_name": "openai-cred", "model": "openai/gpt-5.4-mini"}
    assert _credential_warnings(caplog) == [
        "litellm_credential_name=openai-cred matched none of the 0 loaded credentials; the request runs without it"
    ]


def test_load_credentials_from_list_fills_kwargs_from_the_loaded_credential_without_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.types.utils import CredentialItem
    from litellm.utils import load_credentials_from_list

    loaded = CredentialItem(
        credential_name="openai-cred",
        credential_values={"api_key": "sk-from-db", "api_base": "https://credential.example"},
        credential_info={},
    )
    monkeypatch.setattr(litellm, "credential_list", [loaded])
    request_kwargs = {"litellm_credential_name": "openai-cred", "api_base": "https://request.example"}
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        load_credentials_from_list(request_kwargs)

    assert request_kwargs == {
        "litellm_credential_name": "openai-cred",
        "api_base": "https://request.example",
        "api_key": "sk-from-db",
    }
    assert _credential_warnings(caplog) == []


@pytest.mark.parametrize("blank", [None, ""])
def test_load_credentials_from_list_fills_a_blank_request_api_key_from_the_named_credential(
    monkeypatch: pytest.MonkeyPatch, blank: str | None
) -> None:
    from litellm.types.utils import CredentialItem
    from litellm.utils import load_credentials_from_list

    loaded = CredentialItem(
        credential_name="openai-cred", credential_values={"api_key": "stored-credential-key"}, credential_info={}
    )
    monkeypatch.setattr(litellm, "credential_list", [loaded])
    request_kwargs = {"litellm_credential_name": "openai-cred", "api_key": blank}

    load_credentials_from_list(request_kwargs)

    assert request_kwargs["api_key"] == "stored-credential-key"


@pytest.mark.asyncio
async def test_a_call_by_credential_name_leaves_its_headers_intact_for_later_uploads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="team-openai",
                credential_values={
                    "api_key": "team-openai-key",
                    "api_base": "https://team-openai.example/v1",
                    "extra_headers": {"X-Team": "team-a"},
                },
                credential_info={},
            )
        ],
    )

    with respx.mock(assert_all_called=True) as upstream:
        upstream.get("https://team-openai.example/v1/vector_stores/vs-1/files/file-1").respond(
            200,
            json={
                "id": "file-1",
                "object": "vector_store.file",
                "created_at": 1,
                "usage_bytes": 1,
                "vector_store_id": "vs-1",
                "status": "completed",
                "last_error": None,
                "chunking_strategy": {"type": "auto"},
                "attributes": {},
            },
        )
        upload: Final = upstream.post("https://team-openai.example/v1/files").respond(
            200,
            json={
                "id": "file-uploaded",
                "object": "file",
                "bytes": 5,
                "created_at": 1,
                "filename": "notes.txt",
                "purpose": "assistants",
                "status": "processed",
            },
        )
        await litellm.avector_store_file_retrieve(
            vector_store_id="vs-1",
            file_id="file-1",
            custom_llm_provider="openai",
            litellm_credential_name="team-openai",
        )
        await litellm.acreate_file(
            file=("notes.txt", b"hello", "text/plain"),
            purpose="assistants",
            custom_llm_provider="openai",
            litellm_credential_name="team-openai",
        )

    assert upload.calls.last.request.headers["Content-Type"].startswith("multipart/form-data")
    assert upload.calls.last.request.headers["X-Team"] == "team-a"


_MISTRAL_CHAT_URL: Final = "https://api.mistral.ai/v1/chat/completions"
_MISTRAL_REPLY: Final = {
    "id": "chatcmpl-oidc",
    "object": "chat.completion",
    "created": 0,
    "model": "devstral-latest",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _allowed_token_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str) -> Path:
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    token: Final = tmp_path / "token"
    token.write_text(content)
    return token


def _mistral_credential(api_key: str) -> CredentialItem:
    return CredentialItem(credential_name="mistral-sa", credential_values={"api_key": api_key}, credential_info={})


_PING: Final = [{"role": "user", "content": "ping"}]


def _ping_mistral_through(credential_name: str) -> None:
    litellm.completion(model="mistral/devstral-latest", messages=_PING, litellm_credential_name=credential_name)


def test_named_credential_oidc_file_api_key_sends_the_token_read_on_each_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token: Final = _allowed_token_file(tmp_path, monkeypatch, "token-before-rotation")
    reference: Final = f"oidc/file/{token}"
    monkeypatch.setattr(litellm, "credential_list", [_mistral_credential(reference)])

    with respx.mock(assert_all_called=True) as upstream:
        upstream.post(_MISTRAL_CHAT_URL).respond(200, json=_MISTRAL_REPLY)
        _ping_mistral_through("mistral-sa")
        token.write_text("token-after-rotation")
        _ping_mistral_through("mistral-sa")
        sent: Final = [call.request.headers["Authorization"] for call in upstream.calls]

    assert sent == ["Bearer token-before-rotation", "Bearer token-after-rotation"]
    assert litellm.credential_list[0].credential_values["api_key"] == reference


def test_named_credential_oidc_api_key_reaches_its_own_api_base_when_the_call_sends_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_value: Final = "file-token"
    token: Final = _allowed_token_file(tmp_path, monkeypatch, token_value)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="mistral-sa",
                credential_values={"api_key": f"oidc/file/{token}", "api_base": "https://mistral-gateway.example/v1"},
                credential_info={},
            )
        ],
    )

    with respx.mock(assert_all_called=True) as upstream:
        route: Final = upstream.post("https://mistral-gateway.example/v1/chat/completions").respond(
            200, json=_MISTRAL_REPLY
        )
        litellm.completion(
            model="mistral/devstral-latest",
            messages=_PING,
            litellm_credential_name="mistral-sa",
            api_key=None,
            api_base=None,
        )

    assert route.calls.last.request.headers["Authorization"] == f"Bearer {token_value}"


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.asyncio
async def test_a_resolved_named_credential_oidc_key_carries_the_api_base_it_was_checked_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank: str | None
) -> None:
    from litellm.utils import aresolved_api_key_update, resolved_api_key_update

    token: Final = _allowed_token_file(tmp_path, monkeypatch, "file-token")
    gateway: Final = "https://mistral-gateway.example/v1"
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="mistral-sa",
                credential_values={"api_key": f"oidc/file/{token}", "api_base": gateway},
                credential_info={},
            )
        ],
    )
    call: Final = {
        "model": "mistral/devstral-latest",
        "litellm_credential_name": "mistral-sa",
        "api_key": blank,
        "api_base": blank,
    }

    updates: Final = (resolved_api_key_update(call), await aresolved_api_key_update(call))

    assert [(update["api_key"], update["api_base"]) for update in updates] == [("file-token", gateway)] * 2


@pytest.mark.asyncio
async def test_deployment_oidc_env_api_key_resolves_per_call_and_the_router_keeps_the_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("MISTRAL_SA_TOKEN", "env-token-one")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "devstral",
                "litellm_params": {"model": "mistral/devstral-latest", "api_key": "oidc/env/MISTRAL_SA_TOKEN"},
            }
        ]
    )

    with respx.mock(assert_all_called=True) as upstream:
        upstream.post(_MISTRAL_CHAT_URL).respond(200, json=_MISTRAL_REPLY)
        await router.acompletion(model="devstral", messages=[{"role": "user", "content": "ping"}])
        monkeypatch.setenv("MISTRAL_SA_TOKEN", "env-token-two")
        await router.acompletion(model="devstral", messages=[{"role": "user", "content": "ping"}])
        sent: Final = [call.request.headers["Authorization"] for call in upstream.calls]

    assert sent == ["Bearer env-token-one", "Bearer env-token-two"]
    assert router.get_model_list(model_name="devstral")[0]["litellm_params"]["api_key"] == "oidc/env/MISTRAL_SA_TOKEN"


def test_explicit_api_key_wins_over_a_named_credential_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    monkeypatch.setattr(litellm, "credential_list", [_mistral_credential(f"oidc/file/{tmp_path / 'absent'}")])

    with respx.mock(assert_all_called=True) as upstream:
        upstream.post(_MISTRAL_CHAT_URL).respond(200, json=_MISTRAL_REPLY)
        litellm.completion(
            model="mistral/devstral-latest",
            messages=_PING,
            litellm_credential_name="mistral-sa",
            api_key="sk-explicit",
        )
        sent: Final = upstream.calls.last.request.headers["Authorization"]

    assert sent == "Bearer sk-explicit"


@pytest.mark.parametrize(
    ("make_reference", "reason"),
    [
        (lambda tmp_path: f"oidc/file/{tmp_path / 'absent'}", "No such file or directory"),
        (lambda tmp_path: f"oidc/file/{tmp_path.parent}/outside", "outside the allowed credential directories"),
        (lambda tmp_path: "oidc/file//run/secrets/lit-absent-token", "outside the allowed credential directories"),
        (lambda tmp_path: "oidc/file/relative/token", "must be absolute"),
        (lambda tmp_path: "oidc/env/LIT_UNSET_SA_TOKEN", "environment variable is not set"),
        (lambda tmp_path: f"oidc/file/{tmp_path / 'empty'}", "empty value"),
        (lambda tmp_path: f"oidc/file/{tmp_path / 'binary'}", "not UTF-8 text"),
    ],
)
def test_unresolvable_oidc_api_key_fails_closed_naming_the_reason_without_its_target_or_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    make_reference: Callable[[Path], str],
    reason: str,
) -> None:
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    monkeypatch.delenv("LIT_UNSET_SA_TOKEN", raising=False)
    (tmp_path / "empty").write_text("")
    (tmp_path / "binary").write_bytes(b"\xffFILE-CONTENT")
    (tmp_path.parent / "outside").write_text("FILE-CONTENT")
    reference: Final = make_reference(tmp_path)
    monkeypatch.setattr(litellm, "credential_list", [_mistral_credential(reference)])

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_MISTRAL_CHAT_URL).respond(200, json=_MISTRAL_REPLY)
        with caplog.at_level(logging.WARNING, logger="LiteLLM"), pytest.raises(litellm.AuthenticationError) as excinfo:
            _ping_mistral_through("mistral-sa")

    assert not route.called
    assert excinfo.value.status_code == 401
    assert reason in excinfo.value.message
    assert reference.split("/", 2)[2] not in excinfo.value.message
    assert reference in caplog.text
    assert "FILE-CONTENT" not in excinfo.value.message
    assert "0xff" not in excinfo.value.message


@pytest.mark.parametrize(
    ("reference", "kind"),
    [
        ("oidc/env_path/MISTRAL_SA_TOKEN_PATH", "oidc/env_path"),
        ("oidc/github/mistral", "oidc/github"),
        ("oidc/env_MISTRAL_SA_TOKEN_PATH", "oidc/<unknown kind>"),
        ("oidc/LIT-UNKNOWN-KIND/MISTRAL_SA_TOKEN_PATH", "oidc/<unknown kind>"),
    ],
)
def test_oidc_api_key_of_a_kind_api_key_cannot_resolve_fails_closed_as_an_authentication_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference: str, kind: str
) -> None:
    token: Final = _allowed_token_file(tmp_path, monkeypatch, "must-not-be-sent")
    monkeypatch.setenv("MISTRAL_SA_TOKEN_PATH", str(token))
    monkeypatch.setattr(litellm, "credential_list", [_mistral_credential(reference)])

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_MISTRAL_CHAT_URL).respond(200, json=_MISTRAL_REPLY)
        with pytest.raises(litellm.AuthenticationError) as excinfo:
            _ping_mistral_through("mistral-sa")

    assert not route.called
    assert excinfo.value.status_code == 401
    assert f"{kind} secret reference" in excinfo.value.message
    assert "oidc/google/<audience>" in excinfo.value.message
    assert reference.removeprefix(kind).lstrip("/") not in excinfo.value.message
    assert "MISTRAL_SA_TOKEN_PATH" not in excinfo.value.message


@pytest.mark.asyncio
async def test_router_fails_over_from_a_deployment_whose_oidc_api_key_kind_cannot_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "devstral",
                "litellm_params": {
                    "model": "mistral/devstral-latest",
                    "api_key": "oidc/github/mistral",
                    "order": 1,
                },
            },
            {
                "model_name": "devstral",
                "litellm_params": {"model": "mistral/devstral-latest", "api_key": "sk-healthy", "order": 2},
            },
        ],
        num_retries=1,
        retry_after=0,
    )

    try:
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(_MISTRAL_CHAT_URL).respond(200, json=_MISTRAL_REPLY)
            response: Final = await router.acompletion(model="devstral", messages=_PING)
            sent: Final = [call.request.headers["Authorization"] for call in upstream.calls]
    finally:
        router.discard()

    assert response.choices[0].message.content == "pong"
    assert sent == ["Bearer sk-healthy"]


def test_an_oidc_api_key_sent_with_the_call_goes_upstream_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token: Final = _allowed_token_file(tmp_path, monkeypatch, "server-secret")
    reference: Final = f"oidc/file/{token}"

    with respx.mock(assert_all_called=True) as upstream:
        upstream.post(_MISTRAL_CHAT_URL).respond(200, json=_MISTRAL_REPLY)
        litellm.completion(model="mistral/devstral-latest", messages=_PING, api_key=reference)
        sent: Final = upstream.calls.last.request.headers["Authorization"]

    assert sent == f"Bearer {reference}"


_GOOGLE_METADATA_IDENTITY: Final = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"
)
_VLLM_BASE: Final = "https://vllm.example.test/v1"
_VLLM_CHAT_URL: Final = f"{_VLLM_BASE}/chat/completions"
_VLLM_MODEL: Final = "hosted_vllm/qwen3-0.6b"
_VLLM_REPLY: Final = {**_MISTRAL_REPLY, "model": "qwen3-0.6b"}
_CLOCK_START: Final = 1_900_000_000.0
_GOOGLE_TOKEN_LIFETIME: Final = 3600


def _jwt_segment(claims: Mapping[str, object]) -> str:
    return base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")


def _google_id_token(audience: str, issued_at: float) -> str:
    claims: Final = {"aud": audience, "iat": int(issued_at), "exp": int(issued_at) + _GOOGLE_TOKEN_LIFETIME}
    return f"{_jwt_segment({'alg': 'RS256', 'typ': 'JWT'})}.{_jwt_segment(claims)}.signature"


def _google_reference() -> tuple[str, str]:
    audience: Final = f"https://vllm.example.test/{uuid.uuid4().hex}"
    return audience, f"oidc/google/{audience}"


def _metadata_identity(fetched_on: queue.SimpleQueue[int], request: httpx.Request) -> httpx.Response:
    fetched_on.put(threading.get_ident())
    if request.headers.get("Metadata-Flavor") != "Google":
        return httpx.Response(403)
    return httpx.Response(200, text=_google_id_token(request.url.params["audience"], time.time()))


def _vllm_credential(api_key: str) -> CredentialItem:
    return CredentialItem(
        credential_name="vllm-sa", credential_values={"api_key": api_key, "api_base": _VLLM_BASE}, credential_info={}
    )


async def _ping_vllm_through(call_path: str, credential_name: str) -> None:
    if call_path == "async":
        await litellm.acompletion(model=_VLLM_MODEL, messages=_PING, litellm_credential_name=credential_name)
        return
    litellm.completion(model=_VLLM_MODEL, messages=_PING, litellm_credential_name=credential_name)


@pytest.mark.asyncio
@pytest.mark.parametrize("call_path", ["sync", "async"])
async def test_named_credential_oidc_google_api_key_sends_the_metadata_token_and_refreshes_it_before_it_expires(
    monkeypatch: pytest.MonkeyPatch, call_path: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(time, "time", lambda: _CLOCK_START)
    audience, reference = _google_reference()
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])
    refreshed_at: Final = _CLOCK_START + _GOOGLE_TOKEN_LIFETIME - 59

    with respx.mock(assert_all_called=True) as upstream:
        metadata: Final = upstream.get(_GOOGLE_METADATA_IDENTITY).mock(
            side_effect=partial(_metadata_identity, queue.SimpleQueue())
        )
        chat: Final = upstream.post(_VLLM_CHAT_URL).respond(200, json=_VLLM_REPLY)
        await _ping_vllm_through(call_path, "vllm-sa")
        await _ping_vllm_through(call_path, "vllm-sa")
        fetches_within_lifetime: Final = metadata.call_count
        monkeypatch.setattr(time, "time", lambda: refreshed_at)
        await _ping_vllm_through(call_path, "vllm-sa")
        sent: Final = [call.request.headers["Authorization"] for call in chat.calls]
        audiences: Final = [call.request.url.params["audience"] for call in metadata.calls]

    first_token: Final = f"Bearer {_google_id_token(audience, _CLOCK_START)}"
    assert sent == [first_token, first_token, f"Bearer {_google_id_token(audience, refreshed_at)}"]
    assert (fetches_within_lifetime, audiences) == (1, [audience, audience])
    assert litellm.credential_list[0].credential_values["api_key"] == reference


@pytest.mark.asyncio
async def test_router_fetches_an_oidc_google_api_key_token_off_the_event_loop_and_keeps_the_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(time, "time", lambda: _CLOCK_START)
    audience, reference = _google_reference()
    fetched_on: Final[queue.SimpleQueue[int]] = queue.SimpleQueue()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "vllm",
                "litellm_params": {"model": _VLLM_MODEL, "api_base": _VLLM_BASE, "api_key": reference},
            }
        ]
    )

    try:
        with respx.mock(assert_all_called=True) as upstream:
            upstream.get(_GOOGLE_METADATA_IDENTITY).mock(side_effect=partial(_metadata_identity, fetched_on))
            chat: Final = upstream.post(_VLLM_CHAT_URL).respond(200, json=_VLLM_REPLY)
            await router.acompletion(model="vllm", messages=_PING)
            sent: Final = chat.calls.last.request.headers["Authorization"]
    finally:
        router.discard()

    assert sent == f"Bearer {_google_id_token(audience, _CLOCK_START)}"
    assert fetched_on.qsize() == 1
    assert fetched_on.get_nowait() != threading.get_ident()
    assert router.get_model_list(model_name="vllm")[0]["litellm_params"]["api_key"] == reference


@pytest.mark.asyncio
@pytest.mark.parametrize("call_path", ["sync", "async"])
@pytest.mark.parametrize(
    ("metadata_failure", "status_code"),
    [
        (lambda: httpx.Response(500, text="metadata server unavailable"), 503),
        (lambda: httpx.Response(403, text="Missing Metadata-Flavor:Google header"), 401),
        (lambda: httpx.Response(200, text=""), 401),
        (lambda: httpx.ConnectError("[Errno -2] Name or service not known"), 503),
        (lambda: httpx.ReadTimeout("timed out"), 503),
        (lambda: httpx.RemoteProtocolError("Server disconnected without sending a response."), 503),
    ],
    ids=["server error", "refused", "empty token", "not on GCP", "timeout", "disconnected"],
)
async def test_oidc_google_api_key_fails_closed_when_the_metadata_server_fails_and_recovers_on_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    call_path: str,
    metadata_failure: Callable[[], httpx.Response | httpx.HTTPError],
    status_code: int,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(time, "time", lambda: _CLOCK_START)
    audience, reference = _google_reference()
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])
    recovered_token: Final = _google_id_token(audience, _CLOCK_START)

    with respx.mock(assert_all_called=True) as upstream:
        upstream.get(_GOOGLE_METADATA_IDENTITY).mock(
            side_effect=[metadata_failure(), httpx.Response(200, text=recovered_token)]
        )
        chat: Final = upstream.post(_VLLM_CHAT_URL).respond(200, json=_VLLM_REPLY)
        with (
            caplog.at_level(logging.WARNING, logger="LiteLLM"),
            pytest.raises((litellm.AuthenticationError, litellm.ServiceUnavailableError)) as excinfo,
        ):
            await _ping_vllm_through(call_path, "vllm-sa")
        sent_while_failing: Final = chat.call_count
        await _ping_vllm_through(call_path, "vllm-sa")
        sent_after_recovery: Final = [call.request.headers["Authorization"] for call in chat.calls]

    assert excinfo.value.status_code == status_code
    assert "api_key oidc/google secret reference could not be resolved" in excinfo.value.message
    assert audience.removeprefix("https://") not in excinfo.value.message
    assert reference in caplog.text
    assert sent_while_failing == 0
    assert sent_after_recovery == [f"Bearer {recovered_token}"]


class _FinishesBeforeItIsAwaited(Executor):
    @override
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        finished: Final[Future[object]] = Future()
        try:
            finished.set_result(fn(*args, **kwargs))
        except Exception as error:
            finished.set_exception(error)
        return finished


@pytest.mark.asyncio
async def test_oidc_google_api_key_recovers_on_the_next_call_when_the_failed_metadata_fetch_finished_before_it_was_awaited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(time, "time", lambda: _CLOCK_START)
    monkeypatch.setattr("litellm.utils._OIDC_TOKEN_FETCH_EXECUTOR", _FinishesBeforeItIsAwaited())
    audience, reference = _google_reference()
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])
    recovered_token: Final = _google_id_token(audience, _CLOCK_START)

    with respx.mock(assert_all_called=True) as upstream:
        metadata: Final = upstream.get(_GOOGLE_METADATA_IDENTITY).mock(
            side_effect=[
                httpx.Response(500, text="metadata server unavailable"),
                httpx.Response(200, text=recovered_token),
            ]
        )
        chat: Final = upstream.post(_VLLM_CHAT_URL).respond(200, json=_VLLM_REPLY)
        with pytest.raises(litellm.ServiceUnavailableError):
            await _ping_vllm_through("async", "vllm-sa")
        await _ping_vllm_through("async", "vllm-sa")
        sent_after_recovery: Final = [call.request.headers["Authorization"] for call in chat.calls]

    assert (metadata.call_count, sent_after_recovery) == (2, [f"Bearer {recovered_token}"])


class _FirstFetchFinishesBeforeItIsAwaited(Executor):
    def __init__(self, later_fetches: Executor) -> None:
        self._first: Final = _FinishesBeforeItIsAwaited()
        self._later_fetches: Final = later_fetches
        self._submitted: Final = itertools.count()

    @override
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        executor: Final = self._first if next(self._submitted) == 0 else self._later_fetches
        return executor.submit(fn, *args, **kwargs)


@pytest.mark.asyncio
async def test_a_call_joins_the_pending_oidc_google_metadata_fetch_that_replaced_one_finished_before_it_was_awaited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(time, "time", lambda: _CLOCK_START)
    audience, reference = _google_reference()
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])
    token: Final = _google_id_token(audience, _CLOCK_START)
    fetch_started: Final[queue.SimpleQueue[int]] = queue.SimpleQueue()
    release: Final = threading.Event()

    def held_token(_request: httpx.Request) -> httpx.Response:
        fetch_started.put(threading.get_ident())
        release.wait(timeout=30)
        return httpx.Response(200, text=token)

    async def join_once_the_retry_is_fetching(observer: Executor) -> object:
        await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(observer, fetch_started.get), timeout=30)
        joiner: Final = asyncio.ensure_future(
            acredential_updates({"model": _VLLM_MODEL, "litellm_credential_name": "vllm-sa"})
        )
        try:
            for _ in range(100):
                await asyncio.sleep(0)
        finally:
            release.set()
        return (await joiner)["api_key"]

    with (
        ThreadPoolExecutor(max_workers=4) as workers,
        ThreadPoolExecutor(max_workers=1) as observer,
        respx.mock(assert_all_called=True) as upstream,
    ):
        monkeypatch.setattr("litellm.utils._OIDC_TOKEN_FETCH_EXECUTOR", _FirstFetchFinishesBeforeItIsAwaited(workers))
        metadata: Final = upstream.get(_GOOGLE_METADATA_IDENTITY).mock(
            side_effect=[httpx.Response(500, text="metadata server unavailable"), held_token, held_token]
        )
        chat: Final = upstream.post(_VLLM_CHAT_URL).respond(200, json=_VLLM_REPLY)
        with pytest.raises(litellm.ServiceUnavailableError):
            await _ping_vllm_through("async", "vllm-sa")
        joined: Final = asyncio.ensure_future(join_once_the_retry_is_fetching(observer))
        try:
            await _ping_vllm_through("async", "vllm-sa")
        finally:
            release.set()
        joined_with: Final = await joined
        sent: Final = [call.request.headers["Authorization"] for call in chat.calls]

    assert (metadata.call_count, joined_with, sent) == (2, token, [f"Bearer {token}"])


@pytest.mark.asyncio
async def test_an_oidc_google_api_key_token_cached_when_the_call_starts_is_sent_though_it_expires_mid_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "time", lambda: _CLOCK_START)
    audience, reference = _google_reference()
    cached_token: Final = _google_id_token(audience, _CLOCK_START)
    oidc_cache.set_cache(key=reference, value=cached_token, ttl=60)
    clock: Final = itertools.chain([_CLOCK_START + 60], itertools.repeat(_CLOCK_START + 61))
    monkeypatch.setattr(time, "time", lambda: next(clock))
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])
    fetched_on: Final[queue.SimpleQueue[int]] = queue.SimpleQueue()

    with respx.mock(assert_all_called=False) as upstream:
        upstream.get(_GOOGLE_METADATA_IDENTITY).mock(side_effect=partial(_metadata_identity, fetched_on))
        updates: Final = await acredential_updates({"model": _VLLM_MODEL, "litellm_credential_name": "vllm-sa"})

    assert updates["api_key"] == cached_token
    assert fetched_on.empty()


@pytest.mark.asyncio
async def test_a_pending_oidc_google_metadata_fetch_leaves_the_default_executor_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _, reference = _google_reference()
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])
    loop: Final = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    fetch_started: Final[queue.SimpleQueue[int]] = queue.SimpleQueue()
    release: Final = threading.Event()

    def pending_metadata(_request: httpx.Request) -> httpx.Response:
        fetch_started.put(threading.get_ident())
        release.wait(timeout=30)
        return httpx.Response(500, text="metadata server unavailable")

    with ThreadPoolExecutor(max_workers=1) as observer, respx.mock(assert_all_called=False) as upstream:
        upstream.get(_GOOGLE_METADATA_IDENTITY).mock(side_effect=pending_metadata)
        chat: Final = upstream.post(_VLLM_CHAT_URL).respond(200, json=_VLLM_REPLY)
        call: Final = asyncio.ensure_future(_ping_vllm_through("async", "vllm-sa"))
        try:
            await asyncio.wait_for(loop.run_in_executor(observer, fetch_started.get), timeout=30)
            other_work: Final = await asyncio.wait_for(loop.run_in_executor(None, lambda: "done"), timeout=30)
        finally:
            release.set()
        with pytest.raises(litellm.ServiceUnavailableError) as excinfo:
            await call

    assert other_work == "done"
    assert excinfo.value.status_code == 503
    assert chat.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata_answer",
    [lambda token: httpx.Response(200, text=token), lambda _token: httpx.Response(500, text="metadata server down")],
    ids=["token", "outage"],
)
async def test_concurrent_calls_that_miss_the_oidc_google_token_cache_share_one_metadata_fetch(
    monkeypatch: pytest.MonkeyPatch, metadata_answer: Callable[[str], httpx.Response]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(time, "time", lambda: _CLOCK_START)
    audience, reference = _google_reference()
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])
    token: Final = _google_id_token(audience, _CLOCK_START)
    fetch_started: Final[queue.SimpleQueue[int]] = queue.SimpleQueue()
    release: Final = threading.Event()

    def held_metadata(_request: httpx.Request) -> httpx.Response:
        fetch_started.put(threading.get_ident())
        release.wait(timeout=30)
        return metadata_answer(token)

    with ThreadPoolExecutor(max_workers=1) as observer, respx.mock(assert_all_called=False) as upstream:
        metadata: Final = upstream.get(_GOOGLE_METADATA_IDENTITY).mock(side_effect=held_metadata)
        chat: Final = upstream.post(_VLLM_CHAT_URL).respond(200, json=_VLLM_REPLY)
        calls: Final = [asyncio.ensure_future(_ping_vllm_through("async", "vllm-sa")) for _ in range(24)]
        loop: Final = asyncio.get_running_loop()
        try:
            await asyncio.wait_for(loop.run_in_executor(observer, fetch_started.get), timeout=30)
            fetch_started_while_held: Final = await loop.run_in_executor(
                observer, partial(_next_fetch_within, fetch_started, 0.5)
            )
        finally:
            release.set()
        outcomes: Final = await asyncio.gather(*calls, return_exceptions=True)
        sent: Final = [call.request.headers["Authorization"] for call in chat.calls]

    assert fetch_started_while_held is None
    if metadata.calls[0].response.status_code == 200:
        assert metadata.call_count == 1
        assert outcomes == [None] * 24
        assert sent == [f"Bearer {token}"] * 24
    else:
        assert [getattr(outcome, "status_code", None) for outcome in outcomes] == [503] * 24
        assert sent == []


def _next_fetch_within(fetches: queue.SimpleQueue[int], seconds: float) -> int | None:
    try:
        return fetches.get(timeout=seconds)
    except queue.Empty:
        return None


@pytest.mark.asyncio
async def test_a_call_an_oidc_google_api_key_may_not_go_to_is_refused_without_a_metadata_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, reference = _google_reference()
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])

    with respx.mock(assert_all_called=False) as upstream:
        metadata: Final = upstream.get(_GOOGLE_METADATA_IDENTITY).respond(500)
        with pytest.raises(litellm.AuthenticationError) as excinfo:
            await acredential_updates(
                {
                    "model": _VLLM_MODEL,
                    "litellm_credential_name": "vllm-sa",
                    "api_base": "https://elsewhere.example.test/v1",
                }
            )

    assert "only to that credential's own api_base" in excinfo.value.message
    assert metadata.call_count == 0


async def _pass_through_chat_call(call_path: str, reference: str) -> None:
    pass_through: Final = {"method": "POST", "endpoint": "v1/chat/completions", "json": {"messages": _PING}}
    if call_path == "sync":
        litellm.llm_passthrough_route(model=_VLLM_MODEL, litellm_credential_name="vllm-sa", **pass_through)
        return
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "vllm-model",
                "litellm_params": {"model": _VLLM_MODEL, "api_base": _VLLM_BASE, "api_key": reference},
            }
        ],
        num_retries=0,
    )
    await router.allm_passthrough_route(model="vllm-model", **pass_through)


@pytest.mark.asyncio
@pytest.mark.parametrize("call_path", ["sync", "async router"])
async def test_a_pass_through_call_with_an_oidc_google_api_key_is_refused_without_a_metadata_fetch(
    monkeypatch: pytest.MonkeyPatch, call_path: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(time, "time", lambda: _CLOCK_START)
    audience, reference = _google_reference()
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])

    with respx.mock(assert_all_called=False) as upstream:
        metadata: Final = upstream.get(_GOOGLE_METADATA_IDENTITY).respond(
            200, text=_google_id_token(audience, _CLOCK_START)
        )
        vllm: Final = upstream.route(host="vllm.example.test").respond(200, json=_VLLM_REPLY)
        with pytest.raises(litellm.AuthenticationError) as excinfo:
            await _pass_through_chat_call(call_path, reference)

    assert "pass-through routes do not fetch Google ID tokens" in excinfo.value.message
    assert metadata.call_count == 0
    assert vllm.call_count == 0


@pytest.mark.parametrize(
    ("configured", "bound"),
    [(None, 3.0), ("1.5", 1.5), ("three seconds", 3.0), ("0", 3.0), ("-2", 3.0)],
    ids=["unset", "configured", "malformed", "zero", "negative"],
)
def test_oidc_google_api_key_metadata_fetch_waits_at_most_gce_metadata_timeout_seconds(
    monkeypatch: pytest.MonkeyPatch, configured: str | None, bound: float
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    if configured is None:
        monkeypatch.delenv("GCE_METADATA_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("GCE_METADATA_TIMEOUT", configured)
    monkeypatch.setattr(time, "time", lambda: _CLOCK_START)
    audience, reference = _google_reference()
    monkeypatch.setattr(litellm, "credential_list", [_vllm_credential(reference)])
    token: Final = _google_id_token(audience, _CLOCK_START)

    with respx.mock(assert_all_called=True) as upstream:
        metadata: Final = upstream.get(_GOOGLE_METADATA_IDENTITY).respond(200, text=token)
        chat: Final = upstream.post(_VLLM_CHAT_URL).respond(200, json=_VLLM_REPLY)
        litellm.completion(model=_VLLM_MODEL, messages=_PING, litellm_credential_name="vllm-sa")
        sent: Final = chat.calls.last.request.headers["Authorization"]
        waits: Final = metadata.calls.last.request.extensions["timeout"]

    assert sent == f"Bearer {token}"
    assert waits == {"connect": bound, "read": bound, "write": bound, "pool": bound}


def test_an_oidc_google_api_key_sent_with_the_call_goes_upstream_as_written_without_a_metadata_fetch() -> None:
    _, reference = _google_reference()

    with respx.mock(assert_all_called=True) as upstream:
        chat: Final = upstream.post(_VLLM_CHAT_URL).respond(200, json=_VLLM_REPLY)
        litellm.completion(model=_VLLM_MODEL, api_base=_VLLM_BASE, messages=_PING, api_key=reference)
        sent: Final = chat.calls.last.request.headers["Authorization"]

    assert sent == f"Bearer {reference}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "expected"),
    [({}, "Bearer env-token"), ({"team_id": "team-1"}, "Bearer oidc/env/MISTRAL_SA_TOKEN")],
    ids=["proxy-level deployment", "team-scoped deployment"],
)
async def test_router_resolves_an_oidc_api_key_only_on_a_proxy_level_deployment(
    monkeypatch: pytest.MonkeyPatch, model_info: Mapping[str, str], expected: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("MISTRAL_SA_TOKEN", "env-token")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "devstral",
                "litellm_params": {"model": "mistral/devstral-latest", "api_key": "oidc/env/MISTRAL_SA_TOKEN"},
                "model_info": dict(model_info),
            }
        ]
    )

    try:
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(_MISTRAL_CHAT_URL).respond(200, json=_MISTRAL_REPLY)
            await router.acompletion(model="devstral", messages=_PING, metadata={"user_api_key_team_id": "team-1"})
            sent: Final = upstream.calls.last.request.headers["Authorization"]
    finally:
        router.discard()

    assert sent == expected


_DEPLOYMENT_HOST_REFERENCE_REFUSAL: Final = "goes only to the host its deployment configures"
_BEDROCK_RUNTIME: Final = "https://bedrock-runtime.us-east-1.amazonaws.com"
_BEDROCK_CLAUDE: Final = "us.anthropic.claude-sonnet-5-5"
_BEDROCK_REPLY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "pong"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
}


def _bedrock_router(api_key: str, endpoint: str | None) -> litellm.Router:
    params: Final = {"model": f"bedrock/converse/{_BEDROCK_CLAUDE}", "aws_region_name": "us-east-1", "api_key": api_key}
    return litellm.Router(
        model_list=[
            {
                "model_name": "claude",
                "litellm_params": {**params, "aws_bedrock_runtime_endpoint": endpoint} if endpoint else params,
            }
        ],
        num_retries=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_endpoint", "call_endpoint"),
    [(None, "https://caller.example"), (_BEDROCK_RUNTIME, f"{_BEDROCK_RUNTIME}:8443")],
    ids=["deployment without an endpoint", "endpoint on another port"],
)
async def test_an_inline_oidc_api_key_is_refused_before_its_file_is_read_when_the_call_picks_another_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deployment_endpoint: str | None, call_endpoint: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    router: Final = _bedrock_router("oidc/file//run/secrets/lit-missing-token", deployment_endpoint)

    try:
        with respx.mock(assert_all_called=False) as upstream:
            upstream.route().respond(200, json=_BEDROCK_REPLY)
            with pytest.raises(litellm.AuthenticationError, match=_DEPLOYMENT_HOST_REFERENCE_REFUSAL) as excinfo:
                await router.acompletion(model="claude", messages=_PING, aws_bedrock_runtime_endpoint=call_endpoint)
    finally:
        router.discard()

    assert upstream.calls.call_count == 0
    assert "/run/secrets" not in excinfo.value.message


@pytest.mark.asyncio
async def test_an_inline_oidc_api_key_reaches_the_endpoint_its_deployment_configures_when_the_call_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    token: Final = _allowed_token_file(tmp_path, monkeypatch, "file-token")
    router: Final = _bedrock_router(f"oidc/file/{token}", _BEDROCK_RUNTIME)

    try:
        with respx.mock(assert_all_called=False) as upstream:
            upstream.route().respond(200, json=_BEDROCK_REPLY)
            await router.acompletion(
                model="claude",
                messages=_PING,
                aws_bedrock_runtime_endpoint="https://BEDROCK-runtime.us-east-1.amazonaws.com",
            )
            sent: Final = tuple(
                (call.request.url.host, call.request.headers["Authorization"]) for call in upstream.calls
            )
    finally:
        router.discard()

    assert sent == (("bedrock-runtime.us-east-1.amazonaws.com", "Bearer file-token"),)


_HUGGINGFACE_EMBEDDING: Final = [[0.1, 0.2]]


def _authorizations(calls: respx.models.CallList) -> tuple[tuple[str, str], ...]:
    return tuple(
        (call.request.url.host, call.request.headers["Authorization"])
        for call in calls
        if "Authorization" in call.request.headers
    )


def _huggingface_router(model: str, api_key: str) -> litellm.Router:
    return litellm.Router(
        model_list=[{"model_name": model, "litellm_params": {"model": model, "api_key": api_key}}],
        num_retries=0,
    )


@pytest.mark.asyncio
async def test_an_inline_oidc_api_key_is_refused_when_a_wildcard_call_names_its_own_url_as_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    token: Final = _allowed_token_file(tmp_path, monkeypatch, "file-token")
    router: Final = _huggingface_router("huggingface/*", f"oidc/file/{token}")

    try:
        with respx.mock(assert_all_called=False) as upstream:
            upstream.route().respond(200, json=_HUGGINGFACE_EMBEDDING)
            with pytest.raises(litellm.AuthenticationError, match=_DEPLOYMENT_HOST_REFERENCE_REFUSAL):
                await router.aembedding(
                    model="huggingface/https://caller.example/embed", input=["hello"], input_type="feature-extraction"
                )
    finally:
        router.discard()

    assert _authorizations(upstream.calls) == ()


@pytest.mark.asyncio
async def test_an_inline_oidc_api_key_reaches_the_url_its_deployment_names_as_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    token: Final = _allowed_token_file(tmp_path, monkeypatch, "file-token")
    model: Final = "huggingface/https://endpoint.example/embed"
    router: Final = _huggingface_router(model, f"oidc/file/{token}")

    try:
        with respx.mock(assert_all_called=False) as upstream:
            upstream.route().respond(200, json=_HUGGINGFACE_EMBEDDING)
            await router.aembedding(model=model, input=["hello"], input_type="feature-extraction")
            sent: Final = _authorizations(upstream.calls)
    finally:
        router.discard()

    assert sent == (("endpoint.example", "Bearer file-token"),)


_CALLER_HOST_REFERENCE_REFUSAL: Final = "sends it only to that credential's own api_base"


@pytest.mark.parametrize(
    ("credential_api_base", "call_api_base"),
    [
        ("https://api.mistral.ai/v1", "https://caller.example/v1"),
        (None, "https://caller.example/v1"),
        ("https://api.mistral.ai/v1", "http://api.mistral.ai/v1"),
        ("https://api.mistral.ai/v1", "https://api.mistral.ai@caller.example/v1"),
        ("https://api.mistral.ai/v1", "https://api.mistral.ai:8443/v1"),
        ("https://api.mistral.ai/v1", "http://[api.mistral.ai/v1"),
    ],
    ids=[
        "another host",
        "credential without api_base",
        "another scheme",
        "userinfo trick",
        "another port",
        "unparseable",
    ],
)
def test_a_named_credentials_oidc_api_key_never_goes_to_an_api_base_the_credential_does_not_set(
    monkeypatch: pytest.MonkeyPatch, credential_api_base: str | None, call_api_base: str | None
) -> None:
    monkeypatch.setenv("MISTRAL_SA_TOKEN", "env-token")
    credential_values: Final = {"api_key": "oidc/env/MISTRAL_SA_TOKEN", "api_base": credential_api_base}
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="mistral-sa", credential_values=credential_values, credential_info={})],
    )

    with respx.mock(assert_all_called=False) as upstream:
        upstream.route().respond(200, json=_MISTRAL_REPLY)
        with pytest.raises(litellm.AuthenticationError, match=_CALLER_HOST_REFERENCE_REFUSAL):
            litellm.completion(
                model="mistral/devstral-latest",
                messages=_PING,
                litellm_credential_name="mistral-sa",
                api_base=call_api_base,
            )

    assert upstream.calls.call_count == 0


@pytest.mark.parametrize(
    ("credential_api_base", "call_api_base"),
    [
        ("https://api.mistral.ai/v1", "https://api.mistral.ai:443/v1"),
        ("https://api.mistral.ai:443/v1", "https://API.mistral.ai./v1"),
    ],
    ids=["explicit default port on the call", "explicit default port on the credential"],
)
def test_a_named_credentials_oidc_api_key_reaches_an_api_base_on_the_same_origin(
    monkeypatch: pytest.MonkeyPatch, credential_api_base: str, call_api_base: str
) -> None:
    monkeypatch.setenv("MISTRAL_SA_TOKEN", "env-token")
    credential_values: Final = {"api_key": "oidc/env/MISTRAL_SA_TOKEN", "api_base": credential_api_base}
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="mistral-sa", credential_values=credential_values, credential_info={})],
    )

    with respx.mock(assert_all_called=False) as upstream:
        upstream.route().respond(200, json=_MISTRAL_REPLY)
        litellm.completion(
            model="mistral/devstral-latest",
            messages=_PING,
            litellm_credential_name="mistral-sa",
            api_base=call_api_base,
        )
        sent: Final = tuple(authorization for _, authorization in _authorizations(upstream.calls))

    assert sent == ("Bearer env-token",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row_api_base", "refused"),
    [(None, False), ("https://API.mistral.ai/v1/", False), ("https://team-admin-host.example/v1", True)],
    ids=["row without api_base", "row on the credential's host", "row on another host"],
)
async def test_a_team_row_naming_an_oidc_credential_reaches_only_the_credentials_host(
    monkeypatch: pytest.MonkeyPatch, row_api_base: str | None, refused: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("MISTRAL_SA_TOKEN", "env-token")
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="mistral-sa",
                credential_values={"api_key": "oidc/env/MISTRAL_SA_TOKEN", "api_base": "https://api.mistral.ai"},
                credential_info={},
            )
        ],
    )
    row_params: Final = {"model": "mistral/devstral-latest", "litellm_credential_name": "mistral-sa"}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "devstral",
                "litellm_params": {**row_params, "api_base": row_api_base} if row_api_base else row_params,
                "model_info": {"team_id": "team-1"},
            }
        ],
        num_retries=0,
    )

    try:
        with respx.mock(assert_all_called=False) as upstream:
            upstream.route().respond(200, json=_MISTRAL_REPLY)
            if refused:
                with pytest.raises(litellm.AuthenticationError, match=_CALLER_HOST_REFERENCE_REFUSAL):
                    await router.acompletion(
                        model="devstral", messages=_PING, metadata={"user_api_key_team_id": "team-1"}
                    )
            else:
                await router.acompletion(model="devstral", messages=_PING, metadata={"user_api_key_team_id": "team-1"})
            sent: Final = tuple(
                (call.request.url.host, call.request.headers["Authorization"]) for call in upstream.calls
            )
    finally:
        router.discard()

    assert sent == (() if refused else (("api.mistral.ai", "Bearer env-token"),))


@pytest.mark.parametrize(
    ("listing_params", "expected"),
    [
        (
            lambda reference: LiteLLM_Params(
                **litellm.Router(
                    model_list=[
                        {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": reference}}
                    ]
                ).get_model_list(model_name="openai/*")[0]["litellm_params"]
            ),
            lambda reference: "Bearer listing-token",
        ),
        (
            lambda reference: LiteLLM_Params(model="openai/*", api_key=reference),
            lambda reference: f"Bearer {reference}",
        ),
    ],
    ids=["proxy-level deployment", "caller-built params"],
)
def test_provider_model_listing_sends_the_token_only_behind_a_deployment_oidc_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    listing_params: Callable[[str], LiteLLM_Params],
    expected: Callable[[str], str],
) -> None:
    token: Final = _allowed_token_file(tmp_path, monkeypatch, "listing-token")
    reference: Final = f"oidc/file/{token}"

    with respx.mock(assert_all_called=True) as upstream:
        upstream.get("https://api.openai.com/v1/models").respond(
            200, json={"object": "list", "data": [{"id": "gpt-listed", "object": "model"}]}
        )
        listed: Final = get_valid_models(
            check_provider_endpoint=True, custom_llm_provider="openai", litellm_params=listing_params(reference)
        )
        sent: Final = upstream.calls.last.request.headers["Authorization"]

    assert sent == expected(reference)
    assert any(model.endswith("gpt-listed") for model in listed)


_MOCK_STREAM_ID: Final = "chatcmpl-mock-stream"
_ChunkSnapshot = tuple[str, tuple[str | None, ...], Usage | None]


def _snapshot(chunk: ModelResponseStream) -> _ChunkSnapshot:
    return chunk.id, tuple(choice.delta.content for choice in chunk.choices), getattr(chunk, "usage", None)


def _mock_stream_snapshots(mock_response: object, prompt_tokens: int | None) -> list[_ChunkSnapshot]:
    from litellm.utils import mock_completion_streaming_obj

    return [
        _snapshot(chunk)
        for chunk in mock_completion_streaming_obj(
            ModelResponseStream(id=_MOCK_STREAM_ID, model="gpt-5.4-mini"),
            mock_response=mock_response,
            model="gpt-5.4-mini",
            prompt_tokens=prompt_tokens,
        )
    ]


async def _async_mock_stream_snapshots(mock_response: object, prompt_tokens: int | None) -> list[_ChunkSnapshot]:
    from litellm.utils import async_mock_completion_streaming_obj

    return [
        _snapshot(chunk)
        async for chunk in async_mock_completion_streaming_obj(
            ModelResponseStream(id=_MOCK_STREAM_ID, model="gpt-5.4-mini"),
            mock_response=mock_response,
            model="gpt-5.4-mini",
            prompt_tokens=prompt_tokens,
        )
    ]


_CONTENT_SNAPSHOTS: Final = [(_MOCK_STREAM_ID, (content,), None) for content in ("hel", "lo ", "wor", "ld")]


def _assert_trailing_usage_chunk(snapshots: list[_ChunkSnapshot], prompt_tokens: int) -> None:
    assert snapshots[:-1] == _CONTENT_SNAPSHOTS
    chunk_id, choices, usage = snapshots[-1]
    assert chunk_id == _MOCK_STREAM_ID
    assert choices == ()
    assert usage is not None
    assert usage.prompt_tokens == prompt_tokens
    assert usage.completion_tokens == DEFAULT_MOCK_RESPONSE_COMPLETION_TOKEN_COUNT
    assert usage.total_tokens == prompt_tokens + usage.completion_tokens


@pytest.mark.parametrize("prompt_tokens", (51234, 0))
def test_mock_completion_streaming_obj_emits_usage_chunk_with_admission_prompt_tokens(prompt_tokens: int) -> None:
    _assert_trailing_usage_chunk(_mock_stream_snapshots("hello world", prompt_tokens), prompt_tokens)


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_tokens", (51234, 0))
async def test_async_mock_completion_streaming_obj_emits_usage_chunk_with_admission_prompt_tokens(
    prompt_tokens: int,
) -> None:
    _assert_trailing_usage_chunk(await _async_mock_stream_snapshots("hello world", prompt_tokens), prompt_tokens)


def test_mock_completion_streaming_obj_emits_no_usage_chunk_without_admission_prompt_tokens() -> None:
    assert _mock_stream_snapshots("hello world", None) == _CONTENT_SNAPSHOTS


@pytest.mark.asyncio
async def test_async_mock_completion_streaming_obj_emits_no_usage_chunk_without_admission_prompt_tokens() -> None:
    assert await _async_mock_stream_snapshots("hello world", None) == _CONTENT_SNAPSHOTS


def test_mock_completion_streaming_obj_passes_prebuilt_stream_chunk_through_without_usage_chunk() -> None:
    prebuilt: Final = ModelResponseStream(
        model="gpt-5.4-mini", choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content="prebuilt"))]
    )

    assert _mock_stream_snapshots(prebuilt, 51234) == [(prebuilt.id, ("prebuilt",), None)]


@pytest.mark.asyncio
async def test_async_mock_completion_streaming_obj_raises_mock_exception_before_usage_chunk() -> None:
    mock_exception: Final = litellm.MockException(
        status_code=500, message="boom", llm_provider="openai", model="gpt-5.4-mini"
    )
    with pytest.raises(litellm.MockException):
        await _async_mock_stream_snapshots(mock_exception, 51234)


@contextlib.contextmanager
def _recording_hidden_params_at_submit(submit_target: str) -> "Iterator[queue.SimpleQueue[dict[str, object]]]":
    seen: Final = queue.SimpleQueue()

    def record_submit(_fn, *args, **_kwargs):
        response: Final = next(arg for arg in args if isinstance(arg, litellm.ModelResponse))
        seen.put(dict(response._hidden_params))
        return MagicMock()

    with patch(submit_target, side_effect=record_submit):
        yield seen


@pytest.mark.asyncio
async def test_acompletion_finishes_response_metadata_before_handing_the_response_to_the_logging_thread(monkeypatch):
    monkeypatch.setattr(litellm, "success_callback", [lambda kwargs, response, start_time, end_time: None])
    with _recording_hidden_params_at_submit("litellm.litellm_core_utils.litellm_logging.executor.submit") as seen:
        await litellm.acompletion(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello there!",
            num_retries=0,
        )
    snapshot: Final = seen.get_nowait()
    assert snapshot["litellm_call_id"]
    assert snapshot["response_cost"] is not None
    assert snapshot["api_base"]


class _GatedSyncLoggingHookRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen: Final = queue.SimpleQueue[str | None]()
        self.release: Final = threading.Event()

    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        self.seen.put(result.id if isinstance(result, litellm.ModelResponse) else None)
        self.release.wait(timeout=5)
        return kwargs, result


@pytest.mark.asyncio
async def test_acompletion_runs_a_custom_logger_sync_logging_hook_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    def legacy_sync_callback(
        kwargs: dict[str, object], response: litellm.ModelResponse, start_time: datetime, end_time: datetime
    ) -> None:
        pass

    recorder: Final = _GatedSyncLoggingHookRecorder()
    monkeypatch.setattr(litellm, "success_callback", [legacy_sync_callback, recorder])
    logging_futures: Final = queue.SimpleQueue[Future[object]]()
    real_submit: Final = logging_executor.submit

    def submit_and_track(fn: Callable[..., object], *args: object, **kwargs: object) -> Future[object]:
        future: Final = real_submit(fn, *args, **kwargs)
        logging_futures.put(future)
        return future

    with patch(  # test-quality-ok: wraps the real submit only to collect the futures to join, the pool still runs
        "litellm.litellm_core_utils.litellm_logging.executor.submit", side_effect=submit_and_track
    ):
        response: Final = await litellm.acompletion(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello there!",
            num_retries=0,
        )
        await asyncio.sleep(0)
    recorder.release.set()
    for _ in range(logging_futures.qsize()):
        logging_futures.get_nowait().result(timeout=5)
    assert [recorder.seen.get_nowait() for _ in range(recorder.seen.qsize())] == [response.id]


def test_completion_finishes_response_metadata_before_handing_the_response_to_the_logging_thread():
    with _recording_hidden_params_at_submit("litellm.utils.executor.submit") as seen:
        litellm.completion(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello there!",
        )
    snapshot: Final = seen.get_nowait()
    assert snapshot["litellm_call_id"]
    assert snapshot["response_cost"] is not None
    assert snapshot["api_base"]


def test_get_model_info_gemini(monkeypatch):
    """
    Check rate-limit metadata for supported non-video Gemini model families.
    Gemini 4 Live, Live Translate, and Transcribe Live 1 list RPM as "Not set" in every tier:
    https://ai.google.dev/gemini-api/docs/rate-limits#gemini-4-live
    https://ai.google.dev/gemini-api/docs/rate-limits#gemini-transcribe-live-1
    """
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")

    model_map = litellm.model_cost
    for model, info in model_map.items():
        if (
            model.startswith("gemini/")
            and "video" not in info.get("supported_output_modalities", [])
            and "gemma" not in model
            and "learnlm" not in model
            and "imagen" not in model
            and "veo" not in model
            and "lyria" not in model
            and "robotics" not in model
            and "omni" not in model
            and "3.8-flash-tts" not in model
            and "3.8-flash-lite-tts" not in model
            and "genie" not in model
        ):
            assert info.get("tpm") is not None, f"{model} does not have tpm"
            if model not in (
                "gemini/gemini-4-live",
                "gemini/gemini-4-live-translate",
                "gemini/gemini-transcribe-live-1",
            ):
                assert info.get("rpm") is not None, f"{model} does not have rpm"


def test_register_model_without_a_provider_never_inherits_another_providers_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.model_cost_table import publish

    key: Final = "azure/claude-sonnet-4-6"
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    litellm.model_cost.pop(key, None)
    try:
        litellm.register_model(
            {key: {"input_cost_per_token": 1e-07, "output_cost_per_token": 4e-07}}, persist_across_reloads=False
        )
        assert litellm.model_cost[key].get("litellm_provider") is None
        info: Final = litellm.get_model_info(key)
        assert info["litellm_provider"] == "azure"
        assert info["input_cost_per_token"] == 1e-07
        assert info["output_cost_per_token"] == 4e-07
    finally:
        publish(litellm.model_cost)


@pytest.mark.parametrize(
    "registered_prices, billed_cache_read_rate",
    [
        pytest.param({"input_cost_per_token": 2e-06}, 2.5e-07, id="inherits-builtin-explicit-rate"),
        pytest.param({"cache_read_input_token_cost": 1e-07}, 1e-07, id="own-cache-read-price-wins"),
        pytest.param(
            {"cache_read_input_token_cost": 1e-07, "explicit_cache_read_input_token_cost": 5e-08},
            5e-08,
            id="own-explicit-price-wins",
        ),
    ],
)
def test_register_model_over_a_builtin_row_bills_explicit_cache_hits(
    monkeypatch: pytest.MonkeyPatch, registered_prices: dict[str, float], billed_cache_read_rate: float
) -> None:
    from litellm.litellm_core_utils.model_cost_table import publish

    key: Final = "dashscope/qwen-register-explicit-cache-test"
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    litellm.model_cost[key] = {
        "litellm_provider": "dashscope",
        "mode": "chat",
        "input_cost_per_token": 2.5e-06,
        "output_cost_per_token": 7.5e-06,
        "cache_read_input_token_cost": 5e-07,
        "explicit_cache_read_input_token_cost": 2.5e-07,
    }
    publish(litellm.model_cost)
    try:
        litellm.register_model({key: registered_prices}, persist_across_reloads=False)
        explicit_hit: Final = ModelResponse(
            usage=Usage(
                prompt_tokens=1000,
                completion_tokens=0,
                prompt_tokens_details={"cached_tokens": 1000, "cache_type": "ephemeral"},
            )
        )

        assert litellm.completion_cost(completion_response=explicit_hit, model=key) == pytest.approx(
            1000 * billed_cache_read_rate
        )
    finally:
        publish(litellm.model_cost)


@pytest.mark.parametrize(
    "registered_prices, named_prices",
    [
        pytest.param(
            {"input_cost_per_token": 1e-06, "output_cost_per_token": 5e-06},
            "cache_read_input_token_cost and cache_creation_input_token_cost",
            id="input-priced",
        ),
        pytest.param(
            {"output_cost_per_token": 5e-06},
            "cache_read_input_token_cost and cache_creation_input_token_cost",
            id="output-only",
        ),
        pytest.param({"max_tokens": 4096}, None, id="unpriced"),
        pytest.param(
            {"input_cost_per_token": 1e-06, "output_cost_per_token": 5e-06, "cache_creation_input_token_cost": 1.25e-06},
            "cache_read_input_token_cost",
            id="cache-write-priced",
        ),
        pytest.param(
            {"input_cost_per_token": 1e-06, "output_cost_per_token": 5e-06, "cache_read_input_token_cost": 1e-07},
            None,
            id="cache-read-priced",
        ),
        pytest.param(
            {
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 5e-06,
                "cache_read_input_token_cost": 1e-07,
                "cache_creation_input_token_cost": 1.25e-06,
            },
            None,
            id="cache-priced",
        ),
    ],
)
def test_register_model_warns_when_priced_tokens_leave_the_cache_read_price_unset(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    registered_prices: dict[str, float],
    named_prices: str | None,
) -> None:
    from litellm.litellm_core_utils.model_cost_table import publish

    key: Final = "unpriced-cache-warning-test-model"
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            litellm.register_model({key: registered_prices}, persist_across_reloads=False)
        warnings: Final = [
            record.getMessage() for record in caplog.records if f"register_model: model={key} " in record.getMessage()
        ]
        expected: Final = (
            []
            if named_prices is None
            else [
                f"register_model: model={key} has custom pricing but not in built-in cost map and no prefix/region "
                "variant matched; cache tokens without a price of their own fall back to LiteLLM's default rate, "
                "usually this model's input price (0 when it has none), and a higher rate for a 1-hour cache write "
                f"unless cache writes are priced at 0. To price them separately, add {named_prices} to model_info"
            ]
        )
        assert warnings == expected
    finally:
        publish(litellm.model_cost)


def test_router_deployment_with_custom_token_prices_on_a_builtin_model_with_a_cache_read_price_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.litellm_core_utils.model_cost_table import publish

    builtin_model: Final = next(
        key
        for key, row in litellm.model_cost.items()
        if row.get("litellm_provider") == "openai"
        and row.get("mode") == "chat"
        and row.get("cache_read_input_token_cost") is not None
        and row.get("cache_creation_input_token_cost") is None
    )
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            litellm.Router(
                model_list=[
                    {
                        "model_name": "builtin-with-custom-token-prices",
                        "litellm_params": {"model": f"openai/{builtin_model}", "api_key": "sk-test"},
                        "model_info": {"input_cost_per_token": 1e-06, "output_cost_per_token": 5e-06},
                    }
                ]
            )
        assert [record.getMessage() for record in caplog.records if "register_model: model=" in record.getMessage()] == []
    finally:
        publish(litellm.model_cost)


@pytest.mark.parametrize(
    "model, litellm_params, expects_native_config",
    [
        ("gemini-2.5-flash", None, True),
        ("xai/grok-4.6", None, False),
        ("claude-haiku-4-5@20251001", None, False),
        ("openai/gpt-oss-120b-maas", None, False),
        ("gemma/gemma-3-12b-it", None, False),
        ("agent_engine/1234567890", None, False),
        ("openai/tuned-endpoint", {"base_model": "gemini-2.5-flash"}, True),
    ],
)
def test_vertex_generate_content_config_follows_model_route(
    model: str, litellm_params: dict[str, str] | None, expects_native_config: bool
):
    from litellm.llms.vertex_ai.google_genai.transformation import VertexAIGoogleGenAIConfig

    config: Final = ProviderConfigManager.get_provider_google_genai_generate_content_config(
        model=model, provider=litellm.LlmProviders.VERTEX_AI, litellm_params=litellm_params
    )
    if expects_native_config:
        assert isinstance(config, VertexAIGoogleGenAIConfig)
    else:
        assert config is None


@pytest.mark.parametrize(
    ("max_parallel_requests", "rpm", "tpm", "default_max_parallel_requests", "expected"),
    [
        (3, 100, 100_000, 7, 3),
        (None, 100, 100_000, 7, 100),
        (None, None, 100_000, 7, 600),
        (None, None, 50, 7, 1),
        (None, None, None, 7, 7),
        (None, None, None, None, None),
    ],
)
def test_calculate_max_parallel_requests_precedence(
    max_parallel_requests: int | None,
    rpm: int | None,
    tpm: int | None,
    default_max_parallel_requests: int | None,
    expected: int | None,
) -> None:
    assert (
        calculate_max_parallel_requests(
            max_parallel_requests=max_parallel_requests,
            rpm=rpm,
            tpm=tpm,
            default_max_parallel_requests=default_max_parallel_requests,
        )
        == expected
    )


class _NamedStream(io.BytesIO):
    def __init__(self, name: str | int) -> None:
        super().__init__(b"%PDF-1.4 secret document body")
        self.name = name


def _logged_request_messages(original_function: str, *args: object, **kwargs: object) -> object:
    logging_obj, _ = litellm.utils.function_setup(
        original_function,
        litellm.utils.Rules(),
        datetime.now(),
        *args,
        litellm_call_id="request-text-call",
        **kwargs,
    )
    return logging_obj.messages


@pytest.mark.parametrize(
    ("original_function", "args", "kwargs", "expected"),
    [
        ("search", (), {"query": "Eiffel Tower"}, "Eiffel Tower"),
        ("asearch", ("Eiffel Tower",), {}, "Eiffel Tower"),
        ("asearch", (), {"query": ["Eiffel Tower", "Louvre"]}, "Eiffel Tower\nLouvre"),
        ("asearch", (), {"query": ["Eiffel Tower", 7, None]}, "Eiffel Tower"),
        ("image_edit", (), {"prompt": "make it blue", "image": b"png"}, "make it blue"),
        ("aimage_edit", (b"png", "make it blue"), {}, "make it blue"),
        (
            "aocr",
            (),
            {"document": {"type": "document_url", "document_url": "https://x.test/a.pdf"}},
            "https://x.test/a.pdf",
        ),
        (
            "ocr",
            ("mistral-ocr-latest", {"type": "image_url", "image_url": "https://x.test/a.png"}),
            {},
            "https://x.test/a.png",
        ),
        (
            "aocr",
            (),
            {"document": {"type": "document_url", "document_url": "data:application/pdf;base64,JVBERi0xLjQ="}},
            "data:application/pdf;base64 (12 chars)",
        ),
        (
            "aocr",
            (),
            {"document": {"type": "image_url", "image_url": "https://x.test/a,b.png"}},
            "https://x.test/a,b.png",
        ),
        (
            "aocr",
            (),
            {"document": {"type": "file", "file": PurePath("/tmp/hello.pdf"), "mime_type": "application/pdf"}},
            "file (application/pdf) hello.pdf",
        ),
        ("aocr", (), {"document": {"type": "document_url", "document_url": ""}}, ""),
        ("aocr", (), {"document": {"type": "file", "file": b"%PDF"}}, "file 4 bytes"),
        ("aocr", (), {"document": {"type": "file", "file": io.BytesIO(b"%PDF")}}, "file"),
        ("aocr", (), {"document": {"type": "file", "file": _NamedStream("/tmp/scan.pdf")}}, "file scan.pdf"),
        (
            "aocr",
            (),
            {"document": {"type": "file", "file": _NamedStream(3), "mime_type": "application/pdf"}},
            "file (application/pdf)",
        ),
        ("aocr", (), {"document": "not-a-document"}, "default-message-value"),
    ],
)
def test_function_setup_logs_the_search_query_edit_prompt_and_ocr_document_summary_as_the_request(
    original_function: str, args: tuple[object, ...], kwargs: dict[str, object], expected: str
) -> None:
    assert _logged_request_messages(original_function, *args, **kwargs) == [{"role": "user", "content": expected}]


@pytest.mark.parametrize("original_function", ("atext_completion", "text_completion"))
def test_function_setup_without_a_prompt_leaves_the_missing_prompt_to_request_validation(
    original_function: str,
) -> None:
    assert _logged_request_messages(original_function, model="gpt-4o") is None


def test_search_with_a_mixed_type_query_list_still_reaches_its_own_validation_error() -> None:
    mixed_query: Final = cast(list[str], ["Eiffel Tower", 7])  # cast-ok: the invalid list is the point of the test

    with pytest.raises(litellm.APIConnectionError, match="All items in query list must be strings"):
        litellm.search(query=mixed_query, search_provider="duckduckgo")


def test_function_setup_never_logs_the_ocr_file_bytes() -> None:
    content: Final = b"%PDF-1.4 secret document body"
    logged: Final = _logged_request_messages("aocr", document={"type": "file", "file": content})

    assert logged == [{"role": "user", "content": "file 29 bytes"}]


def test_function_setup_leaves_the_ocr_file_stream_unread_and_never_logs_its_bytes() -> None:
    stream: Final = _NamedStream("/tmp/scan.pdf")
    logged: Final = _logged_request_messages("aocr", document={"type": "file", "file": stream})

    assert logged == [{"role": "user", "content": "file scan.pdf"}]
    assert stream.tell() == 0


def test_function_setup_never_logs_the_ocr_data_uri_payload() -> None:
    payload: Final = base64.b64encode(b"%PDF-1.4 secret document body").decode()
    logged: Final = _logged_request_messages(
        "aocr", document={"type": "document_url", "document_url": f"data:application/pdf;base64,{payload}"}
    )

    assert logged == [{"role": "user", "content": f"data:application/pdf;base64 ({len(payload)} chars)"}]
    assert payload not in str(logged)


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def setup_and_teardown():
    """
    This fixture reloads litellm before every function. To speed up testing by removing callbacks being chained.
    """
    importlib.reload(litellm)
    loop = asyncio.get_event_loop_policy().new_event_loop()
    asyncio.set_event_loop(loop)
    print(litellm)
    yield
    loop.close()
    asyncio.set_event_loop(None)


MODEL: Final = "anthropic/claude-haiku-4-5"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_validate_tool_choice_none():
    """Test that None is returned as-is."""
    result = validate_chat_completion_tool_choice(None, model=MODEL)
    assert result is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_validate_tool_choice_string():
    """Test that string values are returned as-is."""
    assert validate_chat_completion_tool_choice("auto", model=MODEL) == "auto"
    assert validate_chat_completion_tool_choice("none", model=MODEL) == "none"
    assert validate_chat_completion_tool_choice("required", model=MODEL) == "required"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_validate_tool_choice_standard_dict():
    """Test standard OpenAI format with function."""
    tool_choice = {"type": "function", "function": {"name": "my_function"}}
    result = validate_chat_completion_tool_choice(tool_choice, model=MODEL)
    assert result == tool_choice


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_validate_tool_choice_cursor_format():
    """Cursor IDE format {"type": "auto"} is unwrapped to the bare string."""
    assert validate_chat_completion_tool_choice({"type": "auto"}, model=MODEL) == "auto"
    assert validate_chat_completion_tool_choice({"type": "none"}, model=MODEL) == "none"
    assert validate_chat_completion_tool_choice({"type": "required"}, model=MODEL) == "required"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    "tool_choice",
    [
        {},
        {"type": "invalid"},
        {"type": "function"},
        {"name": "lookup_fruit"},
        {"type": "web_search_tool"},
        {"type": ["web_search"]},
    ],
)
def test_validate_tool_choice_invalid_dict_is_a_400(tool_choice):
    """A dict shape chat completions cannot carry is the caller's mistake: a 400 that names the field, never a 500."""
    with pytest.raises(
        litellm.BadRequestError,
        match=f"Invalid tool choice, tool_choice={re.escape(str(tool_choice))}\\. Please ensure",
    ) as exc_info:
        validate_chat_completion_tool_choice(tool_choice, model=MODEL)
    assert exc_info.value.status_code == 400
    assert exc_info.value.model == MODEL


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "web_search"},
        {"type": "web_search_preview"},
        {"type": "file_search"},
        {"type": "tool_search"},
        {"type": "code_interpreter"},
        {"type": "mcp", "server_label": "docs", "name": "search"},
    ],
    ids=lambda choice: str(choice["type"]),
)
def test_validate_tool_choice_forcing_a_hosted_tool_passes_through(tool_choice: dict[str, object]):
    """Forcing an OpenAI hosted tool is a Responses API choice the bridge sends as is, so validation leaves it alone."""
    assert validate_chat_completion_tool_choice(tool_choice, model=MODEL) is tool_choice


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("mode", ["auto", "required"])
def test_validate_tool_choice_allowed_tools_either_layout_comes_back_in_the_chat_layout(mode: str):
    chat_layout: Final = {
        "type": "allowed_tools",
        "allowed_tools": {
            "mode": mode,
            "tools": [{"type": "function", "function": {"name": "get_time"}}, {"type": "mcp", "server_label": "docs"}],
        },
    }
    responses_layout: Final = {
        "type": "allowed_tools",
        "mode": mode,
        "tools": [{"type": "function", "name": "get_time"}, {"type": "mcp", "server_label": "docs"}],
    }
    assert validate_chat_completion_tool_choice(chat_layout, model=MODEL) == chat_layout
    assert validate_chat_completion_tool_choice(responses_layout, model=MODEL) == chat_layout


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function"}]},
        {"type": "allowed_tools", "mode": "required", "tools": []},
        {"type": "allowed_tools"},
        {"type": "allowed_tools", "allowed_tools": {"mode": "required"}},
        {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": []}},
        {"type": "allowed_tools", "allowed_tools": {"mode": "none", "tools": [{"type": "function"}]}},
        {"type": "allowed_tools", "allowed_tools": {"tools": [{"type": "function", "function": {"name": "a"}}]}},
        {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": "get_time"}},
    ],
)
def test_validate_tool_choice_allowed_tools_malformed_is_a_400(tool_choice: dict[str, object]):
    with pytest.raises(litellm.BadRequestError, match="allowed_tools") as exc_info:
        validate_chat_completion_tool_choice(tool_choice, model=MODEL)
    assert exc_info.value.status_code == 400
    assert exc_info.value.model == MODEL
    assert '"mode": "auto" | "required"' in str(exc_info.value)


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "allowed_tools", "mode": "required", "tools": []},
        {"type": "allowed_tools", "allowed_tools": {"mode": "none", "tools": [{"type": "function"}]}},
    ],
)
def test_validate_tool_choice_allowed_tools_malformed_is_dropped_under_drop_params(tool_choice: dict[str, object]):
    assert validate_chat_completion_tool_choice(tool_choice, model=MODEL, drop_params=True) is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("tool_choice", [123, []])
def test_validate_tool_choice_invalid_type_is_a_400(tool_choice):
    """A non-str, non-dict tool_choice is rejected as a 400 that names the type it got."""
    with pytest.raises(
        litellm.BadRequestError, match=f"Got={re.escape(str(type(tool_choice)))}\\. Expecting str, or dict\\."
    ) as exc_info:
        validate_chat_completion_tool_choice(tool_choice, model=MODEL)
    assert exc_info.value.status_code == 400


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_validate_tool_choice_without_model_is_still_a_400():
    """Callers that predate the model argument keep getting a 400, with an empty model on the error."""
    with pytest.raises(litellm.BadRequestError, match="Invalid tool choice") as exc_info:
        validate_chat_completion_tool_choice({"type": "bogus"})
    assert exc_info.value.status_code == 400
    assert exc_info.value.model == ""


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    ("messages", "index"),
    [
        ([{"content": "Say hi in two words."}], 0),
        ([{"role": "user", "content": "hi"}, {"role": None, "content": "hello"}], 1),
        ([{"role": "user", "content": "hi"}, {"role": "", "content": "hello"}], 1),
    ],
)
def test_completion_message_without_role_is_a_400(messages: list[dict[str, str | None]], index: int):
    """A message with no role is the caller's mistake, rejected before any provider sees it, never sent as assistant."""
    with pytest.raises(
        litellm.MissingMessageRoleError, match=re.escape(f"Missing required parameter: 'messages[{index}].role'.")
    ) as exc_info:
        litellm.completion(model=MODEL, messages=messages, mock_response="Hello there!")
    assert exc_info.value.status_code == 400
    assert exc_info.value.model == MODEL
    assert exc_info.value.llm_provider == "anthropic"
    assert exc_info.value.param == f"messages[{index}].role"
    error_information: Final = StandardLoggingPayloadSetup.get_error_information(exc_info.value)
    assert status_code_from_metadata({"error_information": error_information}) == 400


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    ("messages", "param", "sent_type"),
    [
        (
            [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "future_block", "value": "x"}]}],
            "messages[0].content[1].type",
            "'future_block'",
        ),
        (
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": [{"text": "hi"}]}],
            "messages[1].content[0].type",
            "None",
        ),
    ],
)
def test_completion_user_content_part_of_unknown_type_is_a_400(
    messages: list[dict[str, object]], param: str, sent_type: str
):
    """An unknown user content part type is the caller's mistake, rejected with the field named, never a 500."""
    with pytest.raises(litellm.MalformedRequestFieldError, match=re.escape(f"'{param}': {sent_type}")) as exc_info:
        litellm.completion(model=MODEL, messages=messages, mock_response="Hello there!")
    assert exc_info.value.status_code == 400
    assert exc_info.value.model == MODEL
    assert exc_info.value.llm_provider == "anthropic"
    assert exc_info.value.param == param
    error_information: Final = StandardLoggingPayloadSetup.get_error_information(exc_info.value)
    assert status_code_from_metadata({"error_information": error_information}) == 400


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    "call_turn",
    [
        {
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ],
        },
        {"content": None, "function_call": {"name": "get_weather", "arguments": "{}"}},
        {"content": "ok", "tool_calls": []},
        {"content": "ok", "tool_calls": None},
        {"content": "ok", "function_call": None},
        {"content": "Sunny.", "reasoning_content": "The user wants the weather."},
        {"content": "Sunny.", "reasoning_items": []},
        {"content": "Sunny.", "thinking_blocks": [{"type": "thinking", "thinking": "Weather.", "signature": "sig"}]},
        {"content": None, "refusal": "I can't help with that."},
        {"content": None, "audio": {"id": "audio_1"}},
    ],
)
def test_completion_role_less_assistant_turn_is_sent_as_assistant(call_turn: dict[str, object]):
    """Only an assistant turn carries these keys, so one replayed without a role still goes upstream as assistant."""
    messages: Final = [{"role": "user", "content": "Weather in Paris?"}, call_turn]

    assert validate_and_fix_openai_messages(messages)[1]["role"] == "assistant"


@pytest.fixture()
def _vcr_outcome_gate_local_testing(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm globals to their true defaults before each test and
    restores them afterward, so tests don't leak side effects.
    Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("pre_call_rules", "post_call_rules"):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "pre_call_rules",
        "post_call_rules",
    ):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    for attr, default_val in _SCALAR_DEFAULTS.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, default_val)
    yield
    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    publish(litellm.model_cost)


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}


@pytest.fixture(scope="module")
def setup_and_teardown_local_testing():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception as e:
            print(f"Error reloading litellm.proxy.proxy_server: {e}")
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


@pytest.mark.usefixtures(
    "_vcr_outcome_gate_local_testing",
    "isolate_litellm_state",
    "setup_and_teardown_local_testing",
)
def test_vertex_projects():
    litellm.drop_params = True
    model, custom_llm_provider, _, _ = get_llm_provider(model="vertex_ai/textembedding-gecko")
    optional_params = get_optional_params_embeddings(
        model=model,
        user="test-litellm-user-5",
        dimensions=None,
        encoding_format="base64",
        custom_llm_provider=custom_llm_provider,
        **{
            "vertex_ai_project": "my-test-project",
            "vertex_ai_location": "us-east-1",
        },
    )

    print(f"received optional_params: {optional_params}")

    assert "vertex_ai_project" in optional_params
    assert "vertex_ai_location" in optional_params


@pytest.mark.usefixtures(
    "_vcr_outcome_gate_local_testing",
    "isolate_litellm_state",
    "setup_and_teardown_local_testing",
)
def test_bedrock_embed_v2_regular():
    model, custom_llm_provider, _, _ = get_llm_provider(model="bedrock/amazon.titan-embed-text-v2:0")
    optional_params = get_optional_params_embeddings(
        model=model,
        dimensions=512,
        custom_llm_provider=custom_llm_provider,
    )
    print(f"received optional_params: {optional_params}")
    assert optional_params == {"dimensions": 512}


@pytest.mark.usefixtures(
    "_vcr_outcome_gate_local_testing",
    "isolate_litellm_state",
    "setup_and_teardown_local_testing",
)
def test_bedrock_embed_v2_with_drop_params():
    litellm.drop_params = True
    model, custom_llm_provider, _, _ = get_llm_provider(model="bedrock/amazon.titan-embed-text-v2:0")
    optional_params = get_optional_params_embeddings(
        model=model,
        dimensions=512,
        user="test-litellm-user-5",
        encoding_format="base64",
        custom_llm_provider=custom_llm_provider,
    )
    print(f"received optional_params: {optional_params}")
    assert optional_params == {"dimensions": 512, "embeddingTypes": ["binary"]}


@pytest.mark.usefixtures(
    "_vcr_outcome_gate_local_testing",
    "isolate_litellm_state",
    "setup_and_teardown_local_testing",
)
def test_openai_non_text_embedding_3_with_allowed_openai_params():
    """
    Test that `dimensions` is allowed for non-text-embedding-3 OpenAI models
    when `allowed_openai_params=["dimensions"]` is passed. Without this flag,
    an UnsupportedParamsError would be raised.
    """
    model, custom_llm_provider, _, _ = get_llm_provider(model="openai/nvidia/llama-3.2-nv-embedqa-1b-v2")
    optional_params = get_optional_params_embeddings(
        model=model,
        dimensions=1024,
        custom_llm_provider=custom_llm_provider,
        allowed_openai_params=["dimensions"],
    )
    print(f"received optional_params: {optional_params}")
    assert optional_params.get("dimensions") == 1024


@pytest.mark.usefixtures(
    "_vcr_outcome_gate_local_testing",
    "isolate_litellm_state",
    "setup_and_teardown_local_testing",
)
def test_openai_non_text_embedding_3_without_allowed_openai_params_raises():
    """
    Test that passing `dimensions` to a non-text-embedding-3 OpenAI model
    without `allowed_openai_params` still raises UnsupportedParamsError.
    """
    from litellm.exceptions import UnsupportedParamsError

    # ensure global drop_params is off (other tests in this file flip it on)
    prev_drop_params = litellm.drop_params
    litellm.drop_params = False
    try:
        model, custom_llm_provider, _, _ = get_llm_provider(model="openai/nvidia/llama-3.2-nv-embedqa-1b-v2")
        with pytest.raises(UnsupportedParamsError):
            get_optional_params_embeddings(
                model=model,
                dimensions=1024,
                custom_llm_provider=custom_llm_provider,
            )
    finally:
        litellm.drop_params = prev_drop_params


@pytest.mark.usefixtures(
    "_vcr_outcome_gate_local_testing",
    "isolate_litellm_state",
    "setup_and_teardown_local_testing",
)
def test_openai_non_text_embedding_3_drop_params_per_call():
    """
    Regression for https://github.com/BerriAI/litellm/issues/26787

    When drop_params=True is passed per-call, `dimensions` should be silently
    stripped for a non-`text-embedding-3` OpenAI-provider model instead of
    raising UnsupportedParamsError.
    """
    prev_drop_params = litellm.drop_params
    litellm.drop_params = False  # ensure only per-call flag is in effect
    try:
        model, custom_llm_provider, _, _ = get_llm_provider(model="openai/Qwen/Qwen3-Embedding-0.6B")
        optional_params = get_optional_params_embeddings(
            model=model,
            dimensions=1024,
            custom_llm_provider=custom_llm_provider,
            drop_params=True,
        )
        print(f"received optional_params: {optional_params}")
        assert "dimensions" not in optional_params
    finally:
        litellm.drop_params = prev_drop_params


@pytest.mark.usefixtures(
    "_vcr_outcome_gate_local_testing",
    "isolate_litellm_state",
    "setup_and_teardown_local_testing",
)
def test_openai_non_text_embedding_3_drop_params_global():
    """
    Regression for https://github.com/BerriAI/litellm/issues/26787

    When `litellm.drop_params = True` is set globally, `dimensions` should be
    silently stripped for a non-`text-embedding-3` OpenAI-provider model
    instead of raising UnsupportedParamsError.
    """
    prev_drop_params = litellm.drop_params
    litellm.drop_params = True
    try:
        model, custom_llm_provider, _, _ = get_llm_provider(model="openai/Qwen/Qwen3-Embedding-0.6B")
        optional_params = get_optional_params_embeddings(
            model=model,
            dimensions=1024,
            custom_llm_provider=custom_llm_provider,
        )
        print(f"received optional_params: {optional_params}")
        assert "dimensions" not in optional_params
    finally:
        litellm.drop_params = prev_drop_params


@pytest.fixture()
def _vcr_outcome_gate_search_tests(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.mark.usefixtures("_vcr_outcome_gate_search_tests")
def test_search_tool_name_in_all_litellm_params():
    """
    Test that search_tool_name is in all_litellm_params.

    If missing, it gets passed to provider APIs causing errors.
    """
    assert "search_tool_name" in all_litellm_params


@pytest.mark.usefixtures("_vcr_outcome_gate_search_tests")
def test_filter_out_search_tool_name():
    """
    Test that filter_out_litellm_params correctly filters search_tool_name.
    """
    kwargs = {
        "query": "latest ai developments",
        "max_results": 5,
        "scrapeOptions": {"formats": ["markdown"]},
        "search_tool_name": "firecrawl-search",
        "metadata": {"user": "test"},
        "litellm_call_id": "test-123",
    }

    filtered = filter_out_litellm_params(kwargs=kwargs)

    assert "search_tool_name" not in filtered
    assert "metadata" not in filtered
    assert "litellm_call_id" not in filtered

    assert "query" in filtered
    assert "max_results" in filtered
    assert "scrapeOptions" in filtered
    assert filtered["query"] == "latest ai developments"
    assert filtered["max_results"] == 5


@pytest.mark.asyncio
async def test_nested_wrapper_exits_schedule_one_async_success_log(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chat over the Responses bridge exits two @client wrappers with one logging object. Issue
    #44500: both exits enqueued a success handler, and on a large prompt the first one yielded to
    the worker-thread base64 offload before it marked ``has_logged_async_success``, so the second
    passed the check too and the request was logged and billed twice. The schedule step claims the
    log for the object synchronously, so only the inner provider-shaped result is ever logged."""
    from litellm.litellm_core_utils import litellm_logging
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.utils import dispatch_success_logging

    class CountingLogger(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.logged_results: list[object] = []

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
            if kwargs["litellm_call_id"] == "bridge-call-id":
                self.logged_results.append(response_obj)

    counting_logger: Final = CountingLogger()
    monkeypatch.setattr(litellm, "_async_success_callback", [counting_logger])
    real_truncate: Final = litellm_logging.truncate_base64_in_messages_async

    async def yielding_truncate(messages):
        await asyncio.sleep(0)
        return await real_truncate(messages)

    monkeypatch.setattr(litellm_logging, "truncate_base64_in_messages_async", yielding_truncate)

    messages: Final = [{"role": "user", "content": "hello"}]
    logging_obj: Final = Logging(
        model="gpt-5.6-luna",
        messages=messages,
        stream=False,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp(),
        litellm_call_id="bridge-call-id",
        function_id="bridge-fn-id",
    )
    logging_obj.update_environment_variables(
        litellm_params={}, optional_params={}, model="gpt-5.6-luna", custom_llm_provider="openai", input=messages
    )
    inner_result: Final = ModelResponse(id="inner")
    outer_result: Final = ModelResponse(id="outer")
    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for result in (inner_result, outer_result):
        dispatch_success_logging(
            logging_obj=logging_obj,
            result=result,
            start_time=now,
            end_time=now,
            is_completion_with_fallbacks=False,
            is_litellm_internal_call=False,
        )
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)

    assert len(counting_logger.logged_results) == 1, counting_logger.logged_results
    assert counting_logger.logged_results[0] is inner_result


def test_basic_trimming():
    litellm.turn_on_debug()
    messages = [
        {
            "role": "user",
            "content": "This is a long message that definitely exceeds the token limit.",
        }
    ]
    trimmed_messages = trim_messages(messages, model="claude-2", max_tokens=8)
    print("trimmed messages")
    print(trimmed_messages)
    assert (get_token_count(messages=trimmed_messages, model="claude-2")) <= 8


def test_basic_trimming_no_max_tokens_specified():
    messages = [
        {
            "role": "user",
            "content": "This is a long message that is definitely under the token limit.",
        }
    ]
    trimmed_messages = trim_messages(messages, model="gpt-4")
    print("trimmed messages for gpt-4")
    print(trimmed_messages)
    assert (get_token_count(messages=trimmed_messages, model="gpt-4")) <= litellm.model_cost["gpt-4"][
        "max_input_tokens"
    ]


def test_multiple_messages_trimming():
    messages = [
        {
            "role": "user",
            "content": "This is a long message that will exceed the token limit.",
        },
        {
            "role": "user",
            "content": "This is another long message that will also exceed the limit.",
        },
    ]
    trimmed_messages = trim_messages(messages=messages, model="gpt-3.5-turbo", max_tokens=20)
    assert (get_token_count(messages=trimmed_messages, model="gpt-3.5-turbo")) <= 20


def test_multiple_messages_no_trimming():
    messages = [
        {
            "role": "user",
            "content": "This is a long message that will exceed the token limit.",
        },
        {
            "role": "user",
            "content": "This is another long message that will also exceed the limit.",
        },
    ]
    trimmed_messages = trim_messages(messages=messages, model="gpt-3.5-turbo", max_tokens=100)
    print("Trimmed messages")
    print(trimmed_messages)
    assert messages == trimmed_messages


def test_large_trimming_multiple_messages():
    messages = [
        {"role": "user", "content": "This is a singlelongwordthatexceedsthelimit."},
        {"role": "user", "content": "This is a singlelongwordthatexceedsthelimit."},
        {"role": "user", "content": "This is a singlelongwordthatexceedsthelimit."},
        {"role": "user", "content": "This is a singlelongwordthatexceedsthelimit."},
        {"role": "user", "content": "This is a singlelongwordthatexceedsthelimit."},
    ]
    trimmed_messages = trim_messages(messages, max_tokens=20, model="gpt-4-0613")
    print("trimmed messages")
    print(trimmed_messages)
    assert (get_token_count(messages=trimmed_messages, model="gpt-4-0613")) <= 20


def test_large_trimming_single_message():
    messages = [{"role": "user", "content": "This is a singlelongwordthatexceedsthelimit."}]
    trimmed_messages = trim_messages(messages, max_tokens=5, model="gpt-4-0613")
    assert (get_token_count(messages=trimmed_messages, model="gpt-4-0613")) <= 5
    assert (get_token_count(messages=trimmed_messages, model="gpt-4-0613")) > 0


def test_trimming_with_system_message_within_max_tokens():
    messages = [
        {"role": "system", "content": "This is a short system message"},
        {
            "role": "user",
            "content": "This is a medium normal message, let's say litellm is awesome.",
        },
    ]
    trimmed_messages = trim_messages(messages, max_tokens=30, model="gpt-4-0613")
    assert len(trimmed_messages) == 2
    assert trimmed_messages[0]["content"] == "This is a short system message"


def test_trimming_with_system_message_exceeding_max_tokens():
    messages = [
        {"role": "system", "content": "This is a short system message"},
        {
            "role": "user",
            "content": "This is a medium normal message, let's say litellm is awesome.",
        },
    ]
    trimmed_messages = trim_messages(messages, max_tokens=12, model="gpt-4-0613")
    assert len(trimmed_messages) == 1


def test_trimming_with_tool_calls():
    from litellm.types.utils import ChatCompletionMessageToolCall, Function, Message

    messages = [
        {
            "role": "user",
            "content": "What's the weather like in San Francisco, Tokyo, and Paris?",
        },
        Message(
            content=None,
            role="assistant",
            tool_calls=[
                ChatCompletionMessageToolCall(
                    function=Function(
                        arguments='{"location": "San Francisco, CA", "unit": "celsius"}',
                        name="get_current_weather",
                    ),
                    id="call_G11shFcS024xEKjiAOSt6Tc9",
                    type="function",
                ),
                ChatCompletionMessageToolCall(
                    function=Function(
                        arguments='{"location": "Tokyo, Japan", "unit": "celsius"}',
                        name="get_current_weather",
                    ),
                    id="call_e0ss43Bg7H8Z9KGdMGWyZ9Mj",
                    type="function",
                ),
                ChatCompletionMessageToolCall(
                    function=Function(
                        arguments='{"location": "Paris, France", "unit": "celsius"}',
                        name="get_current_weather",
                    ),
                    id="call_nRjLXkWTJU2a4l9PZAf5as6g",
                    type="function",
                ),
            ],
            function_call=None,
        ),
        {
            "tool_call_id": "call_G11shFcS024xEKjiAOSt6Tc9",
            "role": "tool",
            "name": "get_current_weather",
            "content": '{"location": "San Francisco", "temperature": "72", "unit": "fahrenheit"}',
        },
        {
            "tool_call_id": "call_e0ss43Bg7H8Z9KGdMGWyZ9Mj",
            "role": "tool",
            "name": "get_current_weather",
            "content": '{"location": "Tokyo", "temperature": "10", "unit": "celsius"}',
        },
        {
            "tool_call_id": "call_nRjLXkWTJU2a4l9PZAf5as6g",
            "role": "tool",
            "name": "get_current_weather",
            "content": '{"location": "Paris", "temperature": "22", "unit": "celsius"}',
        },
    ]
    num_tool_calls = 3

    result = trim_messages(messages=messages, max_tokens=1)

    print(result)

    assert len(result) == num_tool_calls
    assert result == messages[-num_tool_calls:]

    result = trim_messages(messages=messages, max_tokens=999)
    assert messages == result


def test_trimming_should_not_change_original_messages():
    messages = [
        {"role": "system", "content": "This is a short system message"},
        {
            "role": "user",
            "content": "This is a medium normal message, let's say litellm is awesome.",
        },
    ]
    messages_copy = copy.deepcopy(messages)
    trimmed_messages = trim_messages(messages, max_tokens=12, model="gpt-4-0613")
    assert messages == messages_copy


def test_trimming_shortens_a_long_refusal_part_like_the_same_words_in_a_text_part() -> None:
    def trimmed(kind: str) -> list[dict[str, object]]:
        history: Final = [
            {"role": "user", "content": "A request"},
            {"role": "assistant", "content": [{"type": kind, kind: "I cannot help with that request. " * 40}]},
            {"role": "user", "content": "Please suggest a safe alternative."},
        ]
        return trim_messages(history, model="gpt-4o", max_tokens=60)

    as_text: Final = trimmed("text")
    shortened: Final = as_text[0]["content"][0]["text"]

    assert 0 < len(shortened) < len("I cannot help with that request. " * 40)
    assert trimmed("refusal") == [
        {"role": "assistant", "content": [{"type": "refusal", "refusal": shortened}]},
        *as_text[1:],
    ]


@pytest.mark.parametrize(
    "model",
    [
        "openai/gpt-4o",
        "anthropic/claude-haiku-4-5",
        "vertex_ai/gemini-2.5-pro",
        "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
    ],
)
def test_trimming_with_provider_prefixed_model_uses_the_catalog_context_window(model: str) -> None:
    assert model not in litellm.model_cost
    max_input_tokens: Final = litellm.get_model_info(model)["max_input_tokens"]
    assert max_input_tokens is not None
    budget: Final = 20
    messages: Final = [{"role": "user", "content": "lorem ipsum " * 300}]

    trimmed_messages: Final = trim_messages(messages, model=model, trim_ratio=budget / max_input_tokens)

    assert get_token_count(trimmed_messages, model=model) <= budget


@pytest.mark.parametrize(
    "model",
    ["openai/model-litellm-does-not-map", "unknown-provider/gpt-4o", "model-litellm-does-not-map", "GPT-4o"],
)
def test_trimming_with_unmapped_model_returns_messages_unchanged_and_prints_nothing(
    model: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    messages: Final = [{"role": "user", "content": "lorem ipsum " * 300}]

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        assert trim_messages(messages, model=model) == messages

    assert capsys.readouterr().out == ""
    assert caplog.records == []


@pytest.mark.parametrize("model", ["gpt-5.4-mini", "claude-sonnet-4-6"])
def test_trimming_with_model_cost_max_input_tokens(model):
    messages = [
        {"role": "system", "content": "This is a normal system message"},
        {
            "role": "user",
            "content": "This is a sentence" * 100000,
        },
    ]
    trimmed_messages = trim_messages(messages, model=model)
    assert get_token_count(trimmed_messages, model=model) < litellm.model_cost[model]["max_input_tokens"]


def test_trimming_with_untokenizable_field(caplog: pytest.LogCaptureFixture) -> None:
    from litellm.types.utils import ChatCompletionMessageToolCall, Function, Message

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        },
        {
            "role": "user",
            "content": "What's the weather like in San Francisco?",
            "user_id": 123,
        },
        Message(
            content=None,
            role="assistant",
            tool_calls=[
                ChatCompletionMessageToolCall(
                    function=Function(
                        arguments='{"location": "San Francisco, CA", "unit": "celsius"}',
                        name="get_current_weather",
                    ),
                    id="call_G11shFcS024xEKjiAOSt6Tc9",
                    type="function",
                ),
            ],
            function_call=None,
        ),
        {
            "tool_call_id": "call_G11shFcS024xEKjiAOSt6Tc9",
            "role": "tool",
            "name": "get_current_weather",
            "content": '{"location": "San Francisco", "temperature": "72", "unit": "fahrenheit"}',
        },
    ]

    with caplog.at_level(level=logging.ERROR, logger="LiteLLM"):
        trimmed_messages = trim_messages(messages, max_tokens=999)

    assert trimmed_messages == messages


_LOW_DETAIL_IMAGE: Final = {"type": "image_url", "image_url": {"url": "https://example.com/chart.png", "detail": "low"}}


def _wav_clip(seconds: int) -> dict[str, object]:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 8000 * seconds)
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(buffer.getvalue()).decode(), "format": "wav"}}


def test_trimming_shortens_an_older_turn_with_text_and_an_image_instead_of_dropping_it() -> None:
    history: Final = [
        {"role": "user", "content": [{"type": "text", "text": "chart notes " * 300}, _LOW_DETAIL_IMAGE]},
        {"role": "assistant", "content": "Revenue rose in the third quarter."},
        {"role": "user", "content": "What drove it?"},
    ]

    trimmed: Final = trim_messages(history, model="gpt-4o", max_tokens=400)

    assert trimmed[1:] == history[1:]
    assert trimmed[0]["content"][1] == _LOW_DETAIL_IMAGE
    assert 0 < len(trimmed[0]["content"][0]["text"]) < len(history[0]["content"][0]["text"])
    assert litellm.token_counter(model="gpt-4o", messages=trimmed) <= 400


@pytest.mark.parametrize(
    ("wrap", "unwrap"),
    [
        (lambda parts: parts, lambda content: content),
        (
            lambda parts: [{"type": "tool_result", "tool_use_id": "toolu_01", "content": parts}],
            lambda content: content[0]["content"],
        ),
    ],
    ids=["top_level", "in_tool_result"],
)
def test_trimming_keeps_the_newest_audio_turn_when_it_alone_is_over_the_limit(
    caplog: pytest.LogCaptureFixture,
    wrap: Callable[[list[object]], list[object]],
    unwrap: Callable[[list[object]], list[object]],
) -> None:
    clip: Final = _wav_clip(60)
    history: Final = [
        {"role": "user", "content": "Here is some background on the account."},
        {"role": "assistant", "content": "Thanks, noted."},
        {"role": "user", "content": wrap([{"type": "text", "text": "What does the caller want?"}, clip])},
    ]

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        trimmed: Final = trim_messages(history, model="gpt-audio-1.5", max_tokens=300)

    assert len(trimmed) == 1
    assert trimmed[0]["role"] == "user"
    assert unwrap(trimmed[0]["content"])[1] == clip
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


_LONG_QUESTION: Final = "Where is my package and when will it arrive? " * 40


@pytest.mark.parametrize(
    "content",
    [
        _LONG_QUESTION,
        [{"type": "text", "text": _LONG_QUESTION}],
        [{"type": "tool_result", "tool_use_id": "toolu_01", "content": _LONG_QUESTION}],
    ],
    ids=["string", "text_part", "tool_result"],
)
def test_trimming_never_returns_a_newest_turn_without_media_over_the_limit(content: object) -> None:
    system: Final = {"role": "system", "content": "You answer questions about package deliveries."}
    limit: Final = litellm.token_counter(model="gpt-4o", messages=[system]) + 8
    history: Final = [system, {"role": "user", "content": content}]

    trimmed: Final = trim_messages(history, model="gpt-4o", max_tokens=limit)

    assert litellm.token_counter(model="gpt-4o", messages=trimmed) <= limit


@pytest.fixture
def reset_mock_cache() -> None:
    from litellm.utils import _model_cache

    _model_cache.flush_cache()


@respx.mock
def test_get_valid_models_does_not_ask_a_timed_out_provider_again_on_the_next_listing(reset_mock_cache: None) -> None:
    catalog: Final = respx.get("https://openrouter.ai/api/v1/models/user").mock(
        side_effect=httpx.ReadTimeout("catalog hung")
    )
    deployment: Final = LiteLLM_Params(model="openrouter/*", api_key="sk-or-during-an-outage")

    listings: Final = tuple(
        get_valid_models(check_provider_endpoint=True, custom_llm_provider="openrouter", litellm_params=deployment)
        for _ in range(2)
    )

    assert (listings, catalog.call_count) == (([], []), 1)


@respx.mock
def test_get_valid_models_does_not_ask_a_timed_out_hosted_vllm_server_again_on_the_next_listing(
    reset_mock_cache: None,
) -> None:
    models_route: Final = respx.get("http://vllm-hung.test:8000/v1/models").mock(
        side_effect=httpx.ReadTimeout("vLLM did not answer")
    )
    deployment: Final = LiteLLM_Params(model="hosted_vllm/*", api_base="http://vllm-hung.test:8000/v1")

    listings: Final = tuple(
        get_valid_models(check_provider_endpoint=True, custom_llm_provider="hosted_vllm", litellm_params=deployment)
        for _ in range(2)
    )

    assert (listings, models_route.call_count) == (([], []), 1)


def _oauth_gateway_deployment(client_id: str) -> LiteLLM_Params:
    return LiteLLM_Params(
        model="openai/*",
        api_base="https://gw.test/openai/v1",
        oauth_client_credentials=True,
        oauth_token_url="https://idp.test/oauth/token",
        oauth_client_id=client_id,
        oauth_client_secret="idp-secret",
    )


@respx.mock
def test_get_valid_models_does_not_ask_a_timed_out_oauth_token_endpoint_again_on_the_next_listing(
    reset_mock_cache: None,
) -> None:
    token_route: Final = respx.post("https://idp.test/oauth/token").mock(
        side_effect=httpx.ConnectTimeout("IdP did not answer")
    )
    deployment: Final = _oauth_gateway_deployment("idp-hung")

    listings: Final = tuple(
        get_valid_models(check_provider_endpoint=True, custom_llm_provider="openai", litellm_params=deployment)
        for _ in range(2)
    )

    assert (listings, token_route.call_count) == (([], []), 1)


@respx.mock
def test_get_valid_models_lists_an_oauth_gateway_again_right_after_its_token_endpoint_refuses(
    reset_mock_cache: None,
) -> None:
    respx.post("https://idp.test/oauth/token").mock(
        side_effect=(httpx.Response(503), httpx.Response(200, json={"access_token": "gw-token", "expires_in": 3600}))
    )
    respx.get("https://gw.test/openai/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )
    deployment: Final = _oauth_gateway_deployment("idp-recovers")

    listings: Final = tuple(
        get_valid_models(check_provider_endpoint=True, custom_llm_provider="openai", litellm_params=deployment)
        for _ in range(2)
    )

    assert listings == ([], ["gemini-4-example"])


@respx.mock
def test_get_valid_models_lists_a_provider_again_right_after_a_fast_failure(reset_mock_cache: None) -> None:
    respx.get("https://openrouter.ai/api/v1/models/user").mock(
        side_effect=(httpx.Response(503), httpx.Response(200, json={"data": [{"id": "anthropic/claude-haiku-5-5"}]}))
    )
    deployment: Final = LiteLLM_Params(model="openrouter/*", api_key="sk-or-recovers")

    listings: Final = tuple(
        get_valid_models(check_provider_endpoint=True, custom_llm_provider="openrouter", litellm_params=deployment)
        for _ in range(2)
    )

    assert listings == ([], ["openrouter/anthropic/claude-haiku-5-5"])


@respx.mock
def test_get_valid_models_keeps_a_good_listing_when_an_overlapping_listing_fails_after_it(
    reset_mock_cache: None,
) -> None:
    deployment: Final = LiteLLM_Params(model="openrouter/*", api_key="sk-or-overlapping-listings")
    first_request: Final = iter((True, False))

    def answer_after_an_overlapping_listing(request: httpx.Request) -> httpx.Response:
        if next(first_request):
            get_valid_models(check_provider_endpoint=True, custom_llm_provider="openrouter", litellm_params=deployment)
            raise httpx.ReadTimeout("catalog hung", request=request)
        return httpx.Response(200, json={"data": [{"id": "anthropic/claude-haiku-5-5"}]})

    respx.get("https://openrouter.ai/api/v1/models/user").mock(side_effect=answer_after_an_overlapping_listing)
    get_valid_models(check_provider_endpoint=True, custom_llm_provider="openrouter", litellm_params=deployment)

    assert get_valid_models(
        check_provider_endpoint=True, custom_llm_provider="openrouter", litellm_params=deployment
    ) == ["openrouter/anthropic/claude-haiku-5-5"]


@respx.mock
def test_get_valid_models_asks_a_provider_once_when_many_listings_start_together(reset_mock_cache: None) -> None:
    def slow_catalog(request: httpx.Request) -> httpx.Response:
        threading.Event().wait(0.2)
        return httpx.Response(200, json={"data": [{"id": "anthropic/claude-haiku-5-5"}]})

    catalog: Final = respx.get("https://openrouter.ai/api/v1/models/user").mock(side_effect=slow_catalog)
    deployment: Final = LiteLLM_Params(model="openrouter/*", api_key="sk-or-many-listings")

    def list_models(_: int) -> tuple[str, ...]:
        return tuple(
            get_valid_models(check_provider_endpoint=True, custom_llm_provider="openrouter", litellm_params=deployment)
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        listings: Final = frozenset(pool.map(list_models, range(8)))

    assert (listings, catalog.call_count) == (frozenset({("openrouter/anthropic/claude-haiku-5-5",)}), 1)


@pytest.fixture
def isolated_openai_model_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "open_ai_chat_completion_models",
        set(litellm.open_ai_chat_completion_models),
    )
    monkeypatch.setattr(
        litellm,
        "open_ai_text_completion_models",
        set(litellm.open_ai_text_completion_models),
    )


def test_aget_valid_models():
    with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "temp"}, clear=True):
        valid_models = get_valid_models()
        print(valid_models)

        # list of openai supported llms on litellm
        expected_models = litellm.open_ai_chat_completion_models | litellm.open_ai_text_completion_models

        assert set(valid_models) == set(expected_models)

    # GEMINI
    with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "temp"}, clear=True):
        valid_models = get_valid_models()

        print(valid_models)
        assert set(valid_models) == set(litellm.gemini_models)


def test_validate_environment_empty_model():
    api_key = validate_environment()
    if api_key is None:
        raise Exception()
    assert api_key == {"keys_in_environment": False, "missing_keys": []}


def test_validate_environment_api_key():
    response_obj = validate_environment(model="gpt-5-mini", api_key="sk-my-test-key")
    assert response_obj["keys_in_environment"] is True, f"Missing keys={response_obj['missing_keys']}"


def test_validate_environment_api_version():
    response_obj = validate_environment(
        model="azure/openai-deployment",
        api_key="sk-my-test-key",
        api_base="https://fake.openai.azure.com/",
        api_version="2024-02-15",
    )
    assert response_obj["keys_in_environment"] is True, f"Missing keys={response_obj['missing_keys']}"


def test_validate_environment_api_base_dynamic():
    for provider in ["ollama", "ollama_chat"]:
        kv = validate_environment(provider + "/mistral", api_base="https://example.com")
        assert kv["keys_in_environment"]
        assert kv["missing_keys"] == []


@mock.patch.dict(os.environ, {"OLLAMA_API_BASE": "foo"}, clear=True)
def test_validate_environment_ollama():
    for provider in ["ollama", "ollama_chat"]:
        kv = validate_environment(provider + "/mistral")
        assert kv["keys_in_environment"]
        assert kv["missing_keys"] == []


@mock.patch.dict(os.environ, {}, clear=True)
def test_validate_environment_ollama_failed():
    for provider in ["ollama", "ollama_chat"]:
        kv = validate_environment(provider + "/mistral")
        assert not kv["keys_in_environment"]
        assert kv["missing_keys"] == ["OLLAMA_API_BASE"]


def _live_together_ai_cost_map_rows() -> frozenset[str]:
    return frozenset(
        key
        for key, value in litellm.model_cost.items()
        if value.get("litellm_provider") == "together_ai" and not is_hidden_as_retired(value)
    )


def _resolves_to_a_provider(model: str) -> bool:
    try:
        litellm.get_llm_provider(model=model)
    except litellm.BadRequestError:
        return False
    return True


_TOGETHER_AI_KEY_NAMES: Final = ("TOGETHER_API_KEY", "TOGETHER_AI_API_KEY", "TOGETHERAI_API_KEY", "TOGETHER_AI_TOKEN")


@pytest.mark.parametrize("together_ai_key_name", _TOGETHER_AI_KEY_NAMES)
def test_validate_environment_takes_any_together_ai_key_name_for_bare_and_prefixed_together_ai_ids(
    monkeypatch: pytest.MonkeyPatch,
    together_ai_key_name: str,
) -> None:
    claimed_by_other_providers: Final = frozenset(
        itertools.chain.from_iterable(
            models for provider, models in litellm.models_by_provider.items() if provider != "together_ai"
        )
    )
    bare_ids: Final = frozenset(
        key.removeprefix("together_ai/") for key in _live_together_ai_cost_map_rows() if key.startswith("together_ai/")
    )
    unresolved_bare_ids: Final = tuple(
        sorted(bare_id for bare_id in bare_ids - claimed_by_other_providers if not _resolves_to_a_provider(bare_id))
    )
    bare_and_prefixed_ids: Final = (
        *unresolved_bare_ids,
        *(f"together_ai/{bare_id}" for bare_id in unresolved_bare_ids),
    )

    for key_name in _TOGETHER_AI_KEY_NAMES:
        monkeypatch.delenv(key_name, raising=False)
    without_key: Final = {model: validate_environment(model=model) for model in bare_and_prefixed_ids}
    monkeypatch.setenv(together_ai_key_name, "together-test-key")
    with_key: Final = {model: validate_environment(model=model) for model in bare_and_prefixed_ids}

    assert unresolved_bare_ids
    assert without_key == dict.fromkeys(
        bare_and_prefixed_ids, {"keys_in_environment": False, "missing_keys": ["TOGETHERAI_API_KEY"]}
    )
    assert with_key == dict.fromkeys(bare_and_prefixed_ids, {"keys_in_environment": True, "missing_keys": []})


def test_validate_environment_keeps_the_wandb_key_check_for_bare_ids_wandb_shares_with_together_ai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared_bare_ids: Final = tuple(sorted(model for model in litellm.wandb_models if not _resolves_to_a_provider(model)))
    monkeypatch.setattr(
        litellm,
        "together_ai_models",
        frozenset((*litellm.together_ai_models, *(f"together_ai/{model}" for model in shared_bare_ids))),
    )

    for key_name in (*_TOGETHER_AI_KEY_NAMES, "WANDB_API_KEY"):
        monkeypatch.delenv(key_name, raising=False)
    without_key: Final = {model: validate_environment(model=model) for model in shared_bare_ids}
    monkeypatch.setenv("WANDB_API_KEY", "wandb-test-key")
    with_key: Final = {model: validate_environment(model=model) for model in shared_bare_ids}

    assert shared_bare_ids
    assert without_key == dict.fromkeys(
        shared_bare_ids, {"keys_in_environment": False, "missing_keys": ["WANDB_API_KEY"]}
    )
    assert with_key == dict.fromkeys(shared_bare_ids, {"keys_in_environment": True, "missing_keys": []})


@pytest.mark.parametrize(
    ("model", "primary_key_name", "alternate_key_name"),
    [
        ("openrouter/openai/gpt-4o", "OPENROUTER_API_KEY", "OR_API_KEY"),
        ("voyage/voyage-3", "VOYAGE_API_KEY", "VOYAGE_AI_API_KEY"),
        ("voyage/voyage-3", "VOYAGE_API_KEY", "VOYAGE_AI_TOKEN"),
    ],
)
def test_validate_environment_takes_the_alternate_key_names_openrouter_and_voyage_authenticate_with(
    monkeypatch: pytest.MonkeyPatch, model: str, primary_key_name: str, alternate_key_name: str
) -> None:
    for name in ("OPENROUTER_API_KEY", "OR_API_KEY", "VOYAGE_API_KEY", "VOYAGE_AI_API_KEY", "VOYAGE_AI_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    without_key: Final = validate_environment(model=model)
    monkeypatch.setenv(alternate_key_name, "provider-test-key")
    with_alternate_key: Final = validate_environment(model=model)

    assert without_key == {"keys_in_environment": False, "missing_keys": [primary_key_name]}
    assert with_alternate_key == {"keys_in_environment": True, "missing_keys": []}


def test_get_supported_openai_params() -> None:
    assert isinstance(get_supported_openai_params("gpt-4"), list)

    assert get_supported_openai_params("nonexistent") is None


def test_get_chat_completion_prompt():
    """
    Unit test to ensure get_chat_completion_prompt updates messages in logging object.
    """
    from litellm.litellm_core_utils.litellm_logging import Logging

    litellm_logging_obj = Logging(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        litellm_call_id="1234",
        start_time=datetime.now(),
        function_id="1234",
    )

    updated_message = "hello world"

    litellm_logging_obj.get_chat_completion_prompt(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": updated_message}],
        non_default_params={},
        prompt_id="1234",
        prompt_variables=None,
    )

    assert litellm_logging_obj.messages == [{"role": "user", "content": updated_message}]


def test_redact_msgs_from_logs():
    """
    Tests that turn_off_message_logging does not modify the response_obj

    On the proxy some users were seeing the redaction impact client side responses
    """
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.redact_messages import (
        redact_message_input_output_from_logging,
    )

    litellm.turn_off_message_logging = True

    response_obj = litellm.ModelResponse(
        choices=[
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "content": "I'm LLaMA, an AI assistant developed by Meta AI that can understand and respond to human input in a conversational manner.",
                    "role": "assistant",
                },
            }
        ]
    )

    litellm_logging_obj = Logging(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        litellm_call_id="1234",
        start_time=datetime.now(),
        function_id="1234",
    )

    _redacted_response_obj = redact_message_input_output_from_logging(
        result=response_obj,
        model_call_details=litellm_logging_obj.model_call_details,
    )

    # Assert the response_obj content is NOT modified
    assert (
        response_obj.choices[0].message.content
        == "I'm LLaMA, an AI assistant developed by Meta AI that can understand and respond to human input in a conversational manner."
    )

    litellm.turn_off_message_logging = False
    print("Test passed")


def test_redact_embedding_response():
    """
    Tests that EmbeddingResponse redaction preserves critical metadata while clearing sensitive data

    This test ensures that:
    1. usage field is preserved for token/cost tracking
    2. model field is preserved for response structure integrity
    3. data field (containing embeddings) is cleared for privacy
    4. original response object is not modified
    """
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.redact_messages import (
        redact_message_input_output_from_logging,
    )

    litellm.turn_off_message_logging = True

    # Create a test EmbeddingResponse with usage data
    original_usage = litellm.Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10)
    original_data = [
        {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3, 0.4, 0.5]},
        {"object": "embedding", "index": 1, "embedding": [0.6, 0.7, 0.8, 0.9, 1.0]},
    ]

    response_obj = litellm.EmbeddingResponse(
        model="text-embedding-3-small",
        data=original_data,
        usage=original_usage,
        object="list",
    )

    litellm_logging_obj = Logging(
        model="text-embedding-3-small",
        messages=[{"role": "user", "content": "test input"}],
        stream=False,
        call_type="embedding",
        litellm_call_id="1234",
        start_time=datetime.now(),
        function_id="1234",
    )

    _redacted_response_obj = redact_message_input_output_from_logging(
        result=response_obj,
        model_call_details=litellm_logging_obj.model_call_details,
    )

    # Assert the original response_obj is NOT modified
    assert response_obj.data == original_data
    assert response_obj.usage == original_usage
    assert response_obj.model == "text-embedding-3-small"
    assert response_obj.object == "list"

    # Assert the redacted response preserves critical metadata
    assert _redacted_response_obj.usage == original_usage  # usage should be preserved
    assert _redacted_response_obj.model == "text-embedding-3-small"  # model should be preserved
    assert _redacted_response_obj.object == "list"  # object should be preserved

    # Assert sensitive data is cleared
    assert _redacted_response_obj.data == []  # data should be cleared

    # Assert it's still an EmbeddingResponse instance
    assert isinstance(_redacted_response_obj, litellm.EmbeddingResponse)

    litellm.turn_off_message_logging = False
    print("Test passed")


def test_redact_msgs_from_logs_with_dynamic_params():
    """
    Tests redaction behavior based on standard_callback_dynamic_params setting:
    In all tests litellm.turn_off_message_logging is True


    1. When standard_callback_dynamic_params.turn_off_message_logging is False (or not set): No redaction should occur. User has opted out of redaction.
    2. When standard_callback_dynamic_params.turn_off_message_logging is True: Redaction should occur. User has opted in to redaction.
    3. standard_callback_dynamic_params.turn_off_message_logging not set, litellm.turn_off_message_logging is True: Redaction should occur.
    """
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.redact_messages import (
        redact_message_input_output_from_logging,
    )

    litellm.turn_off_message_logging = True
    test_content = "I'm LLaMA, an AI assistant developed by Meta AI that can understand and respond to human input in a conversational manner."
    response_obj = litellm.ModelResponse(
        choices=[
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "content": test_content,
                    "role": "assistant",
                },
            }
        ]
    )

    litellm_logging_obj = Logging(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        litellm_call_id="1234",
        start_time=datetime.now(),
        function_id="1234",
    )

    # Test Case 1: standard_callback_dynamic_params = False (or not set)
    standard_callback_dynamic_params = StandardCallbackDynamicParams(turn_off_message_logging=False)
    litellm_logging_obj.model_call_details["standard_callback_dynamic_params"] = standard_callback_dynamic_params
    _redacted_response_obj = redact_message_input_output_from_logging(
        result=response_obj,
        model_call_details=litellm_logging_obj.model_call_details,
    )
    # Assert no redaction occurred
    assert _redacted_response_obj.choices[0].message.content == test_content

    # Test Case 2: standard_callback_dynamic_params = True
    standard_callback_dynamic_params = StandardCallbackDynamicParams(turn_off_message_logging=True)
    litellm_logging_obj.model_call_details["standard_callback_dynamic_params"] = standard_callback_dynamic_params
    _redacted_response_obj = redact_message_input_output_from_logging(
        result=response_obj,
        model_call_details=litellm_logging_obj.model_call_details,
    )
    # Assert redaction occurred
    assert _redacted_response_obj.choices[0].message.content == "redacted-by-litellm"

    # Test Case 3: standard_callback_dynamic_params does not set turn_off_message_logging
    # since litellm.turn_off_message_logging is True redaction should occur
    standard_callback_dynamic_params = StandardCallbackDynamicParams()
    litellm_logging_obj.model_call_details["standard_callback_dynamic_params"] = standard_callback_dynamic_params
    _redacted_response_obj = redact_message_input_output_from_logging(
        result=response_obj,
        model_call_details=litellm_logging_obj.model_call_details,
    )
    # Assert no redaction occurred
    assert _redacted_response_obj.choices[0].message.content == "redacted-by-litellm"

    # Reset settings
    litellm.turn_off_message_logging = False
    print("Test passed")


@pytest.mark.parametrize(
    "duration, unit",
    [("7s", "s"), ("7m", "m"), ("7h", "h"), ("7d", "d"), ("7mo", "mo")],
)
def test_extract_from_regex(duration, unit):
    value, _unit = _extract_from_regex(duration=duration)

    assert value == 7
    assert _unit == unit


def test_duration_in_seconds_basic():
    assert duration_in_seconds(duration="3s") == 3
    assert duration_in_seconds(duration="3m") == 180
    assert duration_in_seconds(duration="3h") == 10800
    assert duration_in_seconds(duration="3d") == 259200
    assert duration_in_seconds(duration="3w") == 1814400


def test_get_llm_provider_ft_models():
    """
    All ft prefixed models should map to OpenAI
    gpt-3.5-turbo-0125 (recommended),
    gpt-3.5-turbo-1106,
    gpt-3.5-turbo,
    gpt-4-0613 (experimental)
    gpt-4o-2024-05-13.
    babbage-002, davinci-002,

    """
    model, custom_llm_provider, _, _ = get_llm_provider(model="ft:gpt-3.5-turbo-0125")
    assert custom_llm_provider == "openai"

    model, custom_llm_provider, _, _ = get_llm_provider(model="ft:gpt-3.5-turbo-1106")
    assert custom_llm_provider == "openai"

    model, custom_llm_provider, _, _ = get_llm_provider(model="ft:gpt-3.5-turbo")
    assert custom_llm_provider == "openai"

    model, custom_llm_provider, _, _ = get_llm_provider(model="ft:gpt-4-0613")
    assert custom_llm_provider == "openai"

    model, custom_llm_provider, _, _ = get_llm_provider(model="ft:gpt-3.5-turbo")
    assert custom_llm_provider == "openai"

    model, custom_llm_provider, _, _ = get_llm_provider(model="ft:gpt-4o-2024-05-13")
    assert custom_llm_provider == "openai"


def test_convert_model_response_object():
    """
    Unit test to ensure model response object correctly handles openrouter errors.
    """
    args = {
        "response_object": {
            "id": None,
            "choices": None,
            "created": None,
            "model": None,
            "object": None,
            "service_tier": None,
            "system_fingerprint": None,
            "usage": None,
            "error": {
                "message": '{"type":"error","error":{"type":"invalid_request_error","message":"Output blocked by content filtering policy"}}',
                "code": 400,
            },
        },
        "model_response_object": litellm.ModelResponse(
            id="chatcmpl-b88ce43a-7bfc-437c-b8cc-e90d59372cfb",
            choices=[
                litellm.Choices(
                    finish_reason="stop",
                    index=0,
                    message=litellm.Message(content="default", role="assistant"),
                )
            ],
            created=1719376241,
            model="openrouter/anthropic/claude-3.5-sonnet",
            object="chat.completion",
            system_fingerprint=None,
            usage=litellm.Usage(),
        ),
        "response_type": "completion",
        "stream": False,
        "start_time": None,
        "end_time": None,
        "hidden_params": None,
    }

    with pytest.raises(Exception) as exc_info:  # noqa: PT011  # bare Exception() with attributes, so str(e) is empty
        litellm.convert_to_model_response_object(**args)
    e = exc_info.value
    assert e.status_code == 400
    assert (
        e.message
        == '{"type":"error","error":{"type":"invalid_request_error","message":"Output blocked by content filtering policy"}}'
    )


@pytest.mark.parametrize(
    "content, expected_reasoning, expected_content",
    [
        (None, None, None),
        (
            "<think>I am thinking here</think>The sky is a canvas of blue",
            "I am thinking here",
            "The sky is a canvas of blue",
        ),
        (
            "<budget:thinking>I am thinking here</budget:thinking>The sky is a canvas of blue",
            "I am thinking here",
            "The sky is a canvas of blue",
        ),
        ("I am a regular response", None, "I am a regular response"),
    ],
)
def test_parse_content_for_reasoning(content, expected_reasoning, expected_content):
    assert litellm.utils._parse_content_for_reasoning(content) == (
        expected_reasoning,
        expected_content,
    )


def test_usage_object_null_tokens():
    """
    Unit test.

    Asserts Usage obj always returns int.

    Fixes https://github.com/BerriAI/litellm/issues/5096
    """
    usage_obj = litellm.Usage(prompt_tokens=2, completion_tokens=None, total_tokens=2)

    assert usage_obj.completion_tokens == 0


@mock.patch("httpx.AsyncClient")
@mock.patch.dict(
    os.environ,
    {"SSL_VERIFY": "/certificate.pem", "SSL_CERTIFICATE": "/client.pem"},
    clear=True,
)
def test_async_http_handler(mock_async_client):
    import ssl

    timeout = 120
    event_hooks = {"request": [lambda r: r]}
    concurrent_limit = 2

    with mock.patch.object(AsyncHTTPHandler, "create_async_transport") as mock_create_transport:
        mock_transport = mock.MagicMock()
        mock_create_transport.return_value = mock_transport

        AsyncHTTPHandler(timeout, event_hooks, concurrent_limit)

        call_args = mock_async_client.call_args[1]

        assert call_args["cert"] == "/client.pem"
        assert isinstance(call_args["verify"], ssl.SSLContext)
        assert call_args["transport"] == mock_transport
        assert call_args["event_hooks"]["request"] == event_hooks["request"]
        assert call_args["headers"] == headers
        assert call_args["timeout"] == timeout
        assert call_args["follow_redirects"] is True


@mock.patch("httpx.AsyncClient")
@mock.patch.dict(os.environ, {}, clear=True)
def test_async_http_handler_force_ipv4(mock_async_client):
    """
    Test AsyncHTTPHandler when litellm.force_ipv4 is True

    This is prod test - we need to ensure that httpx always uses ipv4 when litellm.force_ipv4 is True
    """
    import ssl

    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    # Set force_ipv4 to True
    litellm.force_ipv4 = True
    litellm.disable_aiohttp_transport = True

    try:
        timeout = 120
        event_hooks = {"request": [lambda r: r]}
        concurrent_limit = 2

        AsyncHTTPHandler(timeout, event_hooks, concurrent_limit)

        # Get the call arguments
        call_args = mock_async_client.call_args[1]

        ############# IMPORTANT ASSERTION #################
        # Assert transport exists and is configured correctly for using ipv4
        assert isinstance(call_args["transport"], httpx.AsyncHTTPTransport)
        print(call_args["transport"])
        assert call_args["transport"]._pool._local_address == "0.0.0.0"
        ####################################

        # Assert other parameters match
        assert call_args["event_hooks"]["request"] == event_hooks["request"]
        assert call_args["headers"] == headers
        assert call_args["timeout"] == timeout
        assert isinstance(call_args["verify"], ssl.SSLContext)
        assert call_args["cert"] is None
        assert call_args["follow_redirects"] is True

    finally:
        # Reset force_ipv4 to default
        litellm.force_ipv4 = False


def test_is_base64_encoded_2():
    from litellm.utils import is_base64_encoded

    assert (
        is_base64_encoded(
            s="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x+AAwMCAO+ip1sAAAAASUVORK5CYII="
        )
        is True
    )

    assert is_base64_encoded(s="Dog") is False


@pytest.mark.parametrize(
    "messages, expected_bool",
    [
        ([{"role": "user", "content": "hi"}], True),
        ([{"role": "user", "content": [{"type": "text", "text": "hi"}]}], True),
        (
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "file",
                            "file": {
                                "file_id": "123",
                                "file_name": "test.txt",
                                "file_size": 100,
                                "file_type": "text/plain",
                                "file_url": "https://example.com/test.txt",
                            },
                        }
                    ],
                }
            ],
            True,
        ),
        (
            [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "url": "https://example.com/image.png"}],
                }
            ],
            True,
        ),
        (
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {
                            "type": "image",
                            "source": {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "1234",
                                },
                            },
                        },
                    ],
                }
            ],
            False,
        ),
    ],
)
def test_validate_chat_completion_user_messages(messages, expected_bool):
    from litellm.utils import validate_chat_completion_user_messages

    if expected_bool:
        validate_chat_completion_user_messages(messages=messages)
    else:
        with pytest.raises(Exception, match="Invalid user message at index 0"):
            validate_chat_completion_user_messages(messages=messages)


@pytest.mark.parametrize(
    "tool_choice, expected_bool",
    [
        ({"type": "function", "function": {"name": "get_current_weather"}}, True),
        ({"type": "tool", "name": "get_current_weather"}, False),
        (None, True),
        ("auto", True),
        ("required", True),
    ],
)
def test_validate_chat_completion_tool_choice(tool_choice, expected_bool):
    from litellm.utils import validate_chat_completion_tool_choice

    if expected_bool:
        validate_chat_completion_tool_choice(tool_choice=tool_choice, model="gpt-5.6-sol")
    else:
        with pytest.raises(litellm.BadRequestError, match="Invalid tool choice"):
            validate_chat_completion_tool_choice(tool_choice=tool_choice, model="gpt-5.6-sol")


def test_models_by_provider():
    """
    Make sure all providers from model map are in the valid providers list
    """
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    from litellm import models_by_provider

    providers = set()
    for k, v in litellm.model_cost.items():
        if "_" in v["litellm_provider"] and "-" in v["litellm_provider"]:
            continue
        elif k == "sample_spec":
            continue
        elif v["litellm_provider"] == "sagemaker" or v["litellm_provider"] == "bedrock_converse":
            continue
        elif v.get("mode") in ("search", "decisions", "extraction"):
            continue
        else:
            providers.add(v["litellm_provider"])

    for provider in providers:
        assert provider in models_by_provider.keys() or JSONProviderRegistry.exists(provider)


@pytest.fixture
def restore_end_user_cost_tracking_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_end_user_cost_tracking", litellm.disable_end_user_cost_tracking)
    monkeypatch.setattr(
        litellm,
        "enable_end_user_cost_tracking_prometheus_only",
        litellm.enable_end_user_cost_tracking_prometheus_only,
    )


@pytest.mark.usefixtures("restore_end_user_cost_tracking_flags")
@pytest.mark.parametrize(
    "litellm_params, disable_end_user_cost_tracking, expected_end_user_id",
    [
        ({}, False, None),
        ({"user_api_key_end_user_id": "123"}, False, "123"),
        ({"user_api_key_end_user_id": "123"}, True, None),
    ],
)
def test_get_end_user_id_for_cost_tracking(litellm_params, disable_end_user_cost_tracking, expected_end_user_id):
    from litellm.utils import get_end_user_id_for_cost_tracking

    litellm.disable_end_user_cost_tracking = disable_end_user_cost_tracking
    assert get_end_user_id_for_cost_tracking(litellm_params=litellm_params) == expected_end_user_id


@pytest.mark.usefixtures("restore_end_user_cost_tracking_flags")
@pytest.mark.parametrize(
    "litellm_params, enable_end_user_cost_tracking_prometheus_only, expected_end_user_id",
    [
        ({}, True, None),
        ({"user_api_key_end_user_id": "123"}, True, "123"),
        ({"user_api_key_end_user_id": "123"}, False, None),
    ],
)
def test_get_end_user_id_for_cost_tracking_prometheus_only(
    litellm_params, enable_end_user_cost_tracking_prometheus_only, expected_end_user_id
):
    from litellm.utils import get_end_user_id_for_cost_tracking

    litellm.enable_end_user_cost_tracking_prometheus_only = enable_end_user_cost_tracking_prometheus_only
    assert (
        get_end_user_id_for_cost_tracking(litellm_params=litellm_params, service_type="prometheus")
        == expected_end_user_id
    )


@pytest.mark.parametrize(
    "litellm_params, expected_end_user_id",
    [
        # Test with only metadata field (old behavior)
        (
            {"metadata": {"user_api_key_end_user_id": "user_from_metadata"}},
            "user_from_metadata",
        ),
        # Test with only litellm_metadata field (new behavior)
        (
            {"litellm_metadata": {"user_api_key_end_user_id": "user_from_litellm_metadata"}},
            "user_from_litellm_metadata",
        ),
        # Test with both fields - metadata should take precedence for user_api_key fields
        (
            {
                "metadata": {"user_api_key_end_user_id": "user_from_metadata"},
                "litellm_metadata": {"user_api_key_end_user_id": "user_from_litellm_metadata"},
            },
            "user_from_metadata",
        ),
        # Test with user_api_key_end_user_id in litellm_params (should take precedence over metadata)
        (
            {
                "user_api_key_end_user_id": "user_from_params",
                "metadata": {"user_api_key_end_user_id": "user_from_metadata"},
            },
            "user_from_params",
        ),
        # Test with empty metadata but valid litellm_metadata
        (
            {
                "metadata": {},
                "litellm_metadata": {"user_api_key_end_user_id": "user_from_litellm_metadata"},
            },
            "user_from_litellm_metadata",
        ),
        # Test with no metadata fields
        ({}, None),
    ],
)
def test_get_end_user_id_for_cost_tracking_metadata_handling(litellm_params, expected_end_user_id):
    """
    Test that get_end_user_id_for_cost_tracking correctly handles both metadata and litellm_metadata
    fields using the get_litellm_metadata_from_kwargs helper function.
    """
    from litellm.utils import get_end_user_id_for_cost_tracking

    # Ensure cost tracking is enabled for this test
    litellm.disable_end_user_cost_tracking = False

    result = get_end_user_id_for_cost_tracking(litellm_params=litellm_params)
    assert result == expected_end_user_id


def test_is_prompt_caching_enabled_error_handling():
    """
    Assert that `is_prompt_caching_valid_prompt` safely handles errors in `token_counter`.
    """
    with patch(
        "litellm.utils.token_counter",
        side_effect=Exception(
            "Mocked error, This should not raise an error. Instead is_prompt_caching_valid_prompt should return False."
        ),
    ):
        result = litellm.utils.is_prompt_caching_valid_prompt(
            messages=[{"role": "user", "content": "test"}],
            tools=None,
            custom_llm_provider="anthropic",
            model="anthropic/claude-sonnet-4-5-20250929",
        )

        assert result is False


def test_token_counter_with_image_url_with_detail_high():
    """
    Assert that token_counter does not make a GET request to the image url when `use_default_image_token_count=True`

    PROD TEST this is importat - Can impact latency very badly
    """
    import logging

    from litellm._logging import verbose_logger
    from litellm.constants import DEFAULT_IMAGE_TOKEN_COUNT

    verbose_logger.setLevel(logging.DEBUG)

    _tokens = litellm.utils.token_counter(
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://www.gstatic.com/webp/gallery/1.webp",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
        model="gpt-4o-mini",
        use_default_image_token_count=True,
    )
    print("tokens", _tokens)
    assert _tokens == DEFAULT_IMAGE_TOKEN_COUNT + 7


def test_logprobs_type():
    from litellm.types.utils import Logprobs

    logprobs = {
        "text_offset": None,
        "token_logprobs": None,
        "tokens": None,
        "top_logprobs": None,
    }
    logprobs = Logprobs(**logprobs)
    assert logprobs.text_offset is None
    assert logprobs.token_logprobs is None
    assert logprobs.tokens is None
    assert logprobs.top_logprobs is None


@respx.mock
def test_get_valid_models_openai_proxy(monkeypatch: pytest.MonkeyPatch, reset_mock_cache: None) -> None:
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "sk-9876")
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://gateway-env.example.test/")
    monkeypatch.delenv("FIREWORKS_AI_ACCOUNT_ID", None)
    monkeypatch.delenv("FIREWORKS_AI_API_KEY", None)

    route: Final = respx.get("https://gateway-env.example.test/v1/models").respond(
        200,
        json={
            "object": "list",
            "data": [
                {
                    "id": "gpt-5.5",
                    "object": "model",
                    "created": 1686935002,
                    "owned_by": "organization-owner",
                },
            ],
        },
    )

    valid_models: Final = litellm.get_valid_models(check_provider_endpoint=True)

    assert "litellm_proxy/gpt-5.5" in valid_models
    assert route.call_count == 1
    assert route.calls.last.request.headers["Authorization"] == "Bearer sk-9876"


def test_pick_cheapest_chat_model_from_llm_provider():
    from litellm.litellm_core_utils.llm_request_utils import (
        pick_cheapest_chat_models_from_llm_provider,
    )

    assert len(pick_cheapest_chat_models_from_llm_provider("openai", n=3)) == 3

    assert len(pick_cheapest_chat_models_from_llm_provider("unknown", n=1)) == 0


@pytest.mark.parametrize("num_retries", [0, 1, 5])
def test_get_num_retries(num_retries):
    from litellm.utils import _get_wrapper_num_retries

    assert _get_wrapper_num_retries(kwargs={"num_retries": num_retries}, exception=Exception("test"), reads_global=True) == (
        num_retries,
        {
            "num_retries": num_retries,
        },
    )


def test_add_custom_logger_callback_to_specific_event_e2e(monkeypatch):

    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [])

    litellm.success_callback = ["humanloop"]

    curr_len_success_callback = len(litellm.success_callback)
    curr_len_failure_callback = len(litellm.failure_callback)

    litellm.completion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "Hello, world!"}],
        mock_response="Testing langfuse",
    )

    assert len(litellm.success_callback) == curr_len_success_callback
    assert len(litellm.failure_callback) == curr_len_failure_callback


def test_custom_logger_exists_in_callbacks_individual_functions(monkeypatch):
    """
    Test _custom_logger_class_exists_in_success_callbacks and _custom_logger_class_exists_in_failure_callbacks helper functions
    Tests if logger is found in different callback lists
    """
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.utils import (
        _custom_logger_class_exists_in_failure_callbacks,
        _custom_logger_class_exists_in_success_callbacks,
    )

    # Create a mock CustomLogger class
    class MockCustomLogger(CustomLogger):
        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            pass

        def log_failure_event(self, kwargs, response_obj, start_time, end_time):
            pass

    # Reset all callback lists
    for list_name in [
        "callbacks",
        "_async_success_callback",
        "_async_failure_callback",
        "success_callback",
        "failure_callback",
    ]:
        monkeypatch.setattr(litellm, list_name, [])

    mock_logger = MockCustomLogger()

    # Test 1: No logger exists in any callback list
    assert _custom_logger_class_exists_in_success_callbacks(mock_logger) == False
    assert _custom_logger_class_exists_in_failure_callbacks(mock_logger) == False

    # Test 2: Logger exists in success_callback
    litellm.success_callback.append(mock_logger)
    assert _custom_logger_class_exists_in_success_callbacks(mock_logger) == True
    assert _custom_logger_class_exists_in_failure_callbacks(mock_logger) == False

    # Reset callbacks
    litellm.success_callback = []

    # Test 3: Logger exists in _async_success_callback
    litellm._async_success_callback.append(mock_logger)
    assert _custom_logger_class_exists_in_success_callbacks(mock_logger) == True
    assert _custom_logger_class_exists_in_failure_callbacks(mock_logger) == False

    # Reset callbacks
    litellm._async_success_callback = []

    # Test 4: Logger exists in failure_callback
    litellm.failure_callback.append(mock_logger)
    assert _custom_logger_class_exists_in_success_callbacks(mock_logger) == False
    assert _custom_logger_class_exists_in_failure_callbacks(mock_logger) == True

    # Reset callbacks
    litellm.failure_callback = []

    # Test 5: Logger exists in _async_failure_callback
    litellm._async_failure_callback.append(mock_logger)
    assert _custom_logger_class_exists_in_success_callbacks(mock_logger) == False
    assert _custom_logger_class_exists_in_failure_callbacks(mock_logger) == True

    # Test 6: Logger exists in both success and failure callbacks
    litellm.success_callback.append(mock_logger)
    litellm.failure_callback.append(mock_logger)
    assert _custom_logger_class_exists_in_success_callbacks(mock_logger) == True
    assert _custom_logger_class_exists_in_failure_callbacks(mock_logger) == True

    # Test 7: Different instance of same logger class
    mock_logger_2 = MockCustomLogger()
    assert _custom_logger_class_exists_in_success_callbacks(mock_logger_2) == True
    assert _custom_logger_class_exists_in_failure_callbacks(mock_logger_2) == True


def test_add_custom_logger_callback_to_specific_event_e2e_failure(monkeypatch):
    from litellm.integrations.openmeter import OpenMeterLogger

    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setenv("OPENMETER_API_KEY", "wedlwe")
    monkeypatch.setenv("OPENMETER_API_URL", "https://openmeter.dev")

    litellm.failure_callback = ["openmeter"]

    curr_len_success_callback = len(litellm.success_callback)
    curr_len_failure_callback = len(litellm.failure_callback)

    litellm.completion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "Hello, world!"}],
        mock_response="Testing langfuse",
    )

    assert len(litellm.success_callback) == curr_len_success_callback
    assert len(litellm.failure_callback) == curr_len_failure_callback

    assert any(isinstance(callback, OpenMeterLogger) for callback in litellm.failure_callback)


@pytest.mark.asyncio
async def test_wrapper_kwargs_passthrough():
    from litellm.litellm_core_utils.litellm_logging import (
        Logging as LiteLLMLoggingObject,
    )
    from litellm.utils import client

    mock_original = AsyncMock()

    @client
    async def test_function(**kwargs):
        return await mock_original(**kwargs)

    test_kwargs = {"base_model": "gpt-5-mini"}

    await test_function(**test_kwargs)

    mock_original.assert_called_once()

    litellm_logging_obj: LiteLLMLoggingObject = mock_original.call_args.kwargs.get("litellm_logging_obj")
    assert litellm_logging_obj is not None

    print(f"litellm_logging_obj.model_call_details: {litellm_logging_obj.model_call_details}")

    assert litellm_logging_obj.model_call_details["litellm_params"]["base_model"] == "gpt-5-mini"


def test_dict_to_response_format_helper():
    from litellm.llms.base_llm.base_utils import _dict_to_response_format_helper

    args = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "$defs": {
                        "CalendarEvent": {
                            "properties": {
                                "name": {"title": "Name", "type": "string"},
                                "date": {"title": "Date", "type": "string"},
                                "participants": {
                                    "items": {"type": "string"},
                                    "title": "Participants",
                                    "type": "array",
                                },
                            },
                            "required": ["name", "date", "participants"],
                            "title": "CalendarEvent",
                            "type": "object",
                            "additionalProperties": False,
                        }
                    },
                    "properties": {
                        "events": {
                            "items": {"$ref": "#/$defs/CalendarEvent"},
                            "title": "Events",
                            "type": "array",
                        }
                    },
                    "required": ["events"],
                    "title": "EventsList",
                    "type": "object",
                    "additionalProperties": False,
                },
                "name": "EventsList",
                "strict": True,
            },
        },
        "ref_template": "/$defs/{model}",
    }
    _dict_to_response_format_helper(**args)
    assert (
        _dict_to_response_format_helper(**args)["json_schema"]["schema"]["properties"]["events"]["items"]["$ref"]
        == "/$defs/CalendarEvent"
    )


def test_validate_user_messages_invalid_content_type():
    from litellm.utils import validate_chat_completion_user_messages

    messages = [{"role": "user", "content": [{"type": "invalid_type", "text": "Hello"}]}]

    with pytest.raises(Exception, match="Please ensure all user messages are valid OpenAI chat completion") as e:
        validate_chat_completion_user_messages(messages)

    assert "Invalid user message at index 0" in str(e)
    print(e)


@pytest.mark.parametrize(
    "test_case",
    [
        {
            "name": "default_on_guardrail",
            "callbacks": [CustomGuardrail(guardrail_name="test_guardrail", default_on=True)],
            "kwargs": {"metadata": {"requester_metadata": {"guardrails": []}}},
            "expected": ["test_guardrail"],
        },
        {
            "name": "request_specific_guardrail",
            "callbacks": [CustomGuardrail(guardrail_name="test_guardrail", default_on=False)],
            "kwargs": {"metadata": {"requester_metadata": {"guardrails": ["test_guardrail"]}}},
            "expected": ["test_guardrail"],
        },
        {
            "name": "multiple_guardrails",
            "callbacks": [
                CustomGuardrail(guardrail_name="default_guardrail", default_on=True),
                CustomGuardrail(guardrail_name="request_guardrail", default_on=False),
            ],
            "kwargs": {"metadata": {"requester_metadata": {"guardrails": ["request_guardrail"]}}},
            "expected": ["default_guardrail", "request_guardrail"],
        },
        {
            "name": "empty_metadata",
            "callbacks": [CustomGuardrail(guardrail_name="test_guardrail", default_on=False)],
            "kwargs": {},
            "expected": [],
        },
        {
            "name": "none_callback",
            "callbacks": [
                None,
                CustomGuardrail(guardrail_name="test_guardrail", default_on=True),
            ],
            "kwargs": {},
            "expected": ["test_guardrail"],
        },
        {
            "name": "non_guardrail_callback",
            "callbacks": [
                Mock(),
                CustomGuardrail(guardrail_name="test_guardrail", default_on=True),
            ],
            "kwargs": {},
            "expected": ["test_guardrail"],
        },
    ],
)
def test_get_applied_guardrails(test_case):

    # Setup
    litellm.callbacks = test_case["callbacks"]

    # Execute
    result = get_applied_guardrails(test_case["kwargs"])

    # Assert
    assert sorted(result) == sorted(test_case["expected"])


@pytest.mark.parametrize(
    "endpoint, params, expected_bool",
    [
        ("localhost:4000/v1/rerank", ["max_chunks_per_doc"], True),
        ("localhost:4000/v2/rerank", ["max_chunks_per_doc"], False),
        ("localhost:4000", ["max_chunks_per_doc"], True),
        ("localhost:4000/v1/rerank", ["max_tokens_per_doc"], True),
        ("localhost:4000/v2/rerank", ["max_tokens_per_doc"], False),
        ("localhost:4000", ["max_tokens_per_doc"], False),
        (
            "localhost:4000/v1/rerank",
            ["max_chunks_per_doc", "max_tokens_per_doc"],
            True,
        ),
        (
            "localhost:4000/v2/rerank",
            ["max_chunks_per_doc", "max_tokens_per_doc"],
            False,
        ),
        ("localhost:4000", ["max_chunks_per_doc", "max_tokens_per_doc"], False),
    ],
)
def test_should_use_cohere_v1_client(endpoint, params, expected_bool):
    assert litellm.utils.should_use_cohere_v1_client(endpoint, params) == expected_bool


def test_add_openai_metadata():
    from litellm.utils import add_openai_metadata

    metadata = {
        "user_api_key_end_user_id": "123",
        "hidden_params": {"api_key": "123"},
        "litellm_parent_otel_span": MagicMock(),
        "none-val": None,
        "int-val": 1,
        "dict-val": {"a": 1, "b": 2},
    }

    result = add_openai_metadata(metadata)

    assert result == {
        "user_api_key_end_user_id": "123",
    }


@pytest.mark.parametrize("customer_count", [0, 1, 16, 17])
def test_affinity_bookkeeping_does_not_replace_provider_metadata(customer_count: int) -> None:
    from litellm.constants import SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY
    from litellm.utils import add_openai_metadata

    customer_metadata: Final = {f"_customer_{index}": str(index) for index in range(customer_count)}
    metadata: Final = {SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY: "deployment-A", **customer_metadata}
    original: Final = dict(metadata)

    assert add_openai_metadata(metadata) == add_openai_metadata(customer_metadata)
    assert metadata == original


def test_message_object():
    from litellm.types.utils import Message

    message = Message(content="Hello, world!", role="user")
    assert message.content == "Hello, world!"
    assert message.role == "user"
    assert not hasattr(message, "audio")
    assert not hasattr(message, "thinking_blocks")
    assert not hasattr(message, "reasoning_content")


def test_delta_object():
    from litellm.types.utils import Delta

    delta = Delta(content="Hello, world!", role="user")
    assert delta.content == "Hello, world!"
    assert delta.role == "user"
    assert not hasattr(delta, "thinking_blocks")
    assert not hasattr(delta, "reasoning_content")


@pytest.mark.parametrize(
    "model, expected_bool",
    [
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", True),
    ],
)
def test_claude_sonnet_4_5_supports_pdf_input(model, expected_bool):
    from litellm.utils import supports_pdf_input

    assert supports_pdf_input(model) == expected_bool


def test_get_valid_models_from_provider():
    """
    Test that get_valid_models returns the correct models for a given provider
    """
    from litellm.utils import get_valid_models

    valid_models = get_valid_models(custom_llm_provider="openai")
    assert len(valid_models) > 0
    assert "gpt-5-mini" in valid_models

    print("Valid models: ", valid_models)
    valid_models.remove("gpt-5-mini")
    assert "gpt-5-mini" not in valid_models

    valid_models = get_valid_models(custom_llm_provider="openai")
    assert len(valid_models) > 0
    assert "gpt-5-mini" in valid_models


def test_get_valid_models_lists_a_json_provider_set_up_through_its_declared_key_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.utils import get_valid_models

    monkeypatch.delenv("PERPLEXITYORCHESTRATOR_API_KEY", raising=False)
    monkeypatch.delenv("PERPLEXITY_ORCHESTRATOR_API_KEY", raising=False)
    monkeypatch.delenv("PERPLEXITYAI_API_KEY", raising=False)
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-test-key")

    assert "perplexity_orchestrator/anthropic/claude-haiku-5-5" in get_valid_models()


@pytest.mark.parametrize(
    ("provider", "api_base", "api_key", "model_id"),
    [
        ("anthropic", "https://anthropic.models.test", "anthropic-test-key", "claude-test-model"),
        ("xai", "https://xai.models.test", "xai-test-key", "grok-test-model"),
    ],
)
def test_get_valid_models_discovers_provider_models_from_http(
    provider: str,
    api_base: str,
    api_key: str,
    model_id: str,
) -> None:
    response_body: Final = {
        "data": [
            {
                "id": model_id,
                "type": "model",
                "display_name": "Test model",
                "created_at": "2024-01-01T00:00:00Z",
            }
        ],
        "has_more": False,
        "first_id": model_id,
        "last_id": model_id,
    }
    models_url: Final = f"{api_base}/v1/models"
    upstream: Final[respx.MockRouter]

    with respx.mock(assert_all_called=True) as upstream:
        model_list_route: Final = upstream.get(models_url).respond(200, json=response_body)

        discovered_models: Final = get_valid_models(
            check_provider_endpoint=True,
            custom_llm_provider=provider,
            api_key=api_key,
            api_base=api_base,
        )

        assert discovered_models == [f"{provider}/{model_id}"]
        assert model_list_route.called
        assert len(upstream.calls) == 1


def test_check_valid_key_returns_false_for_http_unauthorized() -> None:
    response_body: Final = {
        "error": {
            "message": "Invalid API key",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_api_key",
        }
    }
    upstream: Final[respx.MockRouter]

    with respx.mock(assert_all_called=True) as upstream:
        invalid_key_route: Final = upstream.post("https://api.openai.com/v1/chat/completions").respond(
            401,
            json=response_body,
        )

        valid_key: Final = check_valid_key(model="gpt-5-mini", api_key="invalid-test-key")

        assert valid_key is False
        assert invalid_key_route.called
        assert upstream.calls.last.request.headers["Authorization"] == "Bearer invalid-test-key"


def test_check_valid_key_never_counts_a_global_fallback_answer_as_a_valid_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_fallbacks", ["anthropic/claude-haiku-5-5"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-env-key")
    upstream: Final[respx.MockRouter]

    with respx.mock(assert_all_called=False) as upstream:
        _ = upstream.post("https://api.openai.com/v1/chat/completions").respond(
            401, json={"error": {"message": "Invalid API key", "type": "invalid_request_error", "code": "invalid_api_key"}}
        )
        fallback_route: Final = upstream.post("https://api.anthropic.com/v1/messages").respond(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

        valid_key: Final = check_valid_key(model="gpt-5-mini", api_key="invalid-test-key")

    assert valid_key is False
    assert not fallback_route.called


def test_check_valid_key_returns_true_for_successful_completion() -> None:
    response_body: Final = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-5-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    upstream: Final[respx.MockRouter]

    with respx.mock(assert_all_called=True) as upstream:
        valid_key_route: Final = upstream.post("https://api.openai.com/v1/chat/completions").respond(
            200,
            json=response_body,
        )

        valid_key: Final = check_valid_key(model="gpt-5-mini", api_key="valid-test-key")

        assert valid_key is True
        assert valid_key_route.called
        assert upstream.calls.last.request.headers["Authorization"] == "Bearer valid-test-key"


def test_function_to_dict_parses_numpy_docstring_schema() -> None:
    pytest.importorskip("numpydoc")

    def get_current_weather(location: str, unit: str) -> str:
        """Get the current weather in a given location

        Parameters
        ----------
        location : str
            The city and state, e.g. San Francisco, CA
        unit : {'celsius', 'fahrenheit'}
            Temperature unit

        Returns
        -------
        str
            A sentence indicating the weather
        """
        return f"Weather for {location} in {unit}"

    schema: Final = litellm.utils.function_to_dict(get_current_weather)

    assert schema["name"] == "get_current_weather"
    assert schema["description"] == "Get the current weather in a given location"
    assert schema["parameters"]["type"] == "object"
    assert schema["parameters"]["properties"]["location"] == {
        "type": "string",
        "description": "The city and state, e.g. San Francisco, CA",
    }
    assert schema["parameters"]["properties"]["unit"]["type"] == "string"
    assert schema["parameters"]["properties"]["unit"]["description"] == "Temperature unit"
    assert schema["parameters"]["required"] == ["location", "unit"]


def test_duration_in_seconds_one_month_uses_the_fixed_calendar_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_start: Final = datetime(2025, 2, 15, 12, 0, 0, 123456)
    fixed_timestamp: Final = fixed_start.timestamp()
    monkeypatch.setattr(
        "litellm.litellm_core_utils.duration_parser.time_module.time",
        lambda: fixed_timestamp,
    )

    assert duration_in_seconds("1mo") == 28 * 24 * 60 * 60


def test_prompt_caching_image_check_uses_default_image_dimensions() -> None:
    image_bytes: Final = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x+AAwMCAO+ip1sAAAAASUVORK5CYII="
    )
    image_url: Final = "https://93.184.216.34/test.png"
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": image_url, "detail": "high"},
                },
            ],
        }
    ]

    with respx.mock(assert_all_called=False) as upstream:
        image_route: Final = upstream.get(image_url).respond(200, content=image_bytes)
        cacheable: Final = is_prompt_caching_valid_prompt(
            model="gpt-4o-mini",
            messages=messages,
            custom_llm_provider="openai",
            min_token_count=100_000,
        )

        assert cacheable is False
        assert image_route.called is False
        assert len(upstream.calls) == 0


def test_get_valid_models_discovers_fireworks_models_from_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_base: Final = "https://fireworks.models.test/v1"
    api_key: Final = "fireworks-test-key"
    account_id: Final = "fireworks-test-account"
    model_name: Final = "accounts/fireworks/models/llama-test-model"
    models_url: Final = f"https://fireworks.models.test/v1/accounts/{account_id}/models"
    monkeypatch.setenv("FIREWORKS_ACCOUNT_ID", account_id)
    upstream: Final[respx.MockRouter]

    with respx.mock(assert_all_called=True) as upstream:
        model_list_route: Final = upstream.get(models_url).respond(
            200,
            json={"models": [{"name": model_name}]},
        )

        discovered_models: Final = get_valid_models(
            check_provider_endpoint=True,
            custom_llm_provider="fireworks_ai",
            api_key=api_key,
            api_base=api_base,
        )

        assert discovered_models == [f"fireworks_ai/{model_name}"]
        assert model_list_route.called
        assert upstream.calls.last.request.headers["Authorization"] == f"Bearer {api_key}"


def test_get_valid_models_returns_static_fireworks_models_without_endpoint_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", "fireworks-test-key")
    expected_models: Final = litellm.models_by_provider["fireworks_ai"]

    actual_models: Final = get_valid_models(
        check_provider_endpoint=False,
        custom_llm_provider="fireworks_ai",
    )
    env_inferred_models: Final = get_valid_models()

    assert set(actual_models) == expected_models
    assert actual_models
    assert expected_models <= set(env_inferred_models)


def test_get_valid_models_lists_each_live_together_ai_model_once_under_its_cost_map_key() -> None:
    listed: Final = get_valid_models(check_provider_endpoint=False, custom_llm_provider="together_ai")
    listed_bare_ids: Final = {model.removeprefix("together_ai/") for model in listed}
    live_rows: Final = {key for key in _live_together_ai_cost_map_rows() if key.startswith("together_ai/")}

    assert listed
    assert len(listed_bare_ids) == len(listed)
    assert set(listed) == live_rows


@pytest.mark.parametrize("together_ai_key_name", _TOGETHER_AI_KEY_NAMES)
def test_get_valid_models_infers_together_ai_from_any_together_ai_key_name(
    monkeypatch: pytest.MonkeyPatch,
    together_ai_key_name: str,
) -> None:
    for key_name in _TOGETHER_AI_KEY_NAMES:
        monkeypatch.delenv(key_name, raising=False)
    without_key: Final = [model for model in get_valid_models() if model.startswith("together_ai/")]
    monkeypatch.setenv(together_ai_key_name, "together-test-key")
    with_key: Final = [model for model in get_valid_models() if model.startswith("together_ai/")]

    assert with_key
    assert without_key == []
    assert sorted(with_key) == sorted(get_valid_models(custom_llm_provider="together_ai"))


def test_get_valid_models_uses_the_litellm_params_anthropic_api_key() -> None:
    model_id: Final = "claude-test-model"
    models_url: Final = "https://api.anthropic.com/v1/models"
    response_body: Final = {
        "data": [
            {
                "id": model_id,
                "type": "model",
                "display_name": "Test Claude",
                "created_at": "2024-01-01T00:00:00Z",
            }
        ],
        "has_more": False,
        "first_id": model_id,
        "last_id": model_id,
    }
    upstream: Final[respx.MockRouter]

    def response_for_api_key(request: httpx.Request) -> httpx.Response:
        if request.headers["x-api-key"] == "bad-test-key":
            return httpx.Response(401, json={"error": {"message": "invalid key"}}, request=request)
        return httpx.Response(200, json=response_body, request=request)

    with respx.mock(assert_all_called=True) as upstream:
        model_list_route: Final = upstream.get(models_url).mock(side_effect=response_for_api_key)

        bad_key_models: Final = get_valid_models(
            check_provider_endpoint=True,
            custom_llm_provider="anthropic",
            litellm_params=LiteLLM_Params(model="anthropic/*", api_key="bad-test-key"),
        )
        good_key_models: Final = get_valid_models(
            check_provider_endpoint=True,
            custom_llm_provider="anthropic",
            litellm_params=LiteLLM_Params(model="anthropic/*", api_key="good-test-key"),
        )

        assert bad_key_models == []
        assert good_key_models == [f"anthropic/{model_id}"]
        assert model_list_route.called
        assert [call.request.headers["x-api-key"] for call in upstream.calls] == [
            "bad-test-key",
            "good-test-key",
        ]


def test_add_custom_logger_to_success_callback_registers_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])

    add_custom_logger_callback_to_specific_event("langfuse", "success")

    assert len(litellm.success_callback) == 1
    assert isinstance(litellm.success_callback[0], LangfusePromptManagement)
    assert len(litellm._async_success_callback) == 1
    assert isinstance(litellm._async_success_callback[0], LangfusePromptManagement)
    assert litellm.failure_callback == []
    assert litellm._async_failure_callback == []


@pytest.mark.parametrize(
    "registered_lists",
    [
        ("success_callback", "_async_success_callback"),
        ("success_callback",),
    ],
)
def test_add_custom_logger_callback_does_not_duplicate_existing_success_logger(
    monkeypatch: pytest.MonkeyPatch,
    registered_lists: tuple[str, ...],
) -> None:
    logger: Final = HumanloopLogger()
    async_success_callbacks: Final = [logger] if "_async_success_callback" in registered_lists else []
    success_callbacks: Final = [logger] if "success_callback" in registered_lists else []
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", async_success_callbacks)
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "success_callback", success_callbacks)
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])

    add_custom_logger_callback_to_specific_event("humanloop", "success")

    assert sum(type(callback) is HumanloopLogger for callback in litellm.success_callback) == int(
        "success_callback" in registered_lists
    )
    assert sum(type(callback) is HumanloopLogger for callback in litellm._async_success_callback) == int(
        "_async_success_callback" in registered_lists
    )
    assert litellm.failure_callback == []
    assert litellm._async_failure_callback == []


@pytest.mark.parametrize(
    ("registered_lists", "expected_async_success_callback_count"),
    [
        (("success_callback", "_async_success_callback"), 1),
        (("success_callback",), 0),
    ],
)
@pytest.mark.asyncio
async def test_acompletion_does_not_duplicate_a_logger_already_in_success_callbacks(
    monkeypatch: pytest.MonkeyPatch,
    registered_lists: tuple[str, ...],
    expected_async_success_callback_count: int,
) -> None:
    logger: Final = HumanloopLogger()
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [logger])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_input_callback", [])
    monkeypatch.setattr(
        litellm, "_async_success_callback", [logger] if "_async_success_callback" in registered_lists else []
    )
    monkeypatch.setattr(litellm, "_async_failure_callback", [])

    await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "callback registration"}],
        mock_response="ok",
    )

    assert litellm.success_callback == [logger]
    assert litellm._async_success_callback == [logger] * expected_async_success_callback_count


@pytest.mark.asyncio
async def test_custom_logger_in_global_callbacks_registers_once_across_completion_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger: Final = HumanloopLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_input_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])

    for _ in range(11):
        await litellm.acompletion(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "callback registration"}],
            mock_response="ok",
        )

    assert litellm.callbacks == [logger]
    assert litellm.input_callback == [logger]
    assert litellm.success_callback == [logger]
    assert litellm.failure_callback == [logger]
    assert litellm._async_input_callback == []
    assert litellm._async_success_callback == [logger]
    assert litellm._async_failure_callback == [logger]


def test_get_provider_audio_transcription_config_resolves_for_every_provider() -> None:
    configs: Final = {
        provider: ProviderConfigManager.get_provider_audio_transcription_config(model="whisper-1", provider=provider)
        for provider in LlmProviders
    }
    unexpected: Final = {
        provider: config
        for provider, config in configs.items()
        if config is not None and not isinstance(config, BaseAudioTranscriptionConfig)
    }

    assert unexpected == {}
    assert isinstance(configs[LlmProviders.OPENAI], litellm.OpenAIWhisperAudioTranscriptionConfig)


@pytest.mark.parametrize(
    ("custom_llm_provider", "model"),
    [
        ("groq", "whisper-large-v3"),
        ("deepgram", "nova-3"),
        ("mistral", "voxtral-mini-latest"),
        ("elevenlabs", "scribe_v1"),
        ("fireworks_ai", "whisper-v3"),
    ],
)
def test_openai_sdk_transcription_params_pass_through_to_other_providers(custom_llm_provider: str, model: str) -> None:
    hints: Final = {"stream": True, "languages": ["en"], "keywords": ["LiteLLM"]}

    params: Final = get_optional_params_transcription(model=model, custom_llm_provider=custom_llm_provider, **hints)

    forwarded: Final = {**params.get("extra_body", {}), **params}
    assert {key: forwarded.get(key) for key in hints} == hints


@respx.mock
def test_drop_params_keeps_openai_sdk_transcription_params_out_of_a_deepgram_request() -> None:
    route: Final = respx.post(url__startswith="https://api.deepgram.com/v1/listen").mock(
        return_value=httpx.Response(
            200,
            json={"metadata": {"duration": 1.0}, "results": {"channels": [{"alternatives": [{"transcript": "hi"}]}]}},
        )
    )

    litellm.transcription(
        model="deepgram/nova-3",
        file=("sample.wav", b"audio"),
        api_key="dg-test",
        punctuate=True,
        stream=True,
        languages=["en"],
        keywords=["LiteLLM"],
        drop_params=True,
    )

    assert dict(route.calls.last.request.url.params) == {"model": "nova-3", "punctuate": "true"}


def _upstream_form_field_names(request: httpx.Request) -> frozenset[str]:
    return frozenset(name.decode() for name in re.findall(rb'form-data; name="([^"]+)"', request.content))


@pytest.mark.parametrize(
    ("model", "api_base"),
    [("hosted_vllm/whisper", "https://vllm.internal/v1"), ("groq/whisper-large-v3", "https://groq.internal/v1")],
)
def test_openai_compatible_transcription_keeps_deployment_credentials_out_of_the_upstream_form(
    respx_mock: respx.MockRouter, model: str, api_base: str
) -> None:
    route: Final = respx_mock.post(f"{api_base}/audio/transcriptions").respond(200, json={"text": "hi"})

    litellm.transcription(
        model=model,
        file=("sample.wav", b"audio"),
        api_base=api_base,
        api_key="fake-key",
        aws_secret_access_key="deployment-aws-secret",
        aws_session_token="deployment-aws-session",
        vertex_credentials="deployment-vertex-credentials",
        hf_model_name="deployment-hf-model",
        vad_filter="true",
    )

    assert _upstream_form_field_names(route.calls.last.request) == {"file", "model", "vad_filter"}


@respx.mock
def test_deepgram_transcription_keeps_deployment_credentials_out_of_the_upstream_url() -> None:
    route: Final = respx.post(url__startswith="https://api.deepgram.com/v1/listen").mock(
        return_value=httpx.Response(
            200,
            json={"metadata": {"duration": 1.0}, "results": {"channels": [{"alternatives": [{"transcript": "hi"}]}]}},
        )
    )

    litellm.transcription(
        model="deepgram/nova-3",
        file=("sample.wav", b"audio"),
        api_key="dg-test",
        aws_secret_access_key="deployment-aws-secret",
        aws_session_token="deployment-aws-session",
        vertex_credentials="deployment-vertex-credentials",
        hf_model_name="deployment-hf-model",
        punctuate=True,
    )

    assert dict(route.calls.last.request.url.params) == {"model": "nova-3", "punctuate": "true"}


@pytest.mark.parametrize(
    ("model", "optional_params", "expected_response_format"),
    [
        ("whisper-1", {}, "verbose_json"),
        ("my-transcribe-whisper", {}, "verbose_json"),
        ("whisper-1", {"response_format": "srt"}, "srt"),
        ("gpt-4o-mini-transcribe", {}, None),
        ("gpt-transcribe", {}, None),
        ("gpt-transcribe", {"response_format": "text"}, "text"),
    ],
)
def test_openai_transcription_defaults_verbose_json_only_for_whisper_models(
    model: str, optional_params: dict[str, str], expected_response_format: str | None
) -> None:
    config: Final = ProviderConfigManager.get_provider_audio_transcription_config(
        model=model, provider=LlmProviders.OPENAI
    )
    assert config is not None

    request: Final = config.transform_audio_transcription_request(
        model=model, audio_file=b"audio", optional_params=dict(optional_params), litellm_params={}
    )

    assert isinstance(request.data, dict)
    assert request.data.get("response_format") == expected_response_format


def test_get_valid_models_from_provider_cache_invalidation(monkeypatch):
    """
    Test that get_valid_models returns the correct models for a given provider
    """
    from litellm.utils import _model_cache

    monkeypatch.setenv("OPENAI_API_KEY", "123")

    _model_cache.set_cached_model_info("openai", litellm_params=None, available_models=["gpt-5-mini"])
    monkeypatch.delenv("OPENAI_API_KEY")

    assert _model_cache.get_cached_model_info("openai") is None


def test_delta_tool_calls_sequential_indices():
    """
    Test that multiple tool calls without explicit indices receive sequential indices.

    When providers don't include index fields in tool calls, the Delta class
    should automatically assign sequential indices (0, 1, 2, ...) instead of
    defaulting all tool calls to index=0.
    """
    import json

    from litellm.types.utils import Delta

    tool_calls_without_indices = [
        {
            "id": "call_1",
            "function": {"name": "get_weather_for_dallas", "arguments": json.dumps({})},
            "type": "function",
        },
        {
            "id": "call_2",
            "function": {
                "name": "get_weather_precise",
                "arguments": json.dumps({"location": "Dallas, TX"}),
            },
            "type": "function",
        },
    ]

    delta = Delta(content=None, tool_calls=tool_calls_without_indices)

    assert delta.tool_calls is not None, "Tool calls should not be None"
    assert len(delta.tool_calls) == 2
    assert delta.tool_calls[0].index == 0, f"First tool call should have index 0, got {delta.tool_calls[0].index}"
    assert delta.tool_calls[1].index == 1, f"Second tool call should have index 1, got {delta.tool_calls[1].index}"

    assert delta.tool_calls[0].function.name == "get_weather_for_dallas"
    assert delta.tool_calls[1].function.name == "get_weather_precise"


def test_completion_with_no_model():
    """
    Ensure error is raised when no model is provided
    """
    with pytest.raises(TypeError):
        response = litellm.completion(messages=[{"role": "user", "content": "Hello, how are you?"}])


def test_get_base_model_from_metadata():
    """
    Test _get_base_model_from_metadata function with both metadata and litellm_metadata.
    This ensures cost tracking works for both Chat Completions API and Responses API.

    Related issue: https://github.com/BerriAI/litellm/issues/16772
    """
    from litellm.utils import get_base_model_from_metadata

    model_call_details_with_metadata = {"litellm_params": {"metadata": {"model_info": {"base_model": "azure/gpt-5.5"}}}}
    result = get_base_model_from_metadata(model_call_details_with_metadata)
    assert result == "azure/gpt-5.5", f"Expected 'azure/gpt-5.5', got {result}"

    model_call_details_with_litellm_metadata = {
        "litellm_params": {"litellm_metadata": {"model_info": {"base_model": "azure/gpt-5-mini"}}}
    }
    result = get_base_model_from_metadata(model_call_details_with_litellm_metadata)
    assert result == "azure/gpt-5-mini", f"Expected 'azure/gpt-5-mini', got {result}"

    model_call_details_with_direct_base_model = {"litellm_params": {"base_model": "azure/gpt-5-mini"}}
    result = get_base_model_from_metadata(model_call_details_with_direct_base_model)
    assert result == "azure/gpt-5-mini", f"Expected 'azure/gpt-5-mini', got {result}"

    model_call_details_with_both = {
        "litellm_params": {
            "metadata": {"model_info": {"base_model": "azure/gpt-4-from-metadata"}},
            "litellm_metadata": {"model_info": {"base_model": "azure/gpt-4-from-litellm-metadata"}},
        }
    }
    result = get_base_model_from_metadata(model_call_details_with_both)
    assert result == "azure/gpt-4-from-metadata", f"Expected metadata to take precedence, got {result}"

    model_call_details_without_base_model = {"litellm_params": {"metadata": {}}}
    result = get_base_model_from_metadata(model_call_details_without_base_model)
    assert result is None, f"Expected None when no base_model present, got {result}"

    result = get_base_model_from_metadata(None)
    assert result is None, f"Expected None for None input, got {result}"


def _pre_call_rule_for_unit_test(text: str) -> bool:
    return len(text) <= 10


def test_pre_call_rule():
    try:
        litellm.pre_call_rules = [my_pre_call_rule]
        ### completion
        response = completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "say something inappropriate"}],
        )
        pytest.fail(f"Completion call should have been failed. ")
    except Exception:
        pass

    ### async completion
    async def test_async_response():
        user_message = "Hello, how are you?"
        messages = [{"content": user_message, "role": "user"}]
        try:
            response = await acompletion(model="gpt-3.5-turbo", messages=messages)
            pytest.fail(f"acompletion call should have been failed. ")
        except Exception as e:
            pass

    asyncio.run(test_async_response())
    litellm.pre_call_rules = []


def my_pre_call_rule(input: str):
    print(f"input: {input}")
    print(f"INSIDE MY PRE CALL RULE, len(input) - {len(input)}")
    if len(input) > 10:
        return False
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_completion_with_retry_policy(sync_mode):
    from litellm.types.router import RetryPolicy

    retry_number = 1
    retry_policy = RetryPolicy(
        BadRequestErrorRetries=10,
        ContentPolicyViolationErrorRetries=retry_number,
        AuthenticationErrorRetries=0,
    )

    target_function = "completion_with_retries"

    with patch.object(litellm, target_function) as mock_completion_with_retries:
        data = {
            "model": "azure/gpt-3.5-turbo",
            "messages": [{"gm": "vibe", "role": "user"}],
            "retry_policy": retry_policy,
            "mock_response": "Exception: content_filter_policy",
        }
        try:
            if sync_mode:
                completion(**data)
            else:
                await completion(**data)
        except Exception as e:
            print(e)

        mock_completion_with_retries.assert_called_once()
        assert mock_completion_with_retries.call_args.kwargs["num_retries"] == retry_number
        assert retry_policy.ContentPolicyViolationErrorRetries == retry_number


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_responses_retry_on_auth_error(sync_mode, respx_mock: respx.MockRouter, monkeypatch):
    """
    Test that responses API actually retries when encountering authentication errors.
    This validates that the @client decorator properly handles responses/aresponses retries.
    """
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(
            401,
            json={
                "error": {
                    "message": "Incorrect API key provided",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )
    )
    num_retries = 2

    if sync_mode:
        with patch.object(litellm, "responses_with_retries") as mock_retry:
            mock_retry.return_value = None
            try:
                responses(
                    model="gpt-4o",
                    input="Test input",
                    num_retries=num_retries,
                    api_key="sk-invalid-key-12345",
                )
            except Exception:
                pass

            assert mock_retry.called
            assert mock_retry.call_args.kwargs.get("num_retries") == num_retries
    else:
        with patch.object(litellm, "aresponses_with_retries") as mock_retry:
            mock_retry.return_value = None
            try:
                await aresponses(
                    model="gpt-4o",
                    input="Test input",
                    num_retries=num_retries,
                    api_key="sk-invalid-key-12345",
                )
            except Exception:
                pass

            assert mock_retry.called
            assert mock_retry.call_args.kwargs.get("num_retries") == num_retries


@respx.mock
def test_pre_call_rules_see_messages_passed_positionally(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "pre_call_rules", [lambda text: "forbidden" not in text])
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-rules",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )
    )

    with pytest.raises(litellm.APIResponseValidationError, match="failed post-call-rule check"):
        litellm.completion("gpt-4o-mini", [{"role": "user", "content": "say something forbidden"}], api_key="sk-test")
    allowed: Final = litellm.completion("gpt-4o-mini", [{"role": "user", "content": "say hi"}], api_key="sk-test")

    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content)["messages"] == [{"role": "user", "content": "say hi"}]
    assert allowed.choices[0].message.content == "ok"


def test_vertex_llama3_model_info_resolves_without_the_meta_prefix():
    llama3_models: Final = sorted(litellm.vertex_llama3_models)
    assert llama3_models != []

    for model in llama3_models:
        short_name = model.removeprefix("meta/")
        assert short_name != model
        prefixed_info = litellm.get_model_info(model=model, custom_llm_provider="vertex_ai")
        assert litellm.get_model_info(model=short_name, custom_llm_provider="vertex_ai") == prefixed_info, model
        assert prefixed_info["key"] == f"vertex_ai/{model}", model


def test_the_catalog_with_register_model_entries_lists_each_model_once_and_leaves_router_registrations_out() -> None:
    from litellm.utils import catalog_with_runtime_registrations

    catalog: Final = catalog_with_runtime_registrations()
    catalog_size: Final = len(catalog)
    catalogued_model: Final = next(iter(catalog))
    catalogued_entry: Final = dict(catalog[catalogued_model])
    litellm.register_model({catalogued_model: {"supports_prompt_cache_breakpoint": True}})
    litellm.register_model({"qa-registered-only-model": {"litellm_provider": "openai", "mode": "chat"}})
    litellm.register_model({"qa-router-deployment-id": {"mode": "chat"}}, persist_across_reloads=False)

    merged: Final = catalog_with_runtime_registrations()
    listed: Final = list(merged)

    assert len(listed) == len(merged) == catalog_size + 1
    assert "qa-registered-only-model" in listed
    assert "qa-router-deployment-id" not in listed
    assert dict(merged[catalogued_model]) == {**catalogued_entry, "supports_prompt_cache_breakpoint": True}


@pytest.mark.parametrize(
    "key", ("openai.test-converse", "bedrock/openai.test-converse", "bedrock/converse/openai.test-converse")
)
def test_runtime_model_cost_registrations_resolve_bedrock_routing(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    from litellm import utils as model_utils
    from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry

    rates: Final = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}
    alias: Final = "openai.test-converse-alias"
    entry: Final = AliasedCostEntry({"litellm_provider": "bedrock_converse", "mode": "chat"}, (key, alias))
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, key: entry, alias: entry})
    litellm.register_model({key: rates}, persist_across_reloads=False)

    registrations: Final = dict(
        model_utils.runtime_model_cost_registrations("bedrock/converse/openai.test-converse", "bedrock")
    )
    assert registrations[key] == rates
    assert dict(model_utils.runtime_model_cost_registrations(alias, "bedrock"))[alias] == rates
    assert model_utils.runtime_model_cost_registrations("bedrock/converse/openai.other-converse", "bedrock") == ()


def test_get_optional_params_keeps_a_tool_config_cache_point_out_of_the_openai_extra_body():
    """LIT-9880: the hook hands a tool_config point on for the provider step, and OpenAI has no
    step that consumes it, so it must not ride along in extra_body and 400 at OpenAI."""
    optional_params = litellm.utils.get_optional_params(
        model="gpt-4.1",
        custom_llm_provider="openai",
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        cache_control_injection_points=[{"location": "tool_config", "control": {"type": "ephemeral"}}],
        extra_body={"kept": True},
    )

    assert optional_params["extra_body"] == {"kept": True}
    assert "cache_control_injection_points" not in optional_params


@pytest.mark.parametrize(
    ("cost_map_declared", "deployment_declared", "expected"),
    [
        (None, None, None),
        (False, None, False),
        (True, None, True),
        (True, False, False),
        (False, True, True),
        (None, False, False),
    ],
)
def test_declared_mid_conversation_system_support_prefers_the_deployment_over_the_cost_map(
    declare_mid_conversation_system: Callable[[str, bool], None],
    cost_map_declared: bool | None,
    deployment_declared: bool | None,
    expected: bool | None,
) -> None:
    if cost_map_declared is not None:
        declare_mid_conversation_system("hosted_vllm/mid-conversation-probe", cost_map_declared)
    deployment_model_info: Final = (
        {"id": "deployment-1"}
        if deployment_declared is None
        else {"id": "deployment-1", "supports_mid_conversation_system": deployment_declared}
    )
    assert (
        litellm.utils.declared_mid_conversation_system_support(
            "mid-conversation-probe", "hosted_vllm", deployment_model_info
        )
        is expected
    )


def test_declared_mid_conversation_system_support_is_none_when_the_model_lookup_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "hosted_vllm/unreadable-probe", "not a model info entry")
    litellm.get_model_info.cache_clear()
    assert litellm.utils.declared_mid_conversation_system_support("unreadable-probe", "hosted_vllm", None) is None


def test_get_optional_params_forwards_a_tool_config_cache_point_to_a_downstream_litellm_proxy():
    """A litellm_proxy deployment calls the downstream proxy through the OpenAI SDK, and that proxy
    applies cache_control_injection_points itself, so the point must ride along in extra_body."""
    point: Final = {"location": "tool_config", "control": {"type": "ephemeral"}}
    optional_params: Final[dict[str, object]] = litellm.utils.get_optional_params(
        model="claude-sonnet-4-5",
        custom_llm_provider="litellm_proxy",
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        cache_control_injection_points=[point],
        extra_body={"kept": True},
    )

    assert optional_params["extra_body"] == {"kept": True, "cache_control_injection_points": [point]}


@pytest.mark.parametrize(
    ("provider", "expected_warnings"),
    (("streamlake", 1), ("veniceai", 1), ("my-own-llm", 0)),
)
def test_custom_provider_named_like_a_built_in_warns_once(
    provider: str, expected_warnings: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": provider, "custom_handler": litellm.CustomLLM()}])
    monkeypatch.setattr(litellm, "provider_list", list(litellm.provider_list))
    monkeypatch.setattr(litellm, "_custom_providers", [])

    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        litellm.utils.custom_llm_setup()
        litellm.utils.custom_llm_setup()

    warnings: Final = [r for r in caplog.records if f"provider '{provider}'" in r.getMessage()]
    assert len(warnings) == expected_warnings
    assert provider in litellm._custom_providers


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", (False, True))
async def test_success_enqueue_is_tracked_without_starting_callbacks_synchronously(deferred: bool) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.responses.streaming_iterator import drain_logging_tasks
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=now,
        litellm_call_id="shutdown-enqueue",
        function_id="shutdown-enqueue",
    )
    logging_obj.defer_async_logging = deferred
    _schedule_async_success_logging(logging_obj, ModelResponse(), now, now, False)
    if deferred:
        assert not logging_obj.async_success_log_enqueued
        assert logging_obj.enqueue_deferred_logging is not None
        logging_obj.enqueue_deferred_logging()
    assert "has_logged_async_success" not in logging_obj.model_call_details
    await drain_logging_tasks()
    assert GLOBAL_LOGGING_WORKER.pending_count > 0, "Tracked enqueue must finish before worker draining starts"
    await GLOBAL_LOGGING_WORKER.flush()
    assert logging_obj.model_call_details["has_logged_async_success"] is True


@pytest.mark.parametrize("kwargs", [None, "not a mapping"], ids=["none", "string"])
def test_get_first_chars_messages_returns_empty_text_for_input_that_is_not_a_mapping(kwargs: object) -> None:
    assert litellm.get_first_chars_messages(kwargs=kwargs) == ""


def test_get_response_string_joins_the_text_parts_of_a_completed_responses_event() -> None:
    from litellm.types.llms.openai import ResponseCompletedEvent
    from litellm.utils import get_response_string

    response: Final = ResponsesAPIResponse(
        id="resp_1",
        created_at=1700000000,
        model="gpt-5.6",
        object="response",
        status="completed",
        output=[
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "Hello ", "annotations": []},
                    {"type": "refusal", "refusal": "not this part"},
                    {"type": "output_text", "text": "world", "annotations": []},
                ],
            },
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
        ],
    )

    assert get_response_string(ResponseCompletedEvent(type="response.completed", response=response)) == "Hello world"


class _RecordingPreCallDeploymentHook(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen_call_types: tuple[CallTypes | None, ...] = ()

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        self.seen_call_types = (*self.seen_call_types, call_type)
        return None


@pytest.mark.asyncio
async def test_pre_call_deployment_hook_hands_responses_compact_its_call_type(monkeypatch: pytest.MonkeyPatch) -> None:
    hook: Final = _RecordingPreCallDeploymentHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])

    await async_pre_call_deployment_hook({"model": "gpt-5.4-mini"}, "acompact_responses")

    assert hook.seen_call_types == (CallTypes.acompact_responses,)


_REWRITTEN_RESPONSE: Final = ModelResponse(id="rewritten-by-the-deployment-hook")


class _DeploymentLogger(CustomLogger):
    def __init__(
        self,
        name: str,
        journal: list[object],
        replacement: object = None,
        error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.journal = journal
        self.replacement = replacement
        self.error = error
        self.seen: list[tuple[object, ...]] = []

    def _record(self, *seen: object) -> object:
        self.journal.append(self.name)
        self.seen.append(seen)
        if self.error is not None:
            raise self.error
        return self.replacement

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        return cast("dict[str, object] | None", self._record(kwargs, call_type))

    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> object:
        return self._record(request_data, response, call_type)

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: CallTypes | None,
        fallback_depth: int | None = None,
    ) -> None:
        self._record(request_data, exception, call_type, fallback_depth)


class _DeploymentGuardrail(CustomGuardrail):
    def __init__(self, error: Exception) -> None:
        super().__init__(guardrail_name="deployment-guard", default_on=True)
        self.error = error

    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> object:
        raise self.error


class _DeploymentV2(CustomLoggerV2):
    def __init__(self, journal: list[object], replacement: object = None, outcome: Abort | None = None) -> None:
        self.journal = journal
        self.replacement = replacement
        self.outcome = outcome

    @on(Hook.pre_deployment_call, reads={Field.model}, may_abort=True)
    async def pre_deployment(self, view: object, ctx: CallContext[object]) -> Abort | None:
        self.journal.append(("v2", getattr(view, "model")))  # noqa: B009  # the view's declared field
        return self.outcome

    @on(Hook.post_deployment_success, reads={Field.response}, writes={Field.response}, may_abort=True)
    async def post_success(self, view: object, ctx: CallContext[object]) -> Patch | Abort | None:
        self.journal.append(("v2", getattr(view, "response")))  # noqa: B009  # see above
        if self.outcome is not None:
            return self.outcome
        return None if self.replacement is None else Patch().set(Field.response, self.replacement)

    @on(Hook.post_deployment_failure, reads={Field.error}, may_abort=True)
    async def post_failure(self, view: object, ctx: CallContext[object]) -> Abort | None:
        self.journal.append(("v2", str(getattr(view, "error"))))  # noqa: B009  # see above
        return self.outcome


def _with_inert_v2(callbacks: list[object], inert: bool) -> list[object]:
    return [*callbacks, _DeploymentV2([])] if inert else callbacks


@pytest.mark.parametrize("inert", [False, True])
async def test_pre_deployment_hooks_run_in_order_and_a_returned_dict_replaces_the_kwargs(
    monkeypatch: pytest.MonkeyPatch, inert: bool
) -> None:
    journal: Final[list[object]] = []
    replaced: Final[dict[str, object]] = {"model": "replaced"}
    first: Final = _DeploymentLogger("first", journal, replacement=replaced)
    keeper: Final = _DeploymentLogger("keeper", journal)
    last: Final = _DeploymentLogger("last", journal)
    monkeypatch.setattr(litellm, "callbacks", _with_inert_v2([first, "a-string-callback", keeper, last], inert))

    result: Final = await async_pre_call_deployment_hook({"model": "original"}, "acompletion", include_v2=True)

    assert journal == ["first", "keeper", "last"]
    assert first.seen[0][0] == {"model": "original"}
    assert keeper.seen[0][0] is replaced
    assert last.seen[0][0] is replaced
    assert result is replaced
    assert first.seen[0][1] is CallTypes.acompletion


@pytest.mark.parametrize("inert", [False, True])
async def test_a_pre_deployment_hook_error_propagates_unchanged_and_stops_the_hook(
    monkeypatch: pytest.MonkeyPatch, inert: bool
) -> None:
    journal: Final[list[object]] = []
    error: Final = ValueError("rejected before the deployment")
    monkeypatch.setattr(
        litellm,
        "callbacks",
        _with_inert_v2([_DeploymentLogger("first", journal, error=error), _DeploymentLogger("next", journal)], inert),
    )

    with pytest.raises(ValueError, match="rejected before the deployment") as raised:
        await async_pre_call_deployment_hook({"model": "m"}, "acompletion", include_v2=True)

    assert raised.value is error
    assert journal == ["first"]


async def test_a_pre_deployment_v2_callback_between_legacy_hooks_sees_the_first_rewrite_and_its_abort_stops_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal: Final[list[object]] = []
    abort: Final = Abort(status=403, message="deployment not allowed")
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            _DeploymentLogger("first", journal, replacement={"model": "rewritten"}),
            _DeploymentV2(journal, outcome=abort),
            _DeploymentLogger("after", journal),
        ],
    )

    with pytest.raises(V2Outcome) as raised:
        await async_pre_call_deployment_hook({"model": "m"}, "acompletion", include_v2=True)

    assert raised.value.outcome is abort
    assert journal == ["first", ("v2", "rewritten")]


@pytest.mark.parametrize(
    "hook_call",
    [
        pytest.param(lambda: async_pre_call_deployment_hook({"model": "m"}, "acompletion"), id="pre"),
        pytest.param(
            lambda: async_post_call_success_deployment_hook({"model": "m"}, ModelResponse(), CallTypes.acompletion),
            id="success",
        ),
        pytest.param(
            lambda: async_post_call_failure_deployment_hook({"model": "m"}, ValueError("x"), "acompletion"),
            id="failure",
        ),
    ],
)
async def test_callers_that_do_not_ask_for_v2_callbacks_run_only_the_legacy_hooks(
    monkeypatch: pytest.MonkeyPatch, hook_call: Callable[[], object]
) -> None:
    journal: Final[list[object]] = []
    monkeypatch.setattr(litellm, "callbacks", [_DeploymentV2(journal), _DeploymentLogger("legacy", journal)])

    await cast("Awaitable[object]", hook_call())

    assert journal == ["legacy"]


@pytest.mark.parametrize("inert", [False, True])
async def test_post_deployment_success_chains_replacements_and_swallows_a_logger_error(
    monkeypatch: pytest.MonkeyPatch, inert: bool
) -> None:
    journal: Final[list[object]] = []
    replacement: Final = ModelResponse(id="replaced")
    first: Final = _DeploymentLogger("first", journal, replacement=replacement)
    broken: Final = _DeploymentLogger("broken", journal, error=RuntimeError("logger bug"))
    last: Final = _DeploymentLogger("last", journal)
    monkeypatch.setattr(litellm, "callbacks", _with_inert_v2([first, broken, last], inert))
    request: Final[dict[str, object]] = {"model": "m"}
    response: Final = ModelResponse(id="original")

    result: Final = await async_post_call_success_deployment_hook(
        request, response, CallTypes.acompletion, include_v2=True
    )

    assert journal == ["first", "broken", "last"]
    assert first.seen[0][0] is request
    assert first.seen[0][1] is response
    assert broken.seen[0][1] is replacement
    assert last.seen[0][1] is replacement
    assert result is replacement


@pytest.mark.parametrize("inert", [False, True])
async def test_post_deployment_success_reraises_a_guardrail_error_and_stops_the_hook(
    monkeypatch: pytest.MonkeyPatch, inert: bool
) -> None:
    journal: Final[list[object]] = []
    error: Final = ValueError("response blocked")
    monkeypatch.setattr(
        litellm,
        "callbacks",
        _with_inert_v2([_DeploymentGuardrail(error), _DeploymentLogger("next", journal)], inert),
    )

    with pytest.raises(ValueError, match="response blocked") as raised:
        await async_post_call_success_deployment_hook({}, ModelResponse(), CallTypes.acompletion, include_v2=True)

    assert raised.value is error
    assert journal == []


async def test_a_post_deployment_success_v2_callback_between_legacy_hooks_sees_and_replaces_the_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal: Final[list[object]] = []
    first_reply: Final = ModelResponse(id="first")
    native_reply: Final = ModelResponse(id="v2")
    second: Final = _DeploymentLogger("second", journal)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            _DeploymentLogger("first", journal, replacement=first_reply),
            _DeploymentV2(journal, replacement=native_reply),
            second,
        ],
    )

    result: Final = await async_post_call_success_deployment_hook(
        {}, ModelResponse(id="original"), CallTypes.acompletion, include_v2=True
    )

    assert journal == ["first", ("v2", first_reply), "second"]
    assert second.seen[0][1] is native_reply
    assert result is native_reply


@pytest.mark.parametrize("inert", [False, True])
async def test_post_deployment_failure_hands_every_logger_a_snapshot_and_swallows_their_errors(
    monkeypatch: pytest.MonkeyPatch, inert: bool
) -> None:
    journal: Final[list[object]] = []
    broken: Final = _DeploymentLogger("broken", journal, error=RuntimeError("logger bug"))
    last: Final = _DeploymentLogger("last", journal)
    monkeypatch.setattr(litellm, "callbacks", _with_inert_v2([broken, last], inert))
    error: Final = ValueError("deployment failed")

    await async_post_call_failure_deployment_hook(
        {"model": "m", "fallback_depth": 2, "attempted_targets": object()}, error, "acompletion", include_v2=True
    )

    assert journal == ["broken", "last"]
    request, seen_error, call_type, depth = last.seen[0]
    assert dict(cast("Mapping[str, object]", request)) == {"model": "m", "fallback_depth": 2}
    assert type(seen_error) is ValueError
    assert seen_error is not error
    assert broken.seen[0][1] is seen_error
    assert (call_type, depth) == (CallTypes.acompletion, 2)


async def test_a_post_deployment_failure_v2_callback_between_legacy_hooks_runs_in_list_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal: Final[list[object]] = []
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [_DeploymentLogger("first", journal), _DeploymentV2(journal), _DeploymentLogger("second", journal)],
    )

    await async_post_call_failure_deployment_hook({}, ValueError("deployment failed"), "acompletion", include_v2=True)

    assert journal == ["first", ("v2", "deployment failed"), "second"]


class _PreDeploymentRewriter(CustomLogger):
    def __init__(self, seen: list[str]) -> None:
        super().__init__()
        self.seen = seen

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        self.seen.append("legacy")
        return {**kwargs, "mock_response": "rewritten by the pre-deployment hook"}


class _PostDeploymentSuccessRewriter(CustomLogger):
    def __init__(self, seen: list[str]) -> None:
        super().__init__()
        self.seen = seen

    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> object:
        self.seen.append("legacy")
        return _REWRITTEN_RESPONSE


class _PostDeploymentFailureRecorder(CustomLogger):
    def __init__(self, seen: list[str]) -> None:
        super().__init__()
        self.seen = seen
        self.failures: tuple[Exception, ...] = ()

    async def async_post_call_failure_deployment_hook(
        self, request_data: Mapping[str, object], exception: Exception, call_type: CallTypes | None
    ) -> None:
        self.seen.append("legacy")
        self.failures = (*self.failures, exception)


def _deployment_gate(hook: Hook, seen: list[str]) -> CustomLoggerV2:
    class Gate(CustomLoggerV2):
        @on(hook, may_abort=True)
        async def gate(self, view: object, ctx: CallContext[object]) -> None:
            seen.append("v2")

    return Gate()


def _install_deployment_hook(
    monkeypatch: pytest.MonkeyPatch, legacy: CustomLogger, v2_hook: Hook | None, seen: list[str]
) -> None:
    gate: Final = [] if v2_hook is None else [_deployment_gate(v2_hook, seen)]
    monkeypatch.setattr(litellm, "callbacks", [*gate, legacy])


@pytest.mark.parametrize("with_v2", [False, True])
async def test_pre_deployment_call_sends_the_kwargs_the_legacy_hook_returned(
    monkeypatch: pytest.MonkeyPatch, with_v2: bool
) -> None:
    seen: Final[list[str]] = []
    _install_deployment_hook(
        monkeypatch, _PreDeploymentRewriter(seen), Hook.pre_deployment_call if with_v2 else None, seen
    )

    response: Final = await litellm.acompletion(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response="original", num_retries=0
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "rewritten by the pre-deployment hook"
    assert seen == (["v2", "legacy"] if with_v2 else ["legacy"])


@pytest.mark.parametrize("with_v2", [False, True])
async def test_post_deployment_success_returns_what_the_legacy_hook_returned(
    monkeypatch: pytest.MonkeyPatch, with_v2: bool
) -> None:
    seen: Final[list[str]] = []
    _install_deployment_hook(
        monkeypatch, _PostDeploymentSuccessRewriter(seen), Hook.post_deployment_success if with_v2 else None, seen
    )

    response: Final = await litellm.acompletion(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response="original", num_retries=0
    )

    assert response is _REWRITTEN_RESPONSE
    assert seen == (["v2", "legacy"] if with_v2 else ["legacy"])


@pytest.mark.parametrize("with_v2", [False, True])
async def test_post_deployment_failure_reaches_the_legacy_hook_and_keeps_the_real_error(
    monkeypatch: pytest.MonkeyPatch, with_v2: bool
) -> None:
    seen: Final[list[str]] = []
    recorder: Final = _PostDeploymentFailureRecorder(seen)
    _install_deployment_hook(monkeypatch, recorder, Hook.post_deployment_failure if with_v2 else None, seen)
    error: Final = litellm.AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini")

    with pytest.raises(litellm.AuthenticationError, match="bad key") as raised:
        await litellm.acompletion(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response=error, num_retries=0
        )

    assert len(recorder.failures) == 1
    assert type(recorder.failures[0]) is type(raised.value)
    assert recorder.failures[0] is not raised.value
    assert seen == (["v2", "legacy"] if with_v2 else ["legacy"])


def test_changing_a_keyed_get_model_info_result_leaves_later_lookups_alone() -> None:
    litellm.get_model_info.cache_clear()
    try:
        shared_before: Final = litellm.get_model_info("gpt-4o", custom_llm_provider="openai")["max_input_tokens"]
        keyed: Final = cast(
            dict[str, object], litellm.get_model_info("gpt-4o", custom_llm_provider="openai", api_key="caller-key")
        )
        keyed["max_input_tokens"] = -1
        shared_after: Final = litellm.get_model_info("gpt-4o", custom_llm_provider="openai")["max_input_tokens"]
    finally:
        litellm.get_model_info.cache_clear()

    assert shared_after == shared_before


@respx.mock
def test_get_valid_models_honors_deployment_check_provider_endpoint(
    monkeypatch: pytest.MonkeyPatch, reset_mock_cache: None
) -> None:
    import httpx

    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    route: Final = respx.get("https://gw.test/subpath/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )
    deployment: Final = LiteLLM_Params(
        model="openai/gemini-*",
        api_base="https://gw.test/subpath/v1",
        api_key="gw-key",
        check_provider_endpoint=True,
    )

    assert get_valid_models(custom_llm_provider="openai", litellm_params=deployment) == ["gemini-4-example"]
    assert route.called


def _chat_completion_response(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-5.6",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "It is sunny"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _openai_client(openai_api: Mock) -> OpenAI:
    return OpenAI(api_key="<API_KEY>", http_client=httpx.Client(transport=httpx.MockTransport(openai_api)))


def _sent_body(openai_api: Mock) -> object:
    return json.loads(openai_api.call_args.args[0].content)


def test_completion_sends_tool_calls_given_as_a_generator() -> None:
    openai_api: Final = Mock(side_effect=_chat_completion_response)
    tool_call: Final = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}

    completion(
        model="gpt-5.6",
        messages=[
            {"role": "user", "content": "What's the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": (call for call in [tool_call])},
            {"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"},
        ],
        client=_openai_client(openai_api),
    )

    assert _sent_body(openai_api)["messages"][1]["tool_calls"] == [tool_call]



def test_completion_cuts_signatures_from_tool_calls_given_as_a_generator() -> None:
    openai_api: Final = Mock(side_effect=_chat_completion_response)
    signed_id: Final = f"call_1{THOUGHT_SIGNATURE_SEPARATOR}c2ln"
    tool_call: Final = {"id": signed_id, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}

    completion(
        model="gpt-5.6",
        messages=[
            {"role": "user", "content": "What's the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": (call for call in [tool_call])},
            {"role": "tool", "tool_call_id": signed_id, "content": "18C and sunny"},
        ],
        client=_openai_client(openai_api),
    )

    sent_body: Final = _sent_body(openai_api)
    assert [sent_body["messages"][1]["tool_calls"][0]["id"], sent_body["messages"][2]["tool_call_id"]] == ["call_1", "call_1"]


@pytest.mark.parametrize(
    ("call_metadata", "keeps_signature"),
    [
        ({"metadata": {"deployment_model_name": "gemini-flash"}}, True),
        ({"litellm_metadata": {"deployment_model_name": "gemini-flash"}}, True),
        ({"metadata": {"deployment_model_name": "proxy-o56"}}, False),
        ({"metadata": {"deployment_model_name": None}}, False),
        (
            {
                "metadata": {"deployment_model_name": "gemini-flash"},
                "litellm_metadata": {"deployment_model_name": "proxy-o56"},
            },
            False,
        ),
        (
            {"metadata": {"deployment_model_name": "gemini-flash"}, "litellm_metadata": {"user_api_key_hash": "k"}},
            True,
        ),
    ],
)
def test_completion_to_a_litellm_proxy_keeps_signatures_only_under_a_proxy_model_name_with_gemini(
    call_metadata: dict[str, dict[str, str | None]], keeps_signature: bool
) -> None:
    openai_api: Final = Mock(side_effect=_chat_completion_response)
    signed_id: Final = f"call_1{THOUGHT_SIGNATURE_SEPARATOR}c2ln"
    tool_call: Final = {"id": signed_id, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}

    completion(
        model="litellm_proxy/flash",
        api_base="https://gateway.example.com/v1",
        messages=[
            {"role": "user", "content": "What's the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": signed_id, "content": "18C and sunny"},
        ],
        client=_openai_client(openai_api),
        **call_metadata,
    )

    sent_id: Final = signed_id if keeps_signature else "call_1"
    sent_body: Final = _sent_body(openai_api)
    assert [sent_body["messages"][1]["tool_calls"][0]["id"], sent_body["messages"][2]["tool_call_id"]] == [sent_id, sent_id]


@pytest.mark.parametrize(
    ("requested_model", "team_id", "keeps_signature"),
    [
        ("gemini-latest", None, False),
        ("proxy-o41", None, False),
        ("chain", None, True),
        ("gemini-chain", None, True),
        ("gpt-team", "gemini-squad", False),
        ("gemini-team", "team-a", True),
    ],
)
def test_router_judges_litellm_proxy_signatures_by_the_deployment_group_not_the_alias_called(
    requested_model: str, team_id: str | None, keeps_signature: bool
) -> None:
    openai_api: Final = Mock(side_effect=_chat_completion_response)
    signed_id: Final = f"call_1{THOUGHT_SIGNATURE_SEPARATOR}c2ln"
    tool_call: Final = {"id": signed_id, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "proxy-o41",
                "litellm_params": {"model": "litellm_proxy/gpt-4.1", "api_base": "https://gateway.example.com/v1"},
            },
            {
                "model_name": "gemini-chain",
                "litellm_params": {"model": "litellm_proxy/flash", "api_base": "https://gateway.example.com/v1"},
            },
            {
                "model_name": "model_name_gemini-squad_1",
                "litellm_params": {"model": "litellm_proxy/gpt-4.1", "api_base": "https://gateway.example.com/v1"},
                "model_info": {"team_id": "gemini-squad", "team_public_model_name": "gpt-team"},
            },
            {
                "model_name": "model_name_team-a_2",
                "litellm_params": {"model": "litellm_proxy/flash", "api_base": "https://gateway.example.com/v1"},
                "model_info": {"team_id": "team-a", "team_public_model_name": "gemini-team"},
            },
        ],
        model_group_alias={"gemini-latest": "proxy-o41", "chain": "gemini-chain"},
    )

    router.completion(
        model=requested_model,
        messages=[
            {"role": "user", "content": "What's the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": signed_id, "content": "18C and sunny"},
        ],
        client=_openai_client(openai_api),
        metadata={"user_api_key_team_id": team_id},
    )

    sent_id: Final = signed_id if keeps_signature else "call_1"
    sent_body: Final = _sent_body(openai_api)
    assert [sent_body["messages"][1]["tool_calls"][0]["id"], sent_body["messages"][2]["tool_call_id"]] == [sent_id, sent_id]


@pytest.mark.parametrize("model", ("gpt-4o", "gpt-4.1", "o3", "gpt-3.5-turbo"))
def test_encode_and_decode_use_the_encoding_token_counter_counts_with(model: str) -> None:
    text: Final = "anthropomorphization counterrevolutionaries"

    tokens: Final = litellm.encode(model=model, text=text)

    assert len(tokens) == litellm.token_counter(model=model, text=text)
    assert litellm.decode(model=model, tokens=tokens) == text


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_best_effort_drops_unsupported_params_without_forwarding_the_flag(
    use_async: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model: Final = "gpt-6.3-astra"
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(
        200, json={"model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}}]}
    )
    options: Final = dict(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        api_key="<API_KEY>",
        temperature=0.3,
        best_effort=True,
    )

    async def send(params: Mapping[str, object]) -> None:
        if use_async:
            await litellm.acompletion(**params)
        else:
            litellm.completion(**params)

    await send(options)
    body: Final = json.loads(route.calls.last.request.content)
    assert "temperature" not in body
    assert "best_effort" not in body
    assert "drop_params" not in body
    with pytest.raises(litellm.UnsupportedParamsError):
        await send({**options, "drop_params": False})


def test_best_effort_and_drop_params_share_one_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "best_effort", True, raising=False)
    assert litellm.drop_params is True
    monkeypatch.setattr(litellm, "drop_params", False)
    assert litellm.best_effort is False


def test_the_error_tracker_breadcrumb_for_a_call_does_not_print_the_caller_s_otel_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    span: Final = threading.Lock()
    breadcrumbs: Final[list[str]] = []
    monkeypatch.setattr(litellm.utils, "add_breadcrumb", lambda category, message, level: breadcrumbs.append(message))
    metadata: Final = {"litellm_parent_otel_span": span}

    litellm.completion(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response="pong", metadata=metadata
    )

    assert len(breadcrumbs) == 1
    assert "'litellm_parent_otel_span': 'placeholder'" in breadcrumbs[0]
    assert repr(span) not in breadcrumbs[0]
    assert metadata["litellm_parent_otel_span"] is span


@pytest.mark.parametrize("name_map", ["properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"])
def test_remove_strict_from_schema_keeps_a_schema_named_strict_and_drops_the_keyword(name_map: str) -> None:
    schema: Final = {
        "type": "object",
        "strict": True,
        name_map: {"strict": {"type": "object", "strict": True}, "query": {"type": "string"}},
        "required": ["strict", "query"],
    }

    assert remove_strict_from_schema(schema) == {
        "type": "object",
        name_map: {"strict": {"type": "object"}, "query": {"type": "string"}},
        "required": ["strict", "query"],
    }
