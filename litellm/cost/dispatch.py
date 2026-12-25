import re
from dataclasses import dataclass
from typing import Final, cast  # noqa: TID251  # the call type determines the vector store response shape

import litellm
from litellm import verbose_logger
from litellm.cost.batch.calculator import batch_cost_calculator
from litellm.cost.chat.providers import anthropic as anthropic_pricing
from litellm.cost.chat.providers import azure_ai as azure_ai_pricing
from litellm.cost.chat.providers import bedrock as bedrock_pricing
from litellm.cost.chat.providers import dashscope as dashscope_pricing
from litellm.cost.chat.providers import databricks as databricks_pricing
from litellm.cost.chat.providers import fireworks_ai as fireworks_ai_pricing
from litellm.cost.chat.providers import gemini as gemini_pricing
from litellm.cost.chat.providers import perplexity as perplexity_pricing
from litellm.cost.chat.providers import vertex_ai as vertex_ai_pricing
from litellm.cost.chat.providers import xai as xai_pricing
from litellm.cost.decisions.calculator import decisions_cost
from litellm.cost.ocr.calculator import OCRPricing, unpriced_ocr_cost
from litellm.cost.rerank.calculator import rerank_cost
from litellm.cost.search.calculator import search_provider_cost_per_query
from litellm.cost.shared.constants import RERANK_CALL_TYPES as _RERANK_CALL_TYPES
from litellm.cost.shared.constants import SPEECH_CALL_TYPES as _SPEECH_CALL_TYPES
from litellm.cost.shared.constants import TRANSCRIPTION_CALL_TYPES as _TRANSCRIPTION_CALL_TYPES
from litellm.cost.shared.custom_pricing import (
    cost_per_token_custom_pricing_helper as _cost_per_token_custom_pricing_helper,
)
from litellm.cost.shared.decisions_pricing import is_decisions_call_type
from litellm.cost.shared.duration import (
    has_token_or_tiered_pricing as _has_token_or_tiered_pricing,
)
from litellm.cost.shared.duration import (
    per_second_pricing_cost as _per_second_pricing_cost,
)
from litellm.cost.shared.duration import (
    per_second_pricing_cost_from_info as _per_second_pricing_cost_from_info,
)
from litellm.cost.shared.model_resolution import bedrock_pricing_info as _bedrock_pricing_info
from litellm.cost.shared.model_resolution import is_azure_model_router, raw_cost_map_entry
from litellm.cost.shared.rust_routes import (
    rust_ocr_cost,
    rust_rerank_cost,
    rust_speech_cost,
    rust_token_kind_cost,
    rust_transcription_cost,
)
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.cost.speech.calculator import unpriced_speech_cost
from litellm.cost.transcription.calculator import (
    deployment_row_transcription_cost,
    transcription_addon_pricing_models_of,
    transcription_pricing_provider,
    transcription_reports_tokens,
    transcription_uses_token_pricing,
    unpriced_transcription_cost,
)
from litellm.cost.transcription.providers.groq import transcription_billed_duration
from litellm.cost.vector_store_search.calculator import vector_store_search_cost
from litellm.litellm_core_utils.core_helpers import (
    claude_subscription_covers_cost,
    claude_subscription_usage,
)
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.types.llms.anthropic import FIRST_PARTY_ANTHROPIC_API_PROVIDERS
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import CallTypesLiteral, ModelInfo, PromptTokensDetailsWrapper, Usage
from litellm.types.vector_stores import VectorStoreSearchResponse
from litellm.utils import CostPerToken, cached_get_model_info_helper, cached_model_info_for_call


def cost_per_token(
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    response_time_ms: float | None = 0.0,
    custom_llm_provider: str | None = None,
    region_name: object = None,
    ### CHARACTER PRICING ###
    prompt_characters: int | None = None,
    completion_characters: int | None = None,
    ### PROMPT CACHING PRICING ### - used for anthropic
    cache_creation_input_tokens: int | None = 0,
    cache_read_input_tokens: int | None = 0,
    ### CUSTOM PRICING ###
    custom_cost_per_token: CostPerToken | None = None,
    custom_cost_per_second: float | None = None,
    requested_model_info_override: ModelInfo | None = None,
    ### NUMBER OF QUERIES ###
    number_of_queries: int | None = None,
    ### USAGE OBJECT ###
    usage_object: Usage | None = None,  # just read the usage object if provided
    ### BILLED UNITS ###
    rerank_billed_units: RerankBilledUnits | None = None,
    ### CALL TYPE ###
    call_type: CallTypesLiteral = "completion",
    audio_transcription_file_duration: float = 0.0,  # for audio transcription calls - the file time in seconds
    ### SERVICE TIER ###
    service_tier: str | None = None,  # for OpenAI service tier pricing
    ### DATA RESIDENCY ###
    data_residency: str | None = None,  # for OpenAI regional-processing uplift (e.g. "eu", "us")
    ### VERTEX LOCATION ###
    vertex_location: str | None = None,  # for Vertex AI regional-endpoint uplift (e.g. "us-east5", "global")
    response: object | None = None,
    ### REQUEST MODEL ###
    request_model: str | None = None,  # original request model for router detection
    custom_model_info: OCRPricing | None = None,
    bedrock_model_info: ModelInfo | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    deployment_row: ModelInfo | None = None,
    *,
    anthropic_auth_type: str | None = None,
    completion_window: str | None = None,  # for OpenAI background completion window discounts ("2h", "8h")
) -> tuple[float, float]:
    """
    Calculates the cost per token for a given model, prompt tokens, and completion tokens.

    Parameters:
        model (str): The name of the model to use. Default is ""
        prompt_tokens (int): The number of tokens in the prompt.
        completion_tokens (int): The number of tokens in the completion.
        response_time (float): The amount of time, in milliseconds, it took the call to complete.
        prompt_characters (float): The number of characters in the prompt. Used for vertex ai cost calculation.
        completion_characters (float): The number of characters in the completion response. Used for vertex ai cost calculation.
        custom_llm_provider (str): The llm provider to whom the call was made (see init.py for full list)
        custom_cost_per_token: Optional[CostPerToken]: the cost per input + output token for the llm api call.
        custom_cost_per_second: Optional[float]: the cost per second for the llm api call.
        requested_model_info_override: Optional[ModelInfo]: the row to price the call from, instead of the cost map.
        deployment_row: Optional[ModelInfo]: the same row, when it is the Router deployment's own and names the call's
            provider. That provider's pricing rules then apply to it. Read only together with
            requested_model_info_override.
        call_type: Optional[str]: the call type

    Returns:
        tuple: A tuple containing the cost in USD dollars for prompt tokens and completion tokens, respectively.
    """

    if model is None:
        raise Exception("Invalid arg. Model cannot be none.")

    usage: Final = (
        usage_object
        if usage_object is not None
        else Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
        )
    )

    caller_priced: Final = _caller_priced_cost(
        model=model,
        custom_llm_provider=custom_llm_provider,
        subscription_chat_usage=(
            custom_cost_per_token is not None
            and custom_llm_provider in (None, "anthropic")
            and (
                anthropic_auth_type == "claude_subscription"
                or claude_subscription_usage({"custom_llm_provider": "anthropic"}, response) is not None
            )
        ),
        usage_object=usage_object,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
        response_time_ms=response_time_ms,
        custom_cost_per_token=custom_cost_per_token,
        custom_cost_per_second=custom_cost_per_second,
    )
    if caller_priced is not None:
        return caller_priced

    if requested_model_info_override is not None:
        return _override_row_cost(
            requested_model_info_override,
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage=usage,
            call_type=call_type,
            rerank_billed_units=rerank_billed_units,
            prompt_characters=prompt_characters,
            response_time_ms=response_time_ms,
            audio_transcription_file_duration=audio_transcription_file_duration,
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
            response=response,
            deployment_row=deployment_row,
            completion_characters=completion_characters,
            completion_window=completion_window,
        )

    if (
        anthropic_auth_type == "claude_subscription"
        and custom_llm_provider in (None, "anthropic")
        and claude_subscription_covers_cost(
            claude_subscription_usage(
                {"custom_llm_provider": "anthropic", "litellm_params": {"anthropic_auth_type": anthropic_auth_type}},
                response,
            )
        )
    ):
        return 0.0, 0.0

    key: Final = _cost_map_key(model, custom_llm_provider, region_name)
    call: Final = _PricedCall(
        model=key.model,
        model_without_prefix=key.model_without_prefix,
        custom_llm_provider=key.custom_llm_provider,
        usage=usage,
        call_type=call_type,
        response_time_ms=response_time_ms,
        prompt_characters=prompt_characters,
        completion_characters=completion_characters,
        number_of_queries=number_of_queries,
        rerank_billed_units=rerank_billed_units,
        audio_transcription_file_duration=audio_transcription_file_duration,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        response=response,
        request_model=request_model,
        custom_model_info=custom_model_info,
        bedrock_model_info=bedrock_model_info,
        api_base=api_base,
        api_key=api_key,
        completion_window=completion_window,
    )

    call_type_priced: Final = _call_type_cost(call)
    if call_type_priced is not None:
        return call_type_priced

    per_second: Final = _per_second_pricing_cost(
        model=call.model,
        custom_llm_provider=call.custom_llm_provider,
        response_time_ms=response_time_ms,
        audio_seconds=audio_transcription_file_duration,
        api_base=api_base,
        api_key=api_key,
    )
    if per_second is not None:
        return per_second

    rust_priced: Final = _rust_provider_cost(call)
    return rust_priced if rust_priced is not None else _provider_cost(call)


@dataclass(frozen=True, slots=True, kw_only=True)
class _CostMapKey:
    model: str
    model_without_prefix: str
    custom_llm_provider: str


@dataclass(frozen=True, slots=True, kw_only=True)
class _PricedCall:
    model: str
    model_without_prefix: str
    custom_llm_provider: str
    usage: Usage
    call_type: CallTypesLiteral
    response_time_ms: float | None
    prompt_characters: int | None
    completion_characters: int | None
    number_of_queries: int | None
    rerank_billed_units: RerankBilledUnits | None
    audio_transcription_file_duration: float
    service_tier: str | None
    data_residency: str | None
    vertex_location: str | None
    response: object | None
    request_model: str | None
    custom_model_info: OCRPricing | None
    bedrock_model_info: ModelInfo | None
    api_base: str | None
    api_key: str | None
    completion_window: str | None


def _caller_priced_cost(
    *,
    model: object,
    custom_llm_provider: str | None,
    subscription_chat_usage: bool,
    usage_object: Usage | None,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_input_tokens: int | None,
    cache_creation_input_tokens: int | None,
    response_time_ms: float | None,
    custom_cost_per_token: CostPerToken | None,
    custom_cost_per_second: float | None,
) -> tuple[float, float] | None:
    """Price the call from `custom_cost_per_token` or `custom_cost_per_second` when the caller passed one."""
    details: Final[PromptTokensDetailsWrapper | None] = getattr(usage_object, "prompt_tokens_details", None)
    # OpenAI-style usage counts cached tokens inside prompt_tokens. Cache writes arrive as
    # `cache_write_tokens` (kimi-k2) or `cache_creation_tokens`, as db_spend_update_writer reads them.
    openai_read: Final = float(getattr(details, "cached_tokens", 0) or 0)
    openai_creation: Final = float(
        getattr(details, "cache_write_tokens", 0) or getattr(details, "cache_creation_tokens", 0) or 0
    )
    # Anthropic-style usage reports cache tokens beside prompt_tokens, which excludes them.
    anthropic_read: Final[int | None] = getattr(usage_object, "cache_read_input_tokens", None)
    anthropic_creation: Final[int | None] = getattr(usage_object, "cache_creation_input_tokens", None)
    usage_read: Final = openai_read if anthropic_read is None else float(anthropic_read)
    usage_creation: Final = openai_creation if anthropic_creation is None else float(anthropic_creation)

    cache_read_tokens: Final = usage_read or float(cache_read_input_tokens or 0)
    cache_creation_tokens: Final = usage_creation or float(cache_creation_input_tokens or 0)
    anthropic_style: Final = (
        anthropic_read is not None
        or anthropic_creation is not None
        or (not usage_read and bool(cache_read_input_tokens))
        or (not usage_creation and bool(cache_creation_input_tokens))
    )
    # Both clients include cache reads and writes in prompt_tokens even when they also
    # expose Anthropic's top-level counters. Raw counters without a Usage object stay additive.
    prompt_includes_cache: Final = usage_object is not None and (
        subscription_chat_usage
        or custom_llm_provider == "github_copilot"
        or (custom_llm_provider is None and isinstance(model, str) and model.startswith("github_copilot/"))
    )
    cache_tokens_outside_prompt: Final = (
        cache_read_tokens + cache_creation_tokens if anthropic_style and not prompt_includes_cache else 0
    )

    priced: Final = _cost_per_token_custom_pricing_helper(
        prompt_tokens=float(prompt_tokens) + cache_tokens_outside_prompt,
        completion_tokens=completion_tokens,
        response_time_ms=response_time_ms,
        cached_tokens=cache_read_tokens,
        cache_creation_tokens=cache_creation_tokens,
        custom_cost_per_second=custom_cost_per_second,
        custom_cost_per_token=custom_cost_per_token,
    )
    return None if priced is None else (priced[0], priced[1])


def _override_row_cost(
    row: ModelInfo,
    *,
    model: str,
    custom_llm_provider: str | None,
    usage: Usage,
    call_type: CallTypesLiteral,
    rerank_billed_units: RerankBilledUnits | None,
    prompt_characters: int | None,
    response_time_ms: float | None,
    audio_transcription_file_duration: float,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    response: object | None,
    deployment_row: ModelInfo | None,
    completion_characters: int | None,
    completion_window: str | None,
) -> tuple[float, float]:
    """Price the call from the row the caller passed as `requested_model_info_override`, skipping the cost map."""
    if call_type in _RERANK_CALL_TYPES:
        return (
            rust_rerank_cost(model, custom_llm_provider, rerank_billed_units, dict(row))
            if custom_llm_provider
            else None
        ) or rerank_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            billed_units=rerank_billed_units,
            model_info=row,
        )
    character_price: Final = row.get("input_cost_per_character")
    if call_type in _SPEECH_CALL_TYPES and character_price is not None:
        return _rust_override_row_speech_cost(row, model, custom_llm_provider, usage, prompt_characters) or (
            (prompt_characters or 0) * character_price,
            0.0,
        )
    transcription_priced: Final = (
        deployment_row_transcription_cost(
            deployment_row,
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage=usage,
            response=response,
            duration=audio_transcription_file_duration,
            service_tier=service_tier,
            data_residency=data_residency,
        )
        if deployment_row is not None and custom_llm_provider is not None and call_type in _TRANSCRIPTION_CALL_TYPES
        else None
    )
    if transcription_priced is not None:
        return transcription_priced
    per_second: Final = _per_second_pricing_cost_from_info(
        row,
        response_time_ms,
        audio_transcription_file_duration,
        bills_audio_seconds=call_type in _TRANSCRIPTION_CALL_TYPES,
    )
    if per_second is not None:
        return per_second
    if deployment_row is not None and custom_llm_provider is not None:
        provider_priced: Final = _deployment_row_cost(
            deployment_row,
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage=usage,
            call_type=call_type,
            prompt_characters=prompt_characters,
            completion_characters=completion_characters,
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
        )
        if provider_priced is not None:
            return provider_priced
    if custom_llm_provider in FIRST_PARTY_ANTHROPIC_API_PROVIDERS:
        return anthropic_pricing.cost_per_token(
            model=model,
            usage=usage,
            service_tier=service_tier,
            model_info=row,
            custom_llm_provider=custom_llm_provider,
        )
    songs: Final = gemini_pricing.generated_songs(response) if custom_llm_provider == "gemini" else 0
    rust_priced: Final = _rust_override_row_token_cost(
        row, model, custom_llm_provider, usage, service_tier, data_residency, vertex_location, completion_window, songs
    )
    if rust_priced is not None:
        return rust_priced
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider or "",
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        model_info=row,
        completion_window=completion_window,
    )
    if custom_llm_provider == "gemini":
        return prompt_cost, completion_cost + gemini_pricing.cost_per_generated_song(songs, row)
    return prompt_cost, completion_cost


def _rust_override_row_speech_cost(
    row: ModelInfo, model: str, custom_llm_provider: str | None, usage: Usage, prompt_characters: int | None
) -> tuple[float, float] | None:
    """Rust's cost for a speech call on an override row that prices characters, which bills them at the row's
    base rate whatever the tier. None leaves it to the Python product."""
    if not custom_llm_provider:
        return None
    # the row's one character price, so a tier price or a flat price per output on the row never bills
    return rust_speech_cost(
        model,
        custom_llm_provider,
        usage,
        prompt_characters or 0,
        None,
        None,
        {"input_cost_per_character": row.get("input_cost_per_character")},
    )


def _rust_override_row_token_cost(
    row: ModelInfo,
    model: str,
    custom_llm_provider: str | None,
    usage: Usage,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    completion_window: str | None,
    generated_songs: int = 0,
) -> tuple[float, float] | None:
    """Rust's token cost on an override row, the generic rule whatever the provider. None leaves the call to the
    Python generic rule."""
    if not custom_llm_provider or completion_window is not None:
        return None
    return rust_token_kind_cost(
        "generic_tokens",
        model,
        custom_llm_provider,
        usage,
        service_tier,
        data_residency,
        vertex_location,
        row=dict(row),
        generated_songs=generated_songs,
    )


def _deployment_row_cost(
    row: ModelInfo,
    *,
    model: str,
    custom_llm_provider: str,
    usage: Usage,
    call_type: CallTypesLiteral,
    prompt_characters: int | None,
    completion_characters: int | None,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
) -> tuple[float, float] | None:
    """Price the call from the deployment's own row with the rule of its call type or provider.
    None sends the call on to the rules every override row gets."""
    decisions_priced: Final = (
        decisions_cost(model, custom_llm_provider, usage, None, None, service_tier, data_residency, row)
        if is_decisions_call_type(call_type)
        else None
    )
    if decisions_priced is not None:
        return decisions_priced
    match custom_llm_provider:
        case "vertex_ai" if call_type not in ("embedding", "aembedding"):
            return vertex_ai_pricing.cost_per_character(
                model=model,
                custom_llm_provider=custom_llm_provider,
                prompt_characters=prompt_characters,
                completion_characters=completion_characters,
                usage=usage,
                service_tier=service_tier,
                vertex_location=vertex_location,
                row=row,
            )
        case "perplexity":
            return _rust_deployment_row_token_cost(row, model, custom_llm_provider, usage) or (
                perplexity_pricing.cost_per_token(model=model, usage=usage, row=row)
            )
        case "xai":
            return _rust_deployment_row_token_cost(row, model, custom_llm_provider, usage) or (
                xai_pricing.cost_per_token(model=model, usage=usage, row=row)
            )
        case _:
            return None


def _rust_deployment_row_token_cost(
    row: ModelInfo, model: str, custom_llm_provider: str, usage: Usage
) -> tuple[float, float] | None:
    """Rust's cost on a deployment's own row with the provider's token rule. None leaves it to the Python rule."""
    reported: Final = (
        perplexity_pricing.reported_cost(usage)
        if custom_llm_provider == "perplexity"
        else xai_pricing.reported_cost(usage)
    )
    legacy_search_fee: Final[object] = row.get("search_queries_cost_per_query")
    if legacy_search_fee is None or custom_llm_provider != "perplexity":
        return rust_token_kind_cost("tokens", model, custom_llm_provider, usage, reported_cost=reported, row=dict(row))
    if not isinstance(legacy_search_fee, int | float) or isinstance(legacy_search_fee, bool):
        return None
    # the fee's older key, which the Python rule reads ahead of the per-context-size prices
    return rust_token_kind_cost(
        "tokens",
        model,
        custom_llm_provider,
        usage,
        reported_cost=reported,
        row={
            **{key: value for key, value in row.items() if key != "search_queries_cost_per_query"},
            "search_context_cost_per_query": {"search_context_size_low": legacy_search_fee},
        },
    )


def _without_repeated_provider_prefix(model: str, provider_prefix: str) -> str:
    """Router deployments may repeat the provider segment, as in "openai/openai/gpt-5.5". Keep one."""
    deduped: Final = re.sub(rf"^(?:{re.escape(provider_prefix)})+", lambda _: provider_prefix, model)
    # `re.sub` returns a plain str. A str Enum with nothing repeated stays itself, since an f-string formats it by name.
    return model if deduped == model else deduped


def _cost_map_key(model: str, custom_llm_provider: str | None, region_name: object) -> _CostMapKey:
    """
    Pick the `litellm.model_cost` key for the call, most specific first:

    1. "bedrock/ap-northeast-1/anthropic.claude-instant-v1", the provider, region, and model
    2. "openai/gpt-4", the provider and model
    3. "gpt-4", the model as passed
    4. "anthropic.claude-3" for "bedrock/anthropic.claude-3", the model without its first segment

    A caller that passes no provider gets no prefix joined on. The provider is then inferred from the model.
    """
    # A test double such as MagicMock answers every `startswith` with a truthy value, so only strings are deduped.
    model_is_str: Final = isinstance(model, str)

    if custom_llm_provider is None:
        _, inferred_provider = resolve_model_and_provider_for_metadata(model=model)
        return _resolved_cost_map_key(None, model, model, inferred_provider)

    prefix: Final = f"{custom_llm_provider}/"
    deduped: Final = _without_repeated_provider_prefix(model, prefix) if model_is_str else model
    has_prefix: Final = model_is_str and deduped.startswith(prefix)
    with_provider: Final = deduped if has_prefix else f"{custom_llm_provider}/{deduped}"
    with_region: Final = (
        f"{custom_llm_provider}/{region_name}/{deduped[len(prefix) :] if has_prefix else deduped}"
        if region_name is not None
        else None
    )
    return _resolved_cost_map_key(with_region, with_provider, deduped, custom_llm_provider)


def _resolved_cost_map_key(with_region: str | None, without_region: str, deduped: str, provider: str) -> _CostMapKey:
    model_cost: Final = litellm.model_cost
    with_provider: Final = with_region if with_region is not None and with_region in model_cost else without_region
    parts: Final = deduped.split("/", 1)
    provider_relative: Final = with_provider == f"{provider}/{deduped}" and with_provider in model_cost
    model_without_prefix: Final = deduped if len(parts) == 1 or provider_relative else parts[1]

    key: Final = next(
        (name for name in (with_provider, deduped, model_without_prefix) if name in model_cost),
        deduped,
    )
    return _CostMapKey(model=key, model_without_prefix=model_without_prefix, custom_llm_provider=provider)


def _rust_call_type_cost(call: _PricedCall) -> tuple[float, float] | None:
    """The call types Rust prices from a typed query. None leaves the call to its Python calculator."""
    match call.call_type:
        case "speech" | "aspeech":
            return rust_speech_cost(
                call.model_without_prefix,
                call.custom_llm_provider,
                call.usage,
                call.prompt_characters,
                call.service_tier,
                call.data_residency,
            )
        case "rerank" | "arerank":
            return rust_rerank_cost(call.model, call.custom_llm_provider, call.rerank_billed_units)
        case "ocr" | "aocr":
            return rust_ocr_cost(call.model, call.custom_llm_provider, call.response, call.custom_model_info)
        case "transcription" | "atranscription":
            return _rust_transcription_cost(call)
        case "retrieve_batch" | "aretrieve_batch":
            return rust_token_kind_cost(
                "batch_line",
                call.model,
                call.custom_llm_provider,
                call.usage,
                data_residency=call.data_residency,
                vertex_location=call.vertex_location,
            )
        case _:
            return None


def _rust_transcription_cost(call: _PricedCall) -> tuple[float, float] | None:
    pricing_provider: Final = transcription_pricing_provider(call.model_without_prefix, call.custom_llm_provider)
    row_key: Final = _row_key(call.model_without_prefix, pricing_provider)
    if row_key is None:
        return None
    addons: Final = [
        addon for addon in transcription_addon_pricing_models_of(call.response) if raw_cost_map_entry(addon) is not None
    ]
    reports_tokens: Final = transcription_reports_tokens(call.usage)
    uses_tokens: Final = transcription_uses_token_pricing(call.model_without_prefix, pricing_provider, call.usage)
    # a Bedrock row is named for its region, so the row is looked up here and named by its key. Tokens are priced on
    # the row the full model name finds, seconds on the one the name without its provider finds
    priced_model: Final = (
        (_row_key(call.model, pricing_provider) if uses_tokens else row_key)
        if call.custom_llm_provider == "bedrock"
        else call.model_without_prefix
    )
    if priced_model is None:
        return None
    if not uses_tokens and not all(_row_key(addon, pricing_provider) for addon in addons):
        # an add-on its provider has no row for is an unmapped model, which the fallback raises on
        return None
    return rust_transcription_cost(
        priced_model,
        pricing_provider,
        call.usage,
        reports_tokens,
        transcription_billed_duration(
            call.model_without_prefix, call.custom_llm_provider, call.audio_transcription_file_duration
        ),
        call.service_tier,
        call.data_residency,
        addons,
    )


def _row_key(model: str, custom_llm_provider: str | None) -> str | None:
    """The key of the row a model resolves to, None for an unmapped model."""
    try:
        return cached_get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider)["key"]
    except Exception:  # noqa: BLE001  # any failure to resolve the row means the model is unmapped
        return None


def _call_type_cost(call: _PricedCall) -> tuple[float, float] | None:
    """Price a call whose call type has its own calculator. None sends the call on to provider token pricing."""
    if is_decisions_call_type(call.call_type):
        rust_decision_cost: Final = _rust_decisions_cost(call)
        if rust_decision_cost is not None:
            return rust_decision_cost
        decision_cost: Final = decisions_cost(
            call.model,
            call.custom_llm_provider,
            call.usage,
            call.api_base,
            call.api_key,
            call.service_tier,
            call.data_residency,
        )
        if decision_cost is not None:
            return decision_cost

    rust_priced: Final = _rust_call_type_cost(call)
    if rust_priced is not None:
        return rust_priced

    match call.call_type:
        case "speech" | "aspeech":
            return unpriced_speech_cost(
                model=call.model,
                model_without_prefix=call.model_without_prefix,
                custom_llm_provider=call.custom_llm_provider,
                prompt_characters=call.prompt_characters,
                call_type=call.call_type,
            )
        case "rerank" | "arerank":
            return rerank_cost(
                model=call.model,
                custom_llm_provider=call.custom_llm_provider,
                billed_units=call.rerank_billed_units,
            )
        case "vector_store_search" | "avector_store_search":
            return vector_store_search_cost(
                model=call.model,
                custom_llm_provider=call.custom_llm_provider,
                response=cast(  # cast-ok: the call type determines the response shape
                    VectorStoreSearchResponse, call.response
                ),
            )
        case "ocr" | "aocr":
            return unpriced_ocr_cost(
                model=call.model,
                custom_llm_provider=call.custom_llm_provider,
                response=call.response,
                model_info=call.custom_model_info,
            )
        case "retrieve_batch" | "aretrieve_batch":
            return batch_cost_calculator(
                usage=call.usage,
                model=call.model,
                custom_llm_provider=call.custom_llm_provider,
                data_residency=call.data_residency,
                vertex_location=call.vertex_location,
            )
        case "transcription" | "atranscription":
            return unpriced_transcription_cost(
                model_without_prefix=call.model_without_prefix,
                custom_llm_provider=call.custom_llm_provider,
                response=call.response,
            )
        case "search" | "asearch":
            return search_provider_cost_per_query(
                model=call.model,
                custom_llm_provider=call.custom_llm_provider,
                number_of_queries=call.number_of_queries or 1,
                optional_params=(getattr(call.response, "_hidden_params", None) if call.response else None),
                search_response=call.response,
            )
        case _:
            return None


def _reads_a_fact_rust_is_not_handed(call: _PricedCall) -> bool:
    """A Bedrock call priced on a row its caller resolved, and an Azure AI call that owes the Model Router fee."""
    match call.custom_llm_provider:
        case "bedrock":
            return call.bedrock_model_info is not None
        case "azure_ai":
            return (
                is_azure_model_router(call.model)
                or azure_ai_pricing.is_router_fee_entry(call.model)
                or (call.request_model is not None and is_azure_model_router(call.request_model))
            )
        case _:
            return False


def _rust_provider_cost(call: _PricedCall) -> tuple[float, float] | None:
    """The token rule Rust ports for the call's provider. None leaves the call to the provider's Python rule."""
    if (
        _reads_a_fact_rust_is_not_handed(call)
        or call.completion_window is not None
        or _reads_a_price_rust_has_no_meter_for(call)
    ):
        return None
    return rust_token_kind_cost(
        "tokens",
        call.model,
        call.custom_llm_provider,
        call.usage,
        call.service_tier,
        call.data_residency,
        call.vertex_location,
        _reported_cost(call),
        generated_songs=gemini_pricing.generated_songs(call.response) if call.custom_llm_provider == "gemini" else 0,
    )


def _rust_decisions_cost(call: _PricedCall) -> tuple[float, float] | None:
    """A decisions call on the row's decisions prices, or as the token call it otherwise is."""
    if (
        _reads_a_fact_rust_is_not_handed(call)
        or call.completion_window is not None
        or _reads_a_price_rust_has_no_meter_for(call)
    ):
        return None
    return rust_token_kind_cost(
        "decisions",
        call.model,
        call.custom_llm_provider,
        call.usage,
        call.service_tier,
        call.data_residency,
        call.vertex_location,
        _reported_cost(call),
    )


def _reads_a_price_rust_has_no_meter_for(call: _PricedCall) -> bool:
    """A Perplexity row that sets the legacy ``search_queries_cost_per_query``, which the Rust catalog does not lower."""
    if call.custom_llm_provider != "perplexity":
        return False
    return any(
        (litellm.model_cost.get(name) or {}).get("search_queries_cost_per_query") is not None  # pyright: ignore[reportUnknownMemberType]  # model cost map is dynamically loaded
        for name in (call.model, f"perplexity/{call.model}")
    )


def _reported_cost(call: _PricedCall) -> float | None:
    """The cost the provider stated on the usage, for the two providers whose rule bills it."""
    match call.custom_llm_provider:
        case "perplexity":
            return perplexity_pricing.reported_cost(call.usage)
        case "xai":
            return xai_pricing.reported_cost(call.usage)
        case _:
            return None


def _provider_cost(call: _PricedCall) -> tuple[float, float]:
    """Price a token call with its provider's rule, or with the generic cost map rule when the provider has none."""
    model: Final = call.model
    usage: Final = call.usage
    service_tier: Final = call.service_tier
    match call.custom_llm_provider:
        case "vertex_ai":
            return _vertex_ai_cost(call)
        case provider if provider in FIRST_PARTY_ANTHROPIC_API_PROVIDERS:
            return anthropic_pricing.cost_per_token(
                model=model, usage=usage, service_tier=service_tier, custom_llm_provider=provider
            )
        case "bedrock":
            return _bedrock_cost(call)
        case "openai":
            return generic_cost_per_token(
                model=model,
                usage=usage,
                custom_llm_provider="openai",
                service_tier=service_tier,
                data_residency=call.data_residency,
                completion_window=call.completion_window,
            )
        case "databricks":
            return databricks_pricing.cost_per_token(model=model, usage=usage, service_tier=service_tier)
        case "fireworks_ai":
            return fireworks_ai_pricing.cost_per_token(model=model, usage=usage)
        case "azure":
            return generic_cost_per_token(
                model=model, usage=usage, custom_llm_provider="azure", service_tier=service_tier
            )
        case "gemini":
            return generic_cost_per_token(
                model=model, usage=usage, custom_llm_provider="gemini", service_tier=service_tier
            )
        case "deepseek" | "tencent" as provider:
            return generic_cost_per_token(model=model, usage=usage, custom_llm_provider=provider)
        case "perplexity":
            return perplexity_pricing.cost_per_token(model=model, usage=usage)
        case "xai":
            return xai_pricing.cost_per_token(model=model, usage=usage)
        case "lemonade":
            # a local, self-hosted server: a call Rust did not price costs nothing, on any model name
            return 0.0, 0.0
        case "dashscope" | "qwencloud" | "qwen_ai_platform":
            return dashscope_pricing.cost_per_token(
                model=model, usage=usage, custom_llm_provider=call.custom_llm_provider
            )
        case "azure_ai":
            return azure_ai_pricing.cost_per_token(
                model=model,
                usage=usage,
                response_time_ms=call.response_time_ms,
                request_model=call.request_model,
                service_tier=service_tier,
            )
        case _:
            return _cost_map_row_cost(call)


def _vertex_ai_cost(call: _PricedCall) -> tuple[float, float]:
    match vertex_ai_pricing.cost_router(
        model=call.model_without_prefix,
        custom_llm_provider=call.custom_llm_provider,
        call_type=call.call_type,
    ):
        case "cost_per_character":
            return vertex_ai_pricing.cost_per_character(
                model=call.model_without_prefix,
                custom_llm_provider=call.custom_llm_provider,
                prompt_characters=call.prompt_characters,
                completion_characters=call.completion_characters,
                usage=call.usage,
                service_tier=call.service_tier,
                vertex_location=call.vertex_location,
            )
        case "cost_per_token":
            return vertex_ai_pricing.cost_per_token(
                model=call.model_without_prefix,
                custom_llm_provider=call.custom_llm_provider,
                usage=call.usage,
                service_tier=call.service_tier,
                vertex_location=call.vertex_location,
            )


def _bedrock_cost(call: _PricedCall) -> tuple[float, float]:
    row: Final = call.bedrock_model_info or _bedrock_pricing_info(call.model, None, "bedrock", False)
    if row is None:
        return bedrock_pricing.cost_per_token(model=call.model, usage=call.usage, service_tier=call.service_tier)
    return generic_cost_per_token(
        model=call.model,
        usage=call.usage,
        custom_llm_provider="bedrock",
        service_tier=call.service_tier,
        model_info=row,
    )


def _cost_map_row_cost(call: _PricedCall) -> tuple[float, float]:
    row: Final = cached_model_info_for_call(call.model, call.custom_llm_provider, call.api_base, call.api_key)
    if _has_token_or_tiered_pricing(row):
        return generic_cost_per_token(
            model=call.model,
            usage=call.usage,
            custom_llm_provider=call.custom_llm_provider,
            service_tier=call.service_tier,
            data_residency=call.data_residency,
        )
    verbose_logger.debug("No per-token, tiered, or per-second pricing for model=%s; cost is 0", call.model)
    return 0.0, 0.0
