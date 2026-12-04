from dataclasses import dataclass
from typing import Final

import litellm
from litellm.cost.chat.overrides import override_token_cost
from litellm.cost.ocr.calculator import OCRPricing
from litellm.cost.shared.custom_pricing import (
    cost_per_token_custom_pricing_helper as _cost_per_token_custom_pricing_helper,
)
from litellm.cost.shared.duration import per_second_pricing_cost_from_info as _per_second_pricing_cost_from_info
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import CallTypesLiteral, ModelInfo, PromptTokensDetailsWrapper, Usage
from litellm.utils import CostPerToken


@dataclass(frozen=True, slots=True)
class CostRequest:
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    response_time_ms: float | None = 0.0
    custom_llm_provider: str | None = None
    region_name: object = None
    prompt_characters: int | None = None
    completion_characters: int | None = None
    cache_creation_input_tokens: int | None = 0
    cache_read_input_tokens: int | None = 0
    custom_cost_per_token: CostPerToken | None = None
    custom_cost_per_second: float | None = None
    requested_model_info_override: ModelInfo | None = None
    number_of_queries: int | None = None
    usage_object: Usage | None = None
    rerank_billed_units: RerankBilledUnits | None = None
    call_type: CallTypesLiteral = "completion"
    audio_transcription_file_duration: float = 0.0
    service_tier: str | None = None
    data_residency: str | None = None
    vertex_location: str | None = None
    response: object | None = None
    request_model: str | None = None
    custom_model_info: OCRPricing | None = None
    bedrock_model_info: ModelInfo | None = None
    api_base: str | None = None
    api_key: str | None = None


@dataclass(frozen=True, slots=True)
class PreparedCostRequest:
    request: CostRequest
    model: str
    provider_model: str
    custom_llm_provider: str
    usage: Usage


def prepare_cost_request(request: CostRequest) -> PreparedCostRequest | tuple[float, float]:
    model = request.model
    prompt_tokens: Final = request.prompt_tokens
    completion_tokens: Final = request.completion_tokens
    response_time_ms: Final = request.response_time_ms
    custom_llm_provider = request.custom_llm_provider
    region_name: Final = request.region_name
    cache_creation_input_tokens: Final = request.cache_creation_input_tokens
    cache_read_input_tokens: Final = request.cache_read_input_tokens
    custom_cost_per_token: Final = request.custom_cost_per_token
    custom_cost_per_second: Final = request.custom_cost_per_second
    requested_model_info_override: Final = request.requested_model_info_override
    usage_object: Final = request.usage_object
    audio_transcription_file_duration: Final = request.audio_transcription_file_duration
    service_tier: Final = request.service_tier
    data_residency: Final = request.data_residency
    vertex_location: Final = request.vertex_location
    if model is None:
        raise Exception("Invalid arg. Model cannot be none.")

    # `model` is normally a string, but callers that mock the transport can pass
    # non-string objects. Only run the string-based dedup/prefix-join when it is
    # actually a string — e.g. a MagicMock's `.startswith()` is always truthy and
    # its slices return new mocks, which would spin the dedup loop forever.
    model_is_str: Final = isinstance(model, str)

    ## RECONSTRUCT USAGE BLOCK ##
    if usage_object is not None:
        usage_block = usage_object
    else:
        usage_block = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
        )

    ## CUSTOM PRICING ##
    # Normalize cache token counts across providers:
    #   - OpenAI-compatible: usage.prompt_tokens_details.cached_tokens
    #     (prompt_tokens already INCLUDES cached_tokens)
    #   - Anthropic: usage.cache_read_input_tokens / cache_creation_input_tokens
    #     (prompt_tokens does NOT include these — adjust before calling helper)
    _cache_read_tokens: float = 0
    _cache_creation_tokens: float = 0
    _is_anthropic_style = False

    if usage_object is not None:
        _pt_details: Final[PromptTokensDetailsWrapper | None] = getattr(usage_object, "prompt_tokens_details", None)
        if _pt_details is not None:
            _cache_read_tokens = float(getattr(_pt_details, "cached_tokens", 0) or 0)
            # OpenAI-compatible providers report cache-write tokens under
            # either `cache_write_tokens` (kimi-k2) or `cache_creation_tokens`.
            # Mirror db_spend_update_writer to stay symmetric.
            _cache_creation_tokens = float(
                getattr(_pt_details, "cache_write_tokens", 0) or getattr(_pt_details, "cache_creation_tokens", 0) or 0
            )

        _anthropic_read: Final[int | None] = getattr(usage_object, "cache_read_input_tokens", None)
        _anthropic_create: Final[int | None] = getattr(usage_object, "cache_creation_input_tokens", None)
        if _anthropic_read is not None or _anthropic_create is not None:
            _is_anthropic_style = True
            if _anthropic_read is not None:
                _cache_read_tokens = float(_anthropic_read)
            if _anthropic_create is not None:
                _cache_creation_tokens = float(_anthropic_create)

    if not _cache_read_tokens and cache_read_input_tokens:
        _cache_read_tokens = float(cache_read_input_tokens)
        _is_anthropic_style = True
    if not _cache_creation_tokens and cache_creation_input_tokens:
        _cache_creation_tokens = float(cache_creation_input_tokens)
        _is_anthropic_style = True

    # Anthropic reports prompt_tokens as input_tokens (excluding cache tokens).
    # Adjust so the helper's "prompt_tokens includes cache tokens" invariant holds.
    copilot_chat_usage: Final = usage_object is not None and (
        custom_llm_provider == "github_copilot"
        or (custom_llm_provider is None and model_is_str and model.startswith("github_copilot/"))
    )
    _normalized_prompt_tokens: Final = float(prompt_tokens) + (
        _cache_read_tokens + _cache_creation_tokens if _is_anthropic_style and not copilot_chat_usage else 0
    )

    response_cost: Final = _cost_per_token_custom_pricing_helper(
        prompt_tokens=_normalized_prompt_tokens,
        completion_tokens=completion_tokens,
        response_time_ms=response_time_ms,
        cached_tokens=_cache_read_tokens,
        cache_creation_tokens=_cache_creation_tokens,
        custom_cost_per_second=custom_cost_per_second,
        custom_cost_per_token=custom_cost_per_token,
    )

    if response_cost is not None:
        return response_cost[0], response_cost[1]

    if requested_model_info_override is not None:
        per_second: Final = _per_second_pricing_cost_from_info(
            requested_model_info_override, response_time_ms, audio_transcription_file_duration
        )
        if per_second is not None:
            return per_second
        return override_token_cost(
            model,
            usage_block,
            custom_llm_provider,
            requested_model_info_override,
            service_tier,
            data_residency,
            vertex_location,
        )

    model_cost_ref: Final = litellm.model_cost
    # Only callers that explicitly pass `custom_llm_provider` get the
    # dedup/prefix-join treatment. When provider is omitted, preserve legacy
    # behavior: `model_with_provider` stays equal to the raw `model` string
    # (provider is detected below for downstream use only).
    caller_supplied_provider: Final = custom_llm_provider is not None

    # Router/proxy deployments may repeat the provider segment (e.g. model_name
    # "openai/openai/gpt-5.5"). Strip duplicated `{provider}/` chains before joining.
    if caller_supplied_provider and model_is_str:
        _dup_prefix: Final = f"{custom_llm_provider}/"
        while model.startswith(_dup_prefix):
            _remainder = model[len(_dup_prefix) :]
            if _remainder.startswith(_dup_prefix):
                model = _remainder
            else:
                break

    model_with_provider = model
    if caller_supplied_provider:
        _prov_prefix: Final = f"{custom_llm_provider}/"
        if model_is_str and model.startswith(_prov_prefix):
            model_with_provider = model
        else:
            model_with_provider = f"{custom_llm_provider}/{model}"
        if region_name is not None:
            bare_model: Final = model[len(_prov_prefix) :] if model_is_str and model.startswith(_prov_prefix) else model
            model_with_provider_and_region: Final = f"{custom_llm_provider}/{region_name}/{bare_model}"
            if model_with_provider_and_region in model_cost_ref:  # use region based pricing, if it's available
                model_with_provider = model_with_provider_and_region
    else:
        _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model)

    assert custom_llm_provider is not None  # caller-supplied or get_llm_provider

    model_parts: Final = model.split("/", 1)
    model_is_provider_relative: Final = (
        model_with_provider == f"{custom_llm_provider}/{model}" and model_with_provider in model_cost_ref
    )
    model_without_prefix: Final = model if len(model_parts) == 1 or model_is_provider_relative else model_parts[1]
    """
    Code block that formats model to lookup in litellm.model_cost
    Option1. model = "bedrock/ap-northeast-1/anthropic.claude-instant-v1". This is the most accurate since it is region based. Should always be option 1
    Option2. model = "openai/gpt-4"       - model = provider/model
    Option3. model = "anthropic.claude-3" - model = model
    """
    if model_with_provider in model_cost_ref:  # Option 2. use model with provider, model = "openai/gpt-4"
        model = model_with_provider
    elif model in model_cost_ref:  # Option 1. use model passed, model="gpt-4"
        model = model
    elif (
        model_without_prefix in model_cost_ref
    ):  # Option 3. if user passed model="bedrock/anthropic.claude-3", use model="anthropic.claude-3"
        model = model_without_prefix

    return PreparedCostRequest(request, model, model_without_prefix, custom_llm_provider, usage_block)
