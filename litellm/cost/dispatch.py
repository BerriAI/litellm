from typing import Final, cast  # noqa: TID251  # the call type determines the vector store response shape

import litellm
from litellm import verbose_logger
from litellm.cost.batch.calculator import batch_cost_calculator
from litellm.cost.decisions.calculator import decisions_cost
from litellm.cost.ocr.calculator import OCRPricing, ocr_cost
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
from litellm.cost.shared.model_resolution import raw_cost_map_entry
from litellm.cost.shared.utils import (
    billed_input_token_minimum,
    deployment_billed_input_token_minimum,
    generic_cost_per_token,
)
from litellm.cost.speech.calculator import speech_cost
from litellm.cost.transcription.calculator import calculate_transcription_cost
from litellm.cost.vector_store_search.calculator import vector_store_search_cost
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import CallTypesLiteral, ModelInfo, PromptTokensDetailsWrapper, Usage
from litellm.types.vector_stores import VectorStoreSearchResponse
from litellm.utils import CallTypes, CostPerToken, cached_model_info_for_call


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
        call_type: Optional[str]: the call type

    Returns:
        tuple: A tuple containing the cost in USD dollars for prompt tokens and completion tokens, respectively.
    """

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

    billed_prompt_tokens: Final = (
        max(
            _normalized_prompt_tokens,
            _custom_rate_input_minimum(
                custom_cost_per_token, requested_model_info_override, model, custom_llm_provider
            ),
        )
        if custom_cost_per_token is not None and _normalized_prompt_tokens > 0
        else _normalized_prompt_tokens
    )
    response_cost: Final = _cost_per_token_custom_pricing_helper(
        prompt_tokens=billed_prompt_tokens,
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
        if call_type in _RERANK_CALL_TYPES:
            return rerank_cost(
                model=model,
                custom_llm_provider=custom_llm_provider,
                billed_units=rerank_billed_units,
                model_info=requested_model_info_override,
            )
        character_price: Final = requested_model_info_override.get("input_cost_per_character")
        if call_type in _SPEECH_CALL_TYPES and character_price is not None:
            return (prompt_characters or 0) * character_price, 0.0
        per_second: Final = _per_second_pricing_cost_from_info(
            requested_model_info_override,
            response_time_ms,
            audio_transcription_file_duration,
            bills_audio_seconds=call_type in _TRANSCRIPTION_CALL_TYPES,
        )
        if per_second is not None:
            return per_second
        if custom_llm_provider == "anthropic":
            from litellm.cost.chat.providers.anthropic import cost_per_token as anthropic_cost_per_token

            return anthropic_cost_per_token(
                model=model, usage=usage_block, service_tier=service_tier, model_info=requested_model_info_override
            )
        return generic_cost_per_token(
            model=model,
            usage=usage_block,
            custom_llm_provider=custom_llm_provider or "",
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
            model_info=requested_model_info_override,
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

    if is_decisions_call_type(call_type):
        decision_cost: Final = decisions_cost(
            model, custom_llm_provider, usage_block, api_base, api_key, service_tier, data_residency
        )
        if decision_cost is not None:
            return decision_cost
    if call_type == "speech" or call_type == "aspeech":
        return speech_cost(
            model=model,
            model_without_prefix=model_without_prefix,
            custom_llm_provider=custom_llm_provider,
            usage_block=usage_block,
            prompt_characters=prompt_characters,
            completion_characters=completion_characters,
            service_tier=service_tier,
            data_residency=data_residency,
            call_type=call_type,
        )
    elif call_type == "arerank" or call_type == "rerank":
        return rerank_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            billed_units=rerank_billed_units,
        )
    elif call_type == "avector_store_search" or call_type == "vector_store_search":
        return vector_store_search_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            response=cast(VectorStoreSearchResponse, response),  # cast-ok: the call type determines the response shape
        )
    elif call_type == "ocr" or call_type == "aocr":
        return ocr_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            response=response,
            model_info=custom_model_info,
        )
    elif (
        call_type == "aretrieve_batch"
        or call_type == "retrieve_batch"
        or call_type == CallTypes.aretrieve_batch
        or call_type == CallTypes.retrieve_batch
    ):
        return batch_cost_calculator(
            usage=usage_block,
            model=model,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
            vertex_location=vertex_location,
        )
    elif call_type == "atranscription" or call_type == "transcription":
        return calculate_transcription_cost(
            model=model,
            model_without_prefix=model_without_prefix,
            custom_llm_provider=custom_llm_provider,
            usage_block=usage_block,
            service_tier=service_tier,
            data_residency=data_residency,
            response=response,
            audio_transcription_file_duration=audio_transcription_file_duration,
        )
    elif call_type == "search" or call_type == "asearch":
        return search_provider_cost_per_query(
            model=model,
            custom_llm_provider=custom_llm_provider,
            number_of_queries=number_of_queries or 1,
            optional_params=(getattr(response, "_hidden_params", None) if response else None),
            search_response=response if isinstance(response, SearchResponse) else None,
        )
    elif (
        per_second_cost := _per_second_pricing_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            response_time_ms=response_time_ms,
            audio_seconds=audio_transcription_file_duration,
            api_base=api_base,
            api_key=api_key,
        )
    ) is not None:
        return per_second_cost
    elif custom_llm_provider == "vertex_ai":
        from litellm.cost.chat.providers.vertex_ai import cost_per_character as google_cost_per_character
        from litellm.cost.chat.providers.vertex_ai import cost_per_token as google_cost_per_token
        from litellm.cost.chat.providers.vertex_ai import cost_router as google_cost_router

        cost_router: Final = google_cost_router(
            model=model_without_prefix,
            custom_llm_provider=custom_llm_provider,
            call_type=call_type,
        )
        if cost_router == "cost_per_character":
            return google_cost_per_character(
                model=model_without_prefix,
                custom_llm_provider=custom_llm_provider,
                prompt_characters=prompt_characters,
                completion_characters=completion_characters,
                usage=usage_block,
                service_tier=service_tier,
                vertex_location=vertex_location,
            )
        elif cost_router == "cost_per_token":
            return google_cost_per_token(
                model=model_without_prefix,
                custom_llm_provider=custom_llm_provider,
                usage=usage_block,
                service_tier=service_tier,
                vertex_location=vertex_location,
            )
    elif custom_llm_provider == "anthropic":
        from litellm.cost.chat.providers.anthropic import cost_per_token as anthropic_cost_per_token

        return anthropic_cost_per_token(model=model, usage=usage_block, service_tier=service_tier)
    elif custom_llm_provider == "bedrock":
        resolved_bedrock_info: Final = bedrock_model_info or _bedrock_pricing_info(model, None, "bedrock", False)
        if resolved_bedrock_info is not None:
            return generic_cost_per_token(
                model=model,
                usage=usage_block,
                custom_llm_provider="bedrock",
                service_tier=service_tier,
                model_info=resolved_bedrock_info,
            )
        from litellm.cost.chat.providers.bedrock import cost_per_token as bedrock_cost_per_token

        return bedrock_cost_per_token(model=model, usage=usage_block, service_tier=service_tier)
    elif custom_llm_provider == "openai":
        from litellm.cost.chat.providers.openai import cost_per_token as openai_cost_per_token

        return openai_cost_per_token(
            model=model,
            usage=usage_block,
            service_tier=service_tier,
            data_residency=data_residency,
        )
    elif custom_llm_provider == "databricks":
        from litellm.cost.chat.providers.databricks import cost_per_token as databricks_cost_per_token

        return databricks_cost_per_token(model=model, usage=usage_block, service_tier=service_tier)
    elif custom_llm_provider == "fireworks_ai":
        from litellm.cost.chat.providers.fireworks_ai import cost_per_token as fireworks_ai_cost_per_token

        return fireworks_ai_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "azure":
        from litellm.cost.chat.providers.azure import cost_per_token as azure_openai_cost_per_token

        return azure_openai_cost_per_token(
            model=model,
            usage=usage_block,
            response_time_ms=response_time_ms,
            service_tier=service_tier,
        )
    elif custom_llm_provider == "gemini":
        from litellm.cost.chat.providers.gemini import cost_per_token as gemini_cost_per_token

        return gemini_cost_per_token(model=model, usage=usage_block, service_tier=service_tier)
    elif custom_llm_provider == "deepseek":
        from litellm.cost.chat.providers.deepseek import cost_per_token as deepseek_cost_per_token

        return deepseek_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "tencent":
        from litellm.cost.chat.providers.tencent import cost_per_token as tencent_cost_per_token

        return tencent_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "perplexity":
        from litellm.cost.chat.providers.perplexity import cost_per_token as perplexity_cost_per_token

        return perplexity_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "xai":
        from litellm.cost.chat.providers.xai import cost_per_token as xai_cost_per_token

        return xai_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "lemonade":
        from litellm.cost.chat.providers.lemonade import cost_per_token as lemonade_cost_per_token

        return lemonade_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider in ("dashscope", "qwencloud", "qwen_ai_platform"):
        from litellm.cost.chat.providers.dashscope import (
            cost_per_token as dashscope_cost_per_token,
        )

        return dashscope_cost_per_token(model=model, usage=usage_block, custom_llm_provider=custom_llm_provider)
    elif custom_llm_provider == "azure_ai":
        from litellm.cost.chat.providers.azure_ai import cost_per_token as azure_ai_cost_per_token

        return azure_ai_cost_per_token(
            model=model,
            usage=usage_block,
            response_time_ms=response_time_ms,
            request_model=request_model,
            service_tier=service_tier,
        )
    else:
        model_info: Final = cached_model_info_for_call(model, custom_llm_provider, api_base, api_key)
        if _has_token_or_tiered_pricing(model_info):
            return generic_cost_per_token(
                model=model,
                usage=usage_block,
                custom_llm_provider=custom_llm_provider,
                service_tier=service_tier,
                data_residency=data_residency,
            )
        verbose_logger.debug("No per-token, tiered, or per-second pricing for model=%s; cost is 0", model)
        return 0.0, 0.0


def _custom_rate_input_minimum(
    custom_cost_per_token: CostPerToken,
    requested_model_info: ModelInfo | None,
    model: str,
    custom_llm_provider: str | None,
) -> int:
    configured_minimum: Final = custom_cost_per_token.get("min_billed_input_tokens")
    if configured_minimum is not None:
        return configured_minimum
    deployment_minimum: Final = (
        None if requested_model_info is None else deployment_billed_input_token_minimum(requested_model_info)
    )
    if deployment_minimum is not None:
        return deployment_minimum
    cost_entry: Final = raw_cost_map_entry(model) or raw_cost_map_entry(f"{custom_llm_provider}/{model}") or {}
    return billed_input_token_minimum(cost_entry)
