"""The call types the Rust cost core prices from a typed query: each builder turns the facts ``cost_per_token``
resolved into the query document of its kind. ``None`` means Rust leaves the call to the Python calculator."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final

import litellm
from litellm.constants import (
    AZURE_COMPUTER_USE_INPUT_COST_PER_1K_TOKENS,
    AZURE_COMPUTER_USE_OUTPUT_COST_PER_1K_TOKENS,
    AZURE_FILE_SEARCH_COST_PER_GB_PER_DAY,
    AZURE_VECTOR_STORE_COST_PER_GB_PER_DAY,
    OPENAI_FILE_SEARCH_COST_PER_1K_CALLS,
)
from litellm.cost.shared.billed_usage import billed_usage
from litellm.cost.shared.pricing_bridge import billed_at
from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs
from litellm.llms.base_llm.ocr.transformation import OCRResponse, OCRUsageInfo
from litellm.rust_bridge._rust import RustReceipt
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import CompletionTokensDetailsWrapper, PromptTokensDetailsWrapper, Usage


def _header(
    model: str,
    provider: str,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    completion_window: str | None = None,
) -> Mapping[str, object]:
    return {
        "candidates": [{"model": model, "provider": provider}],
        "source": {"from": "catalog"},
        # a caller can put anything in these request fields; one that is not text selects no tier, region or location
        "basis": {
            "service_tier": service_tier if isinstance(service_tier, str) else None,
            "data_residency": data_residency if isinstance(data_residency, str) else None,
            "vertex_location": vertex_location if isinstance(vertex_location, str) else None,
            "completion_window": completion_window if isinstance(completion_window, str) else None,
            "at": billed_at(None),
        },
        "adjustments": {"policy": "none"},
    }


_PER_CALL_ROW: Final = "per_call"


def _priced_by_row(header: Mapping[str, object]) -> Mapping[str, object]:
    """``header`` priced by the one row the caller passes for this call, instead of by the cost map."""
    return {**header, "source": {"from": "row", "row": {"key": _PER_CALL_ROW, "provenance": "per_call"}}}


def price_query(
    kind: str, header: Mapping[str, object], facts: Mapping[str, object], row: Mapping[str, object] | None = None
) -> RustReceipt | None:
    """The Rust cost core's receipt for a query. ``row`` is a price row the caller resolved for this call alone."""
    try:
        if row is not None:
            return model_cost_inputs.price_query(
                {"kind": kind, **_priced_by_row(header), **facts}, [(_PER_CALL_ROW, row)]
            )
        return model_cost_inputs.price_query({"kind": kind, **header, **facts})
    except (ValueError, TypeError):
        # facts the typed query cannot hold, such as a negative count, are priced by the Python calculator
        return None


def _split(receipt: RustReceipt | None) -> tuple[float, float] | None:
    return None if receipt is None else (receipt.prompt_cost, receipt.completion_cost)


def rust_rerank_cost(
    model: str,
    custom_llm_provider: str,
    billed_units: RerankBilledUnits | None,
    row: Mapping[str, object] | None = None,
) -> tuple[float, float] | None:
    return _split(price_query("rerank", _header(model, custom_llm_provider), {"billed_units": billed_units}, row))


def rust_speech_cost(
    model: str,
    custom_llm_provider: str,
    usage: Usage,
    prompt_characters: int | None,
    service_tier: str | None,
    data_residency: str | None,
    row: Mapping[str, object] | None = None,
) -> tuple[float, float] | None:
    return _split(
        price_query(
            "speech",
            _header(model, custom_llm_provider, service_tier, data_residency),
            # True counts as one character, and a negative count bills nothing
            {
                "prompt_characters": None if prompt_characters is None else max(int(prompt_characters), 0),
                "usage": billed_usage(usage),
            },
            row,
        )
    )


_OCR_ROW_RATE_KEYS: Final = (
    "ocr_cost_per_page",
    "ocr_cost_per_credit",
    "annotation_cost_per_page",
    "ocr_cost_per_page_batches",
    "annotation_cost_per_page_batches",
)


def _ocr_deployment_rates(custom_model_info: Mapping[str, object] | None) -> Mapping[str, int | float]:
    """The OCR rates of a deployment's own row, the only fields the Python calculator reads off it."""
    return {
        key: _billable(rate)
        for key in _OCR_ROW_RATE_KEYS
        if isinstance(rate := (custom_model_info or {}).get(key), int | float)
    }


def _billable(number: float) -> float:
    """A rate or count as the typed query bills it: nothing for one below zero or one that is not a number."""
    return max(float(number), 0.0) if math.isfinite(number) else 0.0


def _rust_ocr_usage_cost(
    model: str,
    custom_llm_provider: str,
    usage_info: OCRUsageInfo,
    custom_model_info: Mapping[str, object] | None,
    *,
    batch: bool,
) -> tuple[float, float] | None:
    row: Final = _ocr_deployment_rates(custom_model_info)
    credits: Final[object] = None if batch else getattr(usage_info, "credits", None)
    return _split(
        price_query(
            "ocr",
            _header(model, custom_llm_provider),
            {
                "pages_processed": None if usage_info.pages_processed is None else max(usage_info.pages_processed, 0),
                "annotation_pages": max(usage_info.pages_processed_annotation or 0, 0),
                "credits": _billable(credits) if isinstance(credits, int | float) else None,
                "batch": batch,
            },
            row or None,
        )
    )


def rust_ocr_cost(
    model: str, custom_llm_provider: str, response: object, custom_model_info: Mapping[str, object] | None
) -> tuple[float, float] | None:
    if not isinstance(response, OCRResponse) or response.usage_info is None:
        return None
    return _rust_ocr_usage_cost(model, custom_llm_provider, response.usage_info, custom_model_info, batch=False)


def rust_ocr_batch_cost(
    model: str, custom_llm_provider: str | None, usage_info: OCRUsageInfo, model_info: Mapping[str, object] | None
) -> tuple[float, float] | None:
    if custom_llm_provider is None:
        return None
    return _rust_ocr_usage_cost(model, custom_llm_provider, usage_info, model_info, batch=True)


def rust_transcription_cost(
    model: str,
    pricing_provider: str | None,
    usage: Usage,
    reports_tokens: bool,
    billed_duration: float,
    service_tier: str | None,
    data_residency: str | None,
    addons: Sequence[str] = (),
) -> tuple[float, float] | None:
    if pricing_provider is None:
        return None
    return _split(
        price_query(
            "transcription",
            _header(model, pricing_provider, service_tier, data_residency),
            {
                # a length below zero bills nothing
                "duration": _billable(billed_duration),
                "reports_tokens": reports_tokens,
                "usage": billed_usage(usage),
                "addons": [{"model": addon, "provider": pricing_provider} for addon in addons],
            },
        )
    )


def rust_resolved_search_cost(
    model: str,
    custom_llm_provider: str | None,
    number_of_queries: int,
    cost_per_query: object,
    tiers: Sequence[Mapping[str, object]] = (),
    requested_results: float = 0.0,
    surcharges: Sequence[tuple[int, float]] = (),
) -> tuple[float, float] | None:
    """A search billed at the query prices of the row the caller resolved: ``tiers`` is the row's
    ``tiered_pricing`` as written, read at ``requested_results``, and ``cost_per_query`` the flat price of a row
    with no tiers. A deployment's own ``input_cost_per_query`` is such a flat price. ``surcharges`` are the unit
    counts the request bills on top of its queries, each with its price."""
    return _split(
        price_query(
            "search",
            _header(model, custom_llm_provider or ""),
            {
                "queries": max(int(number_of_queries), 0),
                "resolved": {
                    "cost_per_query": cost_per_query or 0.0,
                    "tiers": list(tiers),
                    "requested_results": float(requested_results),
                    "surcharges": [{"units": units, "cost_per_unit": price} for units, price in surcharges],
                },
            },
        )
    )


def rust_parallel_ai_search_cost(
    mode: str, searches: int, additional_results: int, additional_result_price: float
) -> tuple[float, float] | None:
    """Parallel AI's search cost: its searches at the price of the row its mode names, and each result past the
    included ones at ``additional_result_price``."""
    return _split(
        price_query(
            "search",
            _header("parallel_ai/search", "parallel_ai"),
            {
                "queries": searches,
                "additional_results": additional_results,
                "mode": mode,
                "additional_result_default": additional_result_price,
            },
        )
    )


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _provider_usage_facts(custom_llm_provider: str, usage: Usage) -> Mapping[str, object]:
    """The usage fields only one provider's rule reads: xAI's total, Perplexity's citation tokens and searches."""
    match custom_llm_provider:
        case "xai":
            return {"total_tokens": _count(usage.total_tokens), "completion_tokens": _count(usage.completion_tokens)}
        case "dashscope" | "qwencloud" | "qwen_ai_platform":
            return {"completion_tokens": _count(usage.completion_tokens)}
        case "perplexity":
            searches: Final = _count(getattr(usage.prompt_tokens_details, "web_search_requests", None))
            return {
                "completion_tokens": _count(usage.completion_tokens),
                "citation": _count(getattr(usage, "citation_tokens", None)),
                "web_search": {"requests": searches} if searches > 0 else None,
            }
        case (
            "bedrock"
            | "bedrock_converse"
            | "bedrock_mantle"
            | "vertex_ai"
            | "azure_ai"
            | "azure"
            | "anthropic"
            | "anthropic_google_cloud"
            | "claude_platform_on_aws"
        ):
            speed: Final[object] = getattr(usage, "speed", None)
            geo: Final[object] = getattr(usage, "inference_geo", None)
            return {
                "speed": "fast" if speed == "fast" else None,
                "inference_geo": geo if isinstance(geo, str) else None,
            }
        case _:
            return {}


def _batch_output(usage: Usage) -> Mapping[str, object]:
    """A batch line bills its image output tokens, capped at the completion, and every other completion token as
    text."""
    completion: Final = _count(usage.completion_tokens)
    image: Final = min(_count(getattr(usage.completion_tokens_details, "image_tokens", None)), completion)
    return {"output": {"text": completion - image, "audio": 0, "image": image, "video": 0}, "reasoning": 0}


def _azure_deployment_names() -> Mapping[str, str]:
    """The Azure deployment names ``get_model_info`` renames to their cost map row before it looks one up."""
    return {**litellm.azure_llms, **litellm.azure_embedding_models}


def rust_token_kind_cost(
    kind: str,
    model: str,
    custom_llm_provider: str,
    usage: Usage,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    reported_cost: float | None = None,
    row: Mapping[str, object] | None = None,
    generated_songs: int = 0,
    vertex_characters: tuple[float | None, float | None] | None = None,
    vertex_bills_any_model_by_character: bool = False,
    model_router_fee_request_model: tuple[str | None] | None = None,
    completion_window: str | None = None,
) -> tuple[float, float] | None:
    """A kind Rust prices from token usage: ``tokens``, ``generic_tokens``, ``decisions`` or ``batch_line``. ``reported_cost`` is the
    cost the provider stated on the usage, for the providers that bill it, and ``row`` the row the caller resolved
    for this call."""
    header: Final = _header(
        _azure_deployment_names().get(model, model),
        custom_llm_provider,
        service_tier,
        data_residency,
        vertex_location,
        completion_window,
    )
    return _split(
        price_query(
            kind,
            header if reported_cost is None else {**header, "reported": {"source": "usage.cost", "usd": reported_cost}},
            {
                "usage": {
                    **billed_usage(usage),
                    # the generic rule reads none of the fields one provider's rule adds
                    **({} if kind == "generic_tokens" else _provider_usage_facts(custom_llm_provider, usage)),
                    **(_batch_output(usage) if kind == "batch_line" else {}),
                    "generated_songs": generated_songs,
                    "vertex_characters": None
                    if vertex_characters is None
                    else {
                        "prompt": vertex_characters[0],
                        "completion": vertex_characters[1],
                        "completion_tokens": _count(usage.completion_tokens),
                        "any_model": vertex_bills_any_model_by_character,
                    },
                },
                # the Azure AI Model Router fee, which only the public cost_per_token bills in the prompt cost
                "model_router_fee": None
                if model_router_fee_request_model is None
                else {"request_model": model_router_fee_request_model[0]},
            },
            row,
        )
    )


def rust_video_cost(
    model: str,
    custom_llm_provider: str,
    duration_seconds: float,
    resolution: str | None,
    video_count: int,
    billable_input_images: int,
    row: Mapping[str, object] | None = None,
) -> float | None:
    receipt: Final = price_query(
        "video",
        _header(model, custom_llm_provider),
        {
            "duration": float(duration_seconds),
            "resolution": resolution,
            "video_count": video_count,
            "billable_input_images": billable_input_images,
        },
        row,
    )
    return None if receipt is None else receipt.total


def rust_session_meter_cost(
    models: Sequence[str | None],
    custom_llm_provider: str,
    facts: Mapping[str, object],
    rates: Mapping[str, float | None] | None = None,
) -> float | None:
    """The Rust cost core's price for the meters of a realtime session. ``rates`` are prices the caller resolved,
    which bill instead of any row. Without them each meter reads the first of ``models`` that lists its rate, and
    None says no row priced the session."""
    named: Final = [model for model in models if model is not None]
    receipt: Final = price_query(
        "session",
        {
            **_header(named[0] if named else "", custom_llm_provider),
            "candidates": [{"model": model, "provider": custom_llm_provider} for model in named],
        },
        facts if rates is None else {**facts, "resolved": rates},
    )
    if rates is not None:
        return 0.0 if receipt is None else receipt.total
    return receipt.total if receipt is not None and receipt.total > 0 else None


def _rowless_header(reported_cost: float | None = None) -> Mapping[str, object]:
    """The header of a kind priced from what the platform owner configured, with no cost map row."""
    return {
        "candidates": [],
        "source": {"from": "catalog"},
        "basis": {"at": billed_at(None)},
        "adjustments": {"policy": "none"},
        "reported": None if reported_cost is None else {"source": "response_cost", "usd": reported_cost},
    }


def rust_mcp_cost(
    tool_name: str, tool_cost_per_query: Mapping[str, float], default_cost_per_query: float | None
) -> float | None:
    receipt: Final = price_query(
        "mcp",
        _rowless_header(),
        {
            "tool_name": tool_name,
            "tool_cost_per_query": tool_cost_per_query,
            "default_cost_per_query": default_cost_per_query,
        },
    )
    return None if receipt is None else receipt.total


def rust_a2a_cost(
    cost_per_query: float | None,
    input_cost_per_token: float | None,
    output_cost_per_token: float | None,
    tokens: tuple[int, int] | None,
) -> float | None:
    receipt: Final = price_query(
        "a2a",
        _rowless_header(),
        {
            "cost_per_query": cost_per_query,
            "input_cost_per_token": input_cost_per_token,
            "output_cost_per_token": output_cost_per_token,
            "tokens": None if tokens is None else {"prompt": tokens[0], "completion": tokens[1]},
        },
    )
    return None if receipt is None else receipt.total


def rust_returned_image_cost(
    model: str,
    custom_llm_provider: str,
    returned_images: int,
    billable_input_images: int,
    row: Mapping[str, object] | None = None,
) -> float | None:
    """The cost of an image call billed for each returned image, and for DashScope each billable input image."""
    receipt: Final = price_query(
        "image",
        _header(model, custom_llm_provider),
        {"returned_images": returned_images, "billable_input_images": billable_input_images},
        row,
    )
    return None if receipt is None else receipt.total


def rust_image_cost(
    model: str, custom_llm_provider: str, facts: Mapping[str, object], row: Mapping[str, object] | None = None
) -> float | None:
    """The cost of an image call from the facts its provider's rule reads off the request and the response, on
    ``row`` where the deployment sets its own prices."""
    receipt: Final = rust_image_receipt(model, custom_llm_provider, facts, row)
    return None if receipt is None else receipt.total


def rust_image_receipt(
    model: str,
    custom_llm_provider: str,
    facts: Mapping[str, object],
    row: Mapping[str, object] | None = None,
    *,
    service_tier: str | None = None,
    vertex_location: str | None = None,
) -> RustReceipt | None:
    """The receipt behind ``rust_image_cost``, for a caller that also stores the input and output shares. A Vertex AI
    call names the ``service_tier`` and ``vertex_location`` it ran on."""
    return price_query(
        "image",
        _header(model, custom_llm_provider, service_tier=service_tier, vertex_location=vertex_location),
        facts,
        row,
    )


def rust_image_tool_token_cost(
    model: str,
    custom_llm_provider: str,
    input_text_tokens: int,
    input_image_tokens: int,
    output_text_tokens: int,
    output_image_tokens: int,
    /,
    row: Mapping[str, object] | None = None,
) -> float | None:
    """The Rust cost core's price for the tokens a Responses API image generation tool reports, each type at its own
    rate on the tool model's row. None when Rust bills nothing, so the caller's Python lookup decides."""
    prompt: Final = input_text_tokens + input_image_tokens
    completion: Final = output_text_tokens + output_image_tokens
    usage: Final = Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=input_text_tokens, image_tokens=input_image_tokens
        ),
        completion_tokens_details=CompletionTokensDetailsWrapper(
            text_tokens=output_text_tokens, image_tokens=output_image_tokens
        ),
    )
    cost: Final = rust_image_cost(
        model,
        custom_llm_provider,
        {
            "returned_images": 0,
            "tokens": {"usage": billed_usage(usage), "itemized": True},
            "token_priced_row": row is not None,
        },
        row,
    )
    return cost if cost is not None and cost > 0 else None


def rust_vector_store_search_cost(model: str, custom_llm_provider: str) -> tuple[float, float] | None:
    """The cost of one vector store search, the query price on the store's cost map row."""
    return _split(price_query("vector_store_search", _header(model, custom_llm_provider), {}))


def _assistant_tool_defaults() -> Mapping[str, float]:
    return {
        "vector_store_per_gb_per_day": AZURE_VECTOR_STORE_COST_PER_GB_PER_DAY,
        "computer_use_input_per_1k_tokens": AZURE_COMPUTER_USE_INPUT_COST_PER_1K_TOKENS,
        "computer_use_output_per_1k_tokens": AZURE_COMPUTER_USE_OUTPUT_COST_PER_1K_TOKENS,
        "file_search_per_gb_per_day": AZURE_FILE_SEARCH_COST_PER_GB_PER_DAY,
        "file_search": OPENAI_FILE_SEARCH_COST_PER_1K_CALLS,
    }


def _gigabyte_days(storage: tuple[float, float] | None) -> Mapping[str, float] | None:
    return None if storage is None else {"gigabytes": storage[0], "days": storage[1]}


def rust_azure_assistant_tools_cost(
    model: str,
    vector_store: tuple[float, float] | None,
    computer_use_tokens: tuple[int, int],
    code_interpreter_sessions: int,
    row: Mapping[str, object] | None = None,
) -> float | None:
    """The cost of the Azure Assistants add-ons: stored vector store gigabyte days, computer use tokens and code
    interpreter sessions. ``row`` is the deployment's own row, whose prices win over the cost map's."""
    receipt: Final = price_query(
        "assistant_tools",
        _header(model, "azure"),
        {
            "vector_store": _gigabyte_days(vector_store),
            "computer_use": {"input_tokens": computer_use_tokens[0], "output_tokens": computer_use_tokens[1]},
            "code_interpreter_sessions": code_interpreter_sessions,
            "container": {"model": "azure/container", "provider": "azure"},
            "defaults": _assistant_tool_defaults(),
        },
        row=row,
    )
    return None if receipt is None else receipt.total


def rust_file_search_cost(
    model: str,
    custom_llm_provider: str | None,
    storage: tuple[float, float] | None,
    row: Mapping[str, object] | None,
    *,
    requested: bool,
) -> float | None:
    """The cost of a response's file search: Azure's stored gigabyte days, or the flat price any other provider
    bills. ``row`` is the row Python resolved for the call."""
    receipt: Final = price_query(
        "assistant_tools",
        _header(model, custom_llm_provider or ""),
        {
            "file_search": {"requested": requested, "storage": _gigabyte_days(storage)},
            "defaults": _assistant_tool_defaults(),
        },
        row=row if row is not None else {},
    )
    return None if receipt is None else receipt.total


def rust_web_search_per_call_cost(
    model: str,
    custom_llm_provider: str | None,
    calls: int,
    search_context_size: object,
    row: Mapping[str, object],
) -> float | None:
    """What ``calls`` web searches bill on ``row`` at its price for the requested context size, medium when the
    request names none of the three sizes."""
    receipt: Final = price_query(
        "assistant_tools",
        _header(model, custom_llm_provider or ""),
        {
            "web_search": {
                "requests": calls,
                "context": search_context_size if search_context_size in ("low", "medium", "high") else None,
            },
            "defaults": _assistant_tool_defaults(),
        },
        row=row,
    )
    return None if receipt is None else receipt.total


def rust_guardrail_cost_by_unit(
    pricing_key: str, usage_units: Mapping[str, int], row: Mapping[str, object]
) -> Mapping[str, float | None]:
    """What each usage counter of a Bedrock guardrail bills on ``row``, the cost map row ``pricing_key``. None for a
    counter the row has no price for. A negative count bills nothing."""
    receipt: Final = price_query(
        "guardrail",
        _header(pricing_key, "bedrock"),
        {"usage_units": [{"unit": counter, "units": max(units, 0)} for counter, units in usage_units.items()]},
        row=row,
    )
    billed: Final = {} if receipt is None else dict(receipt.guardrail_unit_costs)
    return {counter: billed.get(counter) for counter in usage_units}
