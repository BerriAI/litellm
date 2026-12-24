"""The call types the Rust cost core prices from a typed query: each builder turns the facts ``cost_per_token``
resolved into the query document of its kind. ``None`` means Rust leaves the call to the Python calculator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from litellm.cost.shared.billed_usage import billed_usage
from litellm.cost.shared.pricing_bridge import billed_at
from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs
from litellm.llms.base_llm.ocr.transformation import OCRResponse
from litellm.rust_bridge._rust import RustReceipt
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import Usage


def _header(
    model: str,
    provider: str,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
) -> Mapping[str, object]:
    return {
        "candidates": [{"model": model, "provider": provider}],
        "source": {"from": "catalog"},
        "basis": {
            "service_tier": service_tier,
            "data_residency": data_residency,
            "vertex_location": vertex_location,
            "at": billed_at(None),
        },
        "adjustments": {"policy": "none"},
    }


def price_query(kind: str, header: Mapping[str, object], facts: Mapping[str, object]) -> RustReceipt | None:
    try:
        return model_cost_inputs.price_query({"kind": kind, **header, **facts})
    except (ValueError, TypeError):
        # facts the typed query cannot hold, such as a negative count, are priced by the Python calculator
        return None


def _split(receipt: RustReceipt | None) -> tuple[float, float] | None:
    return None if receipt is None else (receipt.prompt_cost, receipt.completion_cost)


def rust_rerank_cost(
    model: str, custom_llm_provider: str, billed_units: RerankBilledUnits | None
) -> tuple[float, float] | None:
    return _split(price_query("rerank", _header(model, custom_llm_provider), {"billed_units": billed_units}))


def rust_speech_cost(
    model: str,
    custom_llm_provider: str,
    usage: Usage,
    prompt_characters: int | None,
    service_tier: str | None,
    data_residency: str | None,
) -> tuple[float, float] | None:
    if prompt_characters is None:
        return None
    return _split(
        price_query(
            "speech",
            _header(model, custom_llm_provider, service_tier, data_residency),
            {"prompt_characters": prompt_characters, "usage": billed_usage(usage)},
        )
    )


def rust_ocr_cost(
    model: str, custom_llm_provider: str, response: object, custom_model_info: Mapping[str, object] | None
) -> tuple[float, float] | None:
    if not isinstance(response, OCRResponse) or response.usage_info is None or custom_model_info:
        return None
    usage_info: Final = response.usage_info
    credits: Final[object] = getattr(usage_info, "credits", None)
    return _split(
        price_query(
            "ocr",
            _header(model, custom_llm_provider),
            {
                "pages_processed": usage_info.pages_processed,
                "annotation_pages": usage_info.pages_processed_annotation or 0,
                "credits": credits if isinstance(credits, int | float) else None,
                "batch": False,
            },
        )
    )


def _duration(seconds: float) -> Mapping[str, int]:
    whole: Final = int(seconds)
    return {"secs": whole, "nanos": round((seconds - whole) * 1_000_000_000)}


def rust_transcription_cost(
    model: str,
    pricing_provider: str | None,
    usage: Usage,
    reports_tokens: bool,
    billed_duration: float,
    service_tier: str | None,
    data_residency: str | None,
) -> tuple[float, float] | None:
    if pricing_provider is None or billed_duration < 0:
        return None
    return _split(
        price_query(
            "transcription",
            _header(model, pricing_provider, service_tier, data_residency),
            {"duration": _duration(billed_duration), "reports_tokens": reports_tokens, "usage": billed_usage(usage)},
        )
    )


def rust_search_cost(
    pricing_model: str, custom_llm_provider: str, number_of_queries: int, max_results: object
) -> tuple[float, float] | None:
    if custom_llm_provider in {"parallel_ai", "litellm_proxy"}:
        return None
    if max_results is not None and (not isinstance(max_results, int) or isinstance(max_results, bool)):
        return None
    return _split(
        price_query(
            "search",
            _header(pricing_model, custom_llm_provider),
            {"queries": number_of_queries, "max_results": 10 if max_results is None else max_results},
        )
    )


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _provider_usage_facts(custom_llm_provider: str, usage: Usage) -> Mapping[str, object]:
    """The usage fields only one provider's rule reads: xAI's total, Perplexity's citation tokens and searches."""
    match custom_llm_provider:
        case "xai":
            return {"total_tokens": _count(usage.total_tokens)}
        case "perplexity":
            searches: Final = _count(getattr(usage.prompt_tokens_details, "web_search_requests", None))
            return {
                "citation": _count(getattr(usage, "citation_tokens", None)),
                "web_search": {"requests": searches} if searches > 0 else None,
            }
        case _:
            return {}


def rust_token_kind_cost(
    kind: str,
    model: str,
    custom_llm_provider: str,
    usage: Usage,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    reported_cost: float | None = None,
) -> tuple[float, float] | None:
    """A kind Rust prices from token usage: ``tokens``, ``decisions`` or ``batch_line``. ``reported_cost`` is the
    cost the provider stated on the usage, for the providers that bill it."""
    header: Final = _header(model, custom_llm_provider, service_tier, data_residency, vertex_location)
    return _split(
        price_query(
            kind,
            header if reported_cost is None else {**header, "reported": {"source": "usage.cost", "usd": reported_cost}},
            {"usage": {**billed_usage(usage), **_provider_usage_facts(custom_llm_provider, usage)}},
        )
    )


def rust_video_cost(
    model: str,
    custom_llm_provider: str | None,
    duration_seconds: float,
    resolution: str | None,
    video_count: int,
    billable_input_images: int,
) -> float | None:
    if custom_llm_provider is None or duration_seconds < 0:
        return None
    receipt: Final = price_query(
        "video",
        _header(model, custom_llm_provider),
        {
            "duration": _duration(duration_seconds),
            "resolution": resolution,
            "video_count": video_count,
            "billable_input_images": billable_input_images,
        },
    )
    return None if receipt is None else receipt.total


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
    model: str, custom_llm_provider: str, returned_images: int, billable_input_images: int
) -> float | None:
    """The cost of an image call billed for each returned image, and for DashScope each billable input image."""
    receipt: Final = price_query(
        "image",
        _header(model, custom_llm_provider),
        {"returned_images": returned_images, "billable_input_images": billable_input_images},
    )
    return None if receipt is None else receipt.total
