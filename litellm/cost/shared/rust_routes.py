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


def rust_token_kind_cost(
    kind: str,
    model: str,
    custom_llm_provider: str,
    usage: Usage,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
) -> tuple[float, float] | None:
    """A kind Rust prices from token usage: ``tokens``, ``decisions`` or ``batch_line``."""
    return _split(
        price_query(
            kind,
            _header(model, custom_llm_provider, service_tier, data_residency, vertex_location),
            {"usage": billed_usage(usage)},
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
