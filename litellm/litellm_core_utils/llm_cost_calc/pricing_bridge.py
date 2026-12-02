"""Python's side of the Rust pricing core (``ModelCostMap.price``, ``bound``, ``rates`` and ``adjust``).

Each helper reads the facts Python holds into the document the bridge reads, and hands back what the old Python
API returned. ``None`` from ``price`` means Rust left the call to Python, which then prices it the old way."""

from collections.abc import Mapping
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final, Literal

from typing_extensions import ReadOnly, TypedDict

from litellm._internal_context import current_billing_time
from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs
from litellm.litellm_core_utils.llm_cost_calc.utils import (
    BilledTokenRates,
    BilledUsage,
    billed_usage,
)
from litellm.rust_bridge._rust import AdjustedCost, RateCard, RustReceipt
from litellm.types.utils import Usage

SearchContextSize = Literal["low", "medium", "high"]


class WebSearchUse(TypedDict):
    requests: ReadOnly[int]
    context: ReadOnly[SearchContextSize | None]


class PricedUsage(BilledUsage):
    web_search: ReadOnly[WebSearchUse | None]
    speed: ReadOnly[Literal["fast"] | None]
    inference_geo: ReadOnly[str | None]


class CallFacts(TypedDict):
    """What ``completion_cost`` knows about a finished call before it picks a row."""

    by: ReadOnly[Literal["call"]]
    provider: ReadOnly[str]
    request_model: ReadOnly[str | None]
    response_model: ReadOnly[str | None]
    base_model: ReadOnly[str | None]
    custom_pricing: ReadOnly[bool]
    deployment_id: ReadOnly[str | None]
    region: ReadOnly[str | None]
    invoked_model_id: ReadOnly[str | None]
    provider_response_model: ReadOnly[str | None]
    hidden_model: ReadOnly[str | None]


class ModelFacts(TypedDict):
    """One model a ``cost_per_token`` caller names."""

    by: ReadOnly[Literal["model"]]
    model: ReadOnly[str]
    provider: ReadOnly[str]
    region: ReadOnly[str | None]


class AdjustFacts(TypedDict):
    provider: ReadOnly[str | None]
    model: ReadOnly[str | None]
    region: ReadOnly[str | None]


class _PriceDocument(TypedDict):
    named: ReadOnly[CallFacts | ModelFacts]
    kind: ReadOnly[Literal["tokens"]]
    usage: ReadOnly[PricedUsage]
    requested_model: ReadOnly[str | None]
    service_tier: ReadOnly[str | None]
    data_residency: ReadOnly[str | None]
    vertex_location: ReadOnly[str | None]
    at: ReadOnly[str]
    adjust: ReadOnly[AdjustFacts | None]


class _OcrDocument(TypedDict):
    named: ReadOnly[CallFacts]
    kind: ReadOnly[Literal["ocr"]]
    pages: ReadOnly[int | None]
    annotation_pages: ReadOnly[int]
    credits: ReadOnly[float | None]
    channel: ReadOnly[Literal["online", "batch"]]
    at: ReadOnly[str]
    adjust: ReadOnly[AdjustFacts | None]


def web_search_use(requests: int | None, search_context_size: str | None = None) -> WebSearchUse | None:
    """The web searches a call reports, at the context size it asked for, ``None`` when it reports no count."""
    if requests is None:
        return None
    return WebSearchUse(requests=max(requests, 0), context=_search_context(search_context_size))


def priced_usage(usage: Usage, web_search: WebSearchUse | None) -> PricedUsage:
    """``usage``'s billed quantities with ``web_search`` and the speed and geo the provider reported."""
    billed: Final = billed_usage(usage)
    speed: Final[object] = getattr(usage, "speed", None)
    geo: Final[object] = getattr(usage, "inference_geo", None)
    return PricedUsage(
        **billed,
        web_search=web_search,
        speed="fast" if speed == "fast" else None,
        inference_geo=geo if isinstance(geo, str) else None,
    )


def _search_context(size: str | None) -> SearchContextSize | None:
    if size == "low":
        return "low"
    if size == "medium":
        return "medium"
    return "high" if size == "high" else None


def _billed_at(current_time: datetime | None) -> str:
    reference: Final = current_time if current_time is not None else current_billing_time()
    aware: Final = (
        reference.astimezone(timezone.utc) if reference.tzinfo is not None else reference.replace(tzinfo=timezone.utc)
    )
    return aware.isoformat()


def price(
    named: CallFacts | ModelFacts,
    usage: PricedUsage,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    requested_model: str | None = None,
    adjust: AdjustFacts | None = None,
    row: Mapping[str, object] | None = None,
    current_time: datetime | None = None,
) -> RustReceipt | None:
    document: Final = _PriceDocument(
        named=named,
        kind="tokens",
        usage=usage,
        requested_model=requested_model,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        at=_billed_at(current_time),
        adjust=adjust,
    )
    return model_cost_inputs.price(document, row)


def price_ocr(
    named: CallFacts,
    pages: int | None,
    annotation_pages: int,
    credits: float | None,
    channel: Literal["online", "batch"],
    adjust: AdjustFacts | None,
    row: Mapping[str, object] | None = None,
    current_time: datetime | None = None,
) -> RustReceipt | None:
    """An OCR call priced by its pages, annotated pages or credits, a batch output line at its ``_batches`` rates.
    ``row`` is the call's own OCR prices, each of which overrides the catalog row's. ``None`` when the row prices pages
    but the response reported none."""
    document: Final = _OcrDocument(
        named=named,
        kind="ocr",
        pages=pages,
        annotation_pages=annotation_pages,
        credits=credits,
        channel=channel,
        at=_billed_at(current_time),
        adjust=adjust,
    )
    return model_cost_inputs.price(document, row)


def price_model(
    model: str,
    provider: str,
    usage: Usage,
    service_tier: str | None = None,
    row: Mapping[str, object] | None = None,
) -> tuple[float, float] | None:
    """``cost_per_token``'s prompt and completion cost of ``usage`` on ``model``, ``None`` when Rust leaves it to
    Python. ``row`` is a price row the caller resolved for this call. ``cost_per_token`` never bills the web search
    fee, ``completion_cost`` adds it, so the search count stays out of the price."""
    receipt: Final = price(
        ModelFacts(by="model", model=model, provider=provider, region=None),
        priced_usage(usage, web_search=None),
        service_tier=service_tier,
        row=row,
    )
    return None if receipt is None else (receipt.prompt_cost, receipt.completion_cost)


def billed_token_rates(receipt: RustReceipt) -> BilledTokenRates | None:
    rates: Final = receipt.rates
    if rates is None:
        return None
    return BilledTokenRates(
        input_cost_per_token=rates.input,
        output_cost_per_token=rates.output,
        cache_read_input_token_cost=rates.cache_read,
        cache_read_input_audio_token_cost=rates.cache_read_audio,
        cache_creation_input_token_cost=rates.cache_write,
        cache_creation_input_token_cost_by_ttl=MappingProxyType(
            {"1hr": rates.cache_write_1h, "12hr": rates.cache_write_12h}
        ),
        output_cost_per_reasoning_token=rates.reasoning,
        cache_read_input_image_token_cost=rates.cache_read_image,
    )


def adjusted_cost(
    cost: float, provider: str | None, model: str | None = None, region: str | None = None
) -> AdjustedCost:
    """``cost`` after the provider-keyed ``cost_discount_config`` and then ``cost_margin_config``."""
    return model_cost_inputs.adjust(cost, provider, model, region)


def rate_card(key: str) -> RateCard | None:
    """The rates and raw key facts of the ``litellm.model_cost`` row under exactly ``key``."""
    return model_cost_inputs.rates(key)
