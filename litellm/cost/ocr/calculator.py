from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Literal

from typing_extensions import ReadOnly, TypedDict

from litellm import verbose_logger
from litellm.cost.shared.model_info import first_price, lookup_model_info_or_none, model_info_for_cost
from litellm.cost.shared.model_resolution import deployment_model_info as _deployment_model_info
from litellm.llms.base_llm.ocr.transformation import OCRResponse, OCRUsageInfo
from litellm.types.utils import ModelInfo

OCRPricingField = Literal[
    "ocr_cost_per_page",
    "ocr_cost_per_credit",
    "annotation_cost_per_page",
    "ocr_add_on_cost_per_page",
    "ocr_query_fields_cost_per_page",
]


class OCRPricing(TypedDict, total=False):
    ocr_cost_per_page: ReadOnly[float | None]
    ocr_cost_per_credit: ReadOnly[float | None]
    annotation_cost_per_page: ReadOnly[float | None]
    ocr_add_on_cost_per_page: ReadOnly[float | None]
    ocr_query_fields_cost_per_page: ReadOnly[float | None]


def _first_ocr_price(field: OCRPricingField, *sources: Mapping[str, object] | None) -> float | None:
    return next(
        (price for source in sources if source is not None and isinstance(price := source.get(field), int | float)),
        None,
    )


def layered_ocr_pricing(*sources: Mapping[str, object] | None) -> OCRPricing:
    return OCRPricing(
        ocr_cost_per_page=_first_ocr_price("ocr_cost_per_page", *sources),
        ocr_cost_per_credit=_first_ocr_price("ocr_cost_per_credit", *sources),
        annotation_cost_per_page=_first_ocr_price("annotation_cost_per_page", *sources),
        ocr_add_on_cost_per_page=_first_ocr_price("ocr_add_on_cost_per_page", *sources),
        ocr_query_fields_cost_per_page=_first_ocr_price("ocr_query_fields_cost_per_page", *sources),
    )


def _add_on_pages_cost(pricing: OCRPricing, usage_info: OCRUsageInfo) -> float:
    add_on_rate: Final = pricing.get("ocr_add_on_cost_per_page") or 0.0
    query_fields_rate: Final = pricing.get("ocr_query_fields_cost_per_page") or 0.0
    return add_on_rate * (usage_info.pages_processed_add_on or 0) + query_fields_rate * (
        usage_info.pages_processed_query_fields or 0
    )


def ocr_cost(
    model: str,
    custom_llm_provider: str | None,
    response: object | None = None,
    model_info: OCRPricing | None = None,
) -> tuple[float, float]:
    if not isinstance(response, OCRResponse):
        raise ValueError(f"response must be of type OCRResponse got type={type(response)}")  # noqa: TRY004  # preserve public ValueError contract
    if response.usage_info is None:
        raise ValueError("OCR response usage_info is None")

    credits: Final = getattr(response.usage_info, "credits", None)
    pricing: Final = layered_ocr_pricing(model_info, model_info_for_cost(model, custom_llm_provider))
    cost_per_credit: Final = pricing.get("ocr_cost_per_credit")
    if credits is not None and cost_per_credit is not None:
        return cost_per_credit * credits, 0.0

    ocr_cost_per_page: Final = pricing.get("ocr_cost_per_page")
    annotation_cost_per_page: Final = pricing.get("annotation_cost_per_page")
    annotation_rate: Final = annotation_cost_per_page if annotation_cost_per_page is not None else ocr_cost_per_page
    pages_processed: Final = response.usage_info.pages_processed
    annotation_pages: Final = response.usage_info.pages_processed_annotation or 0
    has_billable_annotation_pages: Final = annotation_rate is not None and annotation_pages > 0
    add_on_pages_cost: Final = _add_on_pages_cost(pricing, response.usage_info)

    if pages_processed is None and not has_billable_annotation_pages:
        if cost_per_credit is not None or ocr_cost_per_page is None:
            verbose_logger.warning(
                "OCR cost: model=%s custom_llm_provider=%s response.usage_info."
                "pages_processed is None and credits=%s; returning 0.0 cost.",
                model,
                custom_llm_provider,
                credits,
            )
            return 0.0, 0.0
        raise ValueError("OCR response pages_processed is None")

    if ocr_cost_per_page is None and not has_billable_annotation_pages:
        verbose_logger.warning(
            "OCR cost: model=%s custom_llm_provider=%s reported "
            "pages_processed=%s but no ocr_cost_per_page is configured; returning %s cost%s.",
            model,
            custom_llm_provider,
            pages_processed,
            add_on_pages_cost,
            " for add-on pages only" if add_on_pages_cost else "",
        )
        if not add_on_pages_cost:
            return 0.0, 0.0

    ocr_pages_cost: Final = (ocr_cost_per_page or 0.0) * (pages_processed or 0)
    annotation_pages_cost: Final = (annotation_rate or 0.0) * annotation_pages
    return ocr_pages_cost + annotation_pages_cost + add_on_pages_cost, 0.0


_OCR_BATCH_PAGE_RATE_KEYS: Final = ("ocr_cost_per_page_batches", "ocr_cost_per_page")
_OCR_BATCH_ANNOTATION_RATE_KEYS: Final = ("annotation_cost_per_page_batches", "annotation_cost_per_page")


def _single_log_line(value: str | None) -> str:
    return str(value).replace("\n", "").replace("\r", "")


def ocr_batch_cost(
    model: str,
    custom_llm_provider: str | None,
    usage_info: OCRUsageInfo,
    model_info: ModelInfo | None = None,
) -> tuple[float, float]:
    pages_processed: Final = usage_info.pages_processed or 0
    annotation_pages: Final = usage_info.pages_processed_annotation or 0
    deployment_page_rate: Final = first_price(model_info, *_OCR_BATCH_PAGE_RATE_KEYS)
    deployment_annotation_rate: Final = first_price(model_info, *_OCR_BATCH_ANNOTATION_RATE_KEYS)
    needs_published_pricing: Final = (pages_processed > 0 and deployment_page_rate is None) or (
        annotation_pages > 0 and deployment_annotation_rate is None
    )
    published: Final = (
        lookup_model_info_or_none(model=model, custom_llm_provider=custom_llm_provider)
        if needs_published_pricing
        else None
    )
    if needs_published_pricing and published is None:
        verbose_logger.warning(
            "OCR batch cost: model=%s custom_llm_provider=%s has no pricing entry; "
            "billing only the per-page families the deployment prices.",
            _single_log_line(model),
            _single_log_line(custom_llm_provider),
        )
    page_rate: Final = (
        deployment_page_rate if deployment_page_rate is not None else first_price(published, *_OCR_BATCH_PAGE_RATE_KEYS)
    )
    annotation_rate: Final = (
        deployment_annotation_rate
        if deployment_annotation_rate is not None
        else first_price(published, *_OCR_BATCH_ANNOTATION_RATE_KEYS)
    )
    if page_rate is None and pages_processed > 0:
        verbose_logger.warning(
            "OCR batch cost: model=%s custom_llm_provider=%s reported pages_processed=%s but no "
            "ocr_cost_per_page is configured; returning 0.0 cost for those pages.",
            _single_log_line(model),
            _single_log_line(custom_llm_provider),
            pages_processed,
        )
    effective_annotation_rate: Final = annotation_rate if annotation_rate is not None else page_rate
    return (page_rate or 0.0) * pages_processed + (effective_annotation_rate or 0.0) * annotation_pages, 0.0


if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


def ocr_model_info(
    litellm_logging_obj: LitellmLoggingObject | None,
    custom_pricing: bool | None,
    router_model_id: str | None,
) -> OCRPricing | None:
    deployment_info: Final = _deployment_model_info(litellm_logging_obj, custom_pricing, router_model_id)
    litellm_params: Final = (
        litellm_logging_obj.litellm_params if custom_pricing and litellm_logging_obj is not None else None
    )
    if litellm_params is None:
        return deployment_info
    return layered_ocr_pricing(litellm_params, deployment_info)
