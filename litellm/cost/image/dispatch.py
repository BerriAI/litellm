import re
from collections.abc import Mapping
from functools import partial
from typing import Final, NoReturn, Protocol

from pydantic import TypeAdapter

import litellm
from litellm import verbose_logger
from litellm._internal_context import current_billing_time
from litellm.constants import RUNWAYML_RENDERED_RATIO_HIDDEN_PARAM
from litellm.cost.shared.billed_usage import billed_usage
from litellm.cost.shared.constants import IMAGE_CALL_TYPES
from litellm.cost.shared.image_pricing import default_image_cost_calculator, prices_image_units
from litellm.cost.shared.image_token_cost import (
    ImageTokenCostReporter,
    calculate_image_response_web_search_cost,
    normalized_image_usage,
    prices_tokens,
    resolve_image_model_info,
)
from litellm.cost.shared.rate_keys import deployment_pricing, get_cost_per_unit
from litellm.cost.shared.rust_routes import (
    rust_image_cost,
    rust_image_receipt,
    rust_returned_image_cost,
    rust_token_kind_cost,
)
from litellm.cost.shared.token_cost import get_token_type_cost_breakdown
from litellm.cost.shared.uplifts import get_vertex_regional_endpoint_uplift
from litellm.litellm_core_utils.core_helpers import (
    attribute_or_none,
)
from litellm.types.utils import CallTypes, ImageObject, ImageResponse, ModelInfo, Usage
from litellm.utils import get_model_info, provider_matched_runtime_model_cost_registrations

_IMAGE_REQUEST_PARAMS: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)

_FLAT_OUTPUT_IMAGE_PRICE: Final[frozenset[str]] = frozenset({"output_cost_per_image"})
_IMAGE_EDIT_CALL_TYPES: Final[frozenset[str]] = frozenset({CallTypes.image_edit.value, CallTypes.aimage_edit.value})
_VOLCENGINE_OUTPUT_IMAGE_PRICES: Final[frozenset[str]] = frozenset(
    {"output_cost_per_image", "output_cost_per_image_1K", "output_cost_per_image_2K"}
)


def _deployment_prices_images_without_an_output_price(
    pricing: ModelInfo | None, output_prices: frozenset[str] = _FLAT_OUTPUT_IMAGE_PRICE
) -> bool:
    return pricing is not None and (
        "input_cost_per_pixel" in pricing or ("input_cost_per_image" in pricing and output_prices.isdisjoint(pricing))
    )


def _deployment_prices_image_from_usage(pricing: ModelInfo | None, image_response: ImageResponse) -> bool:
    return (
        pricing is not None
        and image_response.usage is not None
        and prices_tokens(pricing)
        and not prices_image_units(pricing)
    )


_FULL_CACHE_SPLIT_PROVIDERS: Final = frozenset({litellm.LlmProviders.OPENAI.value, litellm.LlmProviders.AZURE.value})


def _flat_image_cost(custom_llm_provider: str, image_response: ImageResponse, price_table: ModelInfo | None) -> float:
    """The row's per-image price for each returned image, priced by the Rust cost core. Zero on a row without one."""
    price: Final = None if price_table is None else get_cost_per_unit(price_table, "output_cost_per_image", None)
    if not price:
        return 0.0
    return (
        _rust_token_image_cost(
            "",
            custom_llm_provider,
            image_response,
            row={"litellm_provider": custom_llm_provider, "output_cost_per_image": price},
            flat=True,
            token_priced_row=True,
        )
        or 0.0
    )


def _chat_usage_image_cost(
    model: str,
    usage: Usage,
    custom_llm_provider: str,
    price_table: ModelInfo | None,
    report_token_cost: ImageTokenCostReporter | None,
) -> float:
    """An image call whose response carries a chat usage object, billed by the Rust cost core at the row's token
    rates. Raises the lookup error for a model with no price row."""
    pricing: Final = (
        get_model_info(model=model, custom_llm_provider=custom_llm_provider) if price_table is None else price_table
    )
    split: Final = rust_token_kind_cost(
        "generic_tokens",
        model,
        custom_llm_provider,
        usage,
        row={"litellm_provider": custom_llm_provider, **pricing},
    )
    if split is None:
        raise ValueError(f"The Rust cost core cannot price the usage reported for {custom_llm_provider}/{model}")
    if report_token_cost is not None:
        report_token_cost(
            *split,
            get_token_type_cost_breakdown(
                model=model,
                usage=usage,
                custom_llm_provider=custom_llm_provider,
                model_info=pricing,
                current_time=current_billing_time(),
            ),
        )
    return sum(split)


def _usage_image_rendering_cost(
    model: str,
    image_response: ImageResponse,
    custom_llm_provider: str,
    pricing: ModelInfo | None,
    report_token_cost: ImageTokenCostReporter | None,
    *,
    token_priced_row: bool,
) -> float:
    price_table: Final = None if pricing is None else resolve_image_model_info(model, custom_llm_provider, pricing)
    usage: Final[object] = image_response.usage
    if attribute_or_none(usage, "input_tokens") is not None:
        infer_full_cache_split: Final = custom_llm_provider in _FULL_CACHE_SPLIT_PROVIDERS
        rust_cost: Final = _rust_first_token_image_cost(
            model,
            custom_llm_provider,
            image_response,
            pricing,
            report_token_cost,
            infer_full_cache_split=infer_full_cache_split,
            reports_on_model_row=False,
            token_priced_row=token_priced_row,
        )
        if rust_cost is not None:
            return rust_cost
        if not token_priced_row and normalized_image_usage(
            image_response, price_table, infer_full_cache_split=infer_full_cache_split
        ):
            _unpriced_image(model, custom_llm_provider, image_response, pricing)
    if isinstance(usage, Usage):
        return _chat_usage_image_cost(model, usage, custom_llm_provider, price_table, report_token_cost)
    return _flat_image_cost(custom_llm_provider, image_response, price_table)


def _usage_image_cost(
    model: str,
    image_response: ImageResponse,
    custom_llm_provider: str,
    pricing: ModelInfo | None = None,
    report_token_cost: ImageTokenCostReporter | None = None,
    *,
    token_priced_row: bool = False,
) -> float:
    """An image call billed on the tokens its usage reports, else on each returned image, by the Rust cost core.
    A response that also reports the tokens a second model spent authoring an SVG bills those at that model's rates,
    and leaves them out when that model has no price row."""
    rendering_cost: Final = _usage_image_rendering_cost(
        model, image_response, custom_llm_provider, pricing, report_token_cost, token_priced_row=token_priced_row
    )
    svg_usage: Final = image_response.svg_usage
    if svg_usage is None:
        return rendering_cost
    authoring: Final = rust_token_kind_cost(
        "generic_tokens",
        svg_usage.model,
        custom_llm_provider,
        Usage(
            prompt_tokens=svg_usage.input_tokens,
            completion_tokens=svg_usage.output_tokens,
            total_tokens=svg_usage.total_tokens,
        ),
    )
    if authoring is None:
        verbose_logger.debug("Unable to price SVG authoring usage for model=%s", svg_usage.model)
        return rendering_cost
    if report_token_cost is not None:
        report_token_cost(*authoring, None)
    return rendering_cost + authoring[0] + authoring[1]


def _minimax_image_cost(
    model: str,
    image_response: ImageResponse,
    model_info: ModelInfo | None = None,
    *,
    report_token_cost: ImageTokenCostReporter | None,
) -> float:
    return _usage_image_cost(
        model,
        image_response,
        litellm.LlmProviders.MINIMAX.value,
        model_info,
        report_token_cost,
        token_priced_row=True,
    )


def _openai_image_cost_from_usage(
    model: str,
    image_response: ImageResponse,
    custom_llm_provider: str,
    pricing: ModelInfo | None,
    report_token_cost: ImageTokenCostReporter | None,
) -> float | None:
    if "gpt-image" in model.lower():
        return _usage_image_cost(model, image_response, custom_llm_provider, pricing, report_token_cost)
    if not _deployment_prices_image_from_usage(pricing, image_response):
        return None
    bill: Final = partial(_usage_image_cost, model, image_response, custom_llm_provider, pricing, token_priced_row=True)
    return bill(report_token_cost) if bill() > 0 else None


_IMAGE_SIZE_PATTERN: Final = re.compile(r"\d+(?:x|-x-|\*)\d+")


def _requested_image_param(optional_params: Mapping[str, object] | None, key: str) -> str | None:
    value: Final = None if optional_params is None else optional_params.get(key)
    return value if isinstance(value, str) else None


def _requested_image_size(optional_params: Mapping[str, object] | None) -> str | None:
    value: Final = _requested_image_param(optional_params, "size")
    return value.replace("*", "x") if value is not None and _IMAGE_SIZE_PATTERN.fullmatch(value) else None


class _ModelPricedImageCostCalculator(Protocol):
    def __call__(self, model: str, image_response: ImageResponse, model_info: ModelInfo | None = None) -> float: ...


def _model_priced_image_cost_calculator(
    custom_llm_provider: str | None,
    model: str,
    pricing: ModelInfo | None,
    report_token_cost: ImageTokenCostReporter | None,
    call_type: str | None,
) -> _ModelPricedImageCostCalculator | None:
    match custom_llm_provider:
        case litellm.LlmProviders.RECRAFT.value | litellm.LlmProviders.AIML.value | litellm.LlmProviders.COMETAPI.value:
            return partial(_unpriced_returned_image_cost, custom_llm_provider=custom_llm_provider)
        case litellm.LlmProviders.TENCENT.value:
            from litellm.llms.tencent.image_generation.transformation import is_tokenhub_image_model

            return (
                partial(_tencent_image_cost, report_token_cost=report_token_cost)
                if is_tokenhub_image_model(model)
                else None
            )
        case litellm.LlmProviders.VOLCENGINE.value:
            if _deployment_prices_images_without_an_output_price(pricing, _VOLCENGINE_OUTPUT_IMAGE_PRICES):
                return None
            return volcengine_image_cost
        case (
            litellm.LlmProviders.DASHSCOPE.value
            | litellm.LlmProviders.QWENCLOUD.value
            | litellm.LlmProviders.QWEN_AI_PLATFORM.value
        ) if custom_llm_provider == litellm.LlmProviders.DASHSCOPE.value or call_type in _IMAGE_EDIT_CALL_TYPES:
            if _deployment_prices_images_without_an_output_price(pricing):
                return None
            return partial(_unpriced_returned_image_cost, custom_llm_provider=custom_llm_provider)
        case litellm.LlmProviders.MINIMAX.value:
            return partial(_minimax_image_cost, report_token_cost=report_token_cost)
        case _:
            return None


def _unpriced_returned_image_cost(
    model: str, image_response: ImageResponse, model_info: ModelInfo | None = None, *, custom_llm_provider: str
) -> float:
    """Raises for a returned-image call the Rust cost core did not price: the model lookup's own error for a model
    with no price row, as the Python calculators this replaced raised."""
    resolve_image_model_info(model=model, custom_llm_provider=custom_llm_provider, model_info=model_info)
    raise ValueError(f"No image price found for {custom_llm_provider}/{model}, {len(image_response.data or ())} images")


_QWEN_EDIT_IMAGE_PROVIDERS: Final = frozenset(
    {litellm.LlmProviders.QWENCLOUD.value, litellm.LlmProviders.QWEN_AI_PLATFORM.value}
)
_RETURNED_IMAGE_PROVIDERS: Final = frozenset(
    {
        litellm.LlmProviders.RECRAFT.value,
        litellm.LlmProviders.AIML.value,
        litellm.LlmProviders.COMETAPI.value,
        litellm.LlmProviders.DASHSCOPE.value,
    }
)


def _rust_returned_image_cost(
    model: str,
    custom_llm_provider: str | None,
    image_response: ImageResponse,
    pricing: ModelInfo | None,
    call_type: str | None = None,
) -> float | None:
    """The Rust cost core's price for a provider billed per returned image, which the Qwen providers are on an image
    edit. None for any other provider, and for a deployment price table the DashScope rule does not bill by."""
    qwen_edit: Final = custom_llm_provider in _QWEN_EDIT_IMAGE_PROVIDERS and call_type in _IMAGE_EDIT_CALL_TYPES
    if custom_llm_provider is None or (custom_llm_provider not in _RETURNED_IMAGE_PROVIDERS and not qwen_edit):
        return None
    bills_input_images: Final = custom_llm_provider == litellm.LlmProviders.DASHSCOPE.value or qwen_edit
    if bills_input_images and _deployment_prices_images_without_an_output_price(pricing):
        return None
    row: Final = None if pricing is None else dict(resolve_image_model_info(model, custom_llm_provider, pricing))
    input_images: Final = image_response.hidden_params.get("billable_input_image_count")
    return rust_returned_image_cost(
        model,
        custom_llm_provider,
        len(image_response.data or ()),
        max(int(input_images), 0)
        if isinstance(input_images, int) and (bills_input_images or type(input_images) is int)
        else 0,
        row,
    )


def _deployment_row(model: str, custom_llm_provider: str, pricing: ModelInfo | None) -> Mapping[str, object] | None:
    """The row Rust prices a deployment's call on: its own prices laid over the cost map row. None without them."""
    return None if pricing is None else dict(resolve_image_model_info(model, custom_llm_provider, pricing))


def _lists_volcengine_output_price(pricing: Mapping[str, object]) -> bool:
    """Whether a deployment's row names an output image price, at the top level or in its Volcengine entry."""
    entries: Final = _object_map(pricing.get("provider_specific_entry"))
    return any("output_cost_per_image" in key for key in (*pricing, *_object_map(entries.get("volcengine_image"))))


def _object_map(value: object) -> Mapping[str, object]:
    """``value`` as a string-keyed mapping, empty when it is not one."""
    return (_IMAGE_REQUEST_PARAMS.validate_python(value) if isinstance(value, Mapping) else None) or {}


def _volcengine_rows(
    model: str, pricing: ModelInfo | None
) -> tuple[Mapping[str, object] | None, Mapping[str, object]] | None:
    """The deployment's own output image prices, when it sets any, and the row the rest of the call prices on: the
    model's info, which keeps only the prices Python reads off a cost map row, under the deployment's prices."""
    try:
        merged: Final = dict(resolve_image_model_info(model, litellm.LlmProviders.VOLCENGINE.value, pricing))
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model
        return None
    if pricing is None or not _lists_volcengine_output_price(pricing):
        return None, merged
    own: Final = {
        "litellm_provider": litellm.LlmProviders.VOLCENGINE.value,
        **{field: value for field, value in pricing.items() if field.startswith("output_cost_per_image")},
        "provider_specific_entry": {
            "volcengine_image": _object_map(_object_map(pricing.get("provider_specific_entry")).get("volcengine_image"))
        },
    }
    return own, merged


def _rust_volcengine_image_cost(model: str, image_response: ImageResponse, pricing: ModelInfo | None) -> float | None:
    """The Rust cost core's price for a Volcengine call: each returned image at its own size tier, plus the input
    images beyond the free ones. Python reads a deployment's output prices ahead of the merged row's for each image,
    so each image of such a deployment is priced on the deployment's prices first and on the merged row second."""
    if _deployment_prices_images_without_an_output_price(pricing, _VOLCENGINE_OUTPUT_IMAGE_PRICES):
        return None
    rows: Final = _volcengine_rows(model, pricing)
    input_images: Final[object] = (
        None if image_response.usage is None else image_response.usage.model_dump().get("input_images")
    )
    if rows is None:
        return None
    if input_images is not None and (type(input_images) is not int or input_images < 0):
        return None
    own, merged = rows
    fields: Final = tuple(
        image.provider_specific_fields if isinstance(image, ImageObject) else None
        for image in image_response.data or ()
        if image.url or image.b64_json
    )
    sizes: Final = tuple(None if not isinstance(each, Mapping) else each.get("size") for each in fields)
    layers: Final = tuple(None if not isinstance(each, Mapping) else each.get("z_index") for each in fields)
    returned: Final = [
        {"size": size if isinstance(size, str) else None, "layer": isinstance(layer, int) and layer > 0}
        for size, layer in zip(sizes, layers, strict=True)
    ]
    provider: Final = litellm.LlmProviders.VOLCENGINE.value
    billable_input_images: Final = 0 if input_images is None else input_images
    if own is None:
        return rust_image_cost(
            model, provider, {"billable_input_images": billable_input_images, "returned": returned}, merged
        )
    input_cost: Final = rust_image_cost(
        model, provider, {"billable_input_images": billable_input_images, "returned": []}, merged
    )
    if input_cost is None or rust_image_cost(model, provider, {"returned": []}, own) is None:
        return None
    layer_decomposition: Final = any(image["layer"] for image in returned)
    alone: Final = tuple([{"size": image["size"], "layer": layer_decomposition}] for image in returned)
    output_costs: Final = tuple(
        own_cost
        if (own_cost := rust_image_cost(model, provider, {"returned": image, "own_prices_only": True}, own)) is not None
        else rust_image_cost(model, provider, {"returned": image}, merged)
        for image in alone
    )
    if any(cost is None for cost in output_costs):
        return None
    return sum(cost for cost in output_costs if cost is not None) + input_cost


def _runwayml_own_prices(source: Mapping[str, object]) -> Mapping[str, object]:
    """The output image prices one source sets itself, as a row: its flat price and its resolution tier prices."""
    tiers: Final = _object_map(_object_map(source.get("provider_specific_entry")).get("runwayml_image"))
    return {
        "litellm_provider": litellm.LlmProviders.RUNWAYML.value,
        **{key: source[key] for key in ("output_cost_per_image",) if _is_number(source.get(key))},
        "provider_specific_entry": {
            "runwayml_image": {key: value for key, value in tiers.items() if _is_number(value)}
        },
    }


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def runwayml_image_cost(
    model: str,
    image_response: object,
    model_info: ModelInfo | None = None,
    optional_params: Mapping[str, object] | None = None,
    size: str | None = None,
) -> float:
    """The Rust cost core's price for a RunwayML call: each returned image at its resolution tier. The first source
    that prices the tier or sets a flat price bills the call: the deployment, then each runtime registration, then
    the model's row. Raises for a model none of them names and for a ratio the typed query cannot hold."""
    if not isinstance(image_response, ImageResponse):
        raise ValueError(f"image_response must be of type ImageResponse, got type={type(image_response)}")
    provider: Final = litellm.LlmProviders.RUNWAYML.value
    merged: Final = resolve_image_model_info(model, provider, model_info)
    ratio: Final = (optional_params or {}).get("ratio") or image_response.hidden_params.get(
        RUNWAYML_RENDERED_RATIO_HIDDEN_PARAM
    )
    facts: Final = {
        "returned_images": len(image_response.data or ()),
        "ratio": ratio if isinstance(ratio, str) else None,
        # Python reads a ratio that is not text as no tier at all, whatever the size
        "requested_size": size if not ratio else None,
    }
    own_sources: Final = (
        _object_map(model_info),
        *(fields for _, fields in provider_matched_runtime_model_cost_registrations(model, provider)),
    )
    own_costs: Final = (
        rust_image_cost(model, provider, {**facts, "own_prices_only": True}, _runwayml_own_prices(source))
        for source in own_sources
    )
    cost: Final = next((cost for cost in own_costs if cost is not None), None)
    if cost is not None:
        return cost
    last_cost: Final = rust_image_cost(model, provider, facts, _runwayml_own_prices(merged))
    if last_cost is None:
        raise ValueError(f"RunwayML image call on {model} has a count or a price the cost core cannot hold")
    return last_cost


def volcengine_image_cost(model: str, image_response: ImageResponse, model_info: ModelInfo | None = None) -> float:
    """The Rust cost core's price for a Volcengine call. Raises for a model neither the cost map nor the deployment
    prices, and for a count the typed query cannot hold."""
    cost: Final = _rust_volcengine_image_cost(model, image_response, model_info)
    if cost is None:
        resolve_image_model_info(model, litellm.LlmProviders.VOLCENGINE.value, model_info)
        raise ValueError(f"Volcengine image call on {model} has a count or a price the cost core cannot hold")
    return cost


def _bedrock_image_cost(
    model: str, image_response: ImageResponse, size: str, optional_params: Mapping[str, object] | None
) -> float:
    """The cost from the Rust cost core. Only the first Stability family reads ``steps``, and only as over 50 or not,
    so the query carries a whole count on the same side of 50."""
    from litellm.llms.bedrock.image_generation.amazon_titan_transformation import AmazonTitanImageGenerationConfig
    from litellm.llms.bedrock.image_generation.image_handler import BedrockImageGeneration

    config: Final = BedrockImageGeneration.get_config_class(model=model)
    steps: Final[object] = (optional_params or {}).get("steps", 50)
    if config is litellm.AmazonStabilityConfig and not isinstance(steps, int | float):
        raise TypeError(f"steps must be a number, got {type(steps).__name__}")
    over_50_steps: Final = (
        steps > 50 if isinstance(steps, int | float) and config is litellm.AmazonStabilityConfig else None
    )
    if config is AmazonTitanImageGenerationConfig:
        # Titan resolves its row by the bare name, so a region-prefixed name stays unmapped
        litellm.get_model_info(model=model)
    cost: Final = rust_image_cost(
        model,
        litellm.LlmProviders.BEDROCK.value,
        {
            "returned_images": len(image_response.data or ()),
            "requested_size": size,
            "steps": None if over_50_steps is None else 50 + over_50_steps,
        },
    )
    if cost is not None:
        return cost
    if over_50_steps is not None:
        litellm.get_model_info(
            model=f"{size or '1024-x-1024'}/{'max-steps' if over_50_steps else '50-steps'}/{model}",
            custom_llm_provider=litellm.LlmProviders.BEDROCK.value,
        )
    elif config is not AmazonTitanImageGenerationConfig:
        litellm.get_model_info(model=model, custom_llm_provider=litellm.LlmProviders.BEDROCK.value)
    raise ValueError(f"No image price found for bedrock/{model}")


def _rust_xai_image_cost(
    model: str,
    image_response: ImageResponse,
    quality: str | None,
    n: int,
    params: Mapping[str, object],
    call_type: str | None,
    row: Mapping[str, object] | None = None,
) -> float | None:
    """The Rust cost core's price for an xAI call, on ``row`` for a deployment that sets its own prices."""
    if n < 0:
        return None
    extra_body: Final = params.get("extra_body")
    extra: Final = _IMAGE_REQUEST_PARAMS.validate_python(extra_body) if isinstance(extra_body, Mapping) else None
    requested: Final = {
        key: params[key] if key in params else (extra or {}).get(key) for key in ("quality", "resolution")
    }
    settled_quality: Final = quality or image_response.quality or requested["quality"] or None
    resolution: Final = requested["resolution"] or None
    if not isinstance(settled_quality, str | None) or not isinstance(resolution, str | None):
        return None
    return rust_image_cost(
        model,
        litellm.LlmProviders.XAI.value,
        {
            "images": n,
            "returned_images": len(image_response.data or ()),
            "quality": settled_quality,
            "resolution": resolution,
            "edit": call_type in _IMAGE_EDIT_CALL_TYPES,
        },
        row,
    )


def _xai_image_cost(
    model: str,
    image_response: ImageResponse,
    quality: str | None,
    n: int,
    optional_params: Mapping[str, object] | None,
    call_type: str | None,
    pricing: ModelInfo | None,
) -> float | None:
    """The cost xAI reported for the call, else the Rust cost core's price at the requested resolution. None for a
    call neither prices, which the default calculator bills: one on a deployment's flat image price or pixel
    price, which are billed ahead of the row's resolution prices."""
    from litellm.llms.xai.common_utils import xai_reported_cost_in_usd

    own: Final[Mapping[str, object]] = pricing or {}
    if own.get("input_cost_per_pixel") is not None:
        return None
    own_flat_price: Final = any(own.get(key) is not None for key in ("input_cost_per_image", "output_cost_per_image"))
    own_resolution_price: Final = any(
        own.get(key) is not None for key in ("output_cost_per_image_1K", "output_cost_per_image_2K")
    )
    reported_cost: Final = xai_reported_cost_in_usd(getattr(image_response.usage, "cost_in_usd_ticks", None))
    if reported_cost is not None and not (own_flat_price or own_resolution_price):
        return reported_cost
    if own_flat_price:
        return None
    return _rust_xai_image_cost(
        model,
        image_response,
        quality,
        n,
        optional_params or {},
        call_type,
        _deployment_row(model, litellm.LlmProviders.XAI.value, pricing),
    )


def _rust_token_image_cost(
    model: str,
    custom_llm_provider: str,
    image_response: ImageResponse,
    *,
    infer_full_cache_split: bool = False,
    images: int | None = None,
    row: Mapping[str, object] | None = None,
    flat: bool = False,
    report_token_cost: ImageTokenCostReporter | None = None,
    pricing: ModelInfo | None = None,
    reports_on_model_row: bool = True,
    bills_search_grounding: bool = False,
    vertex_location: str | None = None,
    service_tier: str | None = None,
    per_image_uplift: float = 1.0,
    token_priced_row: bool = False,
) -> float | None:
    """The Rust cost core's price for a call billed on the tokens its response reports, else on each returned image,
    or on the ``images`` the request asked for where the provider bills those. ``flat`` leaves the tokens out.
    A call billed on tokens hands ``report_token_cost`` its input and output shares, with the reasoning and cache
    lines read off the row Python read them off: ``pricing`` over the model's row, or with
    ``reports_on_model_row`` off and no ``pricing``, the row the model name resolves to. ``bills_search_grounding`` adds the provider's fee
    for the search grounding requests the usage reports, and ``per_image_uplift`` multiplies a ``flat`` price."""
    if (
        not flat
        and image_response.usage is not None
        and not all(hasattr(image_response.usage, count) for count in ("input_tokens", "output_tokens", "total_tokens"))
    ):
        # a usage object of another shape is read, or refused, by the Python calculator
        return None
    usage: Final = (
        None if flat else normalized_image_usage(image_response, infer_full_cache_split=infer_full_cache_split)
    )
    receipt: Final = rust_image_receipt(
        model,
        custom_llm_provider,
        {
            "returned_images": len(image_response.data or ()),
            **({} if usage is None else {"tokens": {"usage": billed_usage(usage), "itemized": True}}),
            **({} if images is None else {"images": images}),
            "token_priced_row": token_priced_row,
        },
        row,
        service_tier=service_tier,
        vertex_location=vertex_location,
    )
    if receipt is None:
        return None
    total: Final = receipt.total * per_image_uplift + (
        calculate_image_response_web_search_cost(
            image_response, custom_llm_provider, resolve_image_model_info(model, custom_llm_provider, pricing)
        )
        if bills_search_grounding and attribute_or_none(image_response.usage, "web_search_requests")
        else 0.0
    )
    if report_token_cost is None or flat:
        return total
    reported_row: Final = (
        resolve_image_model_info(model, custom_llm_provider, pricing)
        if pricing is not None or reports_on_model_row
        else None
    )
    reported_usage: Final = normalized_image_usage(
        image_response, reported_row, infer_full_cache_split=infer_full_cache_split
    )
    if reported_usage is not None:
        report_token_cost(
            receipt.prompt_cost,
            receipt.completion_cost,
            get_token_type_cost_breakdown(
                model=model,
                usage=reported_usage,
                custom_llm_provider=custom_llm_provider,
                model_info=reported_row
                if reported_row is not None
                else get_model_info(model=model, custom_llm_provider=custom_llm_provider),
                vertex_location=vertex_location,
                service_tier=service_tier,
                current_time=current_billing_time(),
            ),
        )
    return total


def _rust_first_token_image_cost(
    model: str,
    custom_llm_provider: str,
    image_response: ImageResponse,
    pricing: ModelInfo | None,
    report_token_cost: ImageTokenCostReporter | None,
    *,
    infer_full_cache_split: bool = False,
    images: int | None = None,
    reports_on_model_row: bool = True,
    bills_search_grounding: bool = False,
    vertex_location: str | None = None,
    service_tier: str | None = None,
    token_priced_row: bool = False,
) -> float | None:
    """The Rust cost core's price for a token-billed image call, on the Vertex AI location and service tier it ran
    on."""
    if images is not None and images < 0:
        return None
    return _rust_token_image_cost(
        model,
        custom_llm_provider,
        image_response,
        infer_full_cache_split=infer_full_cache_split,
        images=images,
        row=_deployment_row(model, custom_llm_provider, pricing),
        report_token_cost=report_token_cost,
        pricing=pricing,
        reports_on_model_row=reports_on_model_row,
        bills_search_grounding=bills_search_grounding,
        vertex_location=vertex_location,
        service_tier=service_tier,
        token_priced_row=token_priced_row,
    )


def gemini_image_cost(
    model: str,
    image_response: object,
    model_info: ModelInfo | None = None,
    *,
    report_token_cost: ImageTokenCostReporter | None = None,
) -> float:
    """A Gemini image generation or edit, priced by the Rust cost core: the tokens its usage reports, else each
    returned image, plus the search grounding fee. Raises for a model with no price row and for a usage the typed
    query cannot hold, where the Python calculator this replaced raised as well."""
    if not isinstance(image_response, ImageResponse):
        resolve_image_model_info(model, litellm.LlmProviders.GEMINI.value, model_info)
        raise ValueError(f"image_response must be of type ImageResponse got type={type(image_response)}")
    rust_cost: Final = _rust_first_token_image_cost(
        model,
        litellm.LlmProviders.GEMINI.value,
        image_response,
        model_info,
        report_token_cost,
        bills_search_grounding=True,
    )
    if rust_cost is not None:
        return rust_cost
    return _unpriced_image(model, litellm.LlmProviders.GEMINI.value, image_response, model_info)


def _unpriced_image(
    model: str, custom_llm_provider: str, image_response: ImageResponse, pricing: ModelInfo | None
) -> NoReturn:
    """Raise for an image call the Rust cost core declined: the lookup error for a model with no price row, the
    attribute error for a usage object of another shape, else a ``ValueError`` naming the call."""
    resolve_image_model_info(model, custom_llm_provider, pricing)
    normalized_image_usage(image_response)
    raise ValueError(f"The Rust cost core cannot price the image call reported for {custom_llm_provider}/{model}")


def vertex_ai_image_cost(
    model: str,
    image_response: ImageResponse,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
    service_tier: str | None = None,
    *,
    report_token_cost: ImageTokenCostReporter | None = None,
) -> float:
    """A Vertex AI image generation, priced by the Rust cost core: the tokens its usage reports on the location and
    service tier it ran on, else each returned image at the row's regional uplift, plus the search grounding fee.
    Raises where the Python calculator this replaced raised."""
    pricing: Final = model_info
    rust_cost: Final = _rust_first_token_image_cost(
        model,
        litellm.LlmProviders.VERTEX_AI.value,
        image_response,
        pricing,
        report_token_cost,
        vertex_location=vertex_location,
        service_tier=service_tier,
        bills_search_grounding=True,
    )
    if rust_cost is not None:
        return rust_cost
    if vertex_location is not None:
        # no token price: each returned image, at the row's regional uplift
        located_cost: Final = _rust_token_image_cost(
            model,
            litellm.LlmProviders.VERTEX_AI.value,
            image_response,
            row=_deployment_row(model, litellm.LlmProviders.VERTEX_AI.value, pricing),
            flat=True,
            pricing=pricing,
            bills_search_grounding=True,
            per_image_uplift=get_vertex_regional_endpoint_uplift(
                resolve_image_model_info(model, litellm.LlmProviders.VERTEX_AI.value, pricing), vertex_location
            ),
        )
        if located_cost is not None:
            return located_cost
    return _unpriced_image(model, litellm.LlmProviders.VERTEX_AI.value, image_response, pricing)


def _tencent_image_token_pricing(model_info: ModelInfo | None) -> ModelInfo | None:
    """A Tencent deployment's prices with its output token price also read as its image token price."""
    if model_info is None or model_info.get("output_cost_per_image_token") is not None:
        return model_info
    output_cost_per_token: Final = model_info.get("output_cost_per_token")
    if output_cost_per_token is None:
        return model_info
    priced: Final[ModelInfo] = {**model_info, "output_cost_per_image_token": output_cost_per_token}
    return priced


def _tencent_image_cost(
    model: str,
    image_response: ImageResponse,
    model_info: ModelInfo | None = None,
    *,
    report_token_cost: ImageTokenCostReporter | None = None,
) -> float:
    """A Tencent image call, priced by the Rust cost core: the tokens its usage reports, else each returned image,
    which is all a deployment that lists only a per-image price bills."""
    pricing: Final = _tencent_image_token_pricing(model_info)
    rust_cost: Final = _rust_token_image_cost(
        model,
        litellm.LlmProviders.TENCENT.value,
        image_response,
        row=_deployment_row(model, litellm.LlmProviders.TENCENT.value, pricing),
        flat=model_info is not None
        and model_info.get("output_cost_per_image") is not None
        and model_info.get("output_cost_per_image_token") is None
        and model_info.get("output_cost_per_token") is None,
        report_token_cost=report_token_cost,
        pricing=pricing,
    )
    if rust_cost is not None:
        return rust_cost
    return _unpriced_image(model, litellm.LlmProviders.TENCENT.value, image_response, pricing)


def _azure_ai_input_cost_per_pixel(resolved: ModelInfo) -> float:
    deployment_price: Final = get_cost_per_unit(resolved, "input_cost_per_pixel", default_value=None)
    if deployment_price is not None:
        return deployment_price
    model_cost_key: Final = resolved.get("key")
    shared_entry: Final = litellm.model_cost.get(model_cost_key) if model_cost_key is not None else None
    if shared_entry is None:
        return 0.0
    return shared_entry.get("input_cost_per_pixel") or 0.0


def azure_ai_image_cost(
    model: str,
    image_response: object,
    size: str | None = None,
    n: int | None = None,
    optional_params: Mapping[str, object] | None = None,
    model_info: ModelInfo | None = None,
    *,
    report_token_cost: ImageTokenCostReporter | None = None,
) -> float:
    """An Azure AI image generation, priced by the Rust cost core: the tokens its usage reports, else each requested
    image, else the pixels of each on a row priced per pixel. 0.0 on a row that lists none of those prices."""
    provider: Final = litellm.LlmProviders.AZURE_AI.value
    resolved: Final = resolve_image_model_info(model, provider, model_info)
    if not isinstance(image_response, ImageResponse):
        raise ValueError(f"image_response must be of type ImageResponse got type={type(image_response)}")
    images: Final = n if n is not None else len(image_response.data or ())
    rust_cost: Final = _rust_first_token_image_cost(
        model, provider, image_response, model_info, report_token_cost, infer_full_cache_split=True, images=images
    )
    if rust_cost is not None:
        return rust_cost
    if normalized_image_usage(image_response, resolved, infer_full_cache_split=True) is not None:
        return _unpriced_image(model, provider, image_response, model_info)
    output_cost_per_image: Final[float] = resolved.get("output_cost_per_image") or 0.0
    if output_cost_per_image:
        return output_cost_per_image * images
    if not _azure_ai_input_cost_per_pixel(resolved):
        return 0.0
    width: Final = optional_params.get("width") if optional_params else None
    height: Final = optional_params.get("height") if optional_params else None
    return default_image_cost_calculator(
        model=resolved.get("key", model),
        custom_llm_provider=provider,
        size=f"{width}x{height}"
        if type(width) is int and type(height) is int and width > 0 and height > 0
        else size or image_response.size,
        n=images,
        model_info=model_info,
    )


def _model_priced_image_cost(
    custom_llm_provider: str | None,
    model: str,
    image_response: ImageResponse,
    pricing: ModelInfo | None,
    report_token_cost: ImageTokenCostReporter | None,
    call_type: str | None,
) -> float | None:
    """The cost from the Rust cost core, else from the provider's own calculator. None when the provider has neither."""
    rust_cost: Final = (
        None
        if custom_llm_provider == litellm.LlmProviders.VOLCENGINE.value
        else _rust_returned_image_cost(model, custom_llm_provider, image_response, pricing, call_type)
    )
    if rust_cost is not None:
        return rust_cost
    calculator: Final = _model_priced_image_cost_calculator(
        custom_llm_provider, model, pricing, report_token_cost, call_type
    )
    return None if calculator is None else calculator(model=model, image_response=image_response, model_info=pricing)


class CostCalculatorUtils:
    @staticmethod
    def call_type_has_image_response(call_type: str) -> bool:
        """
        Returns True if the call type has an image response

        eg calls that have image response:
        - Image Generation
        - Image Edit
        - Passthrough Image Generation
        """
        return call_type in IMAGE_CALL_TYPES

    _call_type_has_image_response = call_type_has_image_response

    @staticmethod
    def route_image_generation_cost_calculator(
        model: str,
        completion_response: ImageResponse,
        custom_llm_provider: str | None = None,
        quality: str | None = None,
        n: int | None = None,
        size: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        call_type: str | None = None,
        model_info: ModelInfo | None = None,
        vertex_location: str | None = None,
        service_tier: str | None = None,
        *,
        report_token_cost: ImageTokenCostReporter | None = None,
    ) -> float:
        """
        Route the image generation cost calculator based on the custom_llm_provider

        ``model_info`` is the deployment's own price table. Its valid prices are laid over the shared
        cost-map entry and handed to the provider calculator, so per-image, per-pixel and per-token
        deployment prices all apply while provider logic (token-first billing, grounding surcharges,
        image counting) stays in one place. An unparseable price is logged and ignored.
        """
        resolved_size: Final = (
            size or completion_response.size or _requested_image_size(optional_params) or "1024-x-1024"
        )
        resolved_quality: Final = (
            quality or completion_response.quality or _requested_image_param(optional_params, "quality") or "standard"
        )
        resolved_n: Final = n if n is not None else (len(completion_response.data) if completion_response.data else 0)
        pricing: Final = deployment_pricing(model_info)
        if custom_llm_provider == litellm.LlmProviders.XAI.value:
            xai_cost: Final = _xai_image_cost(
                model, completion_response, quality, resolved_n, optional_params, call_type, pricing
            )
            if xai_cost is not None:
                return xai_cost
        model_priced_cost: Final = _model_priced_image_cost(
            custom_llm_provider, model, completion_response, pricing, report_token_cost, call_type
        )
        if model_priced_cost is not None:
            return model_priced_cost
        if custom_llm_provider == litellm.LlmProviders.VERTEX_AI.value:
            if isinstance(completion_response, ImageResponse):
                return vertex_ai_image_cost(
                    model,
                    completion_response,
                    pricing,
                    vertex_location,
                    service_tier,
                    report_token_cost=report_token_cost,
                )
        elif custom_llm_provider == litellm.LlmProviders.BEDROCK.value:
            if isinstance(completion_response, ImageResponse):
                return _bedrock_image_cost(model, completion_response, resolved_size, optional_params)
            raise TypeError("completion_response must be of type ImageResponse for bedrock image cost calculation")
        elif custom_llm_provider == litellm.LlmProviders.GEMINI.value:
            return gemini_image_cost(model, completion_response, pricing, report_token_cost=report_token_cost)
        elif custom_llm_provider == litellm.LlmProviders.AZURE_AI.value:
            return azure_ai_image_cost(
                model,
                completion_response,
                resolved_size,
                resolved_n,
                optional_params,
                pricing,
                report_token_cost=report_token_cost,
            )
        elif custom_llm_provider == litellm.LlmProviders.FAL_AI.value:
            from litellm.cost.image.providers.fal_ai import cost_calculator as fal_ai_image_cost_calculator

            return fal_ai_image_cost_calculator(
                model=model, image_response=completion_response, optional_params=optional_params, model_info=pricing
            )
        elif custom_llm_provider == litellm.LlmProviders.RUNWAYML.value:
            return runwayml_image_cost(
                model,
                completion_response,
                pricing,
                optional_params,
                size or completion_response.size or _requested_image_size(optional_params),
            )
        elif (
            custom_llm_provider == litellm.LlmProviders.OPENAI.value
            or custom_llm_provider == litellm.LlmProviders.AZURE.value
        ):
            usage_cost: Final = _openai_image_cost_from_usage(
                model, completion_response, custom_llm_provider, pricing, report_token_cost
            )
            if usage_cost is not None:
                return usage_cost
            return default_image_cost_calculator(
                model=model,
                quality=resolved_quality,
                custom_llm_provider=custom_llm_provider,
                n=resolved_n,
                size=resolved_size,
                optional_params=optional_params,
                model_info=pricing,
            )
        else:
            return default_image_cost_calculator(
                model=model,
                quality=resolved_quality,
                custom_llm_provider=custom_llm_provider,
                n=resolved_n,
                size=resolved_size,
                optional_params=optional_params,
                model_info=pricing,
            )
        return 0.0
