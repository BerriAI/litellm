import os
from collections.abc import Mapping
from math import ceil, isfinite
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.cost.shared.image_token_cost import resolve_image_model_info
from litellm.cost.shared.rate_keys import deployment_pricing
from litellm.cost.video.pricing import video_clip_cost
from litellm.litellm_core_utils.core_helpers import get_provider_response_headers_from_hidden_params
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry
from litellm.types.utils import ImageObject, ImageResponse, ModelInfo

FAL_KEYED_PRICING_DEFAULT_QUALITY: Final[str] = "high"
_DEFAULT_KEYED_DIMENSIONS: Final[tuple[int, int]] = (1024, 768)
FAL_TEXT_TO_IMAGE_DEFAULT_SIZE: Final[str] = f"{_DEFAULT_KEYED_DIMENSIONS[0]}-x-{_DEFAULT_KEYED_DIMENSIONS[1]}"
FAL_PIXELS_PER_MEGAPIXEL: Final[int] = 1_048_576
FAL_NAMED_IMAGE_SIZES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "square_hd": "1024-x-1024",
        "square": "512-x-512",
        "portrait_4_3": "768-x-1024",
        "portrait_16_9": "576-x-1024",
        "landscape_4_3": "1024-x-768",
        "landscape_16_9": "1024-x-576",
    }
)

_OBJECT_MAP: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])

FAL_AI_QUEUE_DEFAULT_BASE: Final[str] = "https://queue.fal.run"
FAL_BILLABLE_UNITS_HEADER: Final[str] = "x-fal-billable-units"
_UNIT_RATE_FIELD: Final[str] = "output_cost_per_billable_unit"
_SQUARE_RESOLUTION_SUFFIX: Final[str] = "sq"
_PIXEL_AREA_FLAG: Final[str] = "fal_ai_uses_pixel_area_image_tiers"
_PIXEL_AREA_TIERS: Final[tuple[tuple[int, str], ...]] = (
    (768 * 768, "output_cost_per_image_768"),
    (1024 * 1024, "output_cost_per_image_1K"),
    (1536 * 1536, "output_cost_per_image_1.5K"),
    (2048 * 2048, "output_cost_per_image_2K"),
    (4096 * 4096, "output_cost_per_image_4K"),
)
_EVERY_REQUEST_PRICE_FIELDS: Final[frozenset[str]] = frozenset({"output_cost_per_image", "output_cost_per_video"})
_PIXEL_AREA_OVERRIDE_FIELDS: Final[frozenset[str]] = _EVERY_REQUEST_PRICE_FIELDS | {"output_cost_per_pixel"}


def fal_ai_queue_base() -> str:
    return os.getenv("FAL_AI_QUEUE_API_BASE") or FAL_AI_QUEUE_DEFAULT_BASE


def _keyed_size(optional_params: Mapping[str, object]) -> str | None:
    image_size: Final = optional_params.get("image_size")
    if image_size is None or image_size == "auto":
        return FAL_TEXT_TO_IMAGE_DEFAULT_SIZE
    if isinstance(image_size, Mapping):
        image_size_map: Final = _OBJECT_MAP.validate_python(image_size)
        width: Final = image_size_map.get("width")
        height: Final = image_size_map.get("height")
        if isinstance(width, int) and isinstance(height, int):
            return f"{width}-x-{height}"
        return None
    if isinstance(image_size, str):
        return FAL_NAMED_IMAGE_SIZES.get(image_size)
    return None


def _image_dimensions(image: object) -> tuple[int, int] | None:
    if not isinstance(image, ImageObject):
        return None
    raw_provider_specific_fields: Final = image.provider_specific_fields
    if not isinstance(raw_provider_specific_fields, Mapping):
        return None
    provider_specific_fields: Final = _OBJECT_MAP.validate_python(raw_provider_specific_fields)
    width: Final = provider_specific_fields.get("width")
    height: Final = provider_specific_fields.get("height")
    if type(width) is not int or width <= 0 or type(height) is not int or height <= 0:
        return None
    return width, height


def _keyed_quality(optional_params: Mapping[str, object]) -> str:
    raw_quality: Final = optional_params.get("quality")
    return raw_quality if isinstance(raw_quality, str) and raw_quality != "auto" else FAL_KEYED_PRICING_DEFAULT_QUALITY


def _parse_keyed_dimensions(size: str | None) -> tuple[int, int] | None:
    if size is None:
        return None
    parts: Final = tuple(size.split("-x-"))
    if len(parts) != 2:
        return None
    try:
        width, height = (int(part) for part in parts)
    except ValueError:
        return None
    return (width, height) if width > 0 and height > 0 else None


def _cost_map_keys() -> tuple[str, ...]:
    return tuple(key for key in (*litellm.model_cost,) if isinstance(key, str))


def _keyed_rows(model: str, quality: str) -> tuple[tuple[int, int, float], ...]:
    prefix: Final = f"fal_ai/{quality}/"
    suffix: Final = f"/{model}"
    return tuple(
        (width, height, float(raw_cost))
        for key in _cost_map_keys()
        if key.startswith(prefix) and key.endswith(suffix)
        for size in (key[len(prefix) : -len(suffix)],)
        for dimensions in (_parse_keyed_dimensions(size),)
        if dimensions is not None
        for entry in (_entry(key),)
        if entry is not None
        for raw_cost in (entry.get("output_cost_per_image"),)
        if isinstance(raw_cost, (int, float))
        for width, height in (dimensions,)
    )


def _keyed_cost_per_image(
    model: str,
    image: object,
    optional_params: Mapping[str, object],
) -> float | None:
    quality: Final = _keyed_quality(optional_params)
    rows: Final = _keyed_rows(model, quality)
    if not rows:
        return None
    target_dimensions: Final = (
        _image_dimensions(image) or _parse_keyed_dimensions(_keyed_size(optional_params)) or _DEFAULT_KEYED_DIMENSIONS
    )
    target_pixels: Final = target_dimensions[0] * target_dimensions[1]
    return min(rows, key=lambda row: (abs(row[0] * row[1] - target_pixels), row[0] * row[1]))[2]


def _flat_cost_per_image(
    image: object,
    output_cost_per_image: float,
    output_cost_per_pixel: float | None,
) -> float:
    dimensions: Final = _image_dimensions(image)
    if dimensions is None or output_cost_per_pixel is None:
        return output_cost_per_image
    return _per_pixel_cost(dimensions, output_cost_per_pixel)


def _per_pixel_cost(dimensions: tuple[int, int], output_cost_per_pixel: float) -> float:
    megapixels: Final = ceil(dimensions[0] * dimensions[1] / FAL_PIXELS_PER_MEGAPIXEL)
    return output_cost_per_pixel * FAL_PIXELS_PER_MEGAPIXEL * megapixels


def _registered_fields(raw_entry: object) -> frozenset[str]:
    return raw_entry.registered_fields if isinstance(raw_entry, AliasedCostEntry) else frozenset()


def _registers_another_output_price(raw_entry: object) -> bool:
    """
    An operator's ``register_model`` price replaces the catalog unit rate it did not name, unless the catalog
    row has an output price of its own besides that rate: there the operator changed one estimate of a
    row that still bills by the unit. A price that covers only some requests, such as one resolution's or a
    per-pixel one, leaves the unit rate in place, since the other requests would have no price without it.
    """
    registered: Final = _registered_fields(raw_entry)
    if _UNIT_RATE_FIELD in registered or not isinstance(raw_entry, Mapping):
        return False
    if not registered & _EVERY_REQUEST_PRICE_FIELDS:
        return False
    row: Final = _OBJECT_MAP.validate_python(raw_entry)
    other_prices: Final = frozenset(
        name
        for name, value in row.items()
        if name.startswith("output_cost_per_") and name != _UNIT_RATE_FIELD and value is not None
    )
    return bool(other_prices) and other_prices <= registered


def _raw_entry(key: str) -> object:
    return litellm.model_cost.get(key)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # global catalog is untyped


def _entry(key: str) -> Mapping[str, object] | None:
    raw_entry: Final = _raw_entry(key)
    unit_rate_replaced: Final = _registers_another_output_price(raw_entry)
    if not isinstance(raw_entry, Mapping):
        return None
    entry: Final = _OBJECT_MAP.validate_python(raw_entry)
    if unit_rate_replaced and _UNIT_RATE_FIELD in entry:
        return {name: value for name, value in entry.items() if name != _UNIT_RATE_FIELD}
    return entry


def _resolution_key(resolution: object) -> str | None:
    if isinstance(resolution, bool) or not isinstance(resolution, (int, str)):
        return None
    return str(resolution).removesuffix(_SQUARE_RESOLUTION_SUFFIX)


def _resolution_cost_per_image(entry: Mapping[str, object] | None, resolution: object) -> float | None:
    resolution_key: Final = _resolution_key(resolution)
    if entry is None or resolution_key is None:
        return None
    costs: Final = (entry.get(f"output_cost_per_image_{key}") for key in (resolution_key, resolution_key.upper()))
    return next((float(cost) for cost in costs if isinstance(cost, (int, float))), None)


def _uses_pixel_area_tiers(entry: Mapping[str, object]) -> bool:
    flags: Final = entry.get("provider_specific_entry")
    return isinstance(flags, Mapping) and _OBJECT_MAP.validate_python(flags).get(_PIXEL_AREA_FLAG) is True


def _pixel_area_cost_per_image(
    model: str, entry: Mapping[str, object] | None, dimensions: tuple[int, int] | None
) -> float | None:
    if entry is None or dimensions is None or not _uses_pixel_area_tiers(entry):
        return None
    registered: Final = _registered_fields(_raw_entry(f"{litellm.LlmProviders.FAL_AI.value}/{model}"))
    if registered & _PIXEL_AREA_OVERRIDE_FIELDS:
        return None
    area: Final = dimensions[0] * dimensions[1]
    rates: Final = (entry.get(field) for max_area, field in _PIXEL_AREA_TIERS if area <= max_area)
    return next((float(rate) for rate in rates if isinstance(rate, (int, float))), None)


def _entry_with_deployment_prices(
    entry: Mapping[str, object] | None, deployment_prices: Mapping[str, object] | None
) -> Mapping[str, object] | None:
    if entry is None or deployment_prices is None:
        return entry
    return None if deployment_prices.keys() & _PIXEL_AREA_OVERRIDE_FIELDS else {**entry, **deployment_prices}


def _sized_cost_per_image(
    model: str, entry: Mapping[str, object] | None, image: object, optional_params: Mapping[str, object]
) -> float | None:
    dimensions: Final = _image_dimensions(image) or _parse_keyed_dimensions(_keyed_size(optional_params))
    area_cost: Final = _pixel_area_cost_per_image(model, entry, dimensions)
    if area_cost is not None:
        return area_cost
    return _keyed_cost_per_image(model=model, image=image, optional_params=optional_params)


def _header_billable_units(headers: Mapping[str, str] | None) -> float | None:
    raw_units: Final = None if headers is None else headers.get(FAL_BILLABLE_UNITS_HEADER)
    if raw_units is None:
        return None
    try:
        units: Final = float(raw_units)
    except ValueError:
        return None
    return units if isfinite(units) and units >= 0 else None


def fal_ai_reports_billable_units(headers: Mapping[str, str] | None) -> bool:
    return _header_billable_units(headers) is not None


def _billable_unit_rate(prices: Mapping[str, object] | None) -> float | None:
    unit_cost: Final = None if prices is None else prices.get(_UNIT_RATE_FIELD)
    if isinstance(unit_cost, bool) or not isinstance(unit_cost, (int, float)):
        return None
    return float(unit_cost)


def _billable_units_cost(prices: Mapping[str, object] | None, response: object) -> float | None:
    unit_cost: Final = _billable_unit_rate(prices)
    units: Final = _header_billable_units(get_provider_response_headers_from_hidden_params(response))
    if unit_cost is None or units is None:
        return None
    return unit_cost * units


def _requested_image_count(request_body: Mapping[str, object]) -> int:
    num_images: Final = request_body.get("num_images")
    return num_images if type(num_images) is int and num_images > 0 else 1


def _registered_cost_per_pixel(model: str, entry: Mapping[str, object]) -> float | None:
    registered: Final = _registered_fields(_raw_entry(f"{litellm.LlmProviders.FAL_AI.value}/{model}"))
    cost: Final = entry.get("output_cost_per_pixel") if "output_cost_per_pixel" in registered else None
    return float(cost) if isinstance(cost, (int, float)) else None


def _passthrough_cost_per_image(
    model: str, entry: Mapping[str, object], request_body: Mapping[str, object]
) -> float | None:
    resolution_cost: Final = _resolution_cost_per_image(entry, request_body.get("resolution"))
    if resolution_cost is not None:
        return resolution_cost
    dimensions: Final = _parse_keyed_dimensions(_keyed_size(request_body))
    area_cost: Final = _pixel_area_cost_per_image(model, entry, dimensions)
    if area_cost is not None:
        return area_cost
    per_pixel: Final = _registered_cost_per_pixel(model, entry)
    if dimensions is not None and per_pixel is not None:
        return _per_pixel_cost(dimensions, per_pixel)
    cost: Final = entry.get("output_cost_per_image")
    return float(cost) if isinstance(cost, (int, float)) else None


def _passthrough_entry(model: str) -> Mapping[str, object] | None:
    return _entry(f"{litellm.LlmProviders.FAL_AI.value}/{model}")


def _passthrough_app_unit_rate(path: str) -> float | None:
    """
    Fal serves a queue result at `{owner}/{app}/requests/{id}`, without the endpoint's subpath, so a
    result can only be priced when every cost map entry at or under that path has the same unit rate.
    When the unit rates differ, the one an operator registered is the app's rate. An entry whose unit rate
    an operator replaced with their own price is billed at submit and never from a result, so it is not counted.
    """
    key: Final = f"{litellm.LlmProviders.FAL_AI.value}/{path}"
    prefix: Final = f"{key}/"
    rows: Final = tuple(
        (
            _billable_unit_rate(_entry(candidate)),
            _UNIT_RATE_FIELD in _registered_fields(_raw_entry(candidate)),
        )
        for candidate in _cost_map_keys()
        if (candidate == key or candidate.startswith(prefix))
        and not _registers_another_output_price(_raw_entry(candidate))
    )
    rates: Final = frozenset(rate for rate, _ in rows)
    if len(rates) == 1:
        return next(iter(rates))
    registered_rates: Final = frozenset(rate for rate, registered in rows if registered)
    return next(iter(registered_rates)) if None not in rates and len(registered_rates) == 1 else None


def fal_ai_passthrough_bills_from_result(model: str) -> bool:
    app: Final = "/".join(model.split("/")[:2])
    unit_rate: Final = _billable_unit_rate(_passthrough_entry(model))
    return unit_rate is not None and unit_rate == _passthrough_app_unit_rate(app)


def fal_ai_passthrough_result_cost(path: str, response_headers: Mapping[str, str]) -> float | None:
    unit_cost: Final = _passthrough_app_unit_rate(path)
    units: Final = _header_billable_units(response_headers)
    if unit_cost is None or units is None:
        return None
    return unit_cost * units


def fal_ai_passthrough_cost(model: str, request_body: Mapping[str, object]) -> float | None:
    entry: Final = _passthrough_entry(model)
    if entry is None or entry.get(_UNIT_RATE_FIELD) is not None:
        return None
    clip_cost: Final = video_clip_cost(entry, request_body.get("duration"), request_body.get("resolution"))
    if clip_cost is not None:
        return clip_cost
    cost_per_video: Final = entry.get("output_cost_per_video")
    if isinstance(cost_per_video, (int, float)):
        return float(cost_per_video)
    cost_per_image: Final = _passthrough_cost_per_image(model, entry, request_body)
    if cost_per_image is None:
        return None
    return cost_per_image * _requested_image_count(request_body)


def cost_calculator(
    model: str,
    image_response: object,
    optional_params: Mapping[str, object] | None = None,
    model_info: ModelInfo | None = None,
) -> float:
    """
    fal.ai image generation cost calculator
    """
    if not isinstance(image_response, ImageResponse):
        raise ValueError(f"image_response must be of type ImageResponse got type={type(image_response)}")
    normalized_model: Final = model.removeprefix(f"{litellm.LlmProviders.FAL_AI.value}/")
    images: Final = tuple(image_response.data or ())
    deployment_prices: Final = deployment_pricing(model_info)
    deployment_billable_units_cost: Final = _billable_units_cost(deployment_prices, image_response)
    if deployment_billable_units_cost is not None:
        return deployment_billable_units_cost
    deployment_cost_per_image: Final = (
        None if deployment_prices is None else deployment_prices.get("output_cost_per_image")
    )
    if deployment_cost_per_image is not None:
        return deployment_cost_per_image * len(images)
    entry: Final = _entry(f"{litellm.LlmProviders.FAL_AI.value}/{normalized_model}")
    billable_units_cost: Final = _billable_units_cost(entry, image_response)
    if billable_units_cost is not None:
        return billable_units_cost
    params: Final[Mapping[str, object]] = optional_params or MappingProxyType({})
    resolution_cost_per_image: Final = _resolution_cost_per_image(entry, params.get("resolution"))
    if resolution_cost_per_image is not None:
        return resolution_cost_per_image * len(images)
    sized_entry: Final = _entry_with_deployment_prices(entry, deployment_prices)
    keyed_costs: Final = tuple(_sized_cost_per_image(normalized_model, sized_entry, image, params) for image in images)
    if not any(cost is None for cost in keyed_costs):
        return sum(cost for cost in keyed_costs if cost is not None)
    resolved_model_info: Final = resolve_image_model_info(
        model=normalized_model,
        custom_llm_provider=litellm.LlmProviders.FAL_AI.value,
        model_info=deployment_prices,
    )
    raw_output_cost_per_image: Final = resolved_model_info.get("output_cost_per_image")
    output_cost_per_image: Final = (
        float(raw_output_cost_per_image) if isinstance(raw_output_cost_per_image, (int, float)) else 0.0
    )
    raw_output_cost_per_pixel: Final = resolved_model_info.get("output_cost_per_pixel")
    output_cost_per_pixel: Final = (
        float(raw_output_cost_per_pixel) if isinstance(raw_output_cost_per_pixel, (int, float)) else None
    )
    return sum(
        keyed_cost
        if keyed_cost is not None
        else _flat_cost_per_image(
            image=image,
            output_cost_per_image=output_cost_per_image,
            output_cost_per_pixel=output_cost_per_pixel,
        )
        for image, keyed_cost in zip(images, keyed_costs)
    )
