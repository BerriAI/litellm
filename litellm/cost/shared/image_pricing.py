from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.model_cost_table import published
from litellm.types.llms.openai import ImageGenerationRequestQuality
from litellm.types.utils import ModelInfo

_IMAGE_COST_INFO: Final = TypeAdapter(Mapping[str, object])
_IMAGE_PRICE: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)
_IMAGE_UNIT_PRICE_KEYS: Final[tuple[str, ...]] = (
    "input_cost_per_image",
    "output_cost_per_image",
    "input_cost_per_pixel",
)


def prices_image_units(model_info: ModelInfo) -> bool:
    """Whether the price table sets a per-image or per-pixel price for ``default_image_cost_calculator`` to bill."""
    return any(model_info.get(key) is not None for key in _IMAGE_UNIT_PRICE_KEYS)


def _plain_price(value: object) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0)


def _rust_first_listed_unit_cost(
    matched_model: str | None,
    custom_llm_provider: str | None,
    deployment_cost_info: Mapping[str, object] | None,
    image_count: int,
    height: int,
    width: int,
) -> float | None:
    """The Rust cost core's price for the first unit price listed, on the deployment's own table when it lists one
    and else on the cost map row. None for a count or a price the typed query cannot hold, which Python bills."""
    from litellm.cost.shared.rust_routes import rust_image_cost

    if type(image_count) is not int or image_count < 0 or height < 0 or width < 0:
        return None
    own_prices: Final = {
        key: value for key in _IMAGE_UNIT_PRICE_KEYS if (value := (deployment_cost_info or {}).get(key)) is not None
    }
    if not all(_plain_price(value) for value in own_prices.values()):
        return None
    if not own_prices and matched_model is None:
        return None
    provider: Final = custom_llm_provider or ""
    return rust_image_cost(
        matched_model or "",
        provider,
        {"images": image_count, "size": {"height": height, "width": width}, "first_listed_unit": True},
        {"litellm_provider": provider, **own_prices} if own_prices else None,
    )


def default_image_cost_calculator(
    model: str,
    custom_llm_provider: str | None = None,
    quality: str | None = None,
    n: int | None = 1,
    size: str | None = "1024-x-1024",
    optional_params: Mapping[str, object] | None = None,
    model_info: ModelInfo | None = None,
) -> float:
    requested_size: Final = size or "1024-x-1024"
    size_str: Final = (
        requested_size.replace("x", "-x-") if "x" in requested_size and "-x-" not in requested_size else requested_size
    )
    height, width = map(int, size_str.split("-x-"))
    model_name_without_custom_llm_provider: Final = (
        model.replace(f"{custom_llm_provider}/", "")
        if custom_llm_provider and model.startswith(f"{custom_llm_provider}/")
        else None
    )
    base_model_name: Final = (
        f"{custom_llm_provider}/{size_str}/{model_name_without_custom_llm_provider}"
        if model_name_without_custom_llm_provider is not None
        else f"{size_str}/{model}"
    )
    model_name_with_quality: Final = f"{quality}/{base_model_name}" if quality else base_model_name
    provider_first_model_name_with_quality: Final = (
        f"{custom_llm_provider}/{quality}/{size_str}/{model_name_without_custom_llm_provider or model}"
        if quality and custom_llm_provider
        else None
    )
    model_name_with_v2_quality: Final = f"{ImageGenerationRequestQuality.HIGH.value}/{base_model_name}"
    verbose_logger.debug("Looking up cost for models: %s, %s", model_name_with_quality, base_model_name)
    model_without_provider: Final = f"{size_str}/{model.split('/')[-1]}"
    model_with_quality_without_provider: Final = (
        f"{quality}/{model_without_provider}" if quality else model_without_provider
    )
    models_to_check: Final = (
        model_name_with_quality,
        provider_first_model_name_with_quality,
        base_model_name,
        model_name_with_v2_quality,
        model_with_quality_without_provider,
        model_without_provider,
        model,
        model_name_without_custom_llm_provider,
    )
    cost_map: Final = published()
    matched_model: Final = next(
        (candidate for candidate in models_to_check if candidate is not None and candidate in cost_map), None
    )
    if matched_model is None and model_info is None:
        raise Exception(f"Model not found in cost map. Tried checking {models_to_check}")

    shared_cost_info: Final = (
        _IMAGE_COST_INFO.validate_python(cost_map[matched_model]) if matched_model is not None else None
    )
    deployment_cost_info: Final = _IMAGE_COST_INFO.validate_python(model_info) if model_info is not None else None
    price_tables: Final = tuple(table for table in (deployment_cost_info, shared_cost_info) if table is not None)
    image_count: Final = n if n is not None else 1
    rust_cost: Final = _rust_first_listed_unit_cost(
        matched_model, custom_llm_provider, deployment_cost_info, image_count, height, width
    )
    if rust_cost is not None:
        return rust_cost
    unit_counts: Final = (
        ("input_cost_per_image", image_count),
        ("output_cost_per_image", image_count),
        ("input_cost_per_pixel", height * width * image_count),
    )
    table_costs: Final = (
        next(
            (
                price * units
                for key, units in unit_counts
                if (price := _IMAGE_PRICE.validate_python(table.get(key))) is not None
            ),
            None,
        )
        for table in price_tables
    )
    cost: Final = next((table_cost for table_cost in table_costs if table_cost is not None), None)
    if cost is None:
        raise Exception(f"No pricing information found for model {model}. Tried checking {models_to_check}")
    return cost
