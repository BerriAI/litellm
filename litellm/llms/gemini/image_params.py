import math
import re
from collections.abc import Mapping, Sequence
from itertools import chain
from types import MappingProxyType
from typing import Final, NoReturn

from pydantic import ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import camel_case_keys
from litellm.llms.gemini.common_utils import (
    GEMINI_IMAGE_ASPECT_RATIOS,
    GEMINI_IMAGE_SIZE_TO_ASPECT_RATIO,
    gemini_image_row,
    map_openai_size_to_gemini_image_config,
)
from litellm.types.images.main import IMAGE_CONFIG_FIELDS, UnsupportedImageParam
from litellm.types.llms.openai import OpenAIImageGenerationOptionalParams

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_STRINGS: Final = TypeAdapter(tuple[str, ...])
_EMPTY: Final[Mapping[str, object]] = MappingProxyType({})
_FLAT_IMAGE_SETTINGS: Final = MappingProxyType(
    {"aspectRatio": ("aspectRatio", "aspect_ratio"), "imageSize": ("imageSize", "image_size")}
)
_GEMINI_IMAGE_SIZE_TIERS: Final = ("512", "1K", "2K", "4K", "8K")
_GEMINI_IMAGE_SIZE_ALIASES: Final = MappingProxyType({"512P": "512", "512PX": "512"})
_GEMINI_IMAGE_SIZE_DIMENSIONS: Final = re.compile(r"[1-9][0-9]*x[1-9][0-9]*")
_OPENAI_IMAGE_PARAM_NO_OPS: Final = MappingProxyType(
    {"background": ("auto", "opaque"), "moderation": ("auto",), "output_compression": (100,)}
)

GEMINI_IMAGE_PARAMS: Final[tuple[OpenAIImageGenerationOptionalParams, ...]] = (
    "n",
    "size",
    "imageConfig",
    "image_config",
    "aspectRatio",
    "aspect_ratio",
    "imageSize",
    "image_size",
)
GEMINI_IMAGE_GENERATION_PARAMS: Final[tuple[OpenAIImageGenerationOptionalParams, ...]] = (
    *GEMINI_IMAGE_PARAMS,
    "background",
    "moderation",
    "output_compression",
    "tools",
    "web_search_options",
)
GEMINI_IMAGE_EDIT_PARAMS: Final[tuple[str, ...]] = (*GEMINI_IMAGE_PARAMS, "background", "output_compression", "images")


def raise_unsupported_image_param(rejection: UnsupportedImageParam, model: str, llm_provider: str) -> NoReturn:
    raise litellm.UnsupportedParamsError(
        model=model,
        llm_provider=llm_provider,
        message=f"`{rejection.param}` {rejection.reason} for {model}. "
        "To drop it from the call, set `litellm.drop_params = True`.",
    )


def _image_config_object(value: object) -> Mapping[str, object] | None:
    try:
        config: Final = (
            _JSON_OBJECT.validate_json(value) if isinstance(value, str) else _JSON_OBJECT.validate_python(value)
        )
    except ValidationError:
        return None
    return camel_case_keys(config)


def _size_image_config(
    size: object, model: str, drop_params: bool, aspect_ratios: Sequence[str] | None
) -> Mapping[str, object] | None:
    if size == "auto":
        return _EMPTY
    if (
        not isinstance(size, str)
        or (image_config := map_openai_size_to_gemini_image_config(size, model, drop_params, aspect_ratios)) is None
    ):
        return None

    width, height = map(int, size.lower().split("x"))
    aspect_ratio: Final = image_config.get("aspectRatio")
    if (
        aspect_ratio is not None
        and not math.isclose(GEMINI_IMAGE_ASPECT_RATIOS[aspect_ratio], width / height)
        and GEMINI_IMAGE_SIZE_TO_ASPECT_RATIO.get((width, height)) != aspect_ratio
    ):
        verbose_logger.warning("Gemini image size %s is approximated with aspectRatio %s", size, aspect_ratio)
    return MappingProxyType(image_config)


def _flat_image_settings(params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        field: next(params[alias] for alias in aliases if alias in params)
        for field, aliases in _FLAT_IMAGE_SETTINGS.items()
        if any(alias in params for alias in aliases)
    }


def _listed(row: Mapping[str, object], field: str) -> tuple[str, ...] | None:
    values: Final = row.get(field)
    return _STRINGS.validate_python(values) if isinstance(values, (list, tuple)) else None


def _is_gemini_image_setting(field: str, value: object, row: Mapping[str, object]) -> bool:
    if not isinstance(value, str):
        return False
    if field == "aspectRatio":
        listed_ratios: Final = _listed(row, "gemini_image_aspect_ratios")
        return value in (listed_ratios if listed_ratios is not None else tuple(GEMINI_IMAGE_ASPECT_RATIOS))
    if _is_pixel_image_size(value):
        return row.get("gemini_supports_custom_image_size") is not False
    tier: Final = _GEMINI_IMAGE_SIZE_ALIASES.get(value.upper(), value.upper())
    listed_sizes: Final = _listed(row, "gemini_image_sizes")
    return tier in (listed_sizes if listed_sizes is not None else _GEMINI_IMAGE_SIZE_TIERS)


def _is_pixel_image_size(value: object) -> bool:
    return isinstance(value, str) and _GEMINI_IMAGE_SIZE_DIMENSIONS.fullmatch(value) is not None


def _without_aspect_ratio(config: Mapping[str, object], drop: bool) -> Mapping[str, object]:
    return {key: value for key, value in config.items() if not (drop and key == "aspectRatio")}


def _usable_image_settings(
    config: Mapping[str, object], drop_params: bool, row: Mapping[str, object]
) -> Mapping[str, object]:
    return {
        key: value
        for key, value in config.items()
        if not drop_params or key not in _FLAT_IMAGE_SETTINGS or _is_gemini_image_setting(key, value, row)
    }


def _is_openai_image_no_op(param: str, value: object) -> bool:
    no_ops: Final = _OPENAI_IMAGE_PARAM_NO_OPS[param]
    return value in no_ops or (isinstance(value, str) and value in map(str, no_ops))


def _openai_image_param_rejection(params: Mapping[str, object]) -> UnsupportedImageParam | None:
    return next(
        (
            UnsupportedImageParam(param, f"only takes {' or '.join(map(repr, no_ops))}")
            for param, no_ops in _OPENAI_IMAGE_PARAM_NO_OPS.items()
            if param in params and not _is_openai_image_no_op(param, params[param])
        ),
        None,
    )


def map_gemini_image_params(
    params: Mapping[str, object], model: str, drop_params: bool, llm_provider: str
) -> Mapping[str, object] | UnsupportedImageParam:
    image_configs: Final = tuple(
        (alias, _image_config_object(params[alias])) for alias in IMAGE_CONFIG_FIELDS if alias in params
    )
    unmappable_alias: Final = next((alias for alias, config in image_configs if config is None), None)
    row: Final = gemini_image_row(model, llm_provider)
    size_config: Final = (
        _size_image_config(params["size"], model, drop_params, _listed(row, "gemini_image_aspect_ratios"))
        if "size" in params
        else _EMPTY
    )
    openai_param_rejection: Final = _openai_image_param_rejection(params)
    if unmappable_alias is not None and not drop_params:
        return UnsupportedImageParam(unmappable_alias, "must be a JSON object")
    if size_config is None and not drop_params:
        return UnsupportedImageParam("size", "must be 'auto' or '<width>x<height>'")
    if openai_param_rejection is not None and not drop_params:
        return openai_param_rejection
    mapped_configs: Final = tuple(config for _, config in image_configs if config is not None)
    usable_explicit_config: Final = _usable_image_settings(
        dict(chain.from_iterable(config.items() for config in reversed(mapped_configs))), drop_params, row
    )
    usable_flat_settings: Final = _usable_image_settings(_flat_image_settings(params), drop_params, row)
    pixel_size: Final = row.get("gemini_supports_custom_image_size") is not False and _is_pixel_image_size(
        usable_flat_settings.get("imageSize", usable_explicit_config.get("imageSize"))
    )
    explicit_config: Final = _without_aspect_ratio(usable_explicit_config, pixel_size and drop_params)
    size_settings: Final = {
        key: value for key, value in (size_config or _EMPTY).items() if key not in usable_explicit_config
    }
    return {
        **_without_aspect_ratio(size_settings, pixel_size),
        **_without_aspect_ratio(usable_flat_settings, pixel_size and drop_params),
        **({"imageConfig": dict(explicit_config)} if explicit_config else {}),
    }


def gemini_image_config(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **(_image_config_object(optional_params.get("imageConfig") or {}) or _EMPTY),
        **_flat_image_settings(optional_params),
    }
