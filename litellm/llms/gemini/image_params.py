import math
import re
from collections.abc import Mapping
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
    gemini_image_aspect_ratios,
    map_openai_size_to_gemini_image_config,
    supports_gemini_image_size,
)
from litellm.types.images.main import IMAGE_CONFIG_FIELDS, UnsupportedImageParam
from litellm.types.llms.openai import OpenAIImageGenerationOptionalParams

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_EMPTY: Final[Mapping[str, object]] = MappingProxyType({})
_FLAT_IMAGE_SETTINGS: Final = MappingProxyType(
    {"aspectRatio": ("aspectRatio", "aspect_ratio"), "imageSize": ("imageSize", "image_size")}
)
# Google's 400 for an unknown imageSize lists the tiers or '<width>x<height>' as the accepted forms (2026-12-28)
_GEMINI_IMAGE_SIZE_TIERS: Final = frozenset(("512", "1K", "2K", "4K", "8K"))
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


def _size_image_config(size: object, model: str, drop_params: bool) -> Mapping[str, object] | None:
    if size == "auto":
        return _EMPTY
    if (
        not isinstance(size, str)
        or (image_config := map_openai_size_to_gemini_image_config(size, model, drop_params)) is None
    ):
        return None

    width, height = map(int, size.lower().split("x"))
    aspect_ratio: Final = image_config["aspectRatio"]
    if (
        not math.isclose(GEMINI_IMAGE_ASPECT_RATIOS[aspect_ratio], width / height)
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


def _is_gemini_image_setting(field: str, value: object, model: str) -> bool:
    if field == "aspectRatio":
        return value in gemini_image_aspect_ratios(model)
    return (
        isinstance(value, str)
        and (value in _GEMINI_IMAGE_SIZE_TIERS or _GEMINI_IMAGE_SIZE_DIMENSIONS.fullmatch(value) is not None)
        and supports_gemini_image_size(model)
    )


def _usable_image_settings(config: Mapping[str, object], model: str, drop_params: bool) -> Mapping[str, object]:
    return {
        key: value
        for key, value in config.items()
        if not drop_params or key not in _FLAT_IMAGE_SETTINGS or _is_gemini_image_setting(key, value, model)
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
    params: Mapping[str, object], model: str, drop_params: bool
) -> Mapping[str, object] | UnsupportedImageParam:
    image_configs: Final = tuple(
        (alias, _image_config_object(params[alias])) for alias in IMAGE_CONFIG_FIELDS if alias in params
    )
    unmappable_alias: Final = next((alias for alias, config in image_configs if config is None), None)
    size_config: Final = _size_image_config(params["size"], model, drop_params) if "size" in params else _EMPTY
    openai_param_rejection: Final = _openai_image_param_rejection(params)
    if unmappable_alias is not None and not drop_params:
        return UnsupportedImageParam(unmappable_alias, "must be a JSON object")
    if size_config is None and not drop_params:
        return UnsupportedImageParam("size", "must be 'auto' or '<width>x<height>'")
    if openai_param_rejection is not None and not drop_params:
        return openai_param_rejection
    mapped_configs: Final = tuple(config for _, config in image_configs if config is not None)
    explicit_config: Final = _usable_image_settings(
        dict(chain.from_iterable(config.items() for config in reversed(mapped_configs))), model, drop_params
    )
    return {
        **{key: value for key, value in (size_config or _EMPTY).items() if key not in explicit_config},
        **_usable_image_settings(_flat_image_settings(params), model, drop_params),
        **({"imageConfig": dict(explicit_config)} if explicit_config else {}),
    }


def gemini_image_config(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **(_image_config_object(optional_params.get("imageConfig") or {}) or _EMPTY),
        **_flat_image_settings(optional_params),
    }
