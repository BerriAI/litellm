import re
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final, TypeVar

from pydantic import ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.prompt_templates.image_handling import (
    RemoteMedia,
    async_convert_urls_to_base64,
    convert_url_to_base64,
)
from litellm.llms.vertex_ai.gemini.transformation import process_gemini_media, should_inline_remote_media
from litellm.types.images.main import UnsupportedImageParam
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.llms.vertex_ai import PartType


class _ImageReference(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    image_url: str


_Request = TypeVar("_Request")
_REFERENCE: Final = TypeAdapter(_ImageReference)
_ENTRIES: Final = TypeAdapter(tuple[object, ...])
_REFERENCE_URLS: Final = TypeAdapter(tuple[str, ...])
_INLINE_URL: Final = re.compile(r"(https?)://|data:(image/[^;,]+)(?:;[^;,]*)*;base64,", re.IGNORECASE)
_REMOTE_URL_PREFIXES: Final = ("http://", "https://")
_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
_UNREADABLE_IMAGES: Final = UnsupportedImageParam(
    "images", 'takes only a list of {"image_url": "<http(s) or base64 image data URL>"} objects'
)


def _plain_form(url: str) -> str | None:
    match: Final = _INLINE_URL.match(url)
    if match is None:
        return None
    scheme, media_type = match.groups()
    prefix: Final = f"{scheme.lower()}://" if scheme else f"data:{media_type.lower()};base64,"
    return prefix + url[match.end() :]


def _reference_url(entry: object) -> str | None:
    try:
        url: Final = _REFERENCE.validate_python(entry).image_url
    except ValidationError:
        return None
    return _plain_form(url)


def _entries(images: object) -> tuple[object, ...] | None:
    try:
        return _ENTRIES.validate_json(images) if isinstance(images, str) else _ENTRIES.validate_python(images)
    except ValidationError:
        return None


def image_reference_urls(params: Mapping[str, object], drop_params: bool) -> tuple[str, ...] | UnsupportedImageParam:
    if "images" not in params:
        return ()
    entries: Final = _entries(params["images"])
    urls: Final = (None,) if entries is None else tuple(map(_reference_url, entries))
    if None in urls and not drop_params:
        return _UNREADABLE_IMAGES
    return tuple(url for url in urls if url is not None)


def _mapped_reference_urls(params: Mapping[str, object]) -> tuple[str, ...]:
    return _REFERENCE_URLS.validate_python(params.get("images", ()))


def _urls_the_proxy_downloads(urls: tuple[str, ...], custom_llm_provider: str) -> tuple[str, ...]:
    should_inline: Final = should_inline_remote_media(custom_llm_provider)
    return tuple(
        dict.fromkeys(
            url
            for url in urls
            if url.startswith(_REMOTE_URL_PREFIXES) and should_inline(RemoteMedia(url, _NO_FIELDS, "image_url"))
        )
    )


def image_reference_parts(params: Mapping[str, object], model: str, custom_llm_provider: str) -> tuple[PartType, ...]:
    urls: Final = _mapped_reference_urls(params)
    downloads: Final = _urls_the_proxy_downloads(urls, custom_llm_provider)
    data_urls: Final = MappingProxyType({url: convert_url_to_base64(url) for url in downloads})
    return tuple(
        process_gemini_media(data_urls.get(url, url), model=model, custom_llm_provider=custom_llm_provider)
        for url in urls
    )


async def _with_downloaded_image_references(
    params: Mapping[str, object], custom_llm_provider: str
) -> Mapping[str, object]:
    urls: Final = _mapped_reference_urls(params)
    downloads: Final = _urls_the_proxy_downloads(urls, custom_llm_provider)
    if not downloads:
        return params
    data_urls: Final = MappingProxyType(
        dict(zip(downloads, await async_convert_urls_to_base64(downloads), strict=True))
    )
    return {**params, "images": tuple(data_urls.get(url, url) for url in urls)}


async def async_transform_with_image_references(
    image_edit_optional_request_params: Mapping[str, object],
    custom_llm_provider: str,
    transform: Callable[[Mapping[str, object]], _Request],
) -> _Request:
    return transform(await _with_downloaded_image_references(image_edit_optional_request_params, custom_llm_provider))
