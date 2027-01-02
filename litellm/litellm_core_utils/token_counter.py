# What is this?
## Helper utilities for token counting
import base64
import io
import logging
import math
import re
import struct
import sys
import threading
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, cached_property, partial, reduce
from itertools import accumulate, chain, islice, repeat, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, cast

import anyio
import anyio.lowlevel
import httpx
import tiktoken
from pydantic import BaseModel, TypeAdapter
from tiktoken.model import MODEL_TO_ENCODING
from typing_extensions import ParamSpec, TypeVar, override

import litellm
from litellm import verbose_logger
from litellm._lazy_imports import get_default_encoding
from litellm.constants import (
    ANTHROPIC_IMAGE_MAX_LONG_EDGE_PX,
    ANTHROPIC_IMAGE_MAX_PIXELS,
    ANTHROPIC_IMAGE_PIXELS_PER_TOKEN,
    COST_MAP_KEY_MAX_SEGMENTS,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_TOKEN_COUNT,
    DEFAULT_IMAGE_WIDTH,
    DEFAULT_MAX_RECURSE_DEPTH,
    GEMINI_2_ONE_PAGE_PDF_TOKENS,
    GEMINI_2_PDF_PAGE_TOKENS,
    GEMINI_HIGH_PDF_PAGE_TOKENS,
    GEMINI_PDF_PAGE_TOKENS,
    MAX_IMAGE_URL_DOWNLOAD_SIZE_MB,
    MAX_LONG_SIDE_FOR_IMAGE_HIGH_RES,
    MAX_SHORT_SIDE_FOR_IMAGE_HIGH_RES,
    MAX_TILE_HEIGHT,
    MAX_TILE_WIDTH,
    OPENAI_CHAT_MODES,
    OPENAI_MODEL_NAME_MAX_DASHES,
    OPENAI_PDF_TEXT_PAGE_FRAMING_TOKENS,
    PDF_DATA_URL_PREFIX,
    PDF_MAX_FORM_XOBJECT_DEPTH,
    PDF_MAX_XOBJECT_DRAWS_PER_PAGE,
    TEXT_READ_PDF_DOCUMENT_TOKENS,
    TIKTOKEN_ENCODE_CHUNK_SIZE_CHARS,
    TOKEN_COUNTER_MAX_CONCURRENT_COUNTS,
    TOKEN_COUNTER_MAX_EXACT_CHARS,
    TRUNCATED_BASE64_MARKER,
)
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, has_attributes
from litellm.litellm_core_utils.prompt_templates.chat_template_tools import (
    OPENAI_TOOL_CHOICE_TOKENS,
    ChatTemplateToolSection,
    ToolChoiceTokens,
    chat_template_tool_choice_tokens,
    chat_template_tool_section,
)
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    convert_custom_tool_format_to_responses_shape,
)
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR, gemini_file_detail
from litellm.litellm_core_utils.tokenizer import HuggingFaceTokenizer, OpenAIEncoding

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding, HuggingFace
from litellm.litellm_core_utils.deployment_pricing import deployment_media_models, deployment_pricing_models
from litellm.litellm_core_utils.url_utils import safe_get
from litellm.llms.custom_httpx.http_handler import get_httpx_client, header_value
from litellm.rust_bridge.tokenizer import get_encoding
from litellm.types.llms.anthropic import (
    AnthropicContentParamSource,
    AnthropicContentParamSourceFileId,
    AnthropicContentParamSourceUrl,
    AnthropicMessagesDocumentParam,
    AnthropicMessagesImageParam,
    AnthropicMessagesTextParam,
    AnthropicMessagesToolResultParam,
    AnthropicMessagesToolUseParam,
    AnthropicSearchResultParam,
    CompactionBlock,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionDocumentObject,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionThinkingBlock,
    ChatCompletionToolParam,
    OpenAIMessageContentListBlock,
)
from litellm.types.utils import Message, SelectTokenizerResponse, is_custom_tool_fields


class UnsupportedContentTypeError(ValueError):
    pass


def _deployment_token_limit(
    model: str, custom_llm_provider: str | None, deployment_model_info: Mapping[str, object] | None, field: str
) -> int | None:
    from litellm.utils import own_token_limit, own_token_limit_applies

    own: Final = own_token_limit(deployment_model_info, field)
    return own if own is not None and own_token_limit_applies(model, custom_llm_provider, field) else None


def _looked_up_max_input_tokens(
    model: str, api_base: str | None, api_key: str | None, has_own_output_limit: bool
) -> object:
    from litellm.utils import get_model_info_for_call

    try:
        return get_model_info_for_call(model, None, api_base, api_key)["max_input_tokens"]
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model
        if has_own_output_limit:
            return None
        raise


def get_modified_max_tokens(
    model: str,
    base_model: str,
    messages: list[AllMessageValues] | None,
    user_max_tokens: int | None,
    buffer_perc: float | None,
    buffer_num: float | None,
    api_base: str | None = None,
    api_key: str | None = None,
    deployment_model_info: Mapping[str, object] | None = None,
    custom_llm_provider: str | None = None,
) -> int | None:
    """
    Params:

    Returns the user's max output tokens, adjusted for:
    - the size of input - for models where input + output can't exceed X
    - model max output tokens - for models where there is a separate output token limit

    A limit the deployment's own ``model_info`` sets counts where the catalog sets none for ``model``.
    """
    try:
        if user_max_tokens is None:
            return None

        own_max_output_tokens: Final = _deployment_token_limit(
            model, custom_llm_provider, deployment_model_info, "max_output_tokens"
        )
        max_output_tokens: Final = (
            own_max_output_tokens if own_max_output_tokens is not None else litellm.get_max_tokens(model=base_model)
        )

        ## UNKNOWN MAX OUTPUT TOKENS - return user defined amount
        if max_output_tokens is None:
            return user_max_tokens

        input_tokens = litellm.token_counter(model=base_model, messages=messages)

        # token buffer
        if buffer_perc is None:
            buffer_perc = 0.1
        if buffer_num is None:
            buffer_num = 10
        token_buffer: Final = max(
            buffer_perc * input_tokens, buffer_num
        )  # give at least a 10 token buffer. token counting can be imprecise.

        input_tokens += int(token_buffer)
        verbose_logger.debug("max_output_tokens: %s, user_max_tokens: %s", max_output_tokens, user_max_tokens)
        ## CASE 1: model input + output can't exceed X - happens when max input = max output, e.g. gpt-3.5-turbo
        own_max_input_tokens: Final = _deployment_token_limit(
            model, custom_llm_provider, deployment_model_info, "max_input_tokens"
        )
        max_input_tokens: Final = (
            own_max_input_tokens
            if own_max_input_tokens is not None
            else _looked_up_max_input_tokens(model, api_base, api_key, own_max_output_tokens is not None)
        )
        if max_input_tokens == max_output_tokens:
            verbose_logger.debug("input_tokens: %s, max_output_tokens: %s", input_tokens, max_output_tokens)
            if input_tokens > max_output_tokens:
                pass  # allow call to fail normally - don't set max_tokens to negative.
            elif (
                user_max_tokens + input_tokens > max_output_tokens
            ):  # we can still modify to keep it positive but below the limit
                verbose_logger.debug(
                    "MODIFYING MAX TOKENS - user_max_tokens=%s, input_tokens=%s, max_output_tokens=%s",
                    user_max_tokens,
                    input_tokens,
                    max_output_tokens,
                )
                user_max_tokens = int(max_output_tokens - input_tokens)
        ## CASE 2: user_max_tokens> model max output tokens
        elif user_max_tokens > max_output_tokens:
            user_max_tokens = max_output_tokens

        verbose_logger.debug(
            "litellm.litellm_core_utils.token_counter.py::get_modified_max_tokens() - user_max_tokens: %s",
            user_max_tokens,
        )

        return user_max_tokens
    except Exception as e:
        verbose_logger.debug(
            "litellm.litellm_core_utils.token_counter.py::get_modified_max_tokens() - Error while checking max token limit: %s\nmodel=%s, base_model=%s",
            e,
            model,
            base_model,
        )
        return user_max_tokens


def resize_image_high_res(
    width: int,
    height: int,
    *,
    upscale_short_side: bool = False,
) -> tuple[int, int]:
    # Maximum dimensions for high res mode
    max_short_side: Final = MAX_SHORT_SIDE_FOR_IMAGE_HIGH_RES
    max_long_side: Final = MAX_LONG_SIDE_FOR_IMAGE_HIGH_RES

    longer_side: Final = max(width, height)
    shorter_side: Final = min(width, height)

    fits_without_resizing: Final = shorter_side <= max_short_side and longer_side <= max_long_side
    if longer_side <= max_short_side or (fits_without_resizing and not upscale_short_side):
        return width, height

    # Calculate the aspect ratio
    aspect_ratio: Final = longer_side / shorter_side

    # Resize based on the short side being 768px
    if width <= height:  # Portrait or square
        resized_width = max_short_side
        resized_height = int(resized_width * aspect_ratio)
        # if the long side exceeds the limit after resizing, adjust both sides accordingly
        if resized_height > max_long_side:
            resized_height = max_long_side
            resized_width = int(resized_height / aspect_ratio)
    else:  # Landscape
        resized_height = max_short_side
        resized_width = int(resized_height * aspect_ratio)
        # if the long side exceeds the limit after resizing, adjust both sides accordingly
        if resized_width > max_long_side:
            resized_width = max_long_side
            resized_height = int(resized_width / aspect_ratio)

    return resized_width, resized_height


# Test the function with the given example
def calculate_tiles_needed(
    resized_width: int,
    resized_height: int,
    tile_width: int = MAX_TILE_WIDTH,
    tile_height: int = MAX_TILE_HEIGHT,
) -> int:
    tiles_across: Final = (resized_width + tile_width - 1) // tile_width
    tiles_down: Final = (resized_height + tile_height - 1) // tile_height
    total_tiles: Final = tiles_across * tiles_down
    return total_tiles


def high_detail_image_token_upper_bound(base_tokens: int = 85, tile_tokens: int | None = None) -> int:
    largest_tile_count: Final = calculate_tiles_needed(
        MAX_LONG_SIDE_FOR_IMAGE_HIGH_RES, MAX_SHORT_SIDE_FOR_IMAGE_HIGH_RES
    )
    per_tile: Final = base_tokens * 2 if tile_tokens is None else tile_tokens
    return base_tokens + per_tile * largest_tile_count


def _unpack_ints(fmt: str, buffer: bytes) -> tuple[int, ...]:
    return struct.unpack(fmt, buffer)


def get_image_type(image_data: bytes) -> str | None:
    """take an image (really only the first ~100 bytes max are needed)
    and return 'png' 'gif' 'jpeg' 'webp' 'heic' or None. method added to
    allow deprecation of imghdr in 3.13"""

    if image_data[0:8] == b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a":
        return "png"

    if image_data[0:4] == b"GIF8" and image_data[5:6] == b"a":
        return "gif"

    if image_data[0:3] == b"\xff\xd8\xff":
        return "jpeg"

    if image_data[4:8] == b"ftyp":
        return "heic"

    if image_data[0:4] == b"RIFF" and image_data[8:12] == b"WEBP":
        return "webp"

    return None


def get_image_dimensions(
    data: str,
) -> tuple[int, int]:
    """
    Async Function to get the dimensions of an image from a URL or base64 encoded string.

    Args:
        data (str): The URL or base64 encoded string of the image.

    Returns:
        Tuple[int, int]: The width and height of the image.
    """
    img_data: bytes | None = None
    if data.startswith(("http://", "https://")):
        try:
            client: Final = get_httpx_client()
            response: Final[httpx.Response] = safe_get(client, data)
            max_bytes: Final = int(MAX_IMAGE_URL_DOWNLOAD_SIZE_MB * 1024 * 1024)
            content_length: Final[str | None] = header_value(response.headers, "Content-Length")
            if content_length is not None and int(content_length) > max_bytes:
                pass  # skip download; img_data stays None
            else:
                body: Final = response.read()
                if len(body) <= max_bytes:
                    img_data = body
        except Exception as error:
            raise ValueError(f"Could not fetch the image URL to read its dimensions: {error}") from error
        if img_data is None:
            raise ValueError(f"Image URL is larger than the {MAX_IMAGE_URL_DOWNLOAD_SIZE_MB} MB download limit")
    else:
        _header, separator, payload = data.partition(",")
        img_data = base64.b64decode(payload if separator else data)

    return _image_dimensions_from_bytes(img_data)


def _image_dimensions_from_bytes(img_data: bytes) -> tuple[int, int]:
    img_type: Final = get_image_type(img_data)

    if img_type == "png":
        w, h = _unpack_ints(">LL", img_data[16:24])
        return w, h
    elif img_type == "gif":
        w, h = _unpack_ints("<HH", img_data[6:10])
        return w, h
    elif img_type == "jpeg":
        with io.BytesIO(img_data) as fhandle:
            fhandle.seek(0)
            size = 2
            ftype = 0
            while not 0xC0 <= ftype <= 0xCF or ftype in (0xC4, 0xC8, 0xCC):
                fhandle.seek(size, 1)
                byte = fhandle.read(1)
                while ord(byte) == 0xFF:
                    byte = fhandle.read(1)
                ftype = ord(byte)
                size = _unpack_ints(">H", fhandle.read(2))[0] - 2
            fhandle.seek(1, 1)
            h, w = _unpack_ints(">HH", fhandle.read(4))
        return w, h
    elif img_type == "webp":
        # For WebP, the dimensions are stored at different offsets depending on the format
        # Check for VP8X (extended format)
        if img_data[12:16] == b"VP8X":
            w = _unpack_ints("<I", img_data[24:27] + b"\x00")[0] + 1
            h = _unpack_ints("<I", img_data[27:30] + b"\x00")[0] + 1
            return w, h
        # Check for VP8 (lossy format)
        elif img_data[12:16] == b"VP8 ":
            w = _unpack_ints("<H", img_data[26:28])[0] & 0x3FFF
            h = _unpack_ints("<H", img_data[28:30])[0] & 0x3FFF
            return w, h
        # Check for VP8L (lossless format)
        elif img_data[12:16] == b"VP8L":
            bits: Final = _unpack_ints("<I", img_data[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return w, h

    # return sensible default image dimensions if unable to get dimensions
    return DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT


def _auto_image_dimensions(data: str) -> tuple[int, int] | None:
    """Read bounded inline image data without fetching caller-supplied URLs."""
    if not data.startswith("data:image/"):
        return None
    max_bytes: Final = int(MAX_IMAGE_URL_DOWNLOAD_SIZE_MB * 1024 * 1024)
    max_encoded_length: Final = 4 * ((max_bytes + 2) // 3)
    # Bound allocations before splitting or decoding the data URL, including its header.
    if max_bytes <= 0 or len(data) > max_encoded_length + 128:
        return None
    header, separator, encoded = data.partition(",")
    if not separator or len(header) > 128 or not header.endswith(";base64") or len(encoded) > max_encoded_length:
        return None
    try:
        image_data: Final = base64.b64decode(encoded, validate=True)
        if len(image_data) > max_bytes or get_image_type(image_data) not in (
            "png",
            "gif",
            "jpeg",
            "webp",
        ):
            return None
        width, height = _image_dimensions_from_bytes(image_data)
    except (ValueError, TypeError, struct.error):
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height


def calculate_img_tokens(
    data: str,
    mode: Literal["low", "high", "auto"] = "auto",
    base_tokens: int = 85,  # openai default - https://openai.com/pricing
    use_default_image_token_count: bool = False,
    *,
    upscale_short_side: bool = True,
):
    """
    Calculate the number of tokens for an image.

    Args:
        data (str): The URL or base64 encoded string of the image.
        mode (Literal["low", "high", "auto"]): Auto uses high-detail tiles for readable inline images;
            URLs and unreadable images keep the base estimate without network I/O.
        base_tokens (int): The base number of tokens for an image.
        use_default_image_token_count (bool): When True, will NOT make a GET request to the image URL and instead return the default image dimensions.
        upscale_short_side (bool): When False, an image within the high detail limits keeps its own size.

    Returns:
        int: The number of tokens for the image.
    """
    if use_default_image_token_count:
        verbose_logger.debug("Using default image token count: %s", DEFAULT_IMAGE_TOKEN_COUNT)
        return DEFAULT_IMAGE_TOKEN_COUNT
    if mode == "low":
        return base_tokens
    if mode not in ("auto", "high"):
        return None
    dimensions: Final = _auto_image_dimensions(data) if mode == "auto" else get_image_dimensions(data=data)
    if dimensions is None:
        return base_tokens
    width, height = dimensions
    resized_width, resized_height = resize_image_high_res(
        width=width, height=height, upscale_short_side=upscale_short_side
    )
    tiles_needed_high_res = calculate_tiles_needed(resized_width=resized_width, resized_height=resized_height)
    tile_tokens: Final = (base_tokens * 2) * tiles_needed_high_res
    total_tokens: Final = base_tokens + tile_tokens
    return total_tokens


_IMAGE_HEADER_BASE64_CHARS: Final = 65_536
_JPEG_MAX_MARKERS_PAST_HEADER: Final = 1024
_VOYAGE_PIXELS_PER_TOKEN: Final = 560
_VOYAGE_BILLED_PIXEL_RANGE: Final = (50_000, 2_000_000)
_MAX_IMAGE_PATCHES: Final = 30_000
_ANTHROPIC_IMAGE_LIMITS: Final = MappingProxyType(
    {"claude-standard": (ANTHROPIC_IMAGE_MAX_LONG_EDGE_PX, 1568), "claude-high": (2576, 4784)}
)
_TILE_IMAGE_TOKEN_COSTS: Final = MappingProxyType(
    {
        "gpt-4o": (85, 170),
        "gpt-4.1": (85, 170),
        "gpt-4o-mini": (2833, 5667),
        "gpt-5": (70, 140),
        "gpt-5.1": (70, 140),
        "o1": (75, 150),
        "o1-pro": (75, 150),
        "o3": (75, 150),
    }
)
_NATIVE_SIZE_TILE_FAMILIES: Final = frozenset({"gpt-4o", "gpt-4.1"})
_PATCH_IMAGE_MULTIPLIERS: Final = MappingProxyType(
    {
        "gpt-6-astra": 1.2,
        "gpt-5.6-sol": 1.2,
        "gpt-5.6-terra": 1.2,
        "gpt-5.6-luna": 1.2,
        "gpt-5.5": 1.2,
        "gpt-5.4": 1.2,
        "gpt-5.4-mini": 1.2,
        "gpt-5.4-nano": 1.2,
        "gpt-5.2": 1.2,
        "gpt-4.1-mini": 1.62,
    }
)


@dataclass(frozen=True, slots=True)
class _CohereImagePolicy:
    patch_px: int
    overhead_patches: int
    tokens_per_patch: Fraction = Fraction(1)


_COHERE_IMAGE_MIN_PIXELS: Final = 3136
_COHERE_IMAGE_MAX_PIXELS: Final = 2_458_624
_COHERE_EMBED_IMAGE_POLICIES: Final = MappingProxyType(
    {
        "cohere/embed-v4.0": _CohereImagePolicy(28, 2),
        "cohere/embed-v5.0-pro": _CohereImagePolicy(32, 2),
        "cohere/embed-v5.0-fast": _CohereImagePolicy(32, 4),
        "bedrock/cohere.embed-v4:0": _CohereImagePolicy(28, 2, Fraction(98, 25)),
        "azure_ai/embed-v-4-0": _CohereImagePolicy(28, 2, Fraction(98, 25)),
    }
)


def _base64_bytes(data: str, payload_start: int, offset: int, length: int) -> bytes:
    first_group: Final = offset // 3
    end_group: Final = -(-(offset + length) // 3)
    decoded: Final = base64.b64decode(
        data[payload_start + first_group * 4 : payload_start + end_group * 4], validate=True
    )
    return decoded[offset - first_group * 3 : offset - first_group * 3 + length]


def _jpeg_bytes(data: str, payload_start: int, header: bytes, offset: int, length: int) -> bytes:
    if offset + length <= len(header):
        return header[offset : offset + length]
    return _base64_bytes(data, payload_start, offset, length)


def _jpeg_frame_dimensions(data: str, payload_start: int, header: bytes) -> tuple[int, int] | None:
    offset: int = 2  # rebind-ok: each segment's length says where the next marker starts, recursion is banned
    markers_past_header: int = 0  # rebind-ok: each marker past the header costs its own base64 decode
    for _ in range(len(header) + _JPEG_MAX_MARKERS_PAST_HEADER):
        if offset + 4 > len(header):
            markers_past_header = markers_past_header + 1
        if markers_past_header > _JPEG_MAX_MARKERS_PAST_HEADER:
            return None
        marker, marker_type, segment_length = _unpack_ints(">BBH", _jpeg_bytes(data, payload_start, header, offset, 4))
        if marker != 0xFF:
            return None
        if 0xC0 <= marker_type <= 0xCF and marker_type not in (0xC4, 0xC8, 0xCC):
            height, width = _unpack_ints(">HH", _jpeg_bytes(data, payload_start, header, offset + 5, 4))
            return width, height
        offset = offset + 1 if marker_type == 0xFF else offset + 2 + segment_length
    return None


def _inline_image_dimensions(data: str) -> tuple[int, int] | None:
    separator: Final = data.find(",", 0, 256)
    if not data.startswith("data:") or separator < 0 or not data[:separator].endswith(";base64"):
        return None
    encoded_header: Final = data[separator + 1 : separator + 1 + _IMAGE_HEADER_BASE64_CHARS]
    try:
        header: Final = base64.b64decode(encoded_header, validate=True)
        image_type: Final = get_image_type(header)
        if image_type not in ("png", "gif", "jpeg", "webp"):
            return None
        if image_type == "webp" and header[12:16] not in (b"VP8X", b"VP8 ", b"VP8L"):
            return None
        dimensions: Final = (
            _jpeg_frame_dimensions(data, separator + 1, header)
            if image_type == "jpeg"
            else _image_dimensions_from_bytes(header)
        )
    except (ValueError, TypeError, struct.error):
        return None
    if dimensions is None:
        return None
    width, height = dimensions
    return (width, height) if width > 0 and height > 0 else None


def _patch_image_limits(model: str, detail: str) -> tuple[int, int | None]:
    if model in ("gpt-5.2", "gpt-4.1-mini"):
        return (2048, 6144)
    original_default: Final = model in ("gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5")
    effective_detail: Final = ("original" if original_default else "high") if detail == "auto" else detail
    if effective_detail == "low":
        return (2048, 6144) if model in ("gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano") else (512, None)
    if effective_detail == "high":
        return (65_535 if model == "gpt-6-astra" else 2048, 2500)
    return (
        (65_535, None) if model in ("gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna") else (6000, 10_000)
    )


def _image_patch_count(width: int, height: int, max_dimension: int, budget: int | None) -> int:
    dimension_scale: Final = min(1.0, max_dimension / max(width, height))
    fitted_width: Final = max(1, round(width * dimension_scale))
    fitted_height: Final = max(1, round(height * dimension_scale))
    patches: Final = math.ceil(fitted_width / 32) * math.ceil(fitted_height / 32)
    if budget is None or patches <= budget:
        return patches
    shrink: Final = math.sqrt(32**2 * budget / (fitted_width * fitted_height))
    width_patches: Final = fitted_width * shrink / 32
    height_patches: Final = fitted_height * shrink / 32
    aligned_shrink: Final = shrink * min(
        math.floor(width_patches) / width_patches, math.floor(height_patches) / height_patches
    )
    resized_width: Final = max(1, math.floor(fitted_width * aligned_shrink))
    resized_height: Final = max(1, math.floor(fitted_height * aligned_shrink))
    return math.ceil(resized_width / 32) * math.ceil(resized_height / 32)


def _image_policy_model_name(model: str) -> str | None:
    provider, separator, provider_model = model.partition("/")
    if not separator:
        return model
    if provider == "openai":
        return provider_model
    if provider == "openrouter":
        return provider_model.removeprefix("openai/") if provider_model.startswith("openai/") else None
    if provider not in ("azure", "azure_ai"):
        return None
    catalog_entry: Final = as_str_mapping(
        cast(  # cast-ok: read-only view of the legacy string-keyed registry; as_str_mapping checks the entry
            Mapping[str, object], litellm.model_cost
        ).get(model)
    )
    if catalog_entry is not None and catalog_entry.get("litellm_provider") in ("azure", "azure_ai"):
        return provider_model.rsplit("/", 1)[-1]
    return provider_model.removeprefix("responses/").removeprefix("o_series/").removeprefix("openai/")


def _anthropic_image_family(model: str) -> str | None:
    from litellm.utils import get_potential_model_names

    provider, separator, _ = model.partition("/")
    if separator and provider not in (
        "anthropic",
        "anthropic_google_cloud",
        "bedrock",
        "bedrock_converse",
        "bedrock_mantle",
        "vertex_ai",
        "vertex_ai_beta",
        "azure_ai",
        "openrouter",
    ):
        return None
    candidates: Final = get_potential_model_names(model, provider if separator else "anthropic")
    catalog: Final = cast(Mapping[str, object], litellm.model_cost)  # cast-ok: read-only view of the legacy registry
    for candidate in dict.fromkeys(candidates.values()):
        if not isinstance(candidate, str):
            continue
        if (entry := as_str_mapping(catalog.get(candidate))) is None or entry.get("supports_vision") is not True:
            continue
        if (
            version := re.search(
                r"(?:^|[./])claude-(?:(?:haiku|sonnet|opus)-)?(\d+)(?:[-.](\d{1,2})(?!\d))?", candidate
            )
        ) is None:
            continue
        major, minor = int(version[1]), int(version[2] or 0)
        return "claude-high" if (major, minor) >= (4, 7) else "claude-standard"
    return None


def _anthropic_image_tokens(dimensions: tuple[int, int] | None, limits: tuple[int, int]) -> int:
    max_edge, token_budget = limits
    if dimensions is None:
        return token_budget
    long_edge, short_edge = max(dimensions), min(dimensions)
    aspect_ratio: Final = long_edge / short_edge

    def tokens_at_edge(edge: int) -> int:
        return math.ceil(edge / 28) * math.ceil(max(round(edge / aspect_ratio), 1) / 28)

    fitted_edge: Final = bisect_right(range(1, min(long_edge, max_edge) + 1), token_budget, key=tokens_at_edge)
    return tokens_at_edge(max(fitted_edge, 1))


def _cohere_embed_family_name(name: str, provider: str) -> str | None:
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    if provider != "bedrock":
        return f"{provider}/{name}"
    if "." not in name:
        return None
    return f"bedrock/{BedrockModelInfo.get_base_model(name)}"


def _cohere_embed_image_family(model: str) -> str | None:
    provider, separator, provider_model = model.partition("/")
    providers: Final = (provider,) if separator else ("cohere", "bedrock")
    families: Final = map(partial(_cohere_embed_family_name, provider_model if separator else model), providers)
    return next((family for family in families if family in _COHERE_EMBED_IMAGE_POLICIES), None)


def _round_half_up_to_patch(length: int, patch_px: int) -> int:
    return (2 * length + patch_px) // (2 * patch_px) * patch_px


def _cohere_image_patches(width: int, height: int, patch_px: int) -> int:
    rounded_width: Final = max(patch_px, _round_half_up_to_patch(width, patch_px))
    rounded_height: Final = max(patch_px, _round_half_up_to_patch(height, patch_px))
    if rounded_width * rounded_height >= _COHERE_IMAGE_MAX_PIXELS:
        shrink: Final = math.sqrt(width * height / _COHERE_IMAGE_MAX_PIXELS)
        return max(1, math.floor(width / shrink / patch_px)) * max(1, math.floor(height / shrink / patch_px))
    if rounded_width * rounded_height < _COHERE_IMAGE_MIN_PIXELS:
        grow: Final = math.sqrt(_COHERE_IMAGE_MIN_PIXELS / (width * height))
        return math.ceil(width * grow / patch_px) * math.ceil(height * grow / patch_px)
    return (rounded_width // patch_px) * (rounded_height // patch_px)


def _cohere_image_tokens(dimensions: tuple[int, int] | None, policy: _CohereImagePolicy) -> int:
    max_patches: Final = _COHERE_IMAGE_MAX_PIXELS // policy.patch_px**2
    patches: Final = (
        max_patches if dimensions is None else min(max_patches, _cohere_image_patches(*dimensions, policy.patch_px))
    )
    return math.ceil((patches + policy.overhead_patches) * policy.tokens_per_patch)


def _provider_image_family(model: str) -> str | None:
    return _anthropic_image_family(model) or _cohere_embed_image_family(model)


def _image_model_family(model: str) -> str | None:
    if model.startswith("voyage/"):
        return "voyage"
    provider_model: Final = _image_policy_model_name(model)
    if provider_model is None:
        return _provider_image_family(model)
    family: Final = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", provider_model)
    canonical: Final = litellm.azure_llms.get(f"azure/{family}", family) if model.startswith("azure/") else family
    return (
        canonical
        if canonical in _TILE_IMAGE_TOKEN_COSTS or canonical in _PATCH_IMAGE_MULTIPLIERS
        else _provider_image_family(model)
    )


def _bills_small_images_at_native_size(models: Sequence[str]) -> bool:
    return bool(models) and all(_image_model_family(model) in _NATIVE_SIZE_TILE_FAMILIES for model in models)


def _voyage_image_tokens(dimensions: tuple[int, int] | None, inline: bool) -> int:
    fewest, most = _VOYAGE_BILLED_PIXEL_RANGE
    unread_pixels: Final = most if inline else fewest
    pixels: Final = unread_pixels if dimensions is None else min(max(dimensions[0] * dimensions[1], fewest), most)
    return math.ceil(pixels / _VOYAGE_PIXELS_PER_TOKEN)


def _image_policy_tokens(family: str | None, dimensions: tuple[int, int] | None, detail: str, inline: bool) -> int:
    if family is None:
        return DEFAULT_IMAGE_TOKEN_COUNT
    if family == "voyage":
        return _voyage_image_tokens(dimensions, inline)
    cohere_policy: Final = _COHERE_EMBED_IMAGE_POLICIES.get(family)
    if cohere_policy is not None:
        return _cohere_image_tokens(dimensions, cohere_policy)
    anthropic_limits: Final = _ANTHROPIC_IMAGE_LIMITS.get(family)
    if anthropic_limits is not None:
        return _anthropic_image_tokens(dimensions, anthropic_limits)
    tile_costs: Final = _TILE_IMAGE_TOKEN_COSTS.get(family)
    multiplier: Final = _PATCH_IMAGE_MULTIPLIERS.get(family)
    if tile_costs is not None:
        base_tokens, tile_tokens = tile_costs
        if detail == "low":
            return base_tokens
        if dimensions is None:
            return high_detail_image_token_upper_bound(base_tokens, tile_tokens)
        width, height = dimensions
        scale: Final = min(1.0, 2048 / max(width, height), 768 / min(width, height))
        tiles: Final = calculate_tiles_needed(max(1, math.floor(width * scale)), max(1, math.floor(height * scale)))
        return base_tokens + tiles * tile_tokens
    if multiplier is None:
        return DEFAULT_IMAGE_TOKEN_COUNT
    max_dimension, patch_budget = _patch_image_limits(family, detail)
    patches: Final = (
        min(math.ceil(max_dimension / 32) ** 2, patch_budget if patch_budget is not None else _MAX_IMAGE_PATCHES)
        if dimensions is None
        else _image_patch_count(*dimensions, max_dimension, patch_budget)
    )
    return math.ceil(patches * multiplier)


def estimate_image_tokens(
    model: str | Sequence[str], data: str, detail: str = "auto", *, fallback_model: str | None = None
) -> int:
    """Estimate image policies from inline image headers, without fetching media."""
    return _estimate_image_tokens(
        model, partial(_inline_image_dimensions, data), detail, fallback_model, inline=data.startswith("data:")
    )


def _estimate_image_tokens(
    model: str | Sequence[str],
    dimensions: Callable[[], tuple[int, int] | None],
    detail: str,
    fallback_model: str | None = None,
    *,
    inline: bool,
) -> int:
    if detail not in ("low", "high", "auto", "original"):
        return DEFAULT_IMAGE_TOKEN_COUNT
    models: Final = (model,) if isinstance(model, str) else model
    fallback_family: Final = _image_model_family(fallback_model) if fallback_model is not None else None
    families: Final = tuple(
        dict.fromkeys(_image_model_family(candidate) or fallback_family for candidate in models or ("",))
    )
    if all(family is None for family in families):
        return DEFAULT_IMAGE_TOKEN_COUNT
    size: Final = dimensions()
    return max(_image_policy_tokens(family, size, detail, inline) for family in families)


_MEDIA_FILE_CHARS_PER_TOKEN: Final = 4
_EmbeddingInputT = TypeVar("_EmbeddingInputT")


def max_input_tokens(model: str) -> int | None:
    try:
        limit: Final = litellm.get_model_info(model).get("max_input_tokens")
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model
        return None
    return limit if isinstance(limit, int) and limit > 0 else None


def _media_file_tokens(data: str, models: Sequence[str]) -> int:
    text_estimate: Final = len(data) // _MEDIA_FILE_CHARS_PER_TOKEN
    ceilings: Final = tuple(map(max_input_tokens, models))
    known_ceilings: Final = tuple(ceiling for ceiling in ceilings if ceiling is not None)
    if not known_ceilings or len(known_ceilings) != len(ceilings):
        return text_estimate
    return min(text_estimate, max(known_ceilings))


def _block_str_field(block: Mapping[str, object], container: str, field: str) -> str | None:
    inner: Final = as_str_mapping(block.get(container))
    value: Final = inner.get(field) if inner is not None else None
    return value if isinstance(value, str) else None


def estimate_media_block_tokens(block: Mapping[str, object], models: Sequence[str], fallback_model: str | None) -> int:
    from litellm.litellm_core_utils.audio_utils.utils import estimate_audio_tokens

    match block.get("type"):
        case "input_audio":
            return estimate_audio_tokens(
                _block_str_field(block, "input_audio", "data"), models, fallback_model=fallback_model
            )
        case "file":
            return _media_file_tokens(_block_str_field(block, "file", "file_data") or "", models)
        case _:
            detail: Final = _block_str_field(block, "image_url", "detail")
            return estimate_image_tokens(
                models,
                _block_str_field(block, "image_url", "url") or "",
                "auto" if detail is None else detail,
                fallback_model=fallback_model,
            )


_PER_ITEM_DATA_URI_EMBEDDING_PROVIDERS: Final = frozenset({"vertex_ai", "gemini", "azure_ai", "voyage"})

_DataUriMediaScope: TypeAlias = Literal["per_item", "whole_batch"]


def _is_pdf_block(block: Mapping[str, object]) -> bool:
    return (_block_str_field(block, "file", "file_data") or "").startswith("data:application/pdf")


def _bedrock_base_model(resolved_model: str) -> str:
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    return BedrockModelInfo.get_base_model(resolved_model.removeprefix("async_invoke/"))


def _bedrock_data_uri_media_scope(
    resolved_model: str, media: Sequence[Mapping[str, object]], input_type: str | None
) -> _DataUriMediaScope | None:
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
    from litellm.utils import supports_embedding_image_input

    base_model: Final = _bedrock_base_model(resolved_model)
    if not supports_embedding_image_input(f"bedrock/{base_model}"):
        return None
    match BaseAWSLLM.get_bedrock_embedding_provider(base_model):
        case "cohere":
            return "whole_batch"
        case "twelvelabs":
            return "per_item" if input_type == "image" else None
        case "nova" if any(map(_is_pdf_block, media)):
            return None
        case _:
            return "per_item"


def _embedding_provider(model: str) -> tuple[str, str] | None:
    try:
        resolved_model, provider, _, _ = litellm.get_llm_provider(model=model)
    except litellm.exceptions.BadRequestError:
        return None
    return resolved_model, provider


def _is_twelvelabs_embedding_model(model: str) -> bool:
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    resolved: Final = _embedding_provider(model)
    return (
        resolved is not None
        and resolved[1] == "bedrock"
        and BaseAWSLLM.get_bedrock_embedding_provider(_bedrock_base_model(resolved[0])) == "twelvelabs"
    )


def _is_voyage_embedding_model(model: str) -> bool:
    resolved: Final = _embedding_provider(model)
    return resolved is not None and resolved[1] == "voyage"


def _data_uri_media_scope(
    model: str, media: Sequence[Mapping[str, object]], input_type: str | None, media_only_in_content: bool
) -> _DataUriMediaScope | None:
    from litellm.utils import supports_embedding_image_input

    resolved: Final = _embedding_provider(model)
    if resolved is None:
        return None
    resolved_model, provider = resolved
    if media_only_in_content != (provider == "voyage"):
        return None
    if provider == "bedrock":
        return _bedrock_data_uri_media_scope(resolved_model, media, input_type)
    if not supports_embedding_image_input(model):
        return None
    if provider == "cohere":
        return "whole_batch"
    return "per_item" if provider in _PER_ITEM_DATA_URI_EMBEDDING_PROVIDERS else None


def count_embedding_input_tokens(
    value: _EmbeddingInputT,
    media_models: Callable[[], Sequence[str]],
    fallback_model: str | None = None,
    input_type: str | None = None,
    source_images: Sequence[Mapping[str, object]] = (),
) -> tuple[_EmbeddingInputT, int, bool]:
    """The input left to count as text, the tokens of the media priced out of it, and whether it holds media
    no deployment prices, which stays in the text."""
    from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import embedding_item_count

    text, media_tokens, unpriced = _count_embedding_input(value, media_models, fallback_model, input_type)
    if not source_images:
        return text, media_tokens, unpriced
    models: Final = tuple(media_models())
    if not models or not all(map(_is_twelvelabs_embedding_model, models)):
        return text, media_tokens, unpriced
    source_tokens: Final = sum(estimate_media_block_tokens(image, models, fallback_model) for image in source_images)
    return text, media_tokens + source_tokens * embedding_item_count(value), unpriced


def _count_embedding_input(
    value: _EmbeddingInputT,
    media_models: Callable[[], Sequence[str]],
    fallback_model: str | None,
    input_type: str | None,
) -> tuple[_EmbeddingInputT, int, bool]:
    from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import embedding_strings_as_images

    images: Final = embedding_strings_as_images(value) if input_type == "image" else None
    if images is None:
        return _count_embedding_media(value, media_models, fallback_model, input_type)
    models: Final = tuple(media_models())
    if not models or not all(map(_is_twelvelabs_embedding_model, models)):
        return _count_embedding_media(value, lambda: models, fallback_model, input_type)
    text, media = images
    media_tokens: Final = sum(estimate_media_block_tokens(block, models, fallback_model) for block in media)
    return cast(_EmbeddingInputT, text), media_tokens, False  # cast-ok: the projection keeps the input's shape


def _count_embedding_media(
    value: _EmbeddingInputT,
    media_models: Callable[[], Sequence[str]],
    fallback_model: str | None,
    input_type: str | None,
) -> tuple[_EmbeddingInputT, int, bool]:
    from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import (
        embedding_input_holds_media_read_as_text,
        embedding_media_only_in_content,
        split_embedding_content_media_for_tpm,
        split_embedding_media_for_tpm,
    )

    if embedding_input_holds_media_read_as_text(value, input_type):
        return value, 0, True
    projection: Final = split_embedding_media_for_tpm(value)
    if not projection[1]:
        return value, 0, False
    models: Final = tuple(media_models())
    voyage_only: Final = bool(models) and all(map(_is_voyage_embedding_model, models))
    text, media = split_embedding_content_media_for_tpm(value) if voyage_only else projection
    in_content: Final = voyage_only or embedding_media_only_in_content(value)
    if not media or not _prices_embedding_media(value, media, models, input_type, in_content):
        return value, 0, True
    media_tokens: Final = sum(estimate_media_block_tokens(block, models, fallback_model) for block in media)
    return cast(_EmbeddingInputT, text), media_tokens, False  # cast-ok: the projection keeps the input's shape


def split_embedding_input_tokens(
    value: _EmbeddingInputT,
    media_models: Callable[[], Sequence[str]],
    fallback_model: str | None = None,
    input_type: str | None = None,
    source_images: Sequence[Mapping[str, object]] = (),
) -> tuple[_EmbeddingInputT, int]:
    text, media_tokens, _ = count_embedding_input_tokens(value, media_models, fallback_model, input_type, source_images)
    return text, media_tokens


def _prices_embedding_media(
    value: object,
    media: Sequence[Mapping[str, object]],
    models: Sequence[str],
    input_type: str | None,
    in_content: bool,
) -> bool:
    from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import embedding_input_is_all_media

    scopes: Final = frozenset(_data_uri_media_scope(model, media, input_type, in_content) for model in models)
    return bool(models) and None not in scopes and ("whole_batch" not in scopes or embedding_input_is_all_media(value))


def deployment_input_tokens(
    messages: Sequence[Mapping[str, str]] | None,
    text: str | list[str] | None,  # mutable-ok: litellm.token_counter only takes text as list[str]
    deployments: Sequence[object],
) -> Callable[[object], int]:
    try:
        embedding_text, media_tokens = split_embedding_input_tokens(text, partial(deployment_media_models, deployments))
        shared: Final = litellm.token_counter(messages=messages, text=embedding_text) + media_tokens
        clips: Final = input_audio_durations(messages)
    except Exception:
        return _no_input_tokens
    if not clips:
        return lambda _deployment: shared
    return lambda deployment: shared + input_audio_rate_delta(clips, deployment_pricing_models(deployment))


async def deployment_input_tokens_async(
    messages: Sequence[Mapping[str, str]] | None,
    text: str | list[str] | None,  # mutable-ok: litellm.token_counter only takes text as list[str]
    deployments: Sequence[object],
) -> Callable[[object], int]:
    if messages_contain_input_audio_content_blocks(messages):
        return await offload_token_count(deployment_input_tokens)(messages, text, deployments)
    return deployment_input_tokens(messages, text, deployments)


def _no_input_tokens(_deployment: object) -> int:
    return 0


TokenCounterFunction = Callable[[str], int]
"""
Type for a function that counts tokens in a string.
"""

PdfPagePricing: TypeAlias = Literal["openai", "claude", "text", "gemini", "gemini_high", "gemini_2"]
PdfDocumentPricing: TypeAlias = PdfPagePricing | Literal["single_image"]


class _PdfBox(Protocol):
    @property
    def width(self) -> float: ...

    @property
    def height(self) -> float: ...


class _PdfContent(Protocol):
    def get_data(self) -> bytes: ...


class _PdfReference(Protocol):
    def get_object(self) -> object: ...


class _PdfEncodedStream(Protocol):
    @property
    def decoded_self(self) -> object: ...


class _PdfInheriting(Protocol):
    def get_inherited(self, key: str, default: object) -> object: ...


_PdfOperatorVisitor: TypeAlias = Callable[[object, object, object, object], None]


class _PdfPage(Protocol):
    @property
    def mediabox(self) -> _PdfBox: ...

    def extract_text(
        self,
        *,
        visitor_operand_before: _PdfOperatorVisitor | None = None,
        visitor_operand_after: _PdfOperatorVisitor | None = None,
    ) -> str: ...

    def get_contents(self) -> _PdfContent | None: ...


class _PdfReader(Protocol):
    @property
    def pages(self) -> Sequence[_PdfPage]: ...


EXTRAPOLATION_SAMPLES: Final = 16
T_ParamSpec = ParamSpec("T_ParamSpec")
T_Retval = TypeVar("T_Retval")
_COUNT_OFFLOAD_LIMITER: Final = anyio.lowlevel.RunVar[anyio.CapacityLimiter]("litellm_count_offload_limiter")
_ANTHROPIC_TOOL_KEYS_MAPPED_BY_BRIDGE: Final = frozenset(
    (
        "name",
        "input_schema",
        "description",
        "cache_control",
        "strict",
        "type",
        "eager_input_streaming",
        "custom",
        "defer_loading",
    )
)


def _count_offload_limiter_for_this_loop() -> anyio.CapacityLimiter:
    existing: Final = _COUNT_OFFLOAD_LIMITER.get(None)
    if existing is not None:
        return existing
    created: Final = anyio.CapacityLimiter(TOKEN_COUNTER_MAX_CONCURRENT_COUNTS)
    _COUNT_OFFLOAD_LIMITER.set(created)
    return created


def offload_token_count(
    function: Callable[T_ParamSpec, T_Retval],
) -> Callable[T_ParamSpec, Awaitable[T_Retval]]:
    async def offloaded(
        *args: T_ParamSpec.args,
        **kwargs: T_ParamSpec.kwargs,  # kwargs-ok: ParamSpec keeps the wrapped function's own keyword contract
    ) -> T_Retval:
        return await asyncify(function, limiter=_count_offload_limiter_for_this_loop())(*args, **kwargs)

    return offloaded


def _get_tiktoken_count_function(
    encode_length: Callable[[str], int],
    chunk_size: int = TIKTOKEN_ENCODE_CHUNK_SIZE_CHARS,
) -> TokenCounterFunction:
    def count_tokens(text: str) -> int:
        return sum(encode_length(text[start : start + chunk_size]) for start in range(0, len(text), chunk_size))

    return count_tokens


class _MessageCountParams:
    """
    A class to hold the parameters for counting tokens in messages.
    """

    def __init__(
        self,
        model: str,
        custom_tokenizer: Mapping[str, object] | SelectTokenizerResponse | None,
    ):
        from litellm.utils import huggingface_tokenizer_kind, print_verbose

        actual_model: Final = _fix_model_name(model)
        if uses_legacy_message_accounting(model):
            self.tokens_per_message = 4  # every message follows <|start|>{role/name}\n{content}<|end|>\n
            self.tokens_per_name = -1  # if there's a name, the role is omitted
        elif _is_openai_chat_model(actual_model):
            self.tokens_per_message = 3
            self.tokens_per_name = 1
        else:
            print_verbose(f"Warning: unknown model {model}. Using default token params.")
            self.tokens_per_message = 3
            self.tokens_per_name = 1
        self.count_function = _get_count_function(model, custom_tokenizer)
        self.tool_section = chat_template_tool_section(model)
        self.tool_choice_tokens = _tool_choice_tokens(
            model or "",
            self.tool_section,
            bills_no_tool_choice=huggingface_tokenizer_kind(model or "") == "deepseek"
            or "gemini" in (model or "").lower(),
        )
        self._model = model

    @cached_property
    def pdf_pricing(self) -> PdfPagePricing:
        return pdf_page_pricing(self._model)

    @cached_property
    def media_models(self) -> tuple[str, ...]:
        return (self._model,) if self._model else ()

    @cached_property
    def text_field_by_block_type(self) -> Mapping[str, str]:
        if is_openai_model(self._model or ""):
            return _TEXT_FIELD_BY_BLOCK_TYPE_WITH_REFUSAL
        return _TEXT_FIELD_BY_BLOCK_TYPE


def _tool_choice_tokens(
    model: str, tool_section: ChatTemplateToolSection | None, bills_no_tool_choice: bool
) -> ToolChoiceTokens | None:
    if tool_section is not None:
        return chat_template_tool_choice_tokens(model, tool_section)
    if bills_no_tool_choice:
        return None
    return OPENAI_TOOL_CHOICE_TOKENS


def _is_openai_chat_model(model: str) -> bool:
    return model in litellm.open_ai_chat_completion_models or model in litellm.azure_llms


def _openai_deployment_name(model: str) -> str:
    name: Final = model.rpartition("/")[2]
    return name.split(":")[1] if name.startswith("ft:") else name


def _openai_model_family(model: str) -> str | None:
    words: Final = _openai_deployment_name(model).split("-", OPENAI_MODEL_NAME_MAX_DASHES)
    prefixes: Final = ("-".join(words[:end]) for end in range(len(words), 0, -1))
    listed: Final = next((prefix for prefix in prefixes if _is_openai_chat_model(prefix)), None)
    return None if listed is None or _is_listed_non_chat_model(listed) else listed


def _untyped_cost_map() -> object:
    return litellm.model_cost  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # loaded untyped


def _cost_map_entry(model: str) -> Mapping[str, object]:
    cost_map: Final = _pdf_dictionary(_untyped_cost_map()) or {}
    return _pdf_dictionary(cost_map.get(model)) or {}


def _is_azure_openai_chat_model(model: str) -> bool:
    name: Final = _openai_deployment_name(model)
    entry: Final = _cost_map_entry(f"azure/{name}")
    return (
        entry.get("litellm_provider") == "azure"
        and entry.get("mode") in OPENAI_CHAT_MODES
        and (entry.get("supports_pdf_input") is True or name.startswith("gpt-"))
    )


def _is_openai_or_azure_model(model: str) -> bool:
    if _is_listed_non_chat_model(_openai_deployment_name(model)):
        return False
    return _is_openai_chat_model(model) or _openai_model_family(model) is not None or _is_azure_openai_chat_model(model)


_GEMINI_MAJOR_VERSION: Final = re.compile(r"gemini-(\d+)")


def _gemini_pdf_page_pricing(model: str) -> PdfPagePricing:
    version: Final = _GEMINI_MAJOR_VERSION.search(model)
    return "gemini_2" if version is not None and int(version.group(1)) <= 2 else "gemini"


def pdf_page_pricing(model: str | None) -> PdfPagePricing:
    name: Final = model or ""
    if _is_openai_or_azure_model(name):
        return "openai"
    if "gemini" in name.lower():
        return _gemini_pdf_page_pricing(name.lower())
    return "text" if _reads_pdf_pages_as_text(name) else "claude"


@dataclass(frozen=True, slots=True)
class MessageCountFraming:
    legacy_message_accounting: bool
    tool_section: ChatTemplateToolSection | None
    pdf_pricing: PdfPagePricing


def message_count_framing(model: str) -> MessageCountFraming:
    return MessageCountFraming(
        legacy_message_accounting=uses_legacy_message_accounting(model),
        tool_section=chat_template_tool_section(model),
        pdf_pricing=pdf_page_pricing(model),
    )


def _cost_map_name_suffixes(model: str) -> Iterator[str]:
    segments: Final = model.rsplit("/", COST_MAP_KEY_MAX_SEGMENTS)
    return ("/".join(segments[start:]) for start in range(len(segments)))


def _stated_capability(model: str, capability: str) -> object:
    stated: Final = (_cost_map_entry(name).get(capability) for name in _cost_map_name_suffixes(model))
    return next((support for support in stated if support is not None), None)


def reads_pdf_pages(model: str) -> bool:
    return _stated_capability(model, "supports_pdf_input") is True


def _reads_pdf_pages_as_text(model: str) -> bool:
    return reads_pdf_pages(model) and _stated_capability(model, "supports_vision") is False


def token_counter(
    model: str = "",
    custom_tokenizer: Mapping[str, object] | SelectTokenizerResponse | None = None,
    text: str | list[str] | None = None,
    messages: Sequence[AllMessageValues | Message | Mapping[str, object]] | None = None,
    count_response_tokens: bool | None = False,
    tools: list[ChatCompletionToolParam] | None = None,
    tool_choice: str | Mapping[str, object] | None = None,
    use_default_image_token_count: bool | None = False,
    default_token_count: int | None = None,
) -> int:
    """
    Count the number of tokens in a given text using a specified model.

    Args:
    model (str): The name of the model to use for tokenization. Default is an empty string.
    custom_tokenizer (Optional[dict]): A custom tokenizer created with the `create_pretrained_tokenizer` or `create_tokenizer` method. Must be a dictionary with a string value for `type` and Tokenizer for `tokenizer`. Default is None.
    text (str): The raw text string to be passed to the model. Default is None.
    messages (Optional[List[AllMessageValues]]): Alternative to passing in text. A list of dictionaries representing messages with "role" and "content" keys. Default is None.
    count_response_tokens (Optional[bool]): set to True to indicate we are processing a stream response.
    tools (Optional[List[ChatCompletionToolParam]]): The available tools. Default is None.
    tool_choice (Optional[ChatCompletionNamedToolChoiceParam]): The tool choice. Default is None.
    use_default_image_token_count (Optional[bool]): When True, will NOT make a GET request to the image URL and instead return the default image dimensions. Default is False.
    default_token_count (Optional[int]): The default number of tokens to return for a message block, if an error occurs. Default is None.

    Returns:
    int: The number of tokens in the text.
    """
    from litellm.utils import convert_list_message_to_dict

    #########################################################
    # Flag to disable token counter
    # We've gotten reports of this consuming CPU cycles,
    # exposing this flag to allow users to disable
    # it to confirm if this is indeed the issue
    #########################################################
    if litellm.disable_token_counter is True:
        return 0

    if text is not None and messages is not None:
        raise ValueError("text and messages cannot both be set")
    if use_default_image_token_count is None:
        use_default_image_token_count = False

    if text is not None:
        if tools or tool_choice:
            raise ValueError("tools or tool_choice cannot be set if using text")
        if isinstance(text, list):
            text_to_count = "".join(t for t in text if isinstance(t, str))
        elif isinstance(text, str):
            text_to_count = text
        count_function: Final = _get_count_function(model, custom_tokenizer)
        num_tokens = count_function(text_to_count)

    elif messages is not None:
        new_messages: Final = cast(list[AllMessageValues], convert_list_message_to_dict(messages))
        params: Final = _MessageCountParams(model, custom_tokenizer)
        num_tokens = _count_messages(params, new_messages, use_default_image_token_count, default_token_count)
        if count_response_tokens is False:
            includes_system_message: Final = any(message.get("role", None) == "system" for message in new_messages)
            num_tokens += _count_extra(
                params.count_function,
                tools,
                tool_choice,
                includes_system_message,
                params.tool_section,
                params.tool_choice_tokens,
            )

    else:
        raise ValueError("Either text or messages must be provided")

    return num_tokens


def messages_reach_token_count(
    model: str,
    messages: Sequence[AllMessageValues | Message],
    threshold: int,
    tools: list[ChatCompletionToolParam] | None = None,
    use_default_image_token_count: bool = False,
) -> bool:
    """Whether ``messages`` plus ``tools`` hold at least ``threshold`` prompt tokens for ``model``.

    Same arithmetic as ``token_counter(messages=..., tools=...) >= threshold``, counted one message
    at a time and stopped at the first message that crosses the threshold, so a prompt far above it
    costs the tokenizer a few messages rather than the whole conversation.
    """
    from litellm.utils import convert_list_message_to_dict

    if litellm.disable_token_counter is True:
        return threshold <= 0
    new_messages: Final = cast(  # cast-ok: convert_list_message_to_dict is untyped, same as token_counter
        list[AllMessageValues], convert_list_message_to_dict(messages)
    )
    params: Final = _MessageCountParams(model, None)
    includes_system_message: Final = any(message.get("role", None) == "system" for message in new_messages)
    per_message_counts: Final = (
        _count_messages(params, [message], use_default_image_token_count, None) for message in new_messages
    )
    running_totals: Final = accumulate(
        per_message_counts,
        initial=_count_extra(
            params.count_function, tools, None, includes_system_message, params.tool_section, params.tool_choice_tokens
        ),
    )
    return any(total >= threshold for total in running_totals)


def _count_function_call_tokens(
    key: str,
    value: object,
    message: Mapping[str, object],
    count_function: TokenCounterFunction,
) -> int:
    """
    Count tokens contributed by an assistant message's tool/function call payload.

    Handles both the modern `tool_calls` list and the legacy OpenAI
    `function_call` dict. Only the `arguments` string is counted (matching the
    existing tool_calls behavior); names are accounted for elsewhere via the
    tool/function definitions and `tool_choice`.
    """
    if key == "tool_calls":
        if not isinstance(value, list):
            raise ValueError(f"Unsupported type {type(value)} for key tool_calls in message {message}")
        total = 0
        for tool_call in value:
            if (fields := _tool_call_fields(tool_call)) is None or (
                "function" not in fields and "custom" not in fields
            ):
                raise ValueError(f"Unsupported tool call {tool_call} must contain a function or custom key")
            total += sum(count_function(text) for text in _tool_call_texts(fields) if text)
        return total
    if key == "function_call":
        if not isinstance(value, Mapping):
            raise ValueError(f"Unsupported type {type(value)} for key function_call in message {message}")
        return count_function(str(value.get("arguments", "")))
    raise ValueError(f"Unexpected key {key!r}; expected 'tool_calls' or 'function_call'")


class _ToolCallFields(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...

    def __contains__(self, key: object, /) -> bool: ...


def _tool_call_fields(value: object) -> _ToolCallFields | None:
    return value if has_attributes(value, _ToolCallFields, "get", "__contains__") else None


def _payload_text(payload: object, text_key: str) -> str:
    fields: Final = _tool_call_fields(payload)
    if fields is None:
        return "" if payload is None else str(payload)
    return str(fields.get(text_key, ""))


def _tool_call_texts(tool_call: _ToolCallFields) -> tuple[str, str]:
    return _payload_text(tool_call.get("function"), "arguments"), _payload_text(tool_call.get("custom"), "input")


def _count_messages(
    params: _MessageCountParams,
    messages: list[AllMessageValues],
    use_default_image_token_count: bool,
    default_token_count: int | None,
) -> int:
    """
    Count the number of tokens in a list of messages.

    Args:
        params (_MessageCountParams): The parameters for counting tokens.
        messages (List[AllMessageValues]): The list of messages to count tokens in.
        use_default_image_token_count (bool): When True, will NOT make a GET request to the image URL and instead return the default image dimensions.
        default_token_count (Optional[int]): The default number of tokens to return for a message block, if an error occurs.
    """
    num_tokens = 0
    if len(messages) == 0:
        return num_tokens
    for message in messages:
        num_tokens += params.tokens_per_message
        msg_map = as_str_mapping(message)
        thinking_block_texts = _thinking_block_texts(msg_map.get("thinking_blocks")) if msg_map is not None else ()
        for key, value in message.items():
            if value is None:
                pass
            elif key == "reasoning_content" and thinking_block_texts:
                continue
            elif key in ("tool_calls", "function_call"):
                num_tokens += _count_function_call_tokens(key, value, message, params.count_function)
            elif key == "tool_call_id" and isinstance(value, str):
                num_tokens += params.count_function(value.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0])
            elif isinstance(value, str):
                num_tokens += params.count_function(value)
                if key == "name":
                    num_tokens += params.tokens_per_name
            elif key == "content" and isinstance(value, list):
                num_tokens += _count_content_list(
                    params.count_function,
                    value,
                    use_default_image_token_count,
                    default_token_count,
                    params.pdf_pricing,
                    media_models=params.media_models,
                    text_field_by_block_type=params.text_field_by_block_type,
                )
            elif key == "thinking_blocks":
                num_tokens += max(
                    sum(map(params.count_function, thinking_block_texts)),
                    _skipped_reasoning_tokens(msg_map, thinking_block_texts, params.count_function),
                )
            elif key == "provider_specific_fields":
                num_tokens += sum(map(params.count_function, _compaction_summaries(value)))
            elif key == "search_results" and isinstance(value, list):
                from litellm.litellm_core_utils.prompt_templates.common_utils import (
                    extract_search_results_text,
                )

                search_results_text = extract_search_results_text(value)
                if search_results_text:
                    num_tokens += params.count_function(search_results_text)
            else:
                # Skip unsupported keys instead of raising an error
                continue
    return num_tokens


_OBJECT_LIST: Final = TypeAdapter(list[object])
REPLY_PRIMER_TOKENS: Final = 3


def _thinking_block_texts(thinking_blocks: object) -> tuple[str, ...]:
    if not isinstance(thinking_blocks, Sequence) or isinstance(thinking_blocks, (str, bytes, bytearray)):
        return ()
    return tuple(
        thinking
        for item in _OBJECT_LIST.validate_python(thinking_blocks)
        if (block := as_str_mapping(item)) is not None
        and block.get("type") == "thinking"
        and isinstance(thinking := block.get("thinking"), str)
        and thinking
    )


def _skipped_reasoning_tokens(
    msg_map: Mapping[str, object] | None, thinking_block_texts: tuple[str, ...], count_function: TokenCounterFunction
) -> int:
    if msg_map is None or not thinking_block_texts:
        return 0
    reasoning_content: Final = msg_map.get("reasoning_content")
    if not isinstance(reasoning_content, str) or reasoning_content == "".join(thinking_block_texts):
        return 0
    return count_function(reasoning_content)


def _compaction_summaries(provider_specific_fields: object) -> tuple[str, ...]:
    fields: Final = as_str_mapping(provider_specific_fields)
    blocks: Final = fields.get("compaction_blocks") if fields is not None else None
    block_fields: Final = (
        tuple(map(as_str_mapping, _OBJECT_LIST.validate_python(blocks))) if isinstance(blocks, list) else ()
    )
    return tuple(
        content
        for block in block_fields
        if block is not None
        and block.get("type") == "compaction"
        and isinstance(content := block.get("content"), str)
        and content
    )


def _count_extra(
    count_function: TokenCounterFunction,
    tools: list[ChatCompletionToolParam] | None,
    tool_choice: str | Mapping[str, object] | None,
    includes_system_message: bool,
    tool_section: ChatTemplateToolSection | None,
    tool_choice_tokens: ToolChoiceTokens | None,
) -> int:
    """Count extra tokens for function definitions and tool choices.
    Args:
        count_function (TokenCounterFunction): The function to count tokens.
        tools (Optional[List[ChatCompletionToolParam]]): The available tools.
        tool_choice (Optional[ChatCompletionNamedToolChoiceParam]): The tool choice.
        includes_system_message (bool): Whether the messages include a system message.
        tool_section (Optional[ChatTemplateToolSection]): How the model's chat template renders tools, if known.
        tool_choice_tokens (Optional[ToolChoiceTokens]): What the model's chat template adds per tool choice, if any.
    """
    return (
        REPLY_PRIMER_TOKENS
        + _count_tool_definitions(count_function, tools, includes_system_message, tool_section)
        + (_count_tool_choice(count_function, tool_choice, tool_choice_tokens) if tools else 0)
    )


def _count_tool_definitions(
    count_function: TokenCounterFunction,
    tools: Sequence[object] | None,
    includes_system_message: bool,
    tool_section: ChatTemplateToolSection | None,
) -> int:
    if not tools:
        return 0
    if tool_section is not None:
        return _count_chat_template_tools(count_function, tools, includes_system_message, tool_section)
    system_message_discount: Final = 4 if includes_system_message else 0
    return count_function(_format_function_definitions(tools)) + 9 - system_message_discount


def _count_tool_choice(
    count_function: TokenCounterFunction,
    tool_choice: str | Mapping[str, object] | None,
    tool_choice_tokens: ToolChoiceTokens | None,
) -> int:
    if tool_choice_tokens is None:
        return 0
    match tool_choice:
        case "none" | {"type": "none"}:
            return tool_choice_tokens.none
        case "required" | {"type": "any"}:
            return tool_choice_tokens.required
        case {"function": {"name": str() as name}} | {"name": str() as name}:
            return tool_choice_tokens.named + count_function(name)
        case _:
            return 0


def chat_template_tool_choice_count(model: str, tool_choice: str | Mapping[str, object] | None) -> int:
    tool_section: Final = chat_template_tool_section(model)
    choice_tokens: Final = None if tool_section is None else chat_template_tool_choice_tokens(model, tool_section)
    return _count_tool_choice(_get_count_function(model), tool_choice, choice_tokens)


def _named_function_definitions(tools: Sequence[object]) -> Iterable[Mapping[str, object]]:
    return (function for function in _function_definitions(_tools_sent_as_functions(tools)) if function.get("name"))


def sends_function_tools(tools: Sequence[object] | None) -> bool:
    return tools is not None and any(_named_function_definitions(tools))


def _block_type(block: object) -> object:
    fields: Final = as_str_mapping(block)
    return None if fields is None else fields.get("type")


def _is_user_turn(message: Mapping[str, object]) -> bool:
    if message.get("role") != "user":
        return False
    blocks: Final = as_object_list(message.get("content"))
    return not blocks or any(_block_type(block) != "tool_result" for block in blocks)


def _tool_call_count(message: Mapping[str, object]) -> int:
    if message.get("role") != "assistant":
        return 0
    tool_calls: Final = as_object_list(message.get("tool_calls")) or ()
    tool_use_blocks: Final = sum(
        _block_type(block) == "tool_use" for block in as_object_list(message.get("content")) or ()
    )
    return len(tool_calls) + int(message.get("function_call") is not None) + tool_use_blocks


@dataclass(frozen=True, slots=True)
class TurnFraming:
    user_turn: int = 0
    tool_call: int = 0

    def tokens(self, messages: Sequence[object] | None) -> int:
        conversation: Final = tuple(message for message in map(as_str_mapping, messages or ()) if message is not None)
        later_user_turns: Final = max(sum(map(_is_user_turn, conversation)) - 1, 0)
        return self.user_turn * later_user_turns + self.tool_call * sum(map(_tool_call_count, conversation))


def _without_false_strict(function: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in function.items() if key != "strict" or value}


def chat_template_tool_schemas(tools: Sequence[object], tool_section: ChatTemplateToolSection) -> str | None:
    named_functions: Final = tuple(_named_function_definitions(tools))
    functions: Final = (
        tuple(map(_without_false_strict, named_functions))
        if tool_section.renders_strict_only_when_true
        else named_functions
    )
    return tool_section.render_tool_schemas(functions) if functions else None


def _count_chat_template_tools(
    count_function: TokenCounterFunction,
    tools: Sequence[object],
    includes_system_message: bool,
    tool_section: ChatTemplateToolSection,
) -> int:
    schemas: Final = chat_template_tool_schemas(tools, tool_section)
    if schemas is None:
        return 0
    system_turn_tokens: Final = 0 if includes_system_message else tool_section.implicit_system_turn_tokens
    return tool_section.preamble_tokens + system_turn_tokens + count_function(schemas)


def _get_extrapolating_count_function(
    count_exactly: TokenCounterFunction,
    max_exact_chars: int = TOKEN_COUNTER_MAX_EXACT_CHARS,
) -> TokenCounterFunction:
    def count_tokens(text: str) -> int:
        if len(text) <= max_exact_chars:
            return count_exactly(text)
        samples: Final = _evenly_spaced_samples(text, max_exact_chars)
        sampled_chars: Final = sum(len(sample) for sample in samples)
        return round(sum(count_exactly(sample) for sample in samples) * len(text) / sampled_chars)

    return count_tokens


def _evenly_spaced_samples(text: str, total_chars: int) -> tuple[str, ...]:
    sample_count: Final = min(EXTRAPOLATION_SAMPLES, total_chars)
    sample_chars: Final = total_chars // sample_count
    last_start: Final = len(text) - sample_chars
    return tuple(
        text[start : start + sample_chars]
        for start in (last_start * index // max(sample_count - 1, 1) for index in range(sample_count))
    )


_MemoKey: TypeAlias = tuple[int, int, int]
_MemoEntry: TypeAlias = tuple[object, int]


class TokenCountMemo:
    """Least recently used token counts of long texts, so a conversation resent with one more turn only tokenizes
    the new turn. Entries are keyed by the tokenizer's id and the text's length and hash, never the text itself, and
    hold their tokenizer so that id cannot be reused by another one while the entry lives."""

    __slots__ = ("_counts", "_lock", "_max_entries", "_min_chars")

    def __init__(self, max_entries: int = 16_384, min_chars: int = 1024) -> None:
        self._counts: Final[OrderedDict[_MemoKey, _MemoEntry]] = OrderedDict()  # mutable-ok: an LRU evicts in place
        self._lock: Final = threading.Lock()
        self._max_entries: Final = max_entries
        self._min_chars: Final = min_chars

    def wrap(self, tokenizer: object, count: TokenCounterFunction) -> TokenCounterFunction:
        def count_tokens(text: str) -> int:
            if len(text) < self._min_chars:
                return count(text)
            key: Final = (id(tokenizer), len(text), hash(text))
            with self._lock:
                cached: Final = self._counts.get(key)
                if cached is not None:
                    self._counts.move_to_end(key)
                    return cached[1]
            counted: Final = count(text)
            with self._lock:
                self._counts[key] = (tokenizer, counted)
                self._counts.move_to_end(key)
                if len(self._counts) > self._max_entries:
                    self._counts.popitem(last=False)
            return counted

        return count_tokens


_TOKEN_COUNT_MEMO: Final = TokenCountMemo()


UTF8_BYTE_ENCODING: Final = tiktoken.Encoding(
    name="utf8_bytes",
    pat_str=r"[\s\S]+",
    mergeable_ranks={bytes((byte,)): byte for byte in range(256)},
    special_tokens={},
)


def _count_utf8_bytes(text: str) -> int:
    return len(text.encode(errors="surrogatepass"))


def _get_count_function(
    model: str | None,
    custom_tokenizer: Mapping[str, object] | SelectTokenizerResponse | None = None,
) -> TokenCounterFunction:
    exact: Final = _resolve_exact_count(model, custom_tokenizer)
    if exact.tokenizer is UTF8_BYTE_ENCODING:
        return _count_utf8_bytes
    count: Final = _get_extrapolating_count_function(exact.count)
    memoizable: Final = custom_tokenizer is None or isinstance(exact.tokenizer, tiktoken.Encoding | OpenAIEncoding)
    return _TOKEN_COUNT_MEMO.wrap(exact.tokenizer, count) if memoizable else count


@dataclass(frozen=True, slots=True)
class _ExactCount:
    tokenizer: "Encoding | HuggingFace"
    count: TokenCounterFunction


def _resolve_exact_count(
    model: str | None,
    custom_tokenizer: Mapping[str, object] | SelectTokenizerResponse | None = None,
) -> _ExactCount:
    """The tokenizer and the exact count function for the model and custom tokenizer."""
    from litellm.utils import select_tokenizer

    if model is not None or custom_tokenizer is not None:
        tokenizer_json: Final = custom_tokenizer or select_tokenizer(model)
    else:
        default_encoding: Final = get_default_encoding()

        def encode_length(text: str) -> int:
            return _encoding_count(default_encoding, text)

        return _ExactCount(default_encoding, _get_tiktoken_count_function(encode_length))
    if tokenizer_json["type"] == "huggingface_tokenizer":
        tokenizer: Final[HuggingFace] = tokenizer_json["tokenizer"]

        def count_tokens(text: str) -> int:
            if isinstance(tokenizer, HuggingFaceTokenizer):
                return tokenizer.count(text)
            return len(tokenizer.encode_batch_fast([text])[0])

        return _ExactCount(tokenizer, count_tokens)
    if tokenizer_json["type"] == "openai_tokenizer":
        encoding: Final = (
            tokenizer_json["tokenizer"]
            if custom_tokenizer is not None
            and isinstance(tokenizer_json["tokenizer"], tiktoken.Encoding | OpenAIEncoding)
            and not is_openai_model(model or "")
            else openai_tokenizer_encoding(model or "")
        )

        def encode_length(text: str) -> int:
            return _encoding_count(encoding, text)

        return _ExactCount(encoding, _get_tiktoken_count_function(encode_length))
    raise ValueError("Unsupported tokenizer type")


def _encoding_count(encoding: "Encoding", text: str) -> int:
    if isinstance(encoding, OpenAIEncoding):
        return encoding.count(text)
    return len(encoding.encode(text, disallowed_special=()))


def openai_tokenizer_encoding(model: str) -> "Encoding":
    """The encoding `token_counter` uses for a model on the `openai_tokenizer` path."""
    return get_encoding(openai_tokenizer_encoding_name(model))


def _is_listed_non_chat_model(model: str) -> bool:
    modes: Final = (_cost_map_entry(name).get("mode") for name in (model, f"azure/{model}"))
    return any(mode is not None and mode not in OPENAI_CHAT_MODES for mode in modes)


def openai_tokenizer_encoding_name(model: str) -> str:
    """The tiktoken encoding name for `model`, without loading the encoding.

    A listed OpenAI or Azure model that tiktoken does not know is either a suffixed variant of a model it does
    know (`text-embedding-ada-002-v2`) or a newer release than its table, which gets o200k_base, the encoding every
    OpenAI model since gpt-4o uses. Provider and region prefixes (`azure/eu/`, `azure_ai/`) are dropped, a name
    listed only under Azure (`gpt-41`, `openai/o1-mini`) counts as listed through its `azure/` cost-map key, and an
    unlisted name tiktoken counts with o200k_base (`openai/gpt-5.9`) or named like a gpt-5 or o-series release
    (`openai/gpt-6.2`) gets it."""
    model_to_use: Final = _openai_model_name(model) or _fix_model_name(model)
    if "gpt-4o" in model_to_use:
        return "o200k_base"
    try:
        return tiktoken.encoding_name_for_model(model_to_use)
    except KeyError:
        return _suffixed_variant_encoding_name(model_to_use) or (
            "cl100k_base" if _is_listed_non_chat_model(model_to_use) else "o200k_base"
        )


def unresolved_tokenizer_model(model: str) -> str:
    """`model`, or `gpt-3.5-turbo` when resolving the OpenAI model `model` names moves it off cl100k_base, the encoding
    tiktoken gives the name as written, so a count with the result never drops below that one."""
    as_written: Final = _fix_model_name(model)
    as_written_encoding: Final = (
        "o200k_base" if "gpt-4o" in as_written else (_tiktoken_encoding_name(as_written) or "cl100k_base")
    )
    moved_off_cl100k: Final = (
        as_written_encoding == "cl100k_base" and openai_tokenizer_encoding_name(model) != "cl100k_base"
    )
    return "gpt-3.5-turbo" if moved_off_cl100k else model


def usage_tokenizer_model(model: str, base_model: str | None) -> str:
    """The model to estimate missing usage with: a deployment's `base_model` when it names an OpenAI model, since a
    custom deployment name says nothing about its tokenizer, else `model`."""
    return base_model if base_model is not None and is_openai_model(base_model) else model


def is_openai_model(model: str) -> bool:
    """Whether `model` names an OpenAI or Azure OpenAI model, listed in the cost map or counted with o200k_base by
    tiktoken, with or without its prefixes."""
    return _openai_model_name(model) is not None


def deployment_openai_model(deployment: object) -> str | None:
    """The OpenAI model a router deployment serves, read from its base model first, since a custom deployment name
    (`azure/my-gpt-5`) says nothing about its tokenizer, or None when it serves no OpenAI model."""
    return _as_openai_model(_served_model(deployment))


def deployment_openai_models(deployments: Mapping[str, object]) -> Mapping[str, str | None]:
    served: Final = {key: _served_model(deployment) for key, deployment in deployments.items()}
    openai_models: Final = {model: _as_openai_model(model) for model in frozenset(served.values())}
    return {key: openai_models[model] for key, model in served.items()}


def served_openai_models(deployments: Iterable[object]) -> tuple[str | None, ...]:
    """The distinct OpenAI models `deployments` serve, with None standing for any deployment serving another model."""
    served: Final = dict.fromkeys(_served_model(deployment) for deployment in deployments)
    return tuple(dict.fromkeys(_as_openai_model(model) for model in served))


def _served_model(deployment: object) -> str | None:
    return next(iter(deployment_pricing_models(deployment)), None)


def _as_openai_model(model: str | None) -> str | None:
    return model if model is not None and is_openai_model(model) else None


def _openai_model_name(model: str) -> str | None:
    return (
        _listed_openai_model_name(model)
        or _tiktoken_o200k_model_name(model)
        or _versioned_openai_model_name(model)
        or _azure_openai_chat_model_name(model)
    )


def _azure_openai_chat_model_name(model: str) -> str | None:
    return _openai_deployment_name(model) if _is_azure_openai_chat_model(model) else None


_VERSIONED_OPENAI_MODEL: Final = re.compile(r"(?:gpt-(?:[5-9]|[1-9]\d+)|o[1-9]\d*)(?:[.-]|$)")


def _versioned_openai_model_name(model: str) -> str | None:
    name: Final = model.rsplit("/", 1)[-1]
    return name if _VERSIONED_OPENAI_MODEL.match(name) else None


def _tiktoken_o200k_model_name(model: str) -> str | None:
    name: Final = model.rsplit("/", 1)[-1]
    return name if _tiktoken_encoding_name(name) == "o200k_base" else None


def _listed_openai_model_name(model: str) -> str | None:
    listed: Final = any(
        _is_openai_cost_map_model(suffix) or _is_openai_cost_map_model(f"azure/{suffix}")
        for suffix in _cost_map_name_suffixes(model)
    )
    return model.rpartition("/")[2] if listed else None


def _is_openai_cost_map_model(model: str) -> bool:
    return (
        model in litellm.azure_llms
        or model in litellm.open_ai_chat_completion_models
        or _is_azure_openai_text_model(model)
    )


_TEXT_MODEL_MODES: Final = frozenset({"chat", "completion", "responses", "realtime"})


def _is_azure_openai_text_model(model: str) -> bool:
    cost_info: Final[Mapping[str, object]] = litellm.model_cost.get(model) or {}
    return (
        cost_info.get("litellm_provider") == "azure"
        and cost_info.get("mode") in _TEXT_MODEL_MODES
        and _is_openai_model_name(model.rsplit("/", 1)[-1])
    )


def _is_openai_model_name(name: str) -> bool:
    return (
        name in litellm.open_ai_chat_completion_models
        or _tiktoken_encoding_name(name) is not None
        or any(
            name.startswith(f"{listed}-") or listed.startswith(f"{name}-")
            for listed in tuple(litellm.open_ai_chat_completion_models)
        )
    )


def _tiktoken_encoding_name(model: str) -> str | None:
    try:
        return tiktoken.encoding_name_for_model(model)
    except KeyError:
        return None


def _suffixed_variant_encoding_name(model: str) -> str | None:
    known: Final = tuple(name for name in MODEL_TO_ENCODING if model.startswith(f"{name}-"))
    return MODEL_TO_ENCODING[max(known, key=len)] if known else None


def uses_legacy_message_accounting(model: str) -> bool:
    """Whether `token_counter` prices messages with the `gpt-3.5-turbo-0301` constants (4 per message, -1 per name)."""
    return _fix_model_name(model) == "gpt-3.5-turbo-0301"


def _fix_model_name(model: str) -> str:
    """We normalize some model names to others"""
    if model in litellm.azure_llms:
        # azure llms use gpt-35-turbo instead of gpt-3.5-turbo 🙃
        return model.replace("-35", "-3.5")
    elif model in litellm.open_ai_chat_completion_models:
        return model
    else:
        return "gpt-3.5-turbo"


def _count_image_tokens(
    image_url: object,
    use_default_image_token_count: bool,
    *,
    upscale_short_side: bool = True,
) -> int:
    """
    Count tokens for an image_url content block.

    Args:
        image_url: The image URL data - can be a string URL or dict with 'url' and 'detail'
        use_default_image_token_count: Whether to use default image token counts
        upscale_short_side: When False, an image within the high detail limits keeps its own size

    Returns:
        int: Number of tokens for the image

    Raises:
        ValueError: If image_url is invalid type or detail value is invalid
    """
    if isinstance(image_url, dict):
        detail: Final = image_url.get("detail", "auto")
        if detail not in ["low", "high", "auto"]:
            raise ValueError(f"Invalid detail value: {detail}. Expected 'low', 'high', or 'auto'.")
        url: Final = image_url.get("url")
        if not url:
            raise ValueError("Missing required key 'url' in image_url dict.")
        return calculate_img_tokens(
            data=url,
            mode=detail,
            use_default_image_token_count=use_default_image_token_count,
            upscale_short_side=upscale_short_side,
        )
    elif isinstance(image_url, str):
        if not image_url.strip():
            raise ValueError("Empty image_url string is not valid.")
        return calculate_img_tokens(
            data=image_url,
            mode="auto",
            use_default_image_token_count=use_default_image_token_count,
            upscale_short_side=upscale_short_side,
        )
    else:
        raise ValueError(f"Invalid image_url type: {type(image_url).__name__}. Expected str or dict with 'url' field.")


def _validate_anthropic_content(content: Mapping[str, object]) -> type:
    """
    Validate and determine which Anthropic TypedDict applies.

    Returns the corresponding TypedDict class if recognized, otherwise raises.
    """
    content_type: Final = content.get("type")
    if not content_type:
        raise ValueError("Anthropic content missing required field: 'type'")

    mapping: Final = {
        "tool_use": AnthropicMessagesToolUseParam,
        "tool_result": AnthropicMessagesToolResultParam,
        "search_result": AnthropicSearchResultParam,
    }

    expected_cls: Final = mapping.get(content_type) if isinstance(content_type, str) else None
    if expected_cls is None:
        raise ValueError(f"Unknown Anthropic content type: '{content_type}'")

    return expected_cls


def _anthropic_image_source_data(
    source: AnthropicContentParamSource | AnthropicContentParamSourceUrl | AnthropicContentParamSourceFileId,
) -> str:
    if source["type"] == "base64":
        data: Final = source.get("data")
        if not data:
            return ""
        media_type: Final = source.get("media_type") or "image/png"
        return f"data:{media_type};base64,{data}"
    if source["type"] == "url":
        return source.get("url") or ""
    return ""


def _anthropic_rendered_page_image_tokens(width: float, height: float) -> int:
    """A PDF page is rasterized within Anthropic's image limits, then billed by its pixel area."""
    if width <= 0 or height <= 0:
        return 0
    area_at_max_edge: Final = ANTHROPIC_IMAGE_MAX_LONG_EDGE_PX**2 * min(width, height) / max(width, height)
    return math.ceil(min(float(ANTHROPIC_IMAGE_MAX_PIXELS), area_at_max_edge) / ANTHROPIC_IMAGE_PIXELS_PER_TOKEN)


def _pdf_dictionary(node: object) -> Mapping[str, object] | None:
    return node if isinstance(node, Mapping) else None  # pyright: ignore[reportUnknownVariableType]  # read per key


def _pdf_value(container: Mapping[str, object], key: str) -> object:
    return container[key] if key in container else None  # noqa: SIM401  # pypdf resolves references only in []


_PdfXObjects: TypeAlias = Mapping[str, object] | None
_PdfXObjectUse: TypeAlias = tuple[Mapping[str, object], _PdfXObjects]


@dataclass(frozen=True, slots=True)
class _PdfContentSummary:
    drawn_names: tuple[str, ...]
    draws_inline_image: bool


_PdfDrawing: TypeAlias = tuple[_PdfContentSummary, _PdfXObjects]


@dataclass(frozen=True, slots=True)
class _PdfWalk:
    frontier: tuple[_PdfDrawing, ...]
    seen: frozenset[tuple[int, int]]
    summaries: Mapping[int, _PdfContentSummary | None]
    draws: int


def _pdf_xobjects(container: Mapping[str, object], inherited: _PdfXObjects) -> _PdfXObjects:
    resources: Final = _pdf_dictionary(_pdf_value(container, "/Resources"))
    if resources is None:
        return inherited
    return _pdf_dictionary(_pdf_value(resources, "/XObject"))


_PDF_WHITESPACE: Final = rb"\x00\t\n\x0c\r "
_PDF_TOKEN_END: Final = _PDF_WHITESPACE + rb"()<>\[\]{}/%"
_PDF_STRING_NESTING_DEPTH: Final = 4
_PDF_STRING_BODY: Final = reduce(
    lambda inner, _: rb"(?:[^()\\]|\\.|\(" + inner + rb"\))*", range(_PDF_STRING_NESTING_DEPTH), rb"(?:[^()\\]|\\.)*"
)
_PDF_STRING_OR_COMMENT: Final = re.compile(
    rb"%[^\r\n]*|(?<!<)<(?!<)[^<>]*>|\(" + _PDF_STRING_BODY + rb"\)|(?P<unread_from>\().*", re.DOTALL
)
_PDF_XOBJECT_DRAW: Final = re.compile(
    rb"/([^" + _PDF_TOKEN_END + rb"]*)[" + _PDF_WHITESPACE + rb"]+Do(?![^" + _PDF_TOKEN_END + rb"])"
)
_PDF_INLINE_IMAGE: Final = re.compile(rb"(?<![^" + _PDF_WHITESPACE + rb"])BI(?![^" + _PDF_WHITESPACE + rb"/])")
_PDF_NAME_ESCAPE: Final = re.compile(rb"#([0-9A-Fa-f]{2})")
_PDF_NAME_CHARSETS: Final = ("utf-8", "gbk")


def _decoded(raw: bytes, charset: str) -> str | None:
    try:
        return raw.decode(charset)
    except UnicodeDecodeError:
        return None


def _pdf_name(escaped: bytes) -> str:
    raw: Final = _PDF_NAME_ESCAPE.sub(lambda escape: bytes.fromhex(escape[1].decode("ascii")), escaped)
    decoded: Final = (_decoded(raw, charset) for charset in _PDF_NAME_CHARSETS)
    return "/" + next((name for name in decoded if name is not None), raw.decode("latin-1"))


def _pdf_content_summary(content: _PdfContent) -> _PdfContentSummary:
    data: Final = _PDF_STRING_OR_COMMENT.sub(rb" \g<unread_from>", content.get_data())
    draws: Final = islice(_PDF_XOBJECT_DRAW.finditer(data), PDF_MAX_XOBJECT_DRAWS_PER_PAGE + 1)
    leaves_a_string_unread: Final = b"(" in data
    return _PdfContentSummary(
        drawn_names=tuple(_pdf_name(draw[1]) for draw in draws),
        draws_inline_image=leaves_a_string_unread or _PDF_INLINE_IMAGE.search(data) is not None,
    )


def _pdf_form_summary(form: Mapping[str, object]) -> _PdfContentSummary | None:
    from pypdf.generic import StreamObject

    if not isinstance(form, StreamObject):
        return None
    return _pdf_content_summary(cast(_PdfContent, form))  # cast-ok: pypdf is untyped


def _pdf_drawn_xobjects(drawing: _PdfDrawing) -> tuple[_PdfXObjectUse, ...]:
    summary, xobjects = drawing
    if xobjects is None:
        return ()
    resolved: Final = (_pdf_dictionary(_pdf_value(xobjects, name)) for name in summary.drawn_names)
    return tuple((xobject, xobjects) for xobject in resolved if xobject is not None)


def _pdf_drawing_key(use: _PdfXObjectUse) -> tuple[int, int]:
    xobject, inherited = use
    return id(xobject), id(_pdf_xobjects(xobject, inherited))


def _pdf_next_walk(walk: _PdfWalk) -> _PdfWalk | None:
    draws: Final = walk.draws + sum(len(summary.drawn_names) for summary, _ in walk.frontier)
    if draws > PDF_MAX_XOBJECT_DRAWS_PER_PAGE:
        return None
    drawn: Final = tuple(chain.from_iterable(map(_pdf_drawn_xobjects, walk.frontier)))
    if any(_pdf_value(xobject, "/Subtype") == "/Image" for xobject, _ in drawn):
        return None
    forms: Final = {_pdf_drawing_key(use): use for use in drawn if _pdf_value(use[0], "/Subtype") == "/Form"}
    unseen: Final = tuple(forms[key] for key in forms.keys() - walk.seen)
    unparsed: Final = {id(form): form for form, _ in unseen if id(form) not in walk.summaries}
    summaries: Final = MappingProxyType(
        {**walk.summaries, **{key: _pdf_form_summary(form) for key, form in unparsed.items()}}
    )
    drawings: Final = ((summaries[id(form)], _pdf_xobjects(form, inherited)) for form, inherited in unseen)
    return _PdfWalk(
        frontier=tuple((summary, xobjects) for summary, xobjects in drawings if summary is not None),
        seen=walk.seen | frozenset(forms),
        summaries=summaries,
        draws=draws,
    )


def _pdf_page_draws_raster_image(page: _PdfPage) -> bool:
    contents: Final = page.get_contents()
    page_dictionary: Final = _pdf_dictionary(page)
    if contents is None or page_dictionary is None:
        return False
    walk: _PdfWalk = _PdfWalk(  # rebind-ok: breadth-first walk, recursion is banned
        frontier=((_pdf_content_summary(contents), _pdf_xobjects(page_dictionary, None)),),
        seen=frozenset(),
        summaries=MappingProxyType({}),
        draws=0,
    )
    for _ in range(PDF_MAX_FORM_XOBJECT_DEPTH):
        if not walk.frontier:
            return False
        if any(summary.draws_inline_image for summary, _ in walk.frontier):
            return True
        if (next_walk := _pdf_next_walk(walk)) is None:
            return True
        walk = next_walk
    return bool(walk.frontier)


@dataclass(frozen=True, slots=True)
class _PdfPageText:
    page: _PdfPage
    text: Callable[[], str]
    draws_raster_image: Callable[[], bool]


@dataclass(frozen=True, slots=True)
class _PdfReading:
    work_left: int
    free_parse_work: int


@dataclass(frozen=True, slots=True)
class _PdfRead:
    pages: tuple[_PdfPageText, ...] | None
    reading: _PdfReading | None


def _openai_pdf_page_tokens(
    page: _PdfPageText, count_function: TokenCounterFunction, media_models: Sequence[str] = ()
) -> int:
    if page.draws_raster_image():
        return count_function(page.text()) + _openai_page_image_tokens(
            float(page.page.mediabox.width), float(page.page.mediabox.height), media_models
        )
    text: Final = page.text()
    return count_function(text) + OPENAI_PDF_TEXT_PAGE_FRAMING_TOKENS if text.strip() else 0


def _openai_page_image_tokens(width: float, height: float, media_models: Sequence[str]) -> int:
    """A page OpenAI reads as an image, held at the most one image costs under each of `media_models`' own image
    policy at any detail, since OpenAI does not document the size it renders a page at, and never below what
    Anthropic bills for it."""
    model_tokens: Final = (
        _estimate_image_tokens(media_models, lambda: None, "original", inline=True) if media_models else 0
    )
    return max(_anthropic_rendered_page_image_tokens(width, height), model_tokens)


def _anthropic_pdf_page_image_tokens(page: _PdfPage) -> int:
    return _anthropic_rendered_page_image_tokens(float(page.mediabox.width), float(page.mediabox.height))


def _claude_pdf_page_tokens(page: _PdfPageText, count_function: TokenCounterFunction) -> int:
    return count_function(page.text()) + _anthropic_pdf_page_image_tokens(page.page)


def _pdf_page_tokens(
    page: _PdfPageText,
    count_function: TokenCounterFunction,
    pdf_pricing: PdfPagePricing,
    media_models: Sequence[str] = (),
) -> int:
    match pdf_pricing:
        case "openai":
            return _openai_pdf_page_tokens(page, count_function, media_models)
        case "claude":
            return _claude_pdf_page_tokens(page, count_function)
        case "text":
            return count_function(page.text())
        case "gemini" | "gemini_high" | "gemini_2":
            return _GEMINI_PDF_PAGE_TOKENS[pdf_pricing]


_GEMINI_PDF_PAGE_TOKENS: Final = MappingProxyType(
    {
        "gemini": GEMINI_PDF_PAGE_TOKENS,
        "gemini_high": GEMINI_HIGH_PDF_PAGE_TOKENS,
        "gemini_2": GEMINI_2_PDF_PAGE_TOKENS,
    }
)


def _pdf_document_tokens(page_tokens: tuple[int, ...], pdf_pricing: PdfPagePricing) -> int:
    match pdf_pricing:
        case "text":
            return sum(page_tokens) + TEXT_READ_PDF_DOCUMENT_TOKENS
        case "gemini_2" if len(page_tokens) == 1:
            return GEMINI_2_ONE_PAGE_PDF_TOKENS
        case _:
            return sum(page_tokens)


def _file_pdf_pricing(pdf_pricing: PdfPagePricing, detail: str | None) -> PdfPagePricing:
    match pdf_pricing, detail:
        case "gemini", "high":
            return "gemini_high"
        case _:
            return pdf_pricing


class PdfCountBudgetExceeded(Exception):
    """Reading an inline PDF's text needs more work than `pdf_count_budget` allows, so it has no count."""


@dataclass(frozen=True, slots=True)
class _PdfWidthScan:
    skip: int
    entries: int


_pdf_reading: Final[ContextVar[_PdfReading | None]] = ContextVar("pdf_reading", default=None)
_pdf_past_limit_unread: Final[ContextVar[bool]] = ContextVar("pdf_past_limit_unread", default=False)
_pdf_reads: Final[ContextVar[Callable[[str, _PdfReading | None], _PdfRead] | None]] = ContextVar(
    "pdf_reads", default=None
)
_NO_PDF_RESOURCES: Final[Mapping[str, object]] = MappingProxyType({})
_PDF_FONT_PROGRAMS: Final = ("/FontFile", "/FontFile3")
_PDF_FONT_PROGRAM_LENGTHS: Final = ("/Length1", "/Length2", "/Length3")
_PDF_FONT_PROGRAM_BYTES_PER_WORK: Final = 12
_PDF_FLATE_FILTERS: Final = ("/FlateDecode", "/Fl")
_PDF_PREDICTED_BYTES_PER_WORK: Final = 2
_PDF_NAME_WORK: Final = 5
_PDF_FONT_WORK: Final = 256
_PDF_FORM_DRAW_WORK: Final = 128
_PDF_PAGE_WORK: Final = 640
_PDF_CONTENT_STREAM_WORK: Final = 8
_PDF_UNJOINED_CONTENT_WORK: Final = 128
_PDF_SCAN_BYTES_PER_WORK: Final = 64
_PDF_READS_PER_CHARGE: Final = 256
_PDF_READ_WORK: Final = 2
_PDF_FREE_PARSE_WORK: Final = 196_608
_PDF_OBJECT_STREAM_TOKEN_WORK: Final = 5
_PDF_WARNING_WORK: Final = 8
_PDF_XREF_ENTRY_WORK: Final = 16
_PDF_XREF_ENTRIES_PER_WORK: Final = 4
_PDF_FILTER_INPUT_BYTES_PER_WORK: Final[Mapping[str, int]] = MappingProxyType(
    {"/LZWDecode": 1, "/LZW": 1, "/RunLengthDecode": 2, "/RL": 2, "/ASCII85Decode": 4, "/A85": 4}
)
_PDF_FILTER_GROWTH: Final[Mapping[str, int]] = MappingProxyType(
    {"/ASCIIHexDecode": 1, "/AHx": 1, "/ASCII85Decode": 4, "/A85": 4, "/RunLengthDecode": 64, "/RL": 64}
)
_PDF_CAPPED_FILTERS: Final = frozenset(("/FlateDecode", "/Fl", "/LZWDecode", "/LZW", "/BrotliDecode"))
_PDF_TOKEN_WORK: Final = 2
_PDF_TOKEN_CLASSES: Final = bytes(
    ord(" ") if byte in b"\t\n\x0c\r " else ord("(") if byte in b"()<>[]{}/%" else ord("a") for byte in range(256)
)
_PDF_CMAP_RANGE_ENTRY_WORK: Final = 3
_PDF_CMAP_MAX_CODE_HEX_DIGITS: Final = 16
_PDF_CMAP_HEX_TOKEN: Final = re.compile(rb"[0-9A-Fa-f]+")
_PDF_PLAIN_GLYPH_CHARS: Final = 4
_PDF_GLYPH_NAME_CHARS: Final = 32
_PDF_DIFFERENCE_CHARS_PER_WORK: Final = 128
_PDF_TEXT_COPY_OPERATORS: Final = (b"Tj", b"TJ", b"'", b'"', b"T*", b"Td", b"TD", b"Tm", b"ET", b"Do")
_PDF_COPIED_CHARS_PER_WORK: Final = 16_384
_PDF_CID_WIDTHS_PER_WORK: Final = 8
_PDF_MAX_CID_WIDTH_RANGE: Final = 65_536


@contextmanager
def pdf_count_budget(max_work: int, *, past_limit_unread: bool = False) -> Generator[None]:
    """Counts inline PDFs only while reading their text takes at most `max_work` units, one per content, CMap or object
    stream byte pypdf parses plus more per content token, page, font and form, warning pypdf logs and entry it copies
    into a page, and two per read of the file and five per object stream token past a share of those every count gets
    free. A PDF past that limit has no count, or with `past_limit_unread` is priced like a PDF the counter cannot
    read."""
    token: Final = _pdf_reading.set(_PdfReading(max_work, _PDF_FREE_PARSE_WORK))
    unread_token: Final = _pdf_past_limit_unread.set(past_limit_unread)
    try:
        yield
    finally:
        _pdf_past_limit_unread.reset(unread_token)
        _pdf_reading.reset(token)


@contextmanager
def shared_pdf_reads() -> Generator[None]:
    """Reads each inline PDF's text and pages once for every count inside that reads it with the same work left, each
    count still charged that work and pricing the pages itself. Counts inside must run one at a time."""
    token: Final = _pdf_reads.set(cache(_read_inline_pdf))
    try:
        yield
    finally:
        _pdf_reads.reset(token)


def _pdf_work_left() -> int:
    reading: Final = _pdf_reading.get()
    return reading.work_left if reading is not None else 0


def _spend_pdf_work(units: int) -> bool:
    reading: Final = _pdf_reading.get()
    if reading is None:
        return True
    _ = _pdf_reading.set(_PdfReading(reading.work_left - units, reading.free_parse_work))
    return reading.work_left >= units


def _charge_pdf_work(work: Iterable[int]) -> None:
    if not all(map(_spend_pdf_work, work)):
        raise PdfCountBudgetExceeded


def _charge_pdf_parse_work(units: int) -> None:
    reading: Final = _pdf_reading.get()
    if reading is None:
        return
    free: Final = min(units, reading.free_parse_work)
    _ = _pdf_reading.set(_PdfReading(reading.work_left, reading.free_parse_work - free))
    _charge_pdf_work((units - free,))


class _PdfWarningCharge(logging.Filter):
    """Charges each record pypdf logs while it reads a PDF inside `pdf_count_budget` and drops it there, since a
    malformed PDF makes pypdf log a warning per token it cannot parse."""

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        if _pdf_reading.get() is None:
            return True
        _charge_pdf_work((_PDF_WARNING_WORK,))
        return False


_PDF_WARNING_CHARGE: Final = _PdfWarningCharge()


def _charge_pdf_object_stream(data: bytes) -> None:
    if _pdf_reading.get() is not None:
        _charge_pdf_parse_work(_pdf_tokens(data) * _PDF_OBJECT_STREAM_TOKEN_WORK)


def _pdf_object(node: object) -> object:
    return node.get_object() if has_attributes(node, _PdfReference, "get_object") else node


def _pdf_resources(node: object) -> Mapping[str, object]:
    """The resources pypdf reads a page or form XObject's text with, inherited ones included."""
    if not has_attributes(node, _PdfInheriting, "get_inherited"):
        return _NO_PDF_RESOURCES
    return _pdf_dictionary(_pdf_object(node.get_inherited("/Resources", None))) or _NO_PDF_RESOURCES


def _pdf_entries(node: object) -> Sequence[object]:
    entries: Final = as_object_list(node)
    return (node,) if entries is None else entries


def _pdf_predictor(filter_name: object, parameters: object) -> Mapping[str, object] | None:
    found: Final = _pdf_dictionary(_pdf_object(parameters))
    if filter_name not in _PDF_FLATE_FILTERS or found is None or _pdf_value(found, "/Predictor") in (None, 1):
        return None
    return found


def _pdf_predictors(node: object) -> tuple[Mapping[str, object] | None, ...]:
    """The parameters of each of the stream's filters pypdf runs a predictor after, pairing filters with their
    parameters as it does."""
    stream: Final = _pdf_dictionary(node)
    if stream is None:
        return ()
    filters: Final = _pdf_entries(_pdf_object(stream.get("/Filter")))
    return tuple(map(_pdf_predictor, filters, _pdf_entries(stream.get("/DecodeParms"))))


def _pdf_predictor_size(parameters: Mapping[str, object], key: str, default: int) -> int:
    found: Final = _pdf_value(parameters, key)
    return found if isinstance(found, int) and found > 0 else default


def _pdf_predicted_row_bytes(parameters: Mapping[str, object] | None) -> int:
    found: Final = parameters or _NO_PDF_RESOURCES
    bits: Final = (
        _pdf_predictor_size(found, "/Columns", 1)
        * _pdf_predictor_size(found, "/Colors", 1)
        * _pdf_predictor_size(found, "/BitsPerComponent", 8)
    )
    return math.ceil(bits / 8)


def _pdf_stream_bytes(node: object, bytes_per_work: int = 1, paid_bytes: int = 0) -> bytes:
    if not has_attributes(node, _PdfContent, "get_data"):
        return b""
    predictors: Final = _pdf_charged_predictors(node, bytes_per_work, paid_bytes)
    if all(predictor is None for predictor in predictors):
        return _pdf_decoded(node.get_data, bytes_per_work, paid_bytes)
    return _pdf_predicted_bytes(node, predictors)


def _pdf_charged_predictors(
    node: object, bytes_per_work: int, paid_bytes: int
) -> tuple[Mapping[str, object] | None, ...]:
    """`_pdf_predictors` of `node` once the work its filters take is charged, and none while no hold is counting."""
    reading: Final = _pdf_reading.get()
    if reading is None:
        return ()
    _charge_pdf_work((_pdf_filter_work(node, _pdf_decode_limit(reading, bytes_per_work, paid_bytes)),))
    return _pdf_predictors(node)


def _pdf_filter_work(node: object, most: int) -> int:
    """The work pypdf's filters written in Python take to decode `node`, a unit per byte LZW reads and per two and four
    bytes the run-length and ASCII85 filters read, each filter reading at most what the ones before it can write, the
    capped ones `most` bytes, and none once pypdf has kept the stream decoded."""
    if has_attributes(node, _PdfEncodedStream, "decoded_self") and node.decoded_self is not None:
        return 0
    stream: Final = _pdf_dictionary(node)
    if stream is None:
        return 0
    names: Final = tuple(
        name if isinstance(name, str) else "" for name in _pdf_entries(_pdf_object(stream.get("/Filter")))
    )
    reads: Final = accumulate(names, partial(_pdf_filter_output_bound, most=most), initial=_pdf_raw_length(node))
    return sum(
        -(-read // _PDF_FILTER_INPUT_BYTES_PER_WORK[name])
        for name, read in zip(names, reads)
        if name in _PDF_FILTER_INPUT_BYTES_PER_WORK
    )


def _pdf_filter_output_bound(read: int, name: str, most: int) -> int:
    if name in _PDF_CAPPED_FILTERS:
        return most
    return read * _PDF_FILTER_GROWTH[name] if name in _PDF_FILTER_GROWTH else sys.maxsize


def _pdf_raw_length(node: object) -> int:
    from pypdf.generic import (
        StreamObject,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
    )

    return len(StreamObject.get_data(node)) if isinstance(node, StreamObject) else 0  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # pypdf is an optional extra the type-check env lacks


def _pdf_decode_limit(reading: _PdfReading, bytes_per_work: int, paid_bytes: int) -> int:
    return max(1, paid_bytes + max(reading.work_left, 0) * bytes_per_work)


def _pdf_predicted_bytes(stream: _PdfContent, predictors: tuple[Mapping[str, object] | None, ...]) -> bytes:
    """`stream` decoded and charged a unit per predictor row and per two bytes, about what pypdf's predictor costs, when
    only its last filter runs one, and holding the PDF past the work limit when pypdf fails to decode it."""
    if any(predictor is not None for predictor in predictors[:-1]):
        _charge_pdf_work((sys.maxsize,))
    try:
        data: Final = _pdf_decoded(stream.get_data)
    except PdfCountBudgetExceeded:
        raise
    except Exception:
        _charge_pdf_work((sys.maxsize,))
        raise
    rows: Final = -(-len(data) // _pdf_predicted_row_bytes(predictors[-1]))
    _charge_pdf_work((rows + len(data) // _PDF_PREDICTED_BYTES_PER_WORK,))
    return data


def _pdf_decoded(decode: Callable[[], bytes], bytes_per_work: int = 1, paid_bytes: int = 0) -> bytes:
    """`decode`'s streams, each stopped once it decodes to more bytes than `paid_bytes` and the work left pay for at
    `bytes_per_work` bytes a unit, so a stream past the work limit costs no more than the limit to find, and holding
    the PDF past the limit from then on."""
    reading: Final = _pdf_reading.get()
    if reading is None:
        return decode()
    from pypdf import (
        apply_configuration,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
    )
    from pypdf.errors import (
        LimitReachedError,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
    )

    most: Final = _pdf_decode_limit(reading, bytes_per_work, paid_bytes)
    try:
        with apply_configuration(
            zlib_maximum_output_length=most,
            lzw_maximum_output_length=most,
            run_length_maximum_output_length=most,
            brotli_maximum_output_length=most,
            array_based_stream_maximum_output_length=most,
        ):
            return decode()
    except LimitReachedError:
        _charge_pdf_work((sys.maxsize,))
        raise


def _pdf_cmap_lines(data: bytes) -> tuple[bytes, ...]:
    """`data` split into the lines pypdf's `prepare_cm` and `process_cm_line` read a ToUnicode CMap as."""
    marked: Final = (
        data.strip()
        .replace(b"beginbfchar", b"\nbeginbfchar\n")
        .replace(b"endbfchar", b"\nendbfchar\n")
        .replace(b"beginbfrange", b"\nbeginbfrange\n")
        .replace(b"endbfrange", b"\nendbfrange\n")
        .replace(b"<<", b"\n{\n")
        .replace(b">>", b"\n}\n")
    )
    pieces: Final = (_pdf_cmap_piece(piece) for piece in marked.split(b"<"))
    joined: Final = b" ".join(pieces).replace(b"[", b" [ ").replace(b"]", b" ]\n ").replace(b"\r", b"\n")
    return tuple(line.strip(b" \t") for line in joined.split(b"\n"))


def _pdf_cmap_piece(piece: bytes) -> bytes:
    end: Final = piece.find(b">")
    if end < 0:
        return piece
    return (b"." if end == 0 else piece[:end].replace(b" ", b"")) + b" " + piece[end + 1 :]


def _pdf_cmap_in_ranges(in_ranges: bool, line: bytes) -> bool:
    if not line or line.startswith(b"%"):
        return in_ranges
    if b"beginbfrange" in line:
        return True
    if b"endbfrange" in line:
        return False
    return in_ranges


def _pdf_hex(token: bytes) -> int | None:
    try:
        return int(token, 16)
    except ValueError:
        return None


def _pdf_cmap_code(token: bytes) -> int | None:
    return _pdf_hex(token) if len(token) <= _PDF_CMAP_MAX_CODE_HEX_DIGITS else None


def _pdf_cmap_range_size(line: bytes) -> int:
    tokens: Final = line.split(maxsplit=3)
    if len(tokens) < 3 or tokens[2] == b"[" or _pdf_hex(tokens[2]) is None:
        return 0
    low: Final = _pdf_cmap_code(tokens[0])
    high: Final = _pdf_cmap_code(tokens[1])
    if low is None or high is None or low < 0:
        return 0
    return max(0, high - low + 1)


def _pdf_cmap_range_entries(data: bytes) -> int:
    """How many codes the CMap's `lo hi dst` bfrange lines map, each one pypdf decodes and stores on its own."""
    lines: Final = _pdf_cmap_lines(data)
    in_ranges: Final = accumulate(lines, _pdf_cmap_in_ranges, initial=False)
    ranged: Final = (line for line, ranging in zip(lines, in_ranges) if ranging and not line.startswith(b"%"))
    return sum(map(_pdf_cmap_range_size, ranged))


def _pdf_to_unicode_work(font: Mapping[str, object]) -> Iterator[int]:
    data: Final = _pdf_stream_bytes(_pdf_value(font, "/ToUnicode"))
    yield len(data)
    yield _PDF_CMAP_RANGE_ENTRY_WORK * _pdf_cmap_range_entries(data)


def _pdf_differences(font: Mapping[str, object]) -> Sequence[object]:
    encoding: Final = _pdf_dictionary(_pdf_value(font, "/Encoding"))
    return (as_object_list(_pdf_value(encoding, "/Differences")) if encoding is not None else None) or ()


def _pdf_glyph_names(font: Mapping[str, object]) -> Iterator[str]:
    """The glyph names in the font's /Differences, each of which pypdf decodes and keeps as a code's text when it
    knows no shorter one."""
    entries: Final = map(_pdf_object, _pdf_differences(font))
    return (entry for entry in entries if isinstance(entry, str))


def _pdf_differences_work(font: Mapping[str, object]) -> int:
    differences: Final = _pdf_differences(font)
    return len(differences) // 2 + sum(map(len, _pdf_glyph_names(font))) // _PDF_DIFFERENCE_CHARS_PER_WORK


def _pdf_char_procs_work(font: Mapping[str, object]) -> int:
    char_procs: Final = _pdf_dictionary(_pdf_value(font, "/CharProcs"))
    return len(char_procs) // 16 if char_procs is not None else 0


def _pdf_width_number(widths: Sequence[object], index: int) -> int | None:
    width: Final = widths[index] if index < len(widths) else None
    return int(width) if isinstance(width, (int, float)) else None


def _pdf_width_range(low: int, high: int) -> int:
    return min(max(0, high - low), _PDF_MAX_CID_WIDTH_RANGE)


def _pdf_width_step(widths: Sequence[object], scan: _PdfWidthScan, index: int) -> _PdfWidthScan:
    """One step of pypdf's /W walk: `c [w ...]` sets one width per listed entry, `lo hi w` one per code in range."""
    if scan.skip:
        return _PdfWidthScan(scan.skip - 1, scan.entries)
    first: Final = _pdf_width_number(widths, index)
    following: Final = as_object_list(widths[index + 1]) if index + 1 < len(widths) else None
    if first is None:
        return scan
    if following is not None:
        return _PdfWidthScan(1, scan.entries + len(following))
    last: Final = _pdf_width_number(widths, index + 1)
    if last is None or _pdf_width_number(widths, index + 2) is None:
        return scan
    return _PdfWidthScan(2, scan.entries + _pdf_width_range(first, last + 1))


def _pdf_cid_widths_work(font: Mapping[str, object]) -> Iterator[int]:
    descendants: Final = as_object_list(_pdf_value(font, "/DescendantFonts"))
    descendant: Final = _pdf_dictionary(_pdf_object(descendants[0])) if descendants else None
    widths: Final = as_object_list(_pdf_value(descendant, "/W")) if descendant is not None else None
    if widths is None:
        return
    yield len(widths)
    resolved: Final = tuple(map(_pdf_object, widths))
    scans: Final = accumulate(range(len(resolved)), partial(_pdf_width_step, resolved), initial=_PdfWidthScan(0, 0))
    yield max(scan.entries for scan in scans) // _PDF_CID_WIDTHS_PER_WORK


def _pdf_font_program(font: Mapping[str, object]) -> Mapping[str, object] | None:
    """The embedded Type1 font program pypdf parses for its encoding when the font names no base encoding."""
    encoding: Final = _pdf_value(font, "/Encoding")
    names_base_encoding: Final = isinstance(encoding, str) or (
        isinstance(encoding, Mapping) and "/BaseEncoding" in encoding
    )
    descriptor: Final = _pdf_dictionary(_pdf_value(font, "/FontDescriptor"))
    if _pdf_value(font, "/Subtype") != "/Type1" or names_base_encoding or descriptor is None:
        return None
    programs: Final = (_pdf_value(descriptor, key) for key in _PDF_FONT_PROGRAMS)
    return next(
        (_pdf_dictionary(program) for program in programs if has_attributes(program, _PdfContent, "get_data")), None
    )


def _pdf_declared_length(program: Mapping[str, object], key: str) -> int:
    length: Final = _pdf_value(program, key)
    return max(0, int(length)) if isinstance(length, (int, float)) else 0


def _pdf_font_program_work(font: Mapping[str, object]) -> Iterator[int]:
    """The font program pypdf parses, charged at the decoded size it declares before it is decoded and at any size it
    decodes to past that after."""
    program: Final = _pdf_font_program(font)
    if program is None:
        return
    declared: Final = sum(_pdf_declared_length(program, key) for key in _PDF_FONT_PROGRAM_LENGTHS)
    yield declared // _PDF_FONT_PROGRAM_BYTES_PER_WORK
    decoded: Final = _pdf_stream_bytes(program, _PDF_FONT_PROGRAM_BYTES_PER_WORK, declared)
    yield max(0, len(decoded) - declared) // _PDF_FONT_PROGRAM_BYTES_PER_WORK


def _pdf_font_work(font_resource: object) -> Iterator[int]:
    font: Final = _pdf_dictionary(_pdf_object(font_resource))
    if font is None:
        return
    yield from _pdf_to_unicode_work(font)
    yield _pdf_differences_work(font)
    yield _pdf_char_procs_work(font)
    yield from _pdf_cid_widths_work(font)
    yield from _pdf_font_program_work(font)


def _pdf_extraction_work(resources: Mapping[str, object], content: Callable[[], bytes]) -> Iterator[int]:
    """The work pypdf does to read text with `resources`: every font it builds, charged before any is resolved, and
    each one's encoding and widths, then the content, once more for each four characters past the first four that
    the longest string a font maps one code to adds, more for each token pypdf parses in it, and the text read so far
    once more for every show, line and flush, since pypdf copies it at each. Each name in the content costs more
    again, for the name object pypdf builds from it and for `_pdf_drawn_forms` to look it up."""
    if not resources:
        return
    fonts: Final = _pdf_dictionary(_pdf_value(resources, "/Font"))
    yield len(fonts or ()) * _PDF_FONT_WORK
    font_resources: Final = tuple(_pdf_value(fonts, name) for name in fonts) if fonts is not None else ()
    yield from chain.from_iterable(map(_pdf_font_work, font_resources))
    data: Final = content()
    text_read: Final = len(data) * _pdf_glyph_expansion(font_resources)
    yield text_read
    yield _pdf_tokens(data) * _PDF_TOKEN_WORK
    yield sum(map(data.count, _PDF_TEXT_COPY_OPERATORS)) * text_read // _PDF_COPIED_CHARS_PER_WORK
    yield data.count(b"/") * _PDF_NAME_WORK


def _pdf_tokens(content: bytes) -> int:
    """How many tokens `content` splits into: each delimiter, and each run of other bytes up to whitespace or a
    delimiter. Content with a NUL takes the slower pattern, since a NUL ends a number but, as in pypdf, not a name or
    an operator."""
    if b"\x00" in content:
        return sum(1 for _ in _PDF_CONTENT_TOKEN.finditer(content))
    classes: Final = content.translate(_PDF_TOKEN_CLASSES)
    return classes.count(b"(") + classes.count(b" a") + classes.count(b"(a") + int(classes.startswith(b"a"))


def _pdf_glyph_expansion(font_resources: Sequence[object]) -> int:
    longest: Final = max(map(_pdf_longest_glyph_chars, font_resources), default=0)
    return max(1, math.ceil(longest / _PDF_PLAIN_GLYPH_CHARS))


def _pdf_longest_glyph_chars(font_resource: object) -> int:
    """The most characters pypdf can write for one code it reads: a hex string in the font's ToUnicode CMap decodes
    to one per four digits, and a /Differences glyph name longer than any pypdf knows is written as itself."""
    font: Final = _pdf_dictionary(_pdf_object(font_resource))
    if font is None:
        return 0
    lines: Final = _pdf_cmap_lines(_pdf_stream_bytes(_pdf_value(font, "/ToUnicode")))
    tokens: Final = chain.from_iterable(line.split() for line in lines)
    names: Final = (len(name) for name in _pdf_glyph_names(font) if len(name) > _PDF_GLYPH_NAME_CHARS)
    return max(
        max((len(token) // 4 for token in tokens if _PDF_CMAP_HEX_TOKEN.fullmatch(token)), default=0),
        max(names, default=0),
    )


_PYPDF_NAME_END: Final = rb" \t\n\r\x0b\x0c()<>\[\]{}/%"
_PDF_NAME: Final = re.compile(rb"/([^" + _PYPDF_NAME_END + rb"]*)")
_PDF_CONTENT_TOKEN: Final = re.compile(
    rb"[()<>\[\]{}/%]"
    rb"|(?<=/)[^" + _PYPDF_NAME_END + rb"]+"
    rb"|[+,\-.0-9][^" + _PDF_TOKEN_END + rb"]*"
    rb"|[^" + _PDF_TOKEN_END + rb"][^" + _PYPDF_NAME_END + rb"]*"
)


def _pdf_xobjects_read(resources: Mapping[str, object]) -> Mapping[str, object] | None:
    try:
        return _pdf_dictionary(_pdf_value(resources, "/XObject"))
    except PdfCountBudgetExceeded:
        raise
    except Exception:  # noqa: BLE001  # pypdf skips a form that fails for any reason, so counting skips it too
        return None


def _pdf_form(xobjects: Mapping[str, object], name: str) -> Mapping[str, object] | None:
    """The form XObject pypdf reads text from for a `Do` of `name`, or None where it reads none."""
    try:
        form: Final = _pdf_dictionary(_pdf_value(xobjects, name))
    except PdfCountBudgetExceeded:
        raise
    except Exception:  # noqa: BLE001  # pypdf skips a form that fails for any reason, so counting skips it too
        return None
    if form is None or "/Subtype" not in form or _pdf_value(form, "/Subtype") == "/Image":
        return None
    return form


def _pdf_drawn_forms(content: bytes, resources: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    """Every form pypdf can read text from that a name in `content` names, so at least each form it reads.

    Every `Do` pypdf runs names its form with a name token, so counting name tokens never misses a draw it reads. A
    form that draws itself counts again at every depth until the work runs out, where pypdf reads it once.
    """
    xobjects: Final = _pdf_xobjects_read(resources) if b"Do" in content else None
    if xobjects is None:
        return
    names: Final = (_pdf_name(token[1]) for token in _PDF_NAME.finditer(content))
    forms: Final = (_pdf_form(xobjects, name) for name in names if name in xobjects)
    yield from (form for form in forms if form is not None)


def _pdf_form_work(form: Mapping[str, object]) -> Iterator[int]:
    yield _PDF_FORM_DRAW_WORK
    try:
        yield from _pdf_extraction_work(_pdf_resources(form), partial(_pdf_stream_bytes, form))
    except PdfCountBudgetExceeded:
        raise
    except Exception:  # noqa: BLE001  # pypdf skips a form that fails for any reason, so counting skips it too
        return


def _pdf_form_draws(form: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    try:
        resources: Final = _pdf_resources(form)
        content: Final = _pdf_stream_bytes(form) if resources else b""
    except PdfCountBudgetExceeded:
        raise
    except Exception:  # noqa: BLE001  # pypdf skips a form that fails for any reason, so counting skips it too
        return
    yield from _pdf_drawn_forms(content, resources)


def _pdf_draws_affordable() -> int:
    """More form draws than the work left pays for, so a level past it is cut where its charge runs out anyway."""
    reading: Final = _pdf_reading.get()
    return (max(reading.work_left, 0) if reading is not None else 0) // _PDF_FORM_DRAW_WORK + 1


def _pdf_nested_draws(forms: tuple[Mapping[str, object], ...], _: None) -> tuple[Mapping[str, object], ...]:
    return tuple(islice(chain.from_iterable(map(_pdf_form_draws, forms)), _pdf_draws_affordable()))


def _pdf_contents_work(page: _PdfPage) -> Iterator[int]:
    """The work pypdf does to join `page`'s content at each read: little for each stream or null it joins, and more for
    anything else, which pypdf warns about every time."""
    from pypdf.generic import (
        NullObject,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
        StreamObject,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
    )

    page_dictionary: Final = _pdf_dictionary(page)
    contents: Final = _pdf_value(page_dictionary, "/Contents") if page_dictionary is not None else None
    elements: Final = as_object_list(contents)
    if elements is None:
        yield _PDF_CONTENT_STREAM_WORK if contents is not None else 0
        return
    joined: Final = (isinstance(_pdf_object(element), (NullObject, StreamObject)) for element in elements)
    yield from (_PDF_CONTENT_STREAM_WORK if quiet else _PDF_UNJOINED_CONTENT_WORK for quiet in joined)


def _pdf_page_text_work(page: _PdfPage) -> Iterator[int]:
    """The work pypdf does to read `page`'s text: every stream its content joins, charged before any is read, since
    pypdf joins them again at each read, then its fonts and content, then every form it draws, level by level. A page
    without resources has no text, so only its content is read, by the raster image check."""
    yield from _pdf_contents_work(page)
    resources: Final = _pdf_resources(page)
    content: Final = _pdf_page_content(page)
    if not resources:
        yield len(content)
        return
    yield from _pdf_extraction_work(resources, lambda: content)
    drawn: Final = tuple(islice(_pdf_drawn_forms(content, resources), _pdf_draws_affordable()))
    levels: Final = accumulate(repeat(None), _pdf_nested_draws, initial=drawn)
    yield from chain.from_iterable(map(_pdf_form_work, chain.from_iterable(takewhile(bool, levels))))


def _pdf_pages_charged(reader: "_PdfReader") -> Sequence[_PdfPage]:
    """`reader`'s pages once the work to read all their text fits what `pdf_count_budget` has left, so a document
    past it stops before pypdf reads any page."""
    pages: Final = reader.pages
    if _pdf_reading.get() is not None:
        _charge_pdf_work(chain((len(pages) * _PDF_PAGE_WORK,), chain.from_iterable(map(_pdf_page_text_work, pages))))
    return pages


def _page_text(page: _PdfPage) -> str:
    return page.extract_text() or ""


def _pdf_page_content(page: _PdfPage) -> bytes:
    distinct_streams: Final = {id(stream): stream for stream in map(_pdf_object, _pdf_page_streams(page))}
    _ = tuple(map(_pdf_page_stream_charged, distinct_streams.values()))
    return _pdf_decoded(lambda: _pdf_content_bytes(page.get_contents()))


def _pdf_page_stream_charged(node: object) -> None:
    """Charges the work `node`'s filters take before pypdf joins it into its page's content, decoding it first only
    where a predictor's charge needs its length."""
    if not has_attributes(node, _PdfContent, "get_data"):
        return
    predictors: Final = _pdf_charged_predictors(node, 1, 0)
    if any(predictor is not None for predictor in predictors):
        _ = _pdf_predicted_bytes(node, predictors)


def _pdf_page_streams(page: _PdfPage) -> Sequence[object]:
    page_dictionary: Final = _pdf_dictionary(page)
    return _pdf_entries(_pdf_value(page_dictionary, "/Contents") if page_dictionary is not None else None)


def _pdf_content_bytes(contents: _PdfContent | None) -> bytes:
    return contents.get_data() if contents is not None else b""


def _pdf_or_none(operation: Callable[[], T_Retval]) -> T_Retval | None:
    """`operation`'s result, or None when pypdf or the page pricing fails, which prices the document like one image, and
    past the work limit whenever the work it took ran past it, even where pypdf carried on past that."""
    try:
        result: Final = operation()
    except PdfCountBudgetExceeded as e:
        return _past_pdf_work_limit(e)
    except Exception as e:
        if _pdf_work_left() < 0:
            return _past_pdf_work_limit(e)
        verbose_logger.debug("Could not read the PDF document's pages (%s), so it is priced like one image", e)
        return None
    if _pdf_work_left() < 0:
        return _past_pdf_work_limit(None)
    return result


def _past_pdf_work_limit(cause: Exception | None) -> None:
    if _pdf_past_limit_unread.get():
        return
    if isinstance(cause, PdfCountBudgetExceeded):
        raise cause
    raise PdfCountBudgetExceeded from cause


class _PdfFileBytes(io.BytesIO):
    """An inline PDF's bytes, charging a whole-file scan each time pypdf takes a view of all of them, as it does to
    measure the file and to look for every object its cross-reference table does not place, a unit per four of the
    `xref_entries` pypdf holds each time it seeks to the end, as it does before it looks through all of them for where
    a stream with an unusable length ends, and two units per read, since pypdf reads its objects a few bytes at a time."""

    def __init__(self, data: bytes, xref_entries: Callable[[], int]) -> None:
        super().__init__(data)
        self._scan_work: Final = len(data) // _PDF_SCAN_BYTES_PER_WORK + 1
        self._xref_entries: Final = xref_entries
        self._unpaid_reads = 0

    @override
    def getbuffer(self) -> memoryview:
        _charge_pdf_work((self._scan_work,))
        return super().getbuffer()

    @override
    def seek(self, offset: int, whence: int = io.SEEK_SET, /) -> int:
        if whence == io.SEEK_END:
            _charge_pdf_work((self._xref_entries() // _PDF_XREF_ENTRIES_PER_WORK + 1,))
        return super().seek(offset, whence)

    @override
    def read(self, size: int | None = -1, /) -> bytes:
        self._unpaid_reads += 1
        if self._unpaid_reads >= _PDF_READS_PER_CHARGE:
            _charge_pdf_parse_work(self._unpaid_reads * _PDF_READ_WORK)
            self._unpaid_reads = 0
        return super().read(size)


def _pdf_file(data: bytes, xref_entries: Callable[[], int]) -> io.BytesIO:
    return io.BytesIO(data) if _pdf_reading.get() is None else _PdfFileBytes(data, xref_entries)


def _inline_pdf_reader(data_url: str) -> "_PdfReader | None":
    if not data_url.startswith(PDF_DATA_URL_PREFIX) or data_url.startswith(
        TRUNCATED_BASE64_MARKER, len(PDF_DATA_URL_PREFIX)
    ):
        return None
    try:
        from litellm.litellm_core_utils.charged_pdf_reader import ChargedPdfReader, filter_pypdf_logs
    except ImportError:
        verbose_logger.debug("pypdf is not installed, so the PDF document is priced like one image")
        return None
    filter_pypdf_logs(_PDF_WARNING_CHARGE)
    return _pdf_or_none(
        lambda: cast(  # cast-ok: pypdf's PdfReader satisfies _PdfReader, typed only where pypdf is installed
            _PdfReader,
            _charged_pdf_reader(
                partial(
                    ChargedPdfReader,
                    partial(_pdf_file, base64.b64decode(data_url[len(PDF_DATA_URL_PREFIX) :])),
                    _pdf_stream_bytes,
                    _charge_pdf_work,
                    _charge_pdf_object_stream,
                )
            ),
        )
    )


def _charged_pdf_reader(open_reader: Callable[[int | None], T_Retval]) -> T_Retval:
    """`open_reader`'s reader, its cross-reference entries capped at what `pdf_count_budget` has left to pay for."""
    if _pdf_reading.get() is None:
        return open_reader(None)
    from pypdf.errors import (
        LimitReachedError,  # pyright: ignore[reportUnknownVariableType]  # pypdf is an optional extra the type-check env lacks
    )

    try:
        reader: Final = open_reader(max(_pdf_work_left(), 0) // _PDF_XREF_ENTRY_WORK)
    except Exception as e:
        if _pdf_work_left() < 0 or isinstance(e, LimitReachedError) or isinstance(e.__cause__, LimitReachedError):
            raise PdfCountBudgetExceeded from e
        raise
    if _pdf_work_left() < 0:
        raise PdfCountBudgetExceeded
    return reader


def _pdf_page_text(page: _PdfPage, keeps_text: bool) -> _PdfPageText:
    text: Final = partial(_page_text, page)
    return _PdfPageText(page, cache(text) if keeps_text else text, cache(partial(_pdf_page_draws_raster_image, page)))


def _inline_pdf_pages(data_url: str, keeps_text: bool) -> tuple[_PdfPageText, ...] | None:
    """Every page of an inline PDF, its text read when first asked for and kept only when `keeps_text`, or None where
    the document is priced like one image."""
    reader: Final = _inline_pdf_reader(data_url)
    if reader is None:
        return None
    return _pdf_or_none(lambda: tuple(_pdf_page_text(page, keeps_text) for page in _pdf_pages_charged(reader)))


def _read_inline_pdf(data_url: str, reading: _PdfReading | None) -> _PdfRead:
    """`_inline_pdf_pages` read within `reading`, with the reading it leaves, overspent once its work runs out."""
    if reading is None:
        return _PdfRead(_inline_pdf_pages(data_url, keeps_text=True), None)
    token: Final = _pdf_reading.set(reading)
    try:
        return _PdfRead(_inline_pdf_pages(data_url, keeps_text=True), _pdf_reading.get())
    except PdfCountBudgetExceeded:
        return _PdfRead(None, replace(reading, work_left=-1))
    finally:
        _pdf_reading.reset(token)


def _pdf_pages_read(data_url: str) -> tuple[_PdfPageText, ...] | None:
    """`_inline_pdf_pages`, read once in a `shared_pdf_reads` scope and charged to every count that reads it."""
    reads: Final = _pdf_reads.get()
    if reads is None:
        return _inline_pdf_pages(data_url, keeps_text=False)
    read: Final = reads(data_url, _pdf_reading.get())
    if read.reading is not None:
        _ = _pdf_reading.set(read.reading)
    if _pdf_work_left() < 0:
        return _past_pdf_work_limit(None)
    return read.pages


def _count_inline_pdf_tokens(
    data_url: str,
    count_function: TokenCounterFunction,
    pdf_pricing: PdfPagePricing = "claude",
    media_models: Sequence[str] = (),
) -> int | None:
    pages: Final = _pdf_pages_read(data_url)
    if pages is None:
        return None
    return _pdf_or_none(
        lambda: _pdf_document_tokens(
            tuple(_pdf_page_tokens(page, count_function, pdf_pricing, media_models) for page in pages), pdf_pricing
        )
    )


@dataclass(frozen=True, slots=True)
class _ReadPdfPage:
    page: _PdfPageText
    has_text: bool
    text_tokens: int


def _read_pdf_page(page: _PdfPageText, count_function: TokenCounterFunction) -> _ReadPdfPage:
    text: Final = page.text()
    return _ReadPdfPage(page, bool(text.strip()), count_function(text))


def _read_pdf_pages(data_url: str, count_function: TokenCounterFunction) -> tuple[_ReadPdfPage, ...] | None:
    """Every page of an inline PDF with its extracted text counted once, or None where `_count_inline_pdf_tokens`
    would price the document like one image for any page pricing."""
    pages: Final = _pdf_pages_read(data_url)
    if pages is None:
        return None
    return _pdf_or_none(lambda: tuple(_read_pdf_page(page, count_function) for page in pages))


def _read_claude_page_tokens(page: _ReadPdfPage) -> int:
    return page.text_tokens + _anthropic_pdf_page_image_tokens(page.page.page)


def _read_page_tokens(page: _ReadPdfPage, pdf_pricing: PdfPagePricing) -> int:
    match pdf_pricing:
        case "openai" if not page.page.draws_raster_image():
            return page.text_tokens + OPENAI_PDF_TEXT_PAGE_FRAMING_TOKENS if page.has_text else 0
        case "openai" | "claude":
            return _read_claude_page_tokens(page)
        case "text":
            return page.text_tokens
        case "gemini" | "gemini_high" | "gemini_2":
            return _GEMINI_PDF_PAGE_TOKENS[pdf_pricing]


def _read_pdf_tokens(pages: tuple[_ReadPdfPage, ...] | None, pdf_pricing: PdfDocumentPricing) -> int | None:
    if pages is None or pdf_pricing == "single_image":
        return None
    return _pdf_or_none(
        lambda: _pdf_document_tokens(tuple(_read_page_tokens(page, pdf_pricing) for page in pages), pdf_pricing)
    )


def _inline_pdf_prices(
    data_url: str, count_function: TokenCounterFunction, pdf_pricings: tuple[PdfDocumentPricing, ...]
) -> Mapping[PdfDocumentPricing, int]:
    """What `_count_opaque_document_tokens` prices one inline PDF at under each pricing, reading it once."""
    pages: Final = _read_pdf_pages(data_url, count_function)
    priced: Final[tuple[tuple[PdfDocumentPricing, int | None], ...]] = tuple(
        (pricing, _read_pdf_tokens(pages, pricing)) for pricing in pdf_pricings
    )
    as_image: Final = (
        calculate_img_tokens(data=data_url, mode="auto", use_default_image_token_count=False)
        if any(tokens is None for _, tokens in priced)
        else 0
    )
    return MappingProxyType[PdfDocumentPricing, int](
        {pricing: as_image if tokens is None else tokens for pricing, tokens in priced}
    )


def _count_opaque_document_tokens(
    data_url: str,
    count_function: TokenCounterFunction,
    use_default_image_token_count: bool,
    pdf_pricing: PdfDocumentPricing = "claude",
    *,
    media_models: Sequence[str] = (),
) -> int:
    pdf_tokens: Final = (
        None
        if pdf_pricing == "single_image"
        else _count_inline_pdf_tokens(data_url, count_function, pdf_pricing, media_models)
    )
    if pdf_tokens is not None:
        return pdf_tokens
    return calculate_img_tokens(
        data=data_url,
        mode="auto",
        use_default_image_token_count=use_default_image_token_count,
    )


def inline_pdf_token_deltas(
    model: str,
    messages: object,
    pdf_pricings: Iterable[PdfDocumentPricing],
    custom_tokenizer: SelectTokenizerResponse | None = None,
) -> Mapping[PdfDocumentPricing, int]:
    """How much `token_counter(model=model, messages=messages, custom_tokenizer=custom_tokenizer)` changes when every
    inline PDF it reads is priced with each of `pdf_pricings`. Only the PDF documents are priced, so no other content
    is counted or fetched again, and each distinct PDF is read once to calculate all prices."""
    count_function: Final = _get_count_function(model, custom_tokenizer)
    counted_pricing: Final = pdf_page_pricing(model)
    asked: Final = tuple(dict.fromkeys(pdf_pricings))
    occurrences: Final = tuple(_inline_pdf_data_urls(messages))
    prices: Final = MappingProxyType(
        {
            data_url: _inline_pdf_prices(data_url, count_function, (counted_pricing, *asked))
            for data_url in dict.fromkeys(occurrences)
        }
    )
    return MappingProxyType(
        {
            pricing: sum(prices[data_url][pricing] - prices[data_url][counted_pricing] for data_url in occurrences)
            for pricing in asked
        }
    )


def inline_pdf_token_delta(model: str, messages: object, pdf_pricing: PdfDocumentPricing) -> int:
    """`inline_pdf_token_deltas` for one pricing."""
    return inline_pdf_token_deltas(model, messages, (pdf_pricing,))[pdf_pricing]


def without_input_audio(messages: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    """``messages`` as a provider that sends only their text receives them, for its prompt token estimate."""
    return tuple(map(_message_without_input_audio, messages))


def _message_without_input_audio(message: Mapping[str, object]) -> Mapping[str, object]:
    parts: Final = as_object_list(message.get("content"))
    if parts is None:
        return message
    return {**message, "content": [part for part in parts if (as_str_mapping(part) or {}).get("type") != "input_audio"]}


def input_audio_durations(messages: object) -> tuple[float, ...]:
    from litellm.litellm_core_utils.audio_utils.utils import audio_duration_seconds

    if litellm.disable_token_counter is True:
        return ()
    clips: Final = (_block_str_field(block, "input_audio", "data") for block in _input_audio_blocks(messages))
    durations: Final = (audio_duration_seconds(clip) for clip in clips if clip)
    return tuple(seconds for seconds in durations if seconds is not None)


def input_audio_tokens(model: str | None, messages: object) -> int:
    """The part of ``token_counter(model=model, messages=messages)`` that counts the messages' ``input_audio`` clips."""
    if litellm.disable_token_counter is True:
        return 0
    models: Final = (model,) if model else ()
    return sum(estimate_media_block_tokens(block, models, None) for block in _input_audio_blocks(messages))


def input_audio_rate_delta(durations: Sequence[float], models: Sequence[str]) -> int:
    """The tokens clips this long add at the models' audio rate over the rate ``token_counter`` counts them at with
    no model."""
    from litellm.litellm_core_utils.audio_utils.utils import (
        AUDIO_TOKENS_PER_SECOND,
        audio_seconds_tokens,
        audio_token_rate,
    )

    rate: Final = audio_token_rate(models, None)
    return sum(
        audio_seconds_tokens(seconds, rate) - audio_seconds_tokens(seconds, AUDIO_TOKENS_PER_SECOND)
        for seconds in durations
    )


_MEDIA_BLOCK_TYPES: Final = frozenset({"image_url", "image", "input_audio", "file", "document"})


def message_has_media(message: object) -> bool:
    return any(block.get("type") in _MEDIA_BLOCK_TYPES for block in _counted_blocks((message,)))


def _input_audio_blocks(messages: object) -> Iterator[Mapping[str, object]]:
    return (block for block in _counted_blocks(messages) if block.get("type") == "input_audio")


def _inline_pdf_data_urls(messages: object) -> Iterator[str]:
    """Each inline PDF the message counter prices, once per occurrence, read through the content the counter reads.
    A container inside itself is skipped, and the same document repeated elsewhere counts every time."""
    data_urls: Final = map(_inline_pdf_data_url, _counted_blocks(messages))
    return (data_url for data_url in data_urls if data_url is not None)


def _counted_blocks(messages: object) -> Iterator[Mapping[str, object]]:
    pending: Final[list[tuple[object, frozenset[int]]]] = list(  # mutable-ok: traversal stack, recursion is banned
        chain.from_iterable(map(_message_parts, _message_sequence(messages)))
    )
    while pending:
        node, ancestors = pending.pop()
        block, children = _counted_visit(node, ancestors)
        if block is not None:
            yield block
        pending.extend(children)


def _message_sequence(messages: object) -> Sequence[object]:
    return _OBJECT_LIST.validate_python(messages) if isinstance(messages, (list, tuple)) else ()


def _counted_visit(
    node: object, ancestors: frozenset[int]
) -> tuple[Mapping[str, object] | None, tuple[tuple[object, frozenset[int]], ...]]:
    fields: Final = as_str_mapping(node)
    if fields is None or id(node) in ancestors:
        return None, ()
    lineage: Final = ancestors | {id(node)}
    return fields, tuple((child, lineage) for child in _counted_children(fields))


def _message_parts(message: object) -> Iterator[tuple[object, frozenset[int]]]:
    fields: Final = as_str_mapping(message.model_dump(exclude_none=True) if isinstance(message, BaseModel) else message)
    content: Final = (fields or {}).get("content")
    return ((part, frozenset({id(message)})) for part in as_object_list(content) or ())


def _inline_pdf_data_url(block: Mapping[str, object]) -> str | None:
    match block:
        case {"type": "file", "file": {"file_data": str() as data}} | {
            "type": "document",
            "source": {"type": "url", "url": str() as data},
        } if data.startswith(PDF_DATA_URL_PREFIX):
            return data
        case {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": str() as data}}:
            return f"{PDF_DATA_URL_PREFIX}{data}"
        case _:
            return None


def _counted_children(block: Mapping[str, object]) -> Sequence[object]:
    block_type: Final = block.get("type")
    content: Final = block.get("content")
    if block_type == "tool_result":
        return as_object_list(content) or ()
    if block_type == "document":
        source: Final = as_str_mapping(block.get("source")) or {}
        nested: Final = source.get("content") if source.get("type") == "content" else None
        return as_object_list(nested) or ()
    if isinstance(block_type, str) and "content" in _ANTHROPIC_SERVER_TOOL_FIELDS.get(block_type, ()):
        mapped_content: Final = as_str_mapping(content)
        return (mapped_content,) if mapped_content is not None else as_object_list(content) or ()
    return ()


def _count_document_tokens(
    document: ChatCompletionDocumentObject | AnthropicMessagesDocumentParam,
    count_function: TokenCounterFunction,
    use_default_image_token_count: bool,
    default_token_count: int | None,
    pdf_pricing: PdfPagePricing = "claude",
    *,
    media_models: Sequence[str] = (),
) -> int:
    source: Final = document["source"]
    metadata_tokens: Final = sum(
        count_function(text) for text in (document.get("title"), document.get("context")) if text
    )
    if source["type"] == "text":
        return metadata_tokens + count_function(source["data"])
    if source["type"] == "content":
        content: Final = source["content"]
        if isinstance(content, str):
            return metadata_tokens + count_function(content)
        return metadata_tokens + _count_content_list(
            count_function,
            content,
            use_default_image_token_count,
            default_token_count,
            pdf_pricing,
            media_models=media_models,
        )
    return metadata_tokens + _count_opaque_document_tokens(
        _anthropic_image_source_data(source), count_function, use_default_image_token_count, pdf_pricing
    )


def _count_file_tokens(
    file_value: object,
    count_function: TokenCounterFunction,
    use_default_image_token_count: bool,
    pdf_pricing: PdfPagePricing = "claude",
    *,
    media_models: Sequence[str] = (),
) -> int:
    """An OpenAI `file` block is the chat-completions spelling of a document, so it prices like one."""
    if not isinstance(file_value, Mapping):
        return 0
    filename: Final = file_value.get("filename")
    file_data: Final = file_value.get("file_data")
    name_tokens: Final = count_function(filename) if isinstance(filename, str) and filename else 0
    if not isinstance(file_data, str) or not file_data:
        return name_tokens
    return name_tokens + _count_opaque_document_tokens(
        file_data, count_function, use_default_image_token_count, pdf_pricing, media_models=media_models
    )


def count_pdf_file_tokens(
    model: str,
    file_value: Mapping[str, object],
    custom_tokenizer: SelectTokenizerResponse | None = None,
    *,
    media_models: Sequence[str] = (),
) -> int | None:
    """`token_counter`'s count for a chat `file` block whose `file` is `file_value` and holds an inline PDF, without
    the message around it, with a page OpenAI reads as an image priced at the worst of `media_models`' image policies,
    or None where the PDF cannot be read, which `token_counter` prices like one image."""
    count_function: Final = _get_count_function(model, custom_tokenizer)
    filename: Final = file_value.get("filename")
    file_data: Final = file_value.get("file_data")
    pdf_pricing: Final = _file_pdf_pricing(pdf_page_pricing(model), gemini_file_detail(file_value))
    pdf_tokens: Final = (
        _count_inline_pdf_tokens(file_data, count_function, pdf_pricing, media_models)
        if isinstance(file_data, str)
        else None
    )
    if pdf_tokens is None:
        return None
    return pdf_tokens + (count_function(filename) if isinstance(filename, str) and filename else 0)


_ANTHROPIC_SERVER_TOOL_FIELDS: Final = MappingProxyType(
    {
        "server_tool_use": ("name", "input"),
        "mcp_tool_use": ("name", "input"),
        "web_search_tool_result": ("content",),
        "web_fetch_tool_result": ("content",),
        "code_execution_tool_result": ("content",),
        "bash_code_execution_tool_result": ("content",),
        "text_editor_code_execution_tool_result": ("content",),
        "mcp_tool_result": ("content",),
        "web_search_result": ("url", "title", "snippet"),
        "web_fetch_result": ("url", "content"),
        "code_execution_result": ("stdout", "stderr", "content"),
        "bash_code_execution_result": ("stdout", "stderr", "content"),
        "text_editor_code_execution_view_result": ("content",),
        "text_editor_code_execution_str_replace_result": ("lines",),
        "text_editor_code_execution_create_result": (),
        "encrypted_code_execution_result": ("stderr", "content"),
        "code_execution_output": (),
        "bash_code_execution_output": (),
        "web_search_tool_result_error": ("error_code",),
        "web_fetch_tool_result_error": ("error_code",),
        "code_execution_tool_result_error": ("error_code",),
        "bash_code_execution_tool_result_error": ("error_code",),
        "text_editor_code_execution_tool_result_error": ("error_code", "error_message"),
    }
)
_ANTHROPIC_CLIENT_TOOL_TYPES: Final = ("tool_use", "tool_result", "search_result")
_ANTHROPIC_DOCUMENT: Final = TypeAdapter(AnthropicMessagesDocumentParam)


def _is_anthropic_tool_or_document_block(block: Mapping[str, object]) -> bool:
    block_type: Final = block.get("type")
    return (
        block_type in _ANTHROPIC_CLIENT_TOOL_TYPES
        or block_type == "document"
        or (isinstance(block_type, str) and block_type in _ANTHROPIC_SERVER_TOOL_FIELDS)
    )


def _count_single_content_block(
    block: Mapping[str, object],
    count_function: TokenCounterFunction,
    use_default_image_token_count: bool,
    pdf_pricing: PdfPagePricing,
    *,
    media_models: Sequence[str],
) -> int:
    try:
        return _count_content_list(
            count_function,
            cast(list[AnthropicMessagesTextParam], [block]),  # cast-ok: _count_content_list checks each block's type
            use_default_image_token_count,
            None,
            pdf_pricing,
            media_models=media_models,
        )
    except UnsupportedContentTypeError as e:
        raise ValueError(str(e)) from e


def _count_anthropic_content(
    content: Mapping[str, object],
    count_function: TokenCounterFunction,
    use_default_image_token_count: bool,
    default_token_count: int | None,
    pdf_pricing: PdfPagePricing = "claude",
    *,
    _content_depth: int = 0,
    media_models: Sequence[str] = (),
) -> int:
    """
    Count tokens in Anthropic-specific content blocks (tool_use, tool_result, etc.).

    Uses readable server tool fields or the client tool TypedDict definitions.
    """
    if _content_depth >= DEFAULT_MAX_RECURSE_DEPTH:
        raise UnsupportedContentTypeError("Anthropic tool content nesting exceeds the token counter limit")
    content_type: Final = content.get("type")
    if content_type == "document":
        return _count_document_tokens(
            _ANTHROPIC_DOCUMENT.validate_python(content),
            count_function,
            use_default_image_token_count,
            default_token_count,
            pdf_pricing,
            media_models=media_models,
        )
    server_fields: Final = _ANTHROPIC_SERVER_TOOL_FIELDS.get(content_type) if isinstance(content_type, str) else None
    fields: Final[Mapping[str, object]] = (
        dict.fromkeys(server_fields)
        if server_fields is not None
        else getattr(_validate_anthropic_content(content), "__annotations__", {})
    )
    tokens = 0

    skip_fields: Final = {"type", "id", "tool_use_id", "cache_control", "citations", "is_error"}

    for field_name in fields:
        if field_name in skip_fields:
            continue

        field_value = content.get(field_name)
        if field_value is None:
            continue
        try:
            if isinstance(field_value, str):
                tokens += count_function(field_value)
            elif isinstance(field_value, list):
                tokens += _count_content_list(
                    count_function,
                    field_value,
                    use_default_image_token_count,
                    default_token_count,
                    pdf_pricing,
                    media_models=media_models,
                )
            elif isinstance(field_value, dict):
                if (
                    server_fields is not None
                    and field_name == "content"
                    and (field_mapping := as_str_mapping(content[field_name])) is not None
                ):
                    tokens += (
                        _count_anthropic_content(
                            field_mapping,
                            count_function,
                            use_default_image_token_count,
                            default_token_count,
                            pdf_pricing,
                            _content_depth=_content_depth + 1,
                            media_models=media_models,
                        )
                        if _is_anthropic_tool_or_document_block(field_mapping)
                        else _count_single_content_block(
                            field_mapping,
                            count_function,
                            use_default_image_token_count,
                            pdf_pricing,
                            media_models=media_models,
                        )
                    )
                else:
                    tokens += count_function(str(field_value))
        except Exception as e:
            if default_token_count is not None:
                return default_token_count
            if isinstance(e, (UnsupportedContentTypeError, PdfCountBudgetExceeded)):
                raise
            raise (
                UnsupportedContentTypeError(
                    f"The token counter can't read the {field_name} field of a {content_type} block: {e}"
                )
                if server_fields is not None
                else ValueError(f"Error counting field '{field_name}': {e}")
            )
    return tokens


_TEXT_FIELD_BY_BLOCK_TYPE: Final = MappingProxyType(
    {
        "text": "text",
        "thinking": "thinking",
        "redacted_thinking": "thinking",
        "compaction": "content",
        "fallback": "text",
    }
)


_TEXT_FIELD_BY_BLOCK_TYPE_WITH_REFUSAL: Final = MappingProxyType({**_TEXT_FIELD_BY_BLOCK_TYPE, "refusal": "refusal"})


def _count_tool_reference_block(c: Mapping[str, object], count_function: TokenCounterFunction) -> int:
    """Anthropic tool-search pointer to a deferred tool, whose definition the ``tools`` param already counts."""
    tool_name: Final = str(c.get("tool_name") or "")
    return count_function(tool_name) if tool_name else 0


def _count_reasoning_item(item: Mapping[str, object], count_function: TokenCounterFunction) -> int:
    """A reasoning item in chat message content counts its ``text`` and its ``summary``, the fields a chat provider
    is sent: Mistral and the Responses bridge the text, Databricks the summary. No chat provider is sent the item's
    id, status or ``encrypted_content``, which alone is thousands of tokens, so counting them refused, trimmed, rate
    limited and billed chats for a prompt the provider never got. The summary counts whole, as an upper bound."""
    return sum(count_function(str(sent)) for sent in (item.get("text"), item.get("summary")) if sent)


_TEXT_ONLY_BLOCK_COUNTERS: Final[Mapping[str, Callable[[Mapping[str, object], TokenCounterFunction], int]]] = (
    MappingProxyType({"tool_reference": _count_tool_reference_block, "reasoning": _count_reasoning_item})
)


def messages_contain_input_audio_content_blocks(messages: object) -> bool:
    return next(_input_audio_blocks(messages), None) is not None


def batch_entry_contains_input_audio_content_blocks(entry: Mapping[str, object]) -> bool:
    """True when a batch input row's ``body.messages`` carries an ``input_audio`` block."""
    body: Final = as_str_mapping(entry.get("body"))
    return body is not None and messages_contain_input_audio_content_blocks(body.get("messages"))


def _is_text_block(block: object) -> bool:
    mapping: Final = as_str_mapping(block)
    block_type: Final = mapping.get("type") if mapping is not None else None
    return isinstance(block, str) or (isinstance(block_type, str) and block_type in _TEXT_FIELD_BY_BLOCK_TYPE)


def _has_only_text_content(message: object) -> bool:
    normalized: Final[object] = message.model_dump(exclude_none=True) if isinstance(message, BaseModel) else message
    mapping: Final = as_str_mapping(normalized)
    if mapping is None:
        return False
    content: Final = mapping.get("content")
    if content is None or isinstance(content, str):
        return True
    blocks: Final = as_object_list(content)
    return blocks is not None and all(_is_text_block(block) for block in blocks)


def has_only_text_content(messages: Sequence[object]) -> bool:
    """Whether counting ``messages`` stays on the tokenizer, never decoding images, files or documents."""
    return all(_has_only_text_content(message) for message in messages)


def _count_content_list(
    count_function: TokenCounterFunction,
    content_list: str
    | Iterable[
        OpenAIMessageContentListBlock
        | ChatCompletionThinkingBlock
        | ChatCompletionRedactedThinkingBlock
        | AnthropicMessagesTextParam
        | AnthropicMessagesImageParam
        | AnthropicMessagesDocumentParam
        | AnthropicSearchResultParam
        | CompactionBlock
    ],
    use_default_image_token_count: bool,
    default_token_count: int | None,
    pdf_pricing: PdfPagePricing = "claude",
    *,
    media_models: Sequence[str] = (),
    text_field_by_block_type: Mapping[str, str] = _TEXT_FIELD_BY_BLOCK_TYPE,
) -> int:
    """Recursively count tokens from a list of content blocks."""
    try:
        num_tokens = 0
        for c in content_list:
            if isinstance(c, str):
                num_tokens += count_function(c)
            elif c["type"] in text_field_by_block_type:
                block_text = str(c.get(text_field_by_block_type[c["type"]]) or "")
                if block_text:
                    num_tokens += count_function(block_text)
            elif c["type"] == "image_url":
                image_url = c.get("image_url")
                num_tokens += _count_image_tokens(
                    image_url,
                    use_default_image_token_count,
                    upscale_short_side=not _bills_small_images_at_native_size(media_models),
                )
            elif c["type"] == "image":
                num_tokens += calculate_img_tokens(
                    data=_anthropic_image_source_data(c["source"]),
                    mode="auto",
                    use_default_image_token_count=use_default_image_token_count,
                )
            elif c["type"] == "document":
                num_tokens += _count_document_tokens(
                    c,
                    count_function,
                    use_default_image_token_count,
                    default_token_count,
                    pdf_pricing,
                    media_models=media_models,
                )
            elif c["type"] == "file":
                num_tokens += _count_file_tokens(
                    c.get("file"),
                    count_function,
                    use_default_image_token_count,
                    _file_pdf_pricing(pdf_pricing, gemini_file_detail(c)),
                )
            elif c["type"] in _ANTHROPIC_CLIENT_TOOL_TYPES or c["type"] in _ANTHROPIC_SERVER_TOOL_FIELDS:
                num_tokens += _count_anthropic_content(
                    c,
                    count_function,
                    use_default_image_token_count,
                    default_token_count,
                    pdf_pricing,
                    media_models=media_models,
                )
            elif (count_block := _TEXT_ONLY_BLOCK_COUNTERS.get(c["type"])) is not None:
                num_tokens += count_block(c, count_function)
            elif (change := as_str_mapping(c)) is not None and change.get("type") in ("tool_addition", "tool_removal"):
                num_tokens += _tool_change_tokens(count_function, as_str_mapping(change.get("tool")))
            elif c["type"] == "input_audio":
                num_tokens += estimate_media_block_tokens(c, media_models, None)
            else:
                content_type = c.get("type", type(c).__name__) if isinstance(c, dict) else type(c).__name__
                raise UnsupportedContentTypeError(
                    f"The token counter can't count content blocks of type {content_type}"
                )
        return num_tokens
    except Exception as e:
        if default_token_count is not None:
            return default_token_count
        raise (
            e
            if isinstance(e, (UnsupportedContentTypeError, PdfCountBudgetExceeded))
            else ValueError(
                f"Error getting number of tokens from content list: {e}, default_token_count={default_token_count}"
            )
        )


def _tool_change_tokens(count_function: TokenCounterFunction, tool: Mapping[str, object] | None) -> int:
    match tool:
        case {"type": "tool_definition", "definition": definition} if (
            function := as_str_mapping(definition)
        ) is not None:
            return count_function(_format_function_definitions((function,)))
        case {"type": "tool_reference", "name": str() as name}:
            return count_function(name)
        case {"type": "mcp_tool_reference", "server_name": str() as server_name, "name": str() as name}:
            return count_function(server_name) + count_function(name)
        case {"type": "mcp_toolset_reference", "server_name": str() as server_name}:
            return count_function(server_name)
        case _:
            raise UnsupportedContentTypeError(
                f"The token counter can't count tool changes whose target type is "
                f"{None if tool is None else tool.get('type')}"
            )


def _format_function_definitions(tools: Sequence[object]) -> str:
    """Formats tool definitions in the format that OpenAI appears to use.
    Based on https://github.com/forestwanglin/openai-java/blob/main/jtokkit/src/main/java/xyz/felh/openai/jtokkit/utils/TikTokenUtils.java
    """
    lines: Final[list[str]] = []
    lines.append("namespace functions {")
    lines.append("")
    for function in _function_definitions(tools):
        lines.extend(_format_single_function_definition(function))
    lines.append("} // namespace functions")
    return "\n".join(lines)


def _tools_sent_as_functions(tools: Sequence[object]) -> tuple[Mapping[str, object], ...]:
    return tuple(tool for tool in _tool_mappings(tools) if not _is_anthropic_web_search_tool(tool))


def _is_anthropic_web_search_tool(tool: Mapping[str, object]) -> bool:
    return tool.get("name") == "web_search" and "input_schema" not in tool and tool.get("type") != "function"


def _tool_mappings(tools: Sequence[object]) -> Iterable[Mapping[str, object]]:
    for tool in tools:
        if isinstance(tool, Mapping):
            yield cast(Mapping[str, object], tool)


def _function_definitions(tools: Sequence[object]) -> Iterable[Mapping[str, object]]:
    for tool in _tool_mappings(tools):
        yield from _function_definitions_for_tool(tool)


def _function_definitions_for_tool(tool: Mapping[str, object]) -> Iterable[Mapping[str, object]]:
    function: Final = tool.get("function")
    if isinstance(function, Mapping):
        yield function
        return
    custom: Final = as_str_mapping(tool.get("custom")) or None
    if "input_schema" not in tool and is_custom_tool_fields(tool.get("type"), function, custom):
        yield _custom_tool_definition(custom if custom is not None else tool)
        return
    declarations: Final = as_object_list(tool.get("functionDeclarations") or tool.get("function_declarations"))
    if declarations is not None:
        for declaration in declarations:
            if (fields := as_str_mapping(declaration)) is not None:
                yield _google_declaration_definition(fields)
        return
    input_schema: Final = tool.get("input_schema")
    parameters: Final = input_schema or tool.get("parameters") or {}
    normalized_parameters: Final = parameters if isinstance(parameters, Mapping) else {}
    unmapped_anthropic_keys: Final = (
        {key: value for key, value in tool.items() if key not in _ANTHROPIC_TOOL_KEYS_MAPPED_BY_BRIDGE}
        if input_schema is not None
        else {}
    )
    description: Final = tool.get("description")
    strict: Final = tool.get("strict")
    yield {
        "name": tool.get("name"),
        "parameters": {**normalized_parameters, **unmapped_anthropic_keys},
        **({"description": description} if description is not None else {}),
        **({"strict": bool(strict)} if strict is not None else {}),
    }


def _custom_tool_definition(custom: Mapping[str, object]) -> Mapping[str, object]:
    format_obj: Final = as_str_mapping(custom.get("format"))
    grammar: Final = (
        convert_custom_tool_format_to_responses_shape(format_obj).get("definition") if format_obj is not None else None
    )
    description_parts: Final = tuple(str(part) for part in (custom.get("description"), grammar) if part)
    return {
        "name": custom.get("name"),
        **({"description": "\n".join(description_parts)} if description_parts else {}),
    }


_GOOGLE_DECLARATION_PARAMETERS_KEYS: Final = ("parametersJsonSchema", "parameters_json_schema", "parameters")


def _google_declaration_definition(declaration: Mapping[str, object]) -> Mapping[str, object]:
    selected: Final = next(
        (declaration[key] for key in _GOOGLE_DECLARATION_PARAMETERS_KEYS if declaration.get(key) is not None), None
    )
    parameters: Final = as_str_mapping(selected)
    fields: Final = {key: value for key, value in declaration.items() if key not in _GOOGLE_DECLARATION_PARAMETERS_KEYS}
    return fields if parameters is None else {**fields, "parameters": parameters}


def _format_single_function_definition(function: Mapping[str, object]) -> tuple[str, ...]:
    function_name: Final = function.get("name")
    if not function_name:
        return ()
    function_description: Final = function.get("description")
    parameters_value: Final = function.get("parameters") or function.get("parametersJsonSchema")
    parameters: Final = as_str_mapping(parameters_value) or {}
    properties: Final = parameters.get("properties")
    if isinstance(properties, Mapping) and properties:
        return (
            *((f"// {function_description}",) if function_description else ()),
            f"type {function_name} = (_: {{",
            _format_object_parameters(parameters, 0),
            "}) => any;",
            "",
        )
    return (
        *((f"// {function_description}",) if function_description else ()),
        f"type {function_name} = () => any;",
        "",
    )


def _format_object_parameters(parameters: Mapping[str, object], indent: int) -> str:
    properties: Final = parameters.get("properties")
    if not isinstance(properties, Mapping) or not properties:
        return ""
    required: Final = parameters.get("required")
    required_params: Final = frozenset(item for item in as_object_list(required) or () if isinstance(item, str))
    lines: Final[list[str]] = []
    for key, props in properties.items():
        description = props.get("description") if isinstance(props, Mapping) else None
        if description:
            lines.append(f"// {description}")
        question = "?"
        if required_params and key in required_params:
            question = ""
        lines.append(f"{key}{question}: {_format_type(props, indent)},")
    return "\n".join([" " * max(0, indent) + line for line in lines])


def _format_type(props: object, indent: int) -> str:
    schema: Final = as_str_mapping(props)
    if schema is None:
        return "any"
    type: Final = schema.get("type")
    enum: Final = as_object_list(schema.get("enum"))
    if type == "string":
        if enum is not None:
            return " | ".join([f'"{item}"' for item in enum])
        return "string"
    elif type == "array":
        return f"{_format_type(schema.get('items'), indent)}[]"
    elif type == "object":
        return f"{{\n{_format_object_parameters(schema, indent + 2)}\n}}"
    elif type in ["integer", "number"]:
        if enum is not None:
            return " | ".join([f'"{item}"' for item in enum])
        return "number"
    elif type == "boolean":
        return "boolean"
    elif type == "null":
        return "null"
    elif enum:
        return " | ".join([f'"{item}"' if isinstance(item, str) else str(item) for item in enum])
    else:
        # This is a guess, as an empty string doesn't yield the expected token count
        return "any"
