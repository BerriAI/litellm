"""
GigaChat File Handler

Handles file uploads to GigaChat API for image processing.
GigaChat requires files to be uploaded first, then referenced by file_id.
"""

import base64
import hashlib
import json
import re
import uuid
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.llms.gigachat.utils import get_api_base
from litellm.llms.openai.common_utils import decoded_json_object
from litellm.types.utils import LlmProviders

from .authenticator import get_access_token, get_access_token_async

# Simple in-memory cache for file IDs
_file_cache: Final[dict[str, object]] = {}
_DECODED_JSON: Final = TypeAdapter(object)
_NO_LITELLM_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})


def _get_url_hash(url: str) -> str:
    """Generate hash for URL to use as cache key."""
    return hashlib.sha256(url.encode()).hexdigest()


def _file_cache_key(
    image_url: str,
    credentials: str | None,
    api_base: str | None,
    litellm_params: Mapping[str, object] | None,
) -> str:
    access_token: Final = (litellm_params or _NO_LITELLM_PARAMS).get("gigachat_access_token")
    uploader: Final = (get_api_base(api_base), credentials, access_token if isinstance(access_token, str) else None)
    return f"{_get_url_hash(image_url)}:{hashlib.sha256(json.dumps(uploader).encode()).hexdigest()}"


def _parse_data_url(data_url: str) -> tuple[bytes, str, str] | None:
    """
    Parse data URL (base64 image).

    Returns:
        Tuple of (content_bytes, content_type, extension) or None
    """
    match: Final = re.match(r"data:([^;]+);base64,(.+)", data_url)
    if not match:
        return None

    content_type: Final = match.group(1)
    base64_data: Final = match.group(2)
    content_bytes: Final = base64.b64decode(base64_data)
    ext: Final = content_type.split("/")[-1].split(";")[0] or "jpg"

    return content_bytes, content_type, ext


def _content_type_or_default(headers: Mapping[str, str]) -> str:
    """Return the response's ``content-type`` header, falling back to ``image/jpeg`` when absent."""
    try:
        return headers["content-type"]
    except KeyError:
        return "image/jpeg"


def _download_image_sync(url: str) -> tuple[bytes, str, str]:
    """Download image from URL synchronously."""
    client: Final = get_httpx_client(params={"ssl_verify": False})
    response: Final = client.get(url)
    response.raise_for_status()

    content_type: Final = _content_type_or_default(response.headers)
    ext: Final = content_type.split("/")[-1].split(";")[0] or "jpg"

    return response.content, content_type, ext


async def _download_image_async(url: str) -> tuple[bytes, str, str]:
    """Download image from URL asynchronously."""
    client: Final = get_async_httpx_client(
        llm_provider=LlmProviders.GIGACHAT,
        params={"ssl_verify": False},
    )
    response: Final = await client.get(url)
    response.raise_for_status()

    content_type: Final = _content_type_or_default(response.headers)
    ext: Final = content_type.split("/")[-1].split(";")[0] or "jpg"

    return response.content, content_type, ext


def upload_file_sync(
    image_url: str,
    credentials: str | None = None,
    api_base: str | None = None,
    litellm_params: Mapping[str, object] | None = None,
) -> object:
    """
    Upload file to GigaChat and return file_id (sync).

    Args:
        image_url: URL or base64 data URL of the image
        credentials: GigaChat credentials for auth
        api_base: Optional custom API base URL

    Returns:
        file_id string or None if upload failed
    """
    cache_key: Final = _file_cache_key(image_url, credentials, api_base, litellm_params)

    # Check cache
    if cache_key in _file_cache:
        verbose_logger.debug("Image found in cache: %s...", cache_key[:16])
        return _file_cache[cache_key]

    try:
        # Get image data
        parsed: Final = _parse_data_url(image_url)
        if parsed:
            content_bytes, content_type, ext = parsed
            verbose_logger.debug("Decoded base64 image")
        else:
            verbose_logger.debug("Downloading image from URL: %s...", image_url[:80])
            content_bytes, content_type, ext = _download_image_sync(image_url)

        filename: Final = f"{uuid.uuid4()}.{ext}"

        # Get access token
        access_token: Final = get_access_token(credentials=credentials, litellm_params=litellm_params)

        # Upload to GigaChat
        upload_url: Final = join_api_base(get_api_base(api_base), "files")

        client: Final = get_httpx_client(params={"ssl_verify": False})
        response: Final = client.post(
            upload_url,
            headers={"Authorization": f"Bearer {access_token}"},
            files={"file": (filename, content_bytes, content_type)},
            data={"purpose": "general"},
            timeout=60,
        )
        response.raise_for_status()
        result: Final = _DECODED_JSON.validate_python(response.json())

        file_id: Final = decoded_json_object(result).get("id")
        if file_id:
            _file_cache[cache_key] = file_id
            verbose_logger.debug("File uploaded successfully, file_id: %s", file_id)

        return file_id

    except Exception as e:
        verbose_logger.error("Error uploading file to GigaChat: %s", e)
        return None


async def upload_file_async(
    image_url: str,
    credentials: str | None = None,
    api_base: str | None = None,
    litellm_params: Mapping[str, object] | None = None,
) -> object:
    """
    Upload file to GigaChat and return file_id (async).

    Args:
        image_url: URL or base64 data URL of the image
        credentials: GigaChat credentials for auth
        api_base: Optional custom API base URL

    Returns:
        file_id string or None if upload failed
    """
    cache_key: Final = _file_cache_key(image_url, credentials, api_base, litellm_params)

    # Check cache
    if cache_key in _file_cache:
        verbose_logger.debug("Image found in cache: %s...", cache_key[:16])
        return _file_cache[cache_key]

    try:
        # Get image data
        parsed: Final = _parse_data_url(image_url)
        if parsed:
            content_bytes, content_type, ext = parsed
            verbose_logger.debug("Decoded base64 image")
        else:
            verbose_logger.debug("Downloading image from URL: %s...", image_url[:80])
            content_bytes, content_type, ext = await _download_image_async(image_url)

        filename: Final = f"{uuid.uuid4()}.{ext}"

        # Get access token
        access_token: Final = await get_access_token_async(credentials=credentials, litellm_params=litellm_params)

        # Upload to GigaChat
        upload_url: Final = join_api_base(get_api_base(api_base), "files")

        client: Final = get_async_httpx_client(
            llm_provider=LlmProviders.GIGACHAT,
            params={"ssl_verify": False},
        )
        response: Final = await client.post(
            upload_url,
            headers={"Authorization": f"Bearer {access_token}"},
            files={"file": (filename, content_bytes, content_type)},
            data={"purpose": "general"},
            timeout=60,
        )
        response.raise_for_status()
        result: Final = _DECODED_JSON.validate_python(response.json())

        file_id: Final = decoded_json_object(result).get("id")
        if file_id:
            _file_cache[cache_key] = file_id
            verbose_logger.debug("File uploaded successfully, file_id: %s", file_id)

        return file_id

    except Exception as e:
        verbose_logger.error("Error uploading file to GigaChat: %s", e)
        return None
