"""UI theme images an admin uploads, kept in the S3 bucket configured for logging."""

import base64
import binascii
import hashlib
import re
from collections.abc import Awaitable
from dataclasses import dataclass
from enum import Enum
from typing import Final, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, ValidationError

import litellm
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import (
    UI_THEME_ASSET_CACHE_MAX_ITEMS,
    UI_THEME_ASSET_CACHE_TTL_SECONDS,
    UI_THEME_ASSET_MAX_SIZE_BYTES,
    UI_THEME_ASSET_MISS_CACHE_TTL_SECONDS,
    UI_THEME_ASSET_REFERENCE_SCHEME,
    UI_THEME_ASSET_S3_PREFIX,
)
from litellm.proxy.common_utils.static_asset_utils import LOCAL_IMAGE_HEADER_BYTES, detect_local_image_media_type

_REFERENCE: Final = re.compile(rf"{re.escape(UI_THEME_ASSET_REFERENCE_SCHEME)}://([0-9a-f]{{64}})")


def theme_asset_digest(value: object) -> str | None:
    matched: Final = _REFERENCE.fullmatch(value.strip()) if isinstance(value, str) else None
    return None if matched is None else matched.group(1)


def is_theme_asset_reference(value: object) -> bool:
    return theme_asset_digest(value) is not None


class ThemeAssetBucket(Protocol):
    async def put(self, key: str, body: str) -> bool: ...

    async def get(self, key: str) -> object: ...


class ThemeAssetCache(Protocol):
    async def async_get_cache(self, key: str) -> object: ...

    async def async_set_cache(self, key: str, value: object, *, ttl: float) -> None: ...


class _S3UploadSink(Protocol):
    def upload_line_items(self, key: str, body: str, download_name: str) -> Awaitable[bool]: ...


@runtime_checkable
class S3LoggingCallback(Protocol):
    @property
    def sink(self) -> _S3UploadSink: ...

    @property
    def s3_path(self) -> str | None: ...

    @property
    def s3_bucket_name(self) -> str | None: ...

    async def get_proxy_server_request_from_cold_storage_with_object_key(self, object_key: str) -> object: ...


@dataclass(frozen=True, slots=True)
class S3LoggingBucket:
    logger: S3LoggingCallback

    async def put(self, key: str, body: str) -> bool:
        return await self.logger.sink.upload_line_items(self._object_key(key), body, key.rsplit("/", 1)[-1])

    async def get(self, key: str) -> object:
        return await self.logger.get_proxy_server_request_from_cold_storage_with_object_key(self._object_key(key))

    def _object_key(self, key: str) -> str:
        s3_path: Final = self.logger.s3_path
        return f"{s3_path.rstrip('/')}/{key}" if s3_path else key


class _StoredThemeAsset(BaseModel):
    model_config = ConfigDict(frozen=True)

    content_base64: str


@dataclass(frozen=True, slots=True)
class ThemeAsset:
    content: bytes
    media_type: str


@dataclass(frozen=True, slots=True)
class StoredThemeAsset:
    reference: str
    media_type: str
    size_bytes: int


class ThemeAssetRejection(Enum):
    TOO_LARGE = "too_large"
    NOT_AN_IMAGE = "not_an_image"
    STORAGE_FAILED = "storage_failed"
    NOT_READABLE = "not_readable"


@dataclass(frozen=True, slots=True)
class _UnavailableThemeAsset:
    pass


_UNAVAILABLE: Final = _UnavailableThemeAsset()


def _bucket_key(digest: str) -> str:
    return f"{UI_THEME_ASSET_S3_PREFIX}/{digest}.json"


def _decoded_theme_asset(stored: object, digest: str) -> ThemeAsset | None:
    try:
        content: Final = base64.b64decode(_StoredThemeAsset.model_validate(stored).content_base64, validate=True)
    except (ValidationError, binascii.Error):
        return None
    media_type: Final = detect_local_image_media_type(content[:LOCAL_IMAGE_HEADER_BYTES])
    if media_type is None or hashlib.sha256(content).hexdigest() != digest:
        return None
    return ThemeAsset(content=content, media_type=media_type)


@dataclass(frozen=True, slots=True)
class ThemeAssetStore:
    bucket: ThemeAssetBucket
    cache: ThemeAssetCache

    async def save(self, content: bytes) -> StoredThemeAsset | ThemeAssetRejection:
        if len(content) > UI_THEME_ASSET_MAX_SIZE_BYTES:
            return ThemeAssetRejection.TOO_LARGE
        media_type: Final = detect_local_image_media_type(content[:LOCAL_IMAGE_HEADER_BYTES])
        if media_type is None:
            return ThemeAssetRejection.NOT_AN_IMAGE
        digest: Final = hashlib.sha256(content).hexdigest()
        body: Final = _StoredThemeAsset(content_base64=base64.b64encode(content).decode("ascii")).model_dump_json()
        if not await self.bucket.put(_bucket_key(digest), body):
            return ThemeAssetRejection.STORAGE_FAILED
        readable: Final = _decoded_theme_asset(await self.bucket.get(_bucket_key(digest)), digest)
        if readable is None:
            return ThemeAssetRejection.NOT_READABLE
        reference: Final = f"{UI_THEME_ASSET_REFERENCE_SCHEME}://{digest}"
        await self.cache.async_set_cache(reference, readable, ttl=UI_THEME_ASSET_CACHE_TTL_SECONDS)
        return StoredThemeAsset(reference=reference, media_type=media_type, size_bytes=len(content))

    async def load(self, reference: str) -> ThemeAsset | None:
        digest: Final = theme_asset_digest(reference)
        if digest is None:
            return None
        cache_key: Final = reference.strip()
        cached: Final = await self.cache.async_get_cache(cache_key)
        if isinstance(cached, ThemeAsset):
            return cached
        if isinstance(cached, _UnavailableThemeAsset):
            return None
        asset: Final = _decoded_theme_asset(await self.bucket.get(_bucket_key(digest)), digest)
        if asset is None:
            await self.cache.async_set_cache(cache_key, _UNAVAILABLE, ttl=UI_THEME_ASSET_MISS_CACHE_TTL_SECONDS)
            return None
        await self.cache.async_set_cache(cache_key, asset, ttl=UI_THEME_ASSET_CACHE_TTL_SECONDS)
        return asset


_CACHE: Final[ThemeAssetCache] = InMemoryCache(
    max_size_in_memory=UI_THEME_ASSET_CACHE_MAX_ITEMS,
    max_size_per_item=UI_THEME_ASSET_MAX_SIZE_BYTES // 1024 + 1,
)


def theme_asset_store() -> ThemeAssetStore | None:
    logger: Final = next(
        (
            candidate
            for candidate in litellm.logging_callback_manager.get_all_callbacks()
            if isinstance(candidate, S3LoggingCallback) and candidate.s3_bucket_name
        ),
        None,
    )
    return None if logger is None else ThemeAssetStore(bucket=S3LoggingBucket(logger), cache=_CACHE)
