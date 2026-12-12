import base64
import hashlib
import json
from dataclasses import dataclass, field
from typing import Final

import pytest

import litellm
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import (
    UI_THEME_ASSET_CACHE_TTL_SECONDS,
    UI_THEME_ASSET_MAX_SIZE_BYTES,
    UI_THEME_ASSET_MISS_CACHE_TTL_SECONDS,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.common_utils.ui_theme_asset_store import (
    S3LoggingBucket,
    StoredThemeAsset,
    ThemeAsset,
    ThemeAssetRejection,
    ThemeAssetStore,
    is_theme_asset_reference,
    theme_asset_store,
)

PNG: Final = b"\x89PNG\r\n\x1a\n" + b"logo-pixels"
ICO: Final = b"\x00\x00\x01\x00" + b"favicon-pixels"


def _reference(content: bytes) -> str:
    return f"litellm-ui-asset://{hashlib.sha256(content).hexdigest()}"


def _object(content: bytes) -> dict[str, str]:
    return {"content_base64": base64.b64encode(content).decode("ascii")}


@dataclass
class FakeBucket:
    objects: dict[str, object] = field(default_factory=dict)
    accepts_writes: bool = True
    allows_reads: bool = True
    reads: list[str] = field(default_factory=list)

    async def put(self, key: str, body: str) -> bool:
        if self.accepts_writes:
            self.objects[key] = json.loads(body)
        return self.accepts_writes

    async def get(self, key: str) -> object:
        self.reads.append(key)
        return self.objects.get(key) if self.allows_reads else None


@dataclass
class FakeClock:
    now: float = 1_700_000_000.0

    def __call__(self) -> float:
        return self.now


def _store(bucket: FakeBucket, clock: FakeClock | None = None) -> ThemeAssetStore:
    return ThemeAssetStore(bucket=bucket, cache=InMemoryCache(clock=clock))


@pytest.mark.asyncio
@pytest.mark.parametrize(("content", "media_type"), [(PNG, "image/png"), (ICO, "image/x-icon")])
async def test_an_uploaded_image_is_served_back_by_a_replica_that_never_saw_the_upload(
    content: bytes, media_type: str
) -> None:
    bucket: Final = FakeBucket()

    stored: Final = await _store(bucket).save(content)

    assert stored == StoredThemeAsset(reference=_reference(content), media_type=media_type, size_bytes=len(content))
    assert list(bucket.objects) == [f"ui_theme_assets/{hashlib.sha256(content).hexdigest()}.json"]
    assert await _store(bucket).load(stored.reference) == ThemeAsset(content=content, media_type=media_type)


@pytest.mark.asyncio
async def test_an_image_at_the_size_limit_is_stored_and_one_byte_more_is_rejected() -> None:
    bucket: Final = FakeBucket()
    at_limit: Final = PNG + b"\x00" * (UI_THEME_ASSET_MAX_SIZE_BYTES - len(PNG))

    assert isinstance(await _store(bucket).save(at_limit), StoredThemeAsset)
    assert await _store(bucket).save(at_limit + b"\x00") is ThemeAssetRejection.TOO_LARGE
    assert len(bucket.objects) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [b"", b"just text", b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"])
async def test_a_file_that_is_not_a_supported_image_is_rejected_and_nothing_is_stored(content: bytes) -> None:
    bucket: Final = FakeBucket()

    assert await _store(bucket).save(content) is ThemeAssetRejection.NOT_AN_IMAGE
    assert bucket.objects == {}


@pytest.mark.asyncio
async def test_a_failed_bucket_write_is_reported_and_the_image_is_not_served_afterwards() -> None:
    bucket: Final = FakeBucket(accepts_writes=False)
    store: Final = _store(bucket)

    assert await store.save(PNG) is ThemeAssetRejection.STORAGE_FAILED
    assert await store.load(_reference(PNG)) is None


@pytest.mark.asyncio
async def test_an_upload_the_bucket_accepts_but_will_not_hand_back_is_refused_and_never_served() -> None:
    bucket: Final = FakeBucket(allows_reads=False)
    store: Final = _store(bucket)

    assert await store.save(PNG) is ThemeAssetRejection.NOT_READABLE
    assert await store.load(_reference(PNG)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_object",
    [
        None,
        _object(PNG + b"tampered"),
        _object(b"not an image"),
        {"content_base64": "%%% not base64 %%%"},
        {"unexpected": "shape"},
        "a bare string",
    ],
)
async def test_a_missing_tampered_or_malformed_object_is_not_served(stored_object: object) -> None:
    key: Final = f"ui_theme_assets/{hashlib.sha256(PNG).hexdigest()}.json"
    bucket: Final = FakeBucket(objects={} if stored_object is None else {key: stored_object})

    assert await _store(bucket).load(_reference(PNG)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [b"<html><script>alert(1)</script></html>", b"<svg onload='alert(1)'></svg>"])
async def test_bytes_placed_in_the_bucket_that_are_not_an_image_are_not_served_even_under_their_own_digest(
    content: bytes,
) -> None:
    bucket: Final = FakeBucket(
        objects={f"ui_theme_assets/{hashlib.sha256(content).hexdigest()}.json": _object(content)}
    )

    assert await _store(bucket).load(_reference(content)) is None


@pytest.mark.asyncio
async def test_repeated_requests_for_one_image_read_the_bucket_once() -> None:
    bucket: Final = FakeBucket(objects={f"ui_theme_assets/{hashlib.sha256(PNG).hexdigest()}.json": _object(PNG)})
    store: Final = _store(bucket)

    served: Final = [await store.load(_reference(PNG)) for _ in range(25)]

    assert served == [ThemeAsset(content=PNG, media_type="image/png")] * 25
    assert len(bucket.reads) == 1


@pytest.mark.asyncio
async def test_a_missing_image_is_not_refetched_until_the_miss_expires_and_then_recovers() -> None:
    key: Final = f"ui_theme_assets/{hashlib.sha256(PNG).hexdigest()}.json"
    bucket: Final = FakeBucket()
    clock: Final = FakeClock()
    store: Final = _store(bucket, clock)

    assert [await store.load(_reference(PNG)) for _ in range(25)] == [None] * 25
    assert len(bucket.reads) == 1

    bucket.objects[key] = _object(PNG)
    clock.now += UI_THEME_ASSET_MISS_CACHE_TTL_SECONDS - 1
    assert await store.load(_reference(PNG)) is None
    assert len(bucket.reads) == 1

    clock.now += 2
    assert await store.load(_reference(PNG)) == ThemeAsset(content=PNG, media_type="image/png")
    assert len(bucket.reads) == 2
    assert UI_THEME_ASSET_MISS_CACHE_TTL_SECONDS < UI_THEME_ASSET_CACHE_TTL_SECONDS


@pytest.mark.asyncio
async def test_a_value_that_is_not_a_reference_never_reaches_the_bucket() -> None:
    bucket: Final = FakeBucket()

    assert await _store(bucket).load("https://example.com/logo.png") is None
    assert bucket.reads == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (f"litellm-ui-asset://{'a' * 64}", True),
        (f"  litellm-ui-asset://{'0123456789abcdef' * 4}\n", True),
        (f"litellm-ui-asset://{'A' * 64}", False),
        (f"litellm-ui-asset://{'a' * 63}", False),
        (f"litellm-ui-asset://{'a' * 64}/../../etc/passwd", False),
        (f"https://example.com/litellm-ui-asset://{'a' * 64}", False),
        ("litellm-ui-asset:///etc/passwd", False),
        ("https://example.com/logo.png", False),
        ("/etc/passwd", False),
        ("", False),
        (None, False),
        (42, False),
    ],
)
def test_only_a_well_formed_reference_is_recognised(value: object, expected: bool) -> None:
    assert is_theme_asset_reference(value) is expected


@dataclass
class FakeSink:
    uploads: list[tuple[str, str, str]] = field(default_factory=list)

    async def upload_line_items(self, key: str, body: str, download_name: str) -> bool:
        self.uploads.append((key, body, download_name))
        return True


@dataclass
class FakeS3Logger(CustomLogger):
    s3_bucket_name: str | None = "logs-bucket"
    s3_path: str | None = None
    sink: FakeSink = field(default_factory=FakeSink)
    downloads: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__init__()

    async def get_proxy_server_request_from_cold_storage_with_object_key(self, object_key: str) -> object:
        self.downloads.append(object_key)
        stored: Final = {key: body for key, body, _name in self.sink.uploads}
        return json.loads(stored[object_key]) if object_key in stored else None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("s3_path", "expected_key"),
    [
        (None, "ui_theme_assets/abc.json"),
        ("", "ui_theme_assets/abc.json"),
        ("proxy-logs", "proxy-logs/ui_theme_assets/abc.json"),
        ("proxy-logs/", "proxy-logs/ui_theme_assets/abc.json"),
    ],
)
async def test_objects_live_under_the_logging_prefix(s3_path: str | None, expected_key: str) -> None:
    logger: Final = FakeS3Logger(s3_path=s3_path)
    bucket: Final = S3LoggingBucket(logger)

    assert await bucket.put("ui_theme_assets/abc.json", '{"content_base64": ""}') is True
    assert await bucket.get("ui_theme_assets/abc.json") == {"content_base64": ""}

    assert logger.sink.uploads == [(expected_key, '{"content_base64": ""}', "abc.json")]
    assert logger.downloads == [expected_key]


@pytest.mark.asyncio
async def test_uploads_go_to_the_active_s3_logging_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    logger: Final = FakeS3Logger(s3_path="proxy-logs")
    monkeypatch.setattr(litellm, "callbacks", [CustomLogger(), logger])

    store: Final = theme_asset_store()

    assert store is not None
    stored: Final = await store.save(PNG)
    assert isinstance(stored, StoredThemeAsset)
    assert [key for key, _body, _name in logger.sink.uploads] == [
        f"proxy-logs/ui_theme_assets/{hashlib.sha256(PNG).hexdigest()}.json"
    ]


@pytest.mark.parametrize(
    "callbacks",
    [[], [CustomLogger()], [FakeS3Logger(s3_bucket_name=None)], [FakeS3Logger(s3_bucket_name="")]],
    ids=["no callbacks", "other logger", "s3 logger without a bucket", "s3 logger with a blank bucket"],
)
def test_there_is_no_store_without_an_s3_logging_bucket(
    monkeypatch: pytest.MonkeyPatch, callbacks: list[CustomLogger]
) -> None:
    monkeypatch.setattr(litellm, "callbacks", callbacks)

    assert theme_asset_store() is None
