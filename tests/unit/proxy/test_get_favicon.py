import os


import json
from typing import Final

import httpx2 as httpx
import pytest

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.proxy.common_utils.ui_theme_asset_store import StoredThemeAsset, ThemeAssetStore, theme_asset_store
from litellm.proxy.proxy_server import app


@pytest.mark.asyncio
async def test_get_favicon_default():
    """Test that get_favicon returns the default favicon when no URL set."""
    os.environ.pop("LITELLM_FAVICON_URL", None)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as ac:
        response = await ac.get("/get_favicon")

    assert response.status_code in [200, 404]
    if response.status_code == 200:
        assert response.headers["content-type"] == "image/x-icon"


@pytest.mark.asyncio
async def test_get_favicon_with_custom_url(monkeypatch):
    """Test that get_favicon redirects browser-loaded custom URLs."""
    monkeypatch.setenv("LITELLM_FAVICON_URL", "https://example.com/favicon.ico")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as ac:
        response = await ac.get("/get_favicon")

    assert response.status_code == 307
    assert response.headers["location"] == "https://example.com/favicon.ico"


@pytest.mark.asyncio
async def test_get_favicon_remote_url_is_not_server_fetched(monkeypatch):
    """Test that get_favicon does not validate remote URLs server-side."""
    monkeypatch.setenv("LITELLM_FAVICON_URL", "https://invalid.com/favicon.ico")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as ac:
        response = await ac.get("/get_favicon")

    assert response.status_code == 307
    assert response.headers["location"] == "https://invalid.com/favicon.ico"


_FAVICON: Final = b"\x00\x00\x01\x00" + b"favicon-pixels"


class _ThemeAssetBucket:
    def __init__(self) -> None:
        self.objects: Final[dict[str, object]] = {}

    async def put(self, key: str, body: str) -> bool:
        self.objects[key] = json.loads(body)
        return True

    async def get(self, key: str) -> object:
        return self.objects.get(key)


async def _get_favicon() -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as ac:
        return await ac.get("/get_favicon")


@pytest.mark.asyncio
async def test_get_favicon_serves_an_uploaded_favicon_from_the_proxy_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    store: Final = ThemeAssetStore(bucket=_ThemeAssetBucket(), cache=InMemoryCache())
    monkeypatch.setitem(app.dependency_overrides, theme_asset_store, lambda: store)
    uploaded: Final = await store.save(_FAVICON)
    assert isinstance(uploaded, StoredThemeAsset)
    monkeypatch.setenv("LITELLM_FAVICON_URL", uploaded.reference)

    response: Final = await _get_favicon()

    assert (response.status_code, response.headers["content-type"]) == (200, "image/x-icon")
    assert response.content == _FAVICON


@pytest.mark.asyncio
@pytest.mark.parametrize("s3_logging", [True, False], ids=["image missing from the bucket", "no S3 logging"])
async def test_get_favicon_treats_an_unreadable_uploaded_favicon_like_any_unusable_favicon(
    monkeypatch: pytest.MonkeyPatch, s3_logging: bool
) -> None:
    monkeypatch.setenv("LITELLM_FAVICON_URL", "/nonexistent/favicon.ico")
    default_response: Final = await _get_favicon()
    store: Final = ThemeAssetStore(bucket=_ThemeAssetBucket(), cache=InMemoryCache()) if s3_logging else None
    monkeypatch.setitem(app.dependency_overrides, theme_asset_store, lambda: store)
    monkeypatch.setenv("LITELLM_FAVICON_URL", f"litellm-ui-asset://{'0' * 64}")

    response: Final = await _get_favicon()

    assert response.status_code == default_response.status_code
    assert response.content == default_response.content
