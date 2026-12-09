from unittest import mock

# Standard path insertion

import httpx
import pytest
from litellm.proxy.proxy_server import app


@pytest.mark.asyncio
async def test_get_image_redirects_remote_logo_without_server_fetch(monkeypatch):
    """
    Remote logo URLs should be loaded by the browser, not fetched by the proxy.
    """
    monkeypatch.setenv("UI_LOGO_PATH", "http://invalid-url-12345.com/logo.jpg")

    with mock.patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.get"
    ) as mock_get:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as ac:
            response = await ac.get("/get_image")

    assert response.status_code == 307
    assert response.headers["location"] == "http://invalid-url-12345.com/logo.jpg"
    mock_get.assert_not_called()


@pytest.mark.asyncio
async def test_get_image_remote_logo_does_not_use_stale_cache(monkeypatch, tmp_path):
    """
    A stale pre-fix cache file should not mask a configured remote logo URL.
    """
    monkeypatch.setenv("UI_LOGO_PATH", "http://example.com/logo.jpg")
    monkeypatch.setenv("LITELLM_ASSETS_PATH", str(tmp_path))
    (tmp_path / "cached_logo.jpg").write_bytes(b"\xff\xd8\xff cached logo")

    with mock.patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.get"
    ) as mock_get:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as ac:
            response = await ac.get("/get_image")

    assert response.status_code == 307
    assert response.headers["location"] == "http://example.com/logo.jpg"
    mock_get.assert_not_called()


_LIGHT_LOGO = b"\x89PNG\r\n\x1a\n" + b"light-logo"
_DARK_LOGO = b"\xff\xd8\xff" + b"dark-logo"


class _ThemeAssetBucket:
    def __init__(self):
        self.objects = {}

    async def put(self, key, body):
        import json

        self.objects[key] = json.loads(body)
        return True

    async def get(self, key):
        return self.objects.get(key)


@pytest.fixture
def uploaded_theme_assets():
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.proxy.common_utils.ui_theme_asset_store import ThemeAssetStore, theme_asset_store

    store = ThemeAssetStore(bucket=_ThemeAssetBucket(), cache=InMemoryCache())
    app.dependency_overrides[theme_asset_store] = lambda: store
    yield store
    app.dependency_overrides.pop(theme_asset_store, None)


async def _get(path):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as ac:
        return await ac.get(path)


@pytest.mark.asyncio
async def test_get_image_serves_uploaded_logos_from_the_proxy_itself(monkeypatch, uploaded_theme_assets):
    light = await uploaded_theme_assets.save(_LIGHT_LOGO)
    dark = await uploaded_theme_assets.save(_DARK_LOGO)
    monkeypatch.setenv("UI_LOGO_PATH", light.reference)
    monkeypatch.setenv("UI_LOGO_PATH_DARK", dark.reference)

    light_response = await _get("/get_image")
    dark_response = await _get("/get_image?theme=dark")

    assert (light_response.status_code, light_response.headers["content-type"]) == (200, "image/png")
    assert light_response.content == _LIGHT_LOGO
    assert (dark_response.status_code, dark_response.headers["content-type"]) == (200, "image/jpeg")
    assert dark_response.content == _DARK_LOGO


@pytest.mark.asyncio
async def test_get_image_falls_back_from_a_missing_uploaded_dark_logo_to_the_light_one(
    monkeypatch, uploaded_theme_assets
):
    light = await uploaded_theme_assets.save(_LIGHT_LOGO)
    monkeypatch.setenv("UI_LOGO_PATH", light.reference)
    monkeypatch.setenv("UI_LOGO_PATH_DARK", f"litellm-ui-asset://{'0' * 64}")

    response = await _get("/get_image?theme=dark")

    assert response.status_code == 200
    assert response.content == _LIGHT_LOGO


@pytest.mark.asyncio
@pytest.mark.parametrize("s3_logging", [True, False], ids=["image missing from the bucket", "no S3 logging"])
async def test_get_image_serves_the_default_logo_when_the_uploaded_one_cannot_be_read(monkeypatch, s3_logging):
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.proxy.common_utils.ui_theme_asset_store import ThemeAssetStore, theme_asset_store

    monkeypatch.delenv("UI_LOGO_PATH", raising=False)
    monkeypatch.delenv("UI_LOGO_PATH_DARK", raising=False)
    default_response = await _get("/get_image")
    store = ThemeAssetStore(bucket=_ThemeAssetBucket(), cache=InMemoryCache()) if s3_logging else None
    monkeypatch.setitem(app.dependency_overrides, theme_asset_store, lambda: store)
    monkeypatch.setenv("UI_LOGO_PATH", f"litellm-ui-asset://{'0' * 64}")

    response = await _get("/get_image")

    assert response.status_code == 200
    assert response.content == default_response.content
    assert response.headers["content-type"] == default_response.headers["content-type"]
