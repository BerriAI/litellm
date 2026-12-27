"""Tests for the /public/litellm_blog_posts endpoint."""

import asyncio
import time
from typing import Final
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from litellm.litellm_core_utils.get_blog_posts import BLOG_POSTS_TTL_SECONDS, BlogPost, BlogPostsResponse, GetBlogPosts
from litellm.proxy.public_endpoints.public_endpoints import get_litellm_blog_posts

pytestmark = pytest.mark.usefixtures("row_stores")

SAMPLE_POSTS = (
    BlogPost(
        title="Test Post",
        description="A test post.",
        date="2026-01-01",
        url="https://www.litellm.ai/blog/test",
        tags=("anthropic", "day 0 support"),
    ),
)


async def _refresh_allowed() -> bool:
    return True


@pytest.fixture
def client():
    """Create a TestClient with just the public_endpoints router."""
    from fastapi import FastAPI

    from litellm.proxy.public_endpoints.public_endpoints import router

    app = FastAPI()
    app.include_router(router)
    GetBlogPosts._cached_posts = None
    try:
        yield TestClient(app)
    finally:
        GetBlogPosts._cached_posts = None


def test_get_blog_posts_returns_response_shape(client):
    GetBlogPosts._cached_posts = SAMPLE_POSTS
    GetBlogPosts._last_fetch_time = time.time()
    response = client.get("/public/litellm_blog_posts")

    assert response.status_code == 200
    assert response.json() == {
        "posts": [
            {
                "title": "Test Post",
                "description": "A test post.",
                "date": "2026-01-01",
                "url": "https://www.litellm.ai/blog/test",
                "tags": ["anthropic", "day 0 support"],
            }
        ]
    }


def test_get_blog_posts_returns_every_fetched_post(client):
    """The parser owns the cap (BLOG_POSTS_MAX), so the endpoint passes every fetched post through."""
    many_posts = tuple(
        BlogPost(title=f"Post {i}", description="desc", date="2026-01-01", url=f"https://www.litellm.ai/blog/{i}")
        for i in range(10)
    )

    GetBlogPosts._cached_posts = many_posts
    GetBlogPosts._last_fetch_time = time.time()
    response = client.get("/public/litellm_blog_posts")

    assert response.status_code == 200
    assert [p["title"] for p in response.json()["posts"]] == [f"Post {i}" for i in range(10)]


def test_get_blog_posts_returns_local_backup_on_failure(client):
    """Endpoint returns the local backup when the fetcher raises."""
    with patch(
        "litellm.proxy.public_endpoints.public_endpoints._fetch_remote_bytes",
        side_effect=Exception("fetch failed"),
    ):
        response = client.get("/public/litellm_blog_posts")

    assert response.status_code == 200
    backup = [post.model_dump(mode="json") for post in GetBlogPosts.load_local_blog_posts()]
    assert response.json()["posts"] == backup


@pytest.mark.asyncio
async def test_blog_fetch_allows_concurrent_coroutine_progress() -> None:
    progress: Final = asyncio.Event()

    async def fetch(*args: object, **kwargs: object) -> httpx.Response:
        await asyncio.sleep(0)
        await progress.wait()
        return httpx.Response(503, request=httpx.Request("GET", "https://example.test/rss"))

    async def other_request() -> None:
        await asyncio.sleep(0)
        progress.set()

    with patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client") as client_factory:
        client_factory.return_value.get = AsyncMock(side_effect=fetch)
        with patch("litellm.litellm_core_utils.get_blog_posts.httpx.get", side_effect=httpx.ConnectTimeout("timeout")):
            GetBlogPosts._cached_posts = None
            try:
                task: Final = asyncio.create_task(other_request())
                response: Final = await get_litellm_blog_posts()
                assert task.done()
                assert response.posts == GetBlogPosts.load_local_blog_posts()
            finally:
                await task
                GetBlogPosts._cached_posts = None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [httpx.ConnectTimeout("timeout"), "not xml", "<rss><channel /></rss>"])
async def test_blog_fetch_failure_is_cached(failure: Exception | str) -> None:
    with patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client") as client_factory:
        client_factory.return_value.get = AsyncMock(
            side_effect=failure if isinstance(failure, Exception) else None,
            return_value=httpx.Response(
                200,
                text=failure if isinstance(failure, str) else "",
                request=httpx.Request("GET", "https://example.test"),
            ),
        )
        with patch(
            "litellm.litellm_core_utils.get_blog_posts.httpx.get", side_effect=httpx.ConnectTimeout("timeout")
        ) as sync:
            GetBlogPosts._cached_posts = None
            try:
                first: Final = await get_litellm_blog_posts()
                second: Final = await get_litellm_blog_posts()
                assert first.posts == second.posts == GetBlogPosts.load_local_blog_posts()
                assert client_factory.return_value.get.call_count + sync.call_count == 1
                with patch(
                    "litellm.litellm_core_utils.get_blog_posts.time.time",
                    return_value=GetBlogPosts._last_fetch_time + BLOG_POSTS_TTL_SECONDS,
                ):
                    expired: Final = await get_litellm_blog_posts()
                assert expired.posts == first.posts
                assert client_factory.return_value.get.call_count == 2
            finally:
                GetBlogPosts._cached_posts = None


@pytest.mark.asyncio
async def test_blog_fetch_success_is_cached() -> None:
    rss: Final = (
        "<rss><channel><item><title>Async post</title><link>https://example.test/post</link></item></channel></rss>"
    )
    with patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client") as client_factory:
        client_factory.return_value.get = AsyncMock(
            return_value=httpx.Response(200, text=rss, request=httpx.Request("GET", "https://example.test/rss"))
        )
        GetBlogPosts._cached_posts = None
        try:
            first: Final = await get_litellm_blog_posts()
            second: Final = await get_litellm_blog_posts()
            assert (
                first.posts
                == second.posts
                == (BlogPost(title="Async post", description="", date="", url="https://example.test/post"),)
            )
            client_factory.return_value.get.assert_awaited_once()
        finally:
            GetBlogPosts._cached_posts = None


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("fails", [False, True])
async def test_concurrent_blog_refresh_is_shared(expired: bool, fails: bool) -> None:
    started: Final = asyncio.Event()
    release: Final = asyncio.Event()
    rss: Final = (
        b"<rss><channel><item><title>Shared</title><link>https://example.test/post</link></item></channel></rss>"
    )

    async def fetch(url: str) -> bytes:
        started.set()
        await release.wait()
        if fails:
            raise httpx.ConnectTimeout("timeout")
        return rss

    fetcher: Final = AsyncMock(side_effect=fetch)
    GetBlogPosts._cached_posts = SAMPLE_POSTS if expired else None
    GetBlogPosts._last_fetch_time = 0.0
    tasks: Final = tuple(
        asyncio.create_task(GetBlogPosts.aget_blog_posts("https://example.test/rss", fetcher, _refresh_allowed))
        for _ in range(32)
    )
    try:
        await started.wait()
        await asyncio.sleep(0)
        release.set()
        results: Final = await asyncio.gather(*tasks)
        expected: Final = GetBlogPosts.load_local_blog_posts() if fails else GetBlogPosts.parse_rss_to_posts(rss)
        assert all(posts == expected for posts in results)
        assert fetcher.await_count == 1
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        GetBlogPosts._cached_posts = None


@pytest.mark.asyncio
async def test_cancelled_blog_refresh_does_not_wedge_waiters() -> None:
    started: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def fetch(url: str) -> bytes:
        started.set()
        await release.wait()
        return (
            b"<rss><channel><item><title>Recovered</title><link>https://example.test/post</link></item></channel></rss>"
        )

    GetBlogPosts._cached_posts = None
    first: Final = asyncio.create_task(
        GetBlogPosts.aget_blog_posts("https://example.test/rss", fetch, _refresh_allowed)
    )
    await started.wait()
    second: Final = asyncio.create_task(
        GetBlogPosts.aget_blog_posts("https://example.test/rss", fetch, _refresh_allowed)
    )
    try:
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        posts: Final = await asyncio.wait_for(second, timeout=1)
        assert posts == (BlogPost(title="Recovered", description="", date="", url="https://example.test/post"),)
    finally:
        first.cancel()
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)
        GetBlogPosts._cached_posts = None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "saved", "fetches"),
    [
        ({"disable_blog_posts": True}, {}, False),
        ({"disable_blog_posts": "true"}, {}, False),
        ({}, {"disable_blog_posts": True}, False),
        ({"disable_blog_posts": False}, {"disable_blog_posts": True}, True),
        ({}, {"disable_blog_posts": False}, True),
    ],
)
async def test_disable_blog_posts_stops_the_outbound_fetch(
    config: dict[str, bool | str], saved: dict[str, bool], fetches: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import UI_SETTINGS_CACHE_KEY

    rss: Final = b"<rss><channel><item><title>Live</title><link>https://example.test/post</link></item></channel></rss>"
    fetcher: Final = AsyncMock(return_value=rss)
    await proxy_server.ui_settings_cache.async_set_cache(key=UI_SETTINGS_CACHE_KEY, value=saved)
    GetBlogPosts._cached_posts = None
    try:
        with (
            patch.dict(proxy_server.general_settings, config, clear=True),
            patch("litellm.proxy.public_endpoints.public_endpoints._fetch_remote_bytes", fetcher),
        ):
            response: Final = await get_litellm_blog_posts()
        assert fetcher.await_count == (1 if fetches else 0)
        assert response.posts == (GetBlogPosts.parse_rss_to_posts(rss) if fetches else ())
    finally:
        await proxy_server.ui_settings_cache.async_delete_cache(key=UI_SETTINGS_CACHE_KEY)
        GetBlogPosts._cached_posts = None


def _uisettings_table(saved: dict[str, bool]) -> SimpleNamespace:
    return SimpleNamespace(
        litellm_uisettings=SimpleNamespace(find_unique=AsyncMock(return_value=SimpleNamespace(ui_settings=saved)))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("expired_posts", [None, SAMPLE_POSTS])
async def test_disabling_on_another_worker_stops_the_fetch_before_its_cache_catches_up(
    expired_posts: tuple[BlogPost, ...] | None,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import UI_SETTINGS_CACHE_KEY

    fetcher: Final = AsyncMock(return_value=b"<rss><channel /></rss>")
    primary: Final = _uisettings_table({"disable_blog_posts": True})
    prisma: Final = SimpleNamespace(writer_db=primary, db=_uisettings_table({"disable_blog_posts": True}))
    await proxy_server.ui_settings_cache.async_set_cache(key=UI_SETTINGS_CACHE_KEY, value={})
    GetBlogPosts._cached_posts = expired_posts
    GetBlogPosts._last_fetch_time = 0.0
    try:
        with (
            patch.dict(proxy_server.general_settings, {}, clear=True),
            patch.object(proxy_server, "prisma_client", prisma),
            patch("litellm.proxy.public_endpoints.public_endpoints._fetch_remote_bytes", fetcher),
        ):
            first: Final = await get_litellm_blog_posts()
            second: Final = await get_litellm_blog_posts()
        assert fetcher.await_count == 0
        assert first.posts == second.posts == ()
        assert primary.litellm_uisettings.find_unique.await_count == 1
        assert GetBlogPosts._cached_posts == expired_posts
    finally:
        await proxy_server.ui_settings_cache.async_delete_cache(key=UI_SETTINGS_CACHE_KEY)
        GetBlogPosts._cached_posts = None


@pytest.mark.asyncio
async def test_local_blog_posts_mode_skips_the_primary_recheck(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_LOCAL_BLOG_POSTS", "true")
    primary: Final = _uisettings_table({"disable_blog_posts": True})
    prisma: Final = SimpleNamespace(writer_db=primary, db=_uisettings_table({}))
    GetBlogPosts._cached_posts = None
    try:
        with (
            patch.dict(proxy_server.general_settings, {}, clear=True),
            patch.object(proxy_server, "prisma_client", prisma),
        ):
            response: Final = await get_litellm_blog_posts()
        assert response.posts == GetBlogPosts.load_local_blog_posts()
        primary.litellm_uisettings.find_unique.assert_not_awaited()
    finally:
        GetBlogPosts._cached_posts = None


async def _burst(count: int, opened: asyncio.Event, release: asyncio.Event) -> tuple[BlogPostsResponse, ...]:
    requests: Final = tuple(asyncio.create_task(get_litellm_blog_posts()) for _ in range(count))
    try:
        await asyncio.wait_for(opened.wait(), timeout=5)
        await asyncio.sleep(0)
        release.set()
        return tuple(await asyncio.wait_for(asyncio.gather(*requests), timeout=5))
    finally:
        release.set()
        await asyncio.gather(*requests, return_exceptions=True)


@pytest.mark.asyncio
async def test_cold_burst_reads_the_primary_once_and_fetches_once() -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import UI_SETTINGS_CACHE_KEY

    fetching: Final = asyncio.Event()
    release: Final = asyncio.Event()
    rss: Final = b"<rss><channel><item><title>Live</title><link>https://example.test/post</link></item></channel></rss>"

    async def fetch(url: str) -> bytes:
        fetching.set()
        await release.wait()
        return rss

    fetcher: Final = AsyncMock(side_effect=fetch)
    primary: Final = _uisettings_table({"disable_blog_posts": False})
    prisma: Final = SimpleNamespace(writer_db=primary, db=_uisettings_table({}))
    await proxy_server.ui_settings_cache.async_set_cache(key=UI_SETTINGS_CACHE_KEY, value={})
    GetBlogPosts._cached_posts = None
    GetBlogPosts._last_fetch_time = 0.0
    try:
        with (
            patch.dict(proxy_server.general_settings, {}, clear=True),
            patch.object(proxy_server, "prisma_client", prisma),
            patch("litellm.proxy.public_endpoints.public_endpoints._fetch_remote_bytes", fetcher),
        ):
            responses: Final = await _burst(50, fetching, release)
        assert all(response.posts == GetBlogPosts.parse_rss_to_posts(rss) for response in responses)
        assert fetcher.await_count == 1
        assert primary.litellm_uisettings.find_unique.await_count == 1
    finally:
        await proxy_server.ui_settings_cache.async_delete_cache(key=UI_SETTINGS_CACHE_KEY)
        GetBlogPosts._cached_posts = None


@pytest.mark.asyncio
@pytest.mark.parametrize("expired_posts", [None, SAMPLE_POSTS])
async def test_burst_refused_by_the_primary_reads_it_once_and_leaves_the_feed_cache_alone(
    expired_posts: tuple[BlogPost, ...] | None,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import UI_SETTINGS_CACHE_KEY

    reading: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def saved_on_primary(**kwargs: object) -> SimpleNamespace:
        reading.set()
        await release.wait()
        return SimpleNamespace(ui_settings={"disable_blog_posts": True})

    fetcher: Final = AsyncMock(return_value=b"<rss><channel /></rss>")
    primary: Final = SimpleNamespace(
        litellm_uisettings=SimpleNamespace(find_unique=AsyncMock(side_effect=saved_on_primary))
    )
    prisma: Final = SimpleNamespace(writer_db=primary, db=_uisettings_table({"disable_blog_posts": True}))
    await proxy_server.ui_settings_cache.async_set_cache(key=UI_SETTINGS_CACHE_KEY, value={})
    GetBlogPosts._cached_posts = expired_posts
    GetBlogPosts._last_fetch_time = 0.0
    try:
        with (
            patch.dict(proxy_server.general_settings, {}, clear=True),
            patch.object(proxy_server, "prisma_client", prisma),
            patch("litellm.proxy.public_endpoints.public_endpoints._fetch_remote_bytes", fetcher),
        ):
            responses: Final = await _burst(50, reading, release)
        assert all(response.posts == () for response in responses)
        assert fetcher.await_count == 0
        assert primary.litellm_uisettings.find_unique.await_count == 1
        assert GetBlogPosts._cached_posts == expired_posts
        assert GetBlogPosts._last_fetch_time == 0.0
    finally:
        await proxy_server.ui_settings_cache.async_delete_cache(key=UI_SETTINGS_CACHE_KEY)
        GetBlogPosts._cached_posts = None
