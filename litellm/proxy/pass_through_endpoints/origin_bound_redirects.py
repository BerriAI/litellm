from collections.abc import Collection
from typing import Final

import httpx


def _effective_port(url: httpx.URL) -> int | None:
    return url.port or {"http": 80, "https": 443}.get(url.scheme)


def _keeps_origin_bound_headers(url: httpx.URL, location: httpx.URL) -> bool:
    source: Final = (url.scheme, _effective_port(url))
    target: Final = (location.scheme, _effective_port(location))
    return url.host == location.host and (source == target or (source, target) == (("http", 80), ("https", 443)))


def _without_headers(request: httpx.Request, names: Collection[str]) -> httpx.Request:
    dropped: Final = frozenset(name.lower() for name in names)
    return httpx.Request(
        request.method,
        request.url,
        headers=[(key, value) for key, value in request.headers.multi_items() if key.lower() not in dropped],
        stream=request.stream,
        extensions=request.extensions,
    )


async def follow_redirects_keeping_headers_on_origin(
    async_client: httpx.AsyncClient,
    origin_bound_headers: Collection[str],
    response: httpx.Response,
    redirects_left: int | None = None,
) -> httpx.Response:
    remaining: Final = async_client.max_redirects if redirects_left is None else redirects_left
    redirect: Final = response.next_request
    if not origin_bound_headers or redirect is None:
        return response
    await response.aclose()
    if remaining == 0:
        raise httpx.TooManyRedirects("Exceeded maximum allowed redirects.", request=redirect)
    hop: Final = (
        redirect
        if _keeps_origin_bound_headers(response.request.url, redirect.url)
        else _without_headers(redirect, origin_bound_headers)
    )
    return await follow_redirects_keeping_headers_on_origin(
        async_client,
        origin_bound_headers,
        await async_client.send(hop, stream=True, follow_redirects=False),
        remaining - 1,
    )
