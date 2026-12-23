import gzip
from typing import Final

import anyio.to_thread
from cachetools import LRUCache
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm.proxy.middleware.gzip_middleware import COMPRESS_LEVEL, MINIMUM_SIZE_BYTES, accepts_gzip

IMMUTABLE_CACHE_CONTROL: Final = "public, max-age=31536000, immutable"
GZIP_ETAG_SUFFIX: Final = "-gzip"
MAX_COMPRESSED_CACHE_BYTES: Final = 64 * 1024 * 1024
COMPRESSIBLE_TYPES: Final = ("text/", "application/javascript", "application/json", "image/svg+xml")


def _gzip_etag(etag: str) -> str:
    return f'{etag[:-1]}{GZIP_ETAG_SUFFIX}"' if etag.endswith('"') else etag


def _identity_validators(scope: Scope) -> Scope:
    suffix: Final = f'{GZIP_ETAG_SUFFIX}"'.encode()
    return {
        **scope,
        "headers": [
            (key, value.replace(suffix, b'"') if key == b"if-none-match" else value)
            for key, value in Headers(scope=scope).raw
        ],
    }


class _GzipAssetResponder:
    def __init__(self, send: Send, cache: LRUCache[str, bytes], cache_control: str | None) -> None:
        self.send: Final = send
        self.cache: Final = cache
        self.cache_control: Final = cache_control
        self.start: Message | None = None
        self.chunks: Final[list[bytes]] = []  # mutable-ok: buffer the file body until it is complete
        self.passthrough = False

    async def __call__(self, message: Message) -> None:
        if self.passthrough:
            await self.send(message)
            return
        if message["type"] == "http.response.start":
            await self._on_start(message)
            return
        self.chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            await self._finish()

    async def _on_start(self, message: Message) -> None:
        message.setdefault("headers", ())
        headers: Final = MutableHeaders(scope=message)
        status: Final = message["status"]
        if self.cache_control is not None and status in {200, 304}:
            headers["cache-control"] = self.cache_control
        compressible: Final = (
            headers.get("content-type", "").startswith(COMPRESSIBLE_TYPES)
            and "content-encoding" not in headers
            and int(headers.get("content-length", "0")) >= MINIMUM_SIZE_BYTES
        )
        if status == 304 and "etag" in headers:
            headers["etag"] = _gzip_etag(headers["etag"])
            headers.add_vary_header("Accept-Encoding")
        if status != 200 or not compressible:
            self.passthrough = True
            await self.send(message)
            return
        self.start = message

    async def _finish(self) -> None:
        if self.start is None:
            return
        headers: Final = MutableHeaders(scope=self.start)
        etag: Final = headers.get("etag")
        cached: Final = self.cache.get(etag) if etag else None
        compressed: Final = cached or await anyio.to_thread.run_sync(
            gzip.compress, b"".join(self.chunks), COMPRESS_LEVEL
        )
        if etag and cached is None and len(compressed) <= MAX_COMPRESSED_CACHE_BYTES:
            self.cache[etag] = compressed
        if etag:
            headers["etag"] = _gzip_etag(etag)
        headers["content-encoding"] = "gzip"
        headers["content-length"] = str(len(compressed))
        headers.add_vary_header("Accept-Encoding")
        del headers["accept-ranges"]
        await self.send(self.start)
        await self.send({"type": "http.response.body", "body": compressed})


class UIAssetDeliveryMiddleware:
    def __init__(self, app: ASGIApp, *, immutable: bool) -> None:
        self.app: Final = app
        self.cache_control: Final = IMMUTABLE_CACHE_CONTROL if immutable else None
        self.cache: Final[LRUCache[str, bytes]] = LRUCache(MAX_COMPRESSED_CACHE_BYTES, getsizeof=len)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_headers: Final = Headers(scope=scope)
        gzip_wanted: Final = (
            scope["method"] == "GET"
            and "range" not in request_headers
            and accepts_gzip(request_headers.get("accept-encoding", ""))
        )
        if not gzip_wanted:
            await self.app(scope, receive, self._with_cache_control(send))
            return
        await self.app(_identity_validators(scope), receive, _GzipAssetResponder(send, self.cache, self.cache_control))

    def _with_cache_control(self, send: Send) -> Send:
        cache_control: Final = self.cache_control
        if cache_control is None:
            return send

        async def send_with_cache_control(message: Message) -> None:
            if message["type"] == "http.response.start" and message["status"] in {200, 206, 304}:
                message.setdefault("headers", ())
                MutableHeaders(scope=message)["cache-control"] = cache_control
            await send(message)

        return send_with_cache_control
