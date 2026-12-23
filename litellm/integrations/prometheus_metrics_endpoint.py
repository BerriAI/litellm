"""ASGI app for `/metrics` that keeps registry rendering off the event loop.

``prometheus_client.make_asgi_app`` collects and serializes the whole registry
inline in the coroutine, so a large scrape (tens of MB on high cardinality
deployments) blocks every other request on the loop for its whole duration. This
app renders in a worker thread instead, shares one render across concurrent
scrapes that want the same output, and streams the payload back in chunks.
"""

from __future__ import annotations

import asyncio
import zlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from prometheus_client import CollectorRegistry
from prometheus_client.exposition import choose_encoder, gzip_accepted
from prometheus_client.openmetrics.exposition import CONTENT_TYPE_LATEST as OPENMETRICS_CONTENT_TYPE
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.routing import Match, Route, get_route_path
from starlette.types import ASGIApp, Receive, Scope, Send
from typing_extensions import override

from litellm.integrations.prometheus_fast_exposition import ExpositionFormat, iter_exposition

RESPONSE_CHUNK_SIZE_BYTES: Final = 64 * 1024
METRICS_PATH: Final = "/metrics"

_GZIP_HEADERS: Final = MappingProxyType({"Content-Encoding": "gzip"})
_GZIP_WBITS: Final = 31


@dataclass(frozen=True, slots=True)
class ScrapeRequest:
    """What a scrape asks for, normalized so that header spellings sharing an output share a render."""

    exposition_format: ExpositionFormat
    content_type: str
    gzipped: bool
    metric_names: tuple[str, ...]


def parse_scrape_request(accept: str, accept_encoding: str, metric_names: tuple[str, ...]) -> ScrapeRequest:
    _, content_type = choose_encoder(accept)
    return ScrapeRequest(
        exposition_format="openmetrics" if content_type == OPENMETRICS_CONTENT_TYPE else "text",
        content_type=content_type,
        gzipped=gzip_accepted(accept_encoding),
        metric_names=metric_names,
    )


def _gzipped(chunks: Iterator[bytes]) -> Iterator[bytes]:
    compressor: Final = zlib.compressobj(level=zlib.Z_BEST_COMPRESSION, wbits=_GZIP_WBITS)
    for chunk in chunks:
        yield compressor.compress(chunk)
    yield compressor.flush()


def render_scrape(registry: CollectorRegistry, request: ScrapeRequest) -> bytes:
    families: Final = iter_exposition(
        registry.restricted_registry(request.metric_names) if request.metric_names else registry,  # pyright: ignore[reportArgumentType]  # RestrictedRegistry is registry-shaped but not a subclass
        request.exposition_format,
    )
    return b"".join(_gzipped(families) if request.gzipped else families)


class CoalescedScrapeRenderer:
    """Renders the registry in a worker thread, sharing one render per distinct output across concurrent scrapes."""

    def __init__(self, registry: CollectorRegistry) -> None:
        self._registry = registry
        self._inflight: Mapping[ScrapeRequest, asyncio.Task[bytes]] = MappingProxyType({})

    def _forget(self, finished: asyncio.Task[bytes]) -> None:
        self._inflight = MappingProxyType({key: task for key, task in self._inflight.items() if task is not finished})

    async def render(self, request: ScrapeRequest) -> bytes:
        inflight: Final = self._inflight.get(request)
        if inflight is not None:
            return await asyncio.shield(inflight)

        task: Final = asyncio.create_task(asyncio.to_thread(render_scrape, self._registry, request))
        self._inflight = MappingProxyType({**self._inflight, request: task})
        task.add_done_callback(self._forget)
        return await asyncio.shield(task)


def _chunks(body: bytes) -> Iterator[bytes]:
    return (body[start : start + RESPONSE_CHUNK_SIZE_BYTES] for start in range(0, len(body), RESPONSE_CHUNK_SIZE_BYTES))


def make_metrics_asgi_app(registry: CollectorRegistry) -> ASGIApp:
    renderer: Final = CoalescedScrapeRenderer(registry)

    async def metrics_app(scope: Scope, receive: Receive, send: Send) -> None:
        request: Final = Request(scope, receive)
        scrape: Final = parse_scrape_request(
            accept=request.headers.get("accept", ""),
            accept_encoding=request.headers.get("accept-encoding", ""),
            metric_names=tuple(request.query_params.getlist("name[]")),
        )
        body: Final = await renderer.render(scrape)
        response: Final = StreamingResponse(
            _chunks(body),
            media_type=scrape.content_type,
            headers=_GZIP_HEADERS if scrape.gzipped else None,
        )
        await response(scope, receive, send)

    return metrics_app


@dataclass(frozen=True, slots=True)
class _ASGIEndpoint:
    """Makes starlette's ``Route`` serve an ASGI app as one, since it calls a plain function as ``endpoint(request)``."""

    app: ASGIApp

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self.app(scope, receive, send)


class _ExactPathRoute(Route):
    """Starlette's path regex ends in ``$``, which also matches before a trailing newline, a path the metrics auth
    middleware does not recognize."""

    @override
    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if get_route_path(scope) != self.path:
            return Match.NONE, {}
        return super().matches(scope)


def mount_metrics_app(app: Starlette, metrics_app: ASGIApp) -> None:
    """Serve ``metrics_app`` on ``/metrics`` and everything under ``/metrics/``.

    The mount alone answers the bare path with a 307 to ``/metrics/``, which Prometheus
    scrapers do not follow, so the bare path gets its own route.
    """
    app.router.routes.append(_ExactPathRoute(METRICS_PATH, _ASGIEndpoint(metrics_app)))
    app.mount(METRICS_PATH, metrics_app)
