from contextlib import AsyncExitStack
from contextvars import ContextVar
from typing import Final

from anyio import CancelScope
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm.caching.redis_batch import request_redis_batch_scope

_REQUEST_SCOPES: Final = frozenset({"http", "websocket"})


class LegacyHttpParallelSlots(AsyncExitStack):
    """Release callbacks for legacy admissions made during one HTTP request."""

    accepting_slots = True


legacy_http_parallel_slots: Final[ContextVar[LegacyHttpParallelSlots | None]] = ContextVar(
    "legacy_http_parallel_slots", default=None
)


class RedisRequestBatchMiddleware:
    """Opens the request's Redis batch scope so auth, admission and routing reads issued anywhere in the
    request (dependencies, the endpoint, tasks it spawns) share one pipeline per Redis backend."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in _REQUEST_SCOPES:
            await self.app(scope, receive, send)
            return
        with request_redis_batch_scope() as batches:
            try:
                if scope["type"] == "http":
                    await self._run_http(scope, receive, send)
                else:
                    await self.app(scope, receive, send)
            finally:
                await batches.flush_pre_call()

    async def _run_http(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Each admission registers its own release, even when a nested call or a
        # child task takes another slot. Release before the client can reuse its key.
        slots: Final = LegacyHttpParallelSlots()
        token: Final = legacy_http_parallel_slots.set(slots)

        async def send_and_release(message: Message) -> None:
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                with CancelScope(shield=True):
                    await slots.aclose()
            await send(message)

        try:
            await self.app(scope, receive, send_and_release)
        finally:
            try:
                slots.accepting_slots = False
                with CancelScope(shield=True):
                    await slots.aclose()
            finally:
                legacy_http_parallel_slots.reset(token)
