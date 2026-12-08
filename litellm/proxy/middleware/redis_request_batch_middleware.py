from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from typing import Final

from anyio import CancelScope
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm.caching.redis_batch import request_redis_batch_scope

_REQUEST_SCOPES: Final = frozenset({"http", "websocket"})


class LegacyParallelSlots(AsyncExitStack):
    """Release callbacks for legacy admissions made during one ASGI request."""

    accepting_slots = True


legacy_parallel_slots: Final[ContextVar[LegacyParallelSlots | None]] = ContextVar("legacy_parallel_slots", default=None)


@asynccontextmanager
async def retain_legacy_parallel_slots(*, drains_after_disconnect: bool) -> AsyncGenerator[None]:
    """Let an upstream relay own its slots when it can outlive the client socket."""
    slots: Final = legacy_parallel_slots.get() if drains_after_disconnect else None
    releases: Final = slots.pop_all() if slots is not None else None
    try:
        yield
    finally:
        if releases is not None:
            with CancelScope(shield=True):
                await releases.aclose()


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
                await self._run_request(scope, receive, send)
            finally:
                await batches.flush_pre_call()

    async def _run_request(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Each admission registers its own release, even when a nested call or a
        # child task takes another slot. Release before the client can reuse its key.
        slots: Final = LegacyParallelSlots()
        token: Final = legacy_parallel_slots.set(slots)

        async def release_slots() -> None:
            if slots.accepting_slots:
                slots.accepting_slots = False
                with CancelScope(shield=True):
                    await slots.aclose()

        async def receive_and_release() -> Message:
            message: Final = await receive()
            if message["type"] == "websocket.disconnect":
                await release_slots()
            return message

        async def send_and_release(message: Message) -> None:
            kind: Final = message["type"]
            if kind == "websocket.close" or (
                kind in {"http.response.body", "websocket.http.response.body"} and not message.get("more_body", False)
            ):
                await release_slots()
            await send(message)

        try:
            await self.app(scope, receive_and_release, send_and_release)
        finally:
            try:
                await release_slots()
            finally:
                legacy_parallel_slots.reset(token)
