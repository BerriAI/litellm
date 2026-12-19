from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import AsyncExitStack, aclosing, suppress
from dataclasses import dataclass
from typing import Final, Protocol

import anyio
import httpx
from pydantic import TypeAdapter

from litellm.a2a_protocol.providers.claude_managed_agents.client import (
    BedrockSessions,
    Event,
    ManagedAgentError,
    RequestRejected,
)
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping

_ACTION: Final = "This managed agent requires a client tool or approval, which the gateway does not support"
_BLOCKS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
TURN_SECONDS: Final = 300


@dataclass(frozen=True, slots=True)
class Started:
    context_id: str


class TurnStore(Protocol):
    @property
    def session(self) -> str | None: ...

    async def reserve(self) -> None: ...

    def context_id(self, session: str) -> str: ...

    async def complete(self, *, submitted: bool = True) -> None: ...


def _ended(event: Event) -> bool:
    if event.type == "session.status_idle":
        if (event.stop_details or {}).get("type") == "refusal":
            raise ManagedAgentError("The managed agent refused the request")
        match (event.stop_reason or {}).get("type"):
            case "end_turn":
                return True
            case "requires_action":
                raise ManagedAgentError(_ACTION)
            case "retries_exhausted":
                raise ManagedAgentError("Bedrock exhausted its retries")
            case "budget_reached":
                raise ManagedAgentError("The managed agent reached its budget")
            case _:
                raise ManagedAgentError("Bedrock reported an unknown stop reason")
    needs_client: Final = event.type == "agent.custom_tool_use" and event.evaluated_permission != "deny"
    if needs_client or (event.type in ("agent.tool_use", "agent.mcp_tool_use") and event.evaluated_permission == "ask"):
        raise ManagedAgentError(_ACTION)
    if event.type == "session.error":
        retry: Final = as_str_mapping((event.error or {}).get("retry_status"))
        if not retry or retry.get("type") != "retrying":
            raise ManagedAgentError("The managed agent reported an error")
    if event.type in ("session.status_terminated", "session.deleted"):
        raise ManagedAgentError("The managed agent session ended before completing the turn")
    if event.type in ("user.message", "user.interrupt"):
        raise ManagedAgentError("Another message interrupted the managed agent turn")
    return False


async def _after_input(events: AsyncIterator[Event], accepted: str, *, live: bool = False) -> AsyncIterator[Event]:
    async for event in events:
        if event.type == "user.message" and event.id == accepted:
            break
        if event.type in ("session.status_terminated", "session.deleted") or (
            live and event.type in ("session.error", "user.message", "user.interrupt")
        ):
            _ended(event)
    else:
        if live:
            return
        raise ManagedAgentError("The accepted message is missing from the managed agent history")
    async for following in events:
        if following.id != accepted:
            yield following


async def _reconnect(client: BedrockSessions, session: str, accepted: str) -> AsyncGenerator[Event, None]:
    async with client.stream(session) as live:
        async for past in _after_input(client.history(session), accepted):
            yield past
        async for current in live:
            if current.id != accepted:
                yield current


async def _release(store: TurnStore, *, submitted: bool) -> None:
    with anyio.CancelScope(shield=True), suppress(Exception):
        cleanup: Final = asyncio.create_task(asyncio.wait_for(store.complete(submitted=submitted), timeout=2))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            while not cleanup.done():
                with suppress(asyncio.CancelledError, Exception):
                    await asyncio.shield(cleanup)
            raise


async def _events(client: BedrockSessions, store: TurnStore, text: str) -> AsyncGenerator[Event | Started, None]:
    async with AsyncExitStack() as streams:
        try:
            await store.reserve()
            session: Final = await client.create() if store.session is None else store.session
            if store.session is not None:
                await client.require_idle(session)
            started: Final = Started(store.context_id(session))
            live: Final = await streams.enter_async_context(client.stream(session))
            request: Final = await client.prepare_message(session, text)
        except BadRequestError:
            raise
        except BaseException:
            await _release(store, submitted=False)
            raise
        async with client.send(request) as outcome:
            if isinstance(outcome, RequestRejected):
                await _release(store, submitted=False)
                raise outcome
            accepted: Final = outcome
        yield started
        try:
            async for event in _after_input(live, accepted, live=True):
                yield event
        except httpx.TransportError:
            pass
    async with aclosing(_reconnect(client, session, accepted)) as recovered:
        async for event in recovered:
            yield event
    raise ManagedAgentError("Bedrock disconnected before confirming the end of the turn")


def _text_block(block: Mapping[str, object]) -> str | None:
    value: Final = block.get("text")
    return value if block.get("type") == "text" and isinstance(value, str) else None


async def _next_event(events: AsyncIterator[Event | Started], remaining: float) -> Event | Started:
    with anyio.fail_after(remaining):
        return await anext(events)


async def _timed_events(events: AsyncIterator[Event | Started]) -> AsyncIterator[Event | Started]:
    loop: Final = asyncio.get_running_loop()
    deadline: Final = loop.time() + TURN_SECONDS
    while (remaining := deadline - loop.time()) > 0:
        yield await _next_event(events, remaining)
    raise asyncio.TimeoutError


async def run_turn(client: BedrockSessions, store: TurnStore, text: str) -> AsyncGenerator[str | Started, None]:
    seen: Final[set[str]] = set()  # mutable-ok: discard duplicate persisted events across the live stream and replay
    try:
        async with aclosing(_events(client, store, text)) as events:
            async for event in _timed_events(events):
                if isinstance(event, Started):
                    yield event
                    continue
                if event.id and event.id in seen:
                    continue
                if event.id:
                    seen.add(event.id)
                if event.type == "session.status_idle":
                    await _release(store, submitted=True)
                if _ended(event):
                    return
                if event.type == "agent.message":
                    if not event.id:
                        raise ManagedAgentError("Bedrock returned an agent message without an event ID")
                    for block in _BLOCKS.validate_python(event.content):
                        if part := _text_block(block):
                            yield part
    except (ManagedAgentError, BadRequestError):
        raise
    except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException):
        raise ManagedAgentError("Bedrock managed agent timed out. The turn may still be running") from None
    except Exception:  # noqa: BLE001  # provider, signing and store exceptions may contain private URLs or credentials
        raise ManagedAgentError(
            "Bedrock managed agent turn failed. Its outcome is unknown, do not resubmit it"
        ) from None
