"""
Internal request context for LiteLLM.

Provides a ContextVar-based mechanism for internal signals that must not
be settable from user input. Context variables are scoped to the current
asyncio task and cannot be injected via HTTP request bodies.
"""

import inspect
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import wraps
from typing import Final, ParamSpec, Protocol, TypeVar, cast, runtime_checkable

_P = ParamSpec("_P")
_R = TypeVar("_R")
_T = TypeVar("_T")

# When True, suppresses async logging and billing for internal sub-calls
# (e.g., emulated file-search steps that make nested LLM calls).
is_internal_call: Final[ContextVar[bool]] = ContextVar("is_internal_call", default=False)

# One request prices its totals, its per-token-type lines and the rates it reports on
# separate code paths. Each reads the clock for off-peak pricing, so without a pinned
# moment they can land on either side of a window boundary and disagree with each other.
_billing_time: Final[ContextVar[datetime | None]] = ContextVar("billing_time", default=None)

_post_response: Final[ContextVar[bool]] = ContextVar("post_response", default=False)


@dataclass(frozen=True, slots=True)
class _RoundOfAParentRow:
    call_id: str
    internal_outside: bool


_round_of_parent_row: Final[ContextVar[_RoundOfAParentRow | None]] = ContextVar("round_of_parent_row", default=None)

_tool_call_of_a_request: Final[ContextVar[bool]] = ContextVar("tool_call_of_a_request", default=False)

_service_target: Final[ContextVar[str | None]] = ContextVar("service_target", default=None)
# Event-metadata key under which a Redis pipeline reports the sorted, comma-joined families its ops were
# declared under when they span more than one.
REDIS_FAMILIES_METADATA_KEY: Final = "families"

_service_caller: Final[ContextVar[str | None]] = ContextVar("service_caller", default=None)

_resent_on: Final[ContextVar[Callable[[Exception], bool] | None]] = ContextVar("resent_on", default=None)


@contextmanager
def post_response_phase() -> Generator[None]:
    """Work the caller no longer waits for (success callbacks, response-cache writes), including tasks it spawns."""
    token: Final = _post_response.set(True)
    try:
        yield
    finally:
        _post_response.reset(token)


def in_post_response_phase() -> bool:
    return _post_response.get()


def _restore(var: ContextVar[_T], token: Token[_T]) -> None:
    """Reset ``var``; a coroutine the GC closes from another context has no value left to restore."""
    with suppress(ValueError):
        var.reset(token)


@contextmanager
def internal_sub_call(call_id: str) -> Generator[None]:
    round_token: Final = _round_of_parent_row.set(_RoundOfAParentRow(call_id, is_internal_call.get()))
    internal_token: Final = is_internal_call.set(True)
    try:
        yield
    finally:
        _restore(is_internal_call, internal_token)
        _restore(_round_of_parent_row, round_token)


def in_round_of_a_parent_row() -> bool:
    return _round_of_parent_row.get() is not None


def a_round_of_its_parent_row(call_id: str | None) -> bool:
    parent_round: Final = _round_of_parent_row.get()
    return parent_round is not None and parent_round.call_id == call_id


def logged_by_its_parent(call_id: str | None) -> bool:
    """Inside a round only the round's own call is logged by the parent row; any other call it makes logs as it
    would outside the round."""
    parent_round: Final = _round_of_parent_row.get()
    if parent_round is None:
        return is_internal_call.get()
    return parent_round.call_id == call_id or parent_round.internal_outside


@contextmanager
def outside_a_parent_round() -> Generator[None]:
    """Calls a round's agentic loop makes on logging objects of their own, its searches and follow-ups, are
    logged and billed as they would be outside the round."""
    parent_round: Final = _round_of_parent_row.get()
    internal_token: Final = is_internal_call.set(parent_round is not None and parent_round.internal_outside)
    round_token: Final = _round_of_parent_row.set(None)
    try:
        yield
    finally:
        _restore(_round_of_parent_row, round_token)
        _restore(is_internal_call, internal_token)


@contextmanager
def billed_by_its_caller() -> Generator[None]:
    """Nested calls whose cost the caller folds into its own event, so none logs a row of its own, in a round too."""
    internal_token: Final = is_internal_call.set(True)
    round_token: Final = _round_of_parent_row.set(None)
    try:
        yield
    finally:
        _restore(_round_of_parent_row, round_token)
        _restore(is_internal_call, internal_token)


@runtime_checkable
class _RecordsTheAnswerItsLoopReplaced(Protocol):
    def record_answer_an_agentic_loop_replaced(self, answer: object) -> None: ...


def agentic_loop_outside_a_parent_round(hooks: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    """Run an agentic loop's hooks outside the round of a parent row that called them, so the loop's calls bill
    on their own rows, and record the ``response`` a loop replaced on its ``logging_obj`` for the round to bill."""
    signature: Final = inspect.signature(hooks)

    @wraps(hooks)
    async def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:  # kwargs-ok: ParamSpec keeps the hook runner's signature
        if not in_round_of_a_parent_row():
            return await hooks(*args, **kwargs)
        with outside_a_parent_round():
            replaced: Final = await hooks(*args, **kwargs)
        arguments: Final[Mapping[str, object]] = signature.bind(*args, **kwargs).arguments
        logging_obj: Final = arguments.get("logging_obj")
        if replaced is not None and isinstance(logging_obj, _RecordsTheAnswerItsLoopReplaced):
            logging_obj.record_answer_an_agentic_loop_replaced(arguments.get("response"))
        return replaced

    return run


def tool_calls_of_a_request(run_tools: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    """Mark the tool calls a request runs inside itself, which ride the request's parallel slot."""

    @wraps(run_tools)
    async def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:  # kwargs-ok: ParamSpec keeps the tool runner's signature
        token: Final = _tool_call_of_a_request.set(True)
        try:
            return await run_tools(*args, **kwargs)
        finally:
            _restore(_tool_call_of_a_request, token)

    return run


def in_a_tool_call_of_a_request() -> bool:
    return _tool_call_of_a_request.get()


@contextmanager
def service_target(target: str | None) -> Generator[None]:
    """Name what the datastore calls inside this block are for; ``None`` clears an inherited target."""
    token: Final = _service_target.set(target)
    try:
        yield
    finally:
        _restore(_service_target, token)


def current_service_target() -> str | None:
    return _service_target.get()


def with_service_target(target: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Run every call of the decorated function, coroutine functions included, under ``service_target(target)``."""

    def decorate(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        if inspect.iscoroutinefunction(fn):
            awaitable_fn: Final[Callable[_P, Awaitable[object]]] = cast(  # cast-ok: checked by iscoroutinefunction
                "Callable[_P, Awaitable[object]]", fn
            )

            @wraps(fn)
            async def run_async(*args: _P.args, **kwargs: _P.kwargs) -> object:
                with service_target(target):
                    return await awaitable_fn(*args, **kwargs)

            return cast("Callable[_P, _R]", run_async)  # cast-ok: same coroutine-returning signature as ``fn``

        @wraps(fn)
        def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            with service_target(target):
                return fn(*args, **kwargs)

        return run

    return decorate


@contextmanager
def service_caller(caller: str | None) -> Generator[None]:
    """Name the litellm code a datastore call was issued for when its own frames cannot: an operation
    declared in one task and run in another (a batch op retried on the flush) carries the chain captured
    where it was declared."""
    token: Final = _service_caller.set(caller)
    try:
        yield
    finally:
        _restore(_service_caller, token)


def current_service_caller() -> str | None:
    return _service_caller.get()


@contextmanager
def resent_on(rejection: Callable[[Exception], bool]) -> Generator[None]:
    """An attempt its caller sends again when it fails with ``rejection``. That failure is not the request's
    outcome, so it is neither logged as the request's failure nor retried, and its budget reservation and rate-limit
    slot stay with the attempt sent again."""
    outer: Final = _resent_on.get()
    token: Final = _resent_on.set(rejection if outer is None else lambda error: outer(error) or rejection(error))
    try:
        yield
    finally:
        _restore(_resent_on, token)


def is_resent_failure(error: Exception) -> bool:
    rejection: Final = _resent_on.get()
    return rejection is not None and rejection(error)


@contextmanager
def pinned_billing_time(moment: datetime) -> Generator[None]:
    """Price every rate lookup inside this block at ``moment`` rather than at each one's own clock read."""
    token: Final = _billing_time.set(moment)
    try:
        yield
    finally:
        _billing_time.reset(token)


def current_billing_time() -> datetime:
    """The pinned billing moment, or now in UTC outside a pinned block."""
    pinned: Final = _billing_time.get()
    return pinned if pinned is not None else datetime.now(timezone.utc)
