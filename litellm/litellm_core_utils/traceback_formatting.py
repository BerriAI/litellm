"""``traceback.format_exception`` for hot failure paths.

The standard formatter rebuilds every frame's text on each call: it scans the code object's
position table up to the failing instruction, stats the source file and parses the line for its
caret markers. A failing upstream raises through the same frames on every attempt, so the text
of one stack is kept by its (code object, instruction) chain and only the exception lines, which
carry the per-request message, are formatted each time.
"""

import builtins
import logging
import sys
import traceback
from collections.abc import Iterator, Sequence
from types import CodeType, TracebackType
from typing import Final, TypeAlias

_CAUSE_LINK: Final = "\nThe above exception was the direct cause of the following exception:\n\n"
_CONTEXT_LINK: Final = "\nDuring handling of the above exception, another exception occurred:\n\n"
_STACK_HEADER: Final = "Traceback (most recent call last):\n"
_MAX_CACHED_STACKS: Final = 512
_EXCEPTION_GROUP: Final[tuple[type[BaseException], ...]] = (
    (builtins.BaseExceptionGroup,) if hasattr(builtins, "BaseExceptionGroup") else ()
)

_StackKey: TypeAlias = tuple[tuple[CodeType, str, int], ...]
_ExcInfo: TypeAlias = tuple[type[BaseException], BaseException, TracebackType | None] | tuple[None, None, None]
_stack_frames: Final[dict[_StackKey, tuple[str, ...]]] = {}  # mutable-ok: process-wide memo, cleared when full


def _tracebacks(tb: TracebackType) -> Iterator[TracebackType]:
    current: TracebackType | None = tb  # rebind-ok: walks the linked list
    while current is not None:
        yield current
        current = current.tb_next


def format_stack_of(tb: TracebackType, limit: int | None = None) -> str:
    """The first ``limit`` frames of ``tb`` as ``traceback.format_tb`` renders them, joined."""
    if hasattr(sys, "tracebacklimit"):
        return "".join(traceback.format_tb(tb)[:limit])
    key: Final = tuple(
        (entry.tb_frame.f_code, entry.tb_frame.f_code.co_filename, entry.tb_lasti) for entry in _tracebacks(tb)
    )
    cached: Final = _stack_frames.get(key)
    if cached is not None:
        return "".join(cached[:limit])
    frames: Final = tuple(traceback.format_tb(tb))
    if len(_stack_frames) >= _MAX_CACHED_STACKS:
        _stack_frames.clear()
    _stack_frames[key] = frames
    return "".join(frames[:limit])


def _chain(error: BaseException) -> Iterator[tuple[BaseException, str | None]]:
    """``error`` and then each exception the standard formatter prints above it, with the line linking it downwards."""
    seen: Final = {id(error)}
    current: BaseException | None = error  # rebind-ok: walks the chain
    link: str | None = None  # rebind-ok: walks the chain
    while current is not None:
        yield current, link
        cause = current.__cause__
        context = current.__context__
        if cause is not None and id(cause) not in seen:
            current, link = cause, _CAUSE_LINK
        elif context is not None and not current.__suppress_context__ and id(context) not in seen:
            current, link = context, _CONTEXT_LINK
        else:
            current = None
        if current is not None:
            seen.add(id(current))


def _exception_lines(error: BaseException) -> Sequence[str]:
    """``traceback.format_exception_only(error)`` without extracting the stacks of its cause and context,
    which ``TracebackException`` otherwise builds even though these lines never show them."""
    chained: Final = {id(error.__cause__), id(error.__context__)}
    try:
        summary: Final = traceback.TracebackException(type(error), error, None, compact=True, _seen=chained)
    except TypeError:
        return traceback.format_exception_only(error)
    return tuple(summary.format_exception_only())


def _rendered(links: Sequence[tuple[BaseException, str | None]]) -> Iterator[str]:
    for error, link in reversed(links):
        tb = error.__traceback__
        if tb is not None:
            yield _STACK_HEADER
            yield format_stack_of(tb)
        yield from _exception_lines(error)
        if link is not None:
            yield link


def format_exception(error: BaseException) -> str:
    """``"".join(traceback.format_exception(error))``, with each stack's text formatted once per process."""
    links: Final = tuple(_chain(error))
    if hasattr(sys, "tracebacklimit") or any(isinstance(link_error, _EXCEPTION_GROUP) for link_error, _ in links):
        return "".join(traceback.format_exception(error))
    return "".join(_rendered(links))


def format_exc_info(exc_info: _ExcInfo) -> str:
    """``logging.Formatter().formatException(exc_info)``."""
    error: Final = exc_info[1]
    if error is None or exc_info[0] is not type(error) or exc_info[2] is not error.__traceback__:
        return logging.Formatter().formatException(exc_info)
    return format_exception(error).removesuffix("\n")
