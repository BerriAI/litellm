import time
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Final, TypeVar

import httpx
from pydantic import TypeAdapter

_T = TypeVar("_T")
_DUE_AT: Final[ContextVar[float | None]] = ContextVar("litellm_first_output_due_at", default=None)
_UNCAPPED_TIMEOUT: Final = "litellm_timeout_before_first_output_cap"
_TIMEOUT_KINDS: Final = ("connect", "read", "write", "pool")
_TIMEOUTS: Final = TypeAdapter(dict[str, float | None])


class FirstOutputDeadlinePassed(httpx.TimeoutException):
    pass


def call_due_by(at: float, call: Callable[[], _T]) -> _T:
    token: Final = _DUE_AT.set(at)
    try:
        return call()
    finally:
        _DUE_AT.reset(token)


def _capped(timeout: float | None, remaining: float) -> float:
    return remaining if timeout is None else min(timeout, remaining)


def _cap_at_first_output_deadline(request: httpx.Request) -> None:
    due_at: Final = _DUE_AT.get()
    if due_at is None:
        return
    remaining: Final = due_at - time.monotonic()
    if remaining <= 0:
        raise FirstOutputDeadlinePassed("The first output deadline passed before the request was sent", request=request)
    timeouts: Final = _TIMEOUTS.validate_python(request.extensions.get("timeout", {}))
    capped: Final = {kind: _capped(timeouts.get(kind), remaining) for kind in _TIMEOUT_KINDS}
    request.extensions[_UNCAPPED_TIMEOUT] = timeouts  # rebind-ok: an httpx request hook works by editing its request
    request.extensions["timeout"] = capped  # rebind-ok: an httpx request hook works by editing its request


def _uncap_after_headers(response: httpx.Response) -> None:
    extensions: Final = response.request.extensions
    if _UNCAPPED_TIMEOUT in extensions:
        extensions["timeout"] = extensions.pop(_UNCAPPED_TIMEOUT)


def first_output_deadline_hooks() -> Mapping[str, list[Callable[..., object]]]:  # mutable-ok: httpx takes hook lists
    return {"request": [_cap_at_first_output_deadline], "response": [_uncap_after_headers]}
