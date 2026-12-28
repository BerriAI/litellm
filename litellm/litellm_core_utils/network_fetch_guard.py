import contextvars
import threading
from collections.abc import Awaitable, Callable
from typing import Final, TypeVar

_Result = TypeVar("_Result")

_refusals: Final[contextvars.ContextVar[threading.Event | None]] = contextvars.ContextVar(
    "litellm_network_fetch_refusals", default=None
)


class NetworkFetchRefused(LookupError):
    pass


def refusing_network_fetches() -> bool:
    return _refusals.get() is not None


def refuse_network_fetch(url: str) -> None:
    refused: Final = _refusals.get()
    if refused is None:
        return
    refused.set()
    raise NetworkFetchRefused(url)


async def without_network_fetches(call: Callable[[], Awaitable[_Result]]) -> tuple[_Result, bool]:
    """Runs ``call`` with every guarded fetch refused, and reports whether it tried one, since the code
    that reaches a fetch may swallow the refusal and carry on with a different result."""
    refused: Final = threading.Event()
    token: Final = _refusals.set(refused)
    try:
        return await call(), refused.is_set()
    finally:
        _refusals.reset(token)
