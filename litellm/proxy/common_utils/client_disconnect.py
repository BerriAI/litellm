import asyncio
from collections.abc import Callable, Coroutine
from functools import wraps
from typing import Final, ParamSpec, TypeVar

from fastapi import HTTPException, Request

_P = ParamSpec("_P")
_T = TypeVar("_T")

_DISCONNECT_POLL_SECONDS: Final = 0.5
_CLIENT_CLOSED_REQUEST: Final = 499


def stops_when_client_disconnects(
    handler: Callable[_P, Coroutine[object, object, _T]],
) -> Callable[_P, Coroutine[object, object, _T]]:
    """Cancel a route handler once its caller hangs up, so the database work it started stops too.

    The handler must take the FastAPI ``request`` as a keyword argument.
    """

    @wraps(handler)
    async def wrapper(
        *args: _P.args,
        **kwargs: _P.kwargs,  # kwargs-ok: forwards the wrapped handler's ParamSpec unchanged
    ) -> _T:
        request: Final = kwargs.get("request")
        if not isinstance(request, Request):
            return await handler(*args, **kwargs)
        work: Final = asyncio.ensure_future(handler(*args, **kwargs))
        try:
            while not (await asyncio.wait((work,), timeout=_DISCONNECT_POLL_SECONDS))[0]:
                if await request.is_disconnected():
                    raise HTTPException(
                        status_code=_CLIENT_CLOSED_REQUEST, detail={"error": "Client closed the request"}
                    )
            return work.result()
        finally:
            if not work.done():
                _ = work.cancel()
                _ = await asyncio.gather(work, return_exceptions=True)

    return wrapper
