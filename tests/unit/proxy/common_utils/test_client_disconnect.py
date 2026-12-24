import asyncio
from typing import Final

import pytest
from fastapi import HTTPException, Request
from starlette.types import Message

from litellm.proxy.common_utils.client_disconnect import stops_when_client_disconnects


def _request(*, client_gone: bool) -> Request:
    async def receive() -> Message:
        if client_gone:
            return {"type": "http.disconnect"}
        _ = await asyncio.Event().wait()
        return {"type": "http.request"}

    return Request({"type": "http", "method": "GET", "path": "/spend/logs/ui", "headers": []}, receive)


class _SlowRead:
    def __init__(self) -> None:
        self.started: Final = asyncio.Event()
        self.cancelled: bool = False

    @stops_when_client_disconnects
    async def handler(self, request: Request) -> str:
        self.started.set()
        try:
            _ = await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return "finished"


@pytest.mark.asyncio
async def test_handler_work_is_cancelled_once_the_client_has_hung_up() -> None:
    read: Final = _SlowRead()

    with pytest.raises(HTTPException) as exc_info:
        _ = await read.handler(request=_request(client_gone=True))

    assert exc_info.value.status_code == 499
    assert read.started.is_set(), "the handler must have been running when the client left"
    assert read.cancelled, "work the handler started must not outlive the client"


@pytest.mark.asyncio
async def test_handler_answers_normally_while_the_client_is_still_connected() -> None:
    @stops_when_client_disconnects
    async def handler(request: Request) -> str:
        return f"rows for {request.url.path}"

    assert await handler(request=_request(client_gone=False)) == "rows for /spend/logs/ui"


@pytest.mark.asyncio
async def test_handler_errors_reach_the_caller_unchanged() -> None:
    failure: Final = HTTPException(status_code=503, detail={"error": "Spend logs took longer than 30s"})

    @stops_when_client_disconnects
    async def handler(request: Request) -> str:
        raise failure

    with pytest.raises(HTTPException) as exc_info:
        _ = await handler(request=_request(client_gone=False))

    assert exc_info.value is failure
