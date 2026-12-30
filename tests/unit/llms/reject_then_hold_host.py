import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack
from typing import Final, TypeAlias

from aiohttp import web
from pydantic import TypeAdapter

_BODY: Final = TypeAdapter(Mapping[str, object])


class RejectThenHoldHost:
    def __init__(self, rejection: Mapping[str, object], released: asyncio.Event) -> None:
        self._rejection: Final = rejection
        self._released: Final = released
        self.bodies: tuple[Mapping[str, object], ...] = ()
        self.url = ""

    async def answer(self, request: web.Request) -> web.Response:
        self.bodies = (*self.bodies, _BODY.validate_python(await request.json()))
        if len(self.bodies) == 1:
            return web.json_response(dict(self._rejection), status=400)
        await self._released.wait()
        return web.json_response({"error": {"message": "released at teardown"}}, status=503)


StartRejectThenHoldHost: TypeAlias = Callable[[Mapping[str, object]], Awaitable[RejectThenHoldHost]]


async def started_reject_then_hold_host(
    stack: AsyncExitStack, released: asyncio.Event, rejection: Mapping[str, object]
) -> RejectThenHoldHost:
    host: Final = RejectThenHoldHost(rejection, released)
    app: Final = web.Application()
    app.router.add_post("/{tail:.*}", host.answer)
    runner: Final = web.AppRunner(app)
    await runner.setup()
    stack.push_async_callback(runner.cleanup)
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    _, port = runner.addresses[0]
    host.url = f"http://127.0.0.1:{port}"
    return host
