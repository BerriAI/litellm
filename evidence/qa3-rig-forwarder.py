"""A plain HTTP front for api.openai.com that the chaos leg can stop and start, to cut the provider for both legs."""

import aiohttp
from aiohttp import web

UPSTREAM = "https://api.openai.com"
HOP = {"host", "content-length", "transfer-encoding", "connection", "accept-encoding"}


async def handle(request: web.Request) -> web.StreamResponse:
    session: aiohttp.ClientSession = request.app["session"]
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    body = await request.read()
    async with session.request(request.method, UPSTREAM + request.path_qs, headers=headers, data=body) as up:
        resp = web.StreamResponse(status=up.status)
        for k, v in up.headers.items():
            if k.lower() not in HOP and k.lower() != "content-encoding":
                resp.headers[k] = v
        await resp.prepare(request)
        async for chunk in up.content.iter_any():
            await resp.write(chunk)
        await resp.write_eof()
        return resp


async def start(app: web.Application) -> None:
    app["session"] = aiohttp.ClientSession(auto_decompress=True, timeout=aiohttp.ClientTimeout(total=120))


async def stop(app: web.Application) -> None:
    await app["session"].close()


app = web.Application()
app.on_startup.append(start)
app.on_cleanup.append(stop)
app.router.add_route("*", "/{tail:.*}", handle)
web.run_app(app, host="127.0.0.1", port=29320, print=None)
