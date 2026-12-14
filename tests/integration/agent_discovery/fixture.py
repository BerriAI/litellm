import asyncio
import os
import sys

import httpx
from aiohttp import web


async def model(request):
    body = await request.json()
    return web.json_response(
        {
            "id": "chatcmpl-demo",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )


async def engines(request):
    return web.json_response(
        {
            "reasoningEngines": [
                {
                    "name": f"projects/111/locations/us-central1/reasoningEngines/{i}",
                    "displayName": f"demo-discovered-{i}",
                }
                for i in range(100)
            ]
        }
    )


def run_worker():
    from litellm.proxy.agent_discovery.contracts import parse
    from litellm.proxy.agent_discovery.service import serve

    with httpx.Client(trust_env=False, timeout=3) as client:

        def fetch(source, cursor):
            body = client.get("http://127.0.0.1:4873/engines").raise_for_status().json()
            return parse(source, cursor, body)

        asyncio.run(serve(fetch))


if __name__ == "__main__":
    if os.environ.get("DISCOVERY_TEST_DB") != "disposable":
        raise RuntimeError("disposable database required")
    if sys.argv[1:] == ["model"]:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", model)
        app.router.add_get("/engines", engines)
        web.run_app(app, host="127.0.0.1", port=4873, access_log=None)
    else:
        run_worker()
