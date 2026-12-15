"""A fixed OpenAI-compatible chat completion upstream, so the load leg measures the proxy and not a provider."""

import json
import time

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

BODY = {
    "id": "chatcmpl-load",
    "object": "chat.completion",
    "model": "fake",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
}


async def chat(request: Request) -> Response:
    await request.body()
    return Response(json.dumps({**BODY, "created": int(time.time())}), media_type="application/json")


app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])
