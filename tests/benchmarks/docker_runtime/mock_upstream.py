import json, time
from aiohttp import web
BODY = json.dumps({"id": "chatcmpl-mock", "object": "chat.completion", "created": 1700000000, "model": "gpt-4o-mini",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok " * 200}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 10, "completion_tokens": 200, "total_tokens": 210}}).encode()
async def chat(request):
    await request.read()
    return web.Response(body=BODY, content_type="application/json")
app = web.Application(client_max_size=50 * 1024 * 1024)
app.router.add_post("/v1/chat/completions", chat)
web.run_app(app, host="127.0.0.1", port=9000, access_log=None)
