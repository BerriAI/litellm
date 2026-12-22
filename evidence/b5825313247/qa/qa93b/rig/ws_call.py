"""Open a realtime or Responses WebSocket through the proxy, the way an app does, then close it."""
import asyncio
import json
import sys

import websockets

mode, url, key, traceparent, slm = sys.argv[1:6]


async def main() -> None:
    headers = {"Authorization": f"Bearer {key}", "traceparent": traceparent, "x-litellm-spend-logs-metadata": slm}
    seen = []
    try:
        async with websockets.connect(url, additional_headers=headers, open_timeout=30) as ws:
            if mode == "responses":
                await ws.send(json.dumps({"type": "response.create", "model": "gpt-real", "input": "say ok", "max_output_tokens": 16}))
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), 30))
                seen.append(event.get("type"))
                if event.get("type") in ("session.created", "response.completed", "error", "response.failed"):
                    if event.get("type") == "error":
                        seen.append(str(event.get("error"))[:200])
                    break
    except Exception as e:  # noqa: BLE001  # what the app sees
        seen.append(f"{type(e).__name__}: {str(e)[:200]}")
    print(json.dumps({"events": seen}))


asyncio.run(main())
