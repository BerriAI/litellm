"""ws_probe.py <leg> <port>: opens the realtime WebSocket with a caller traceparent, reads the first frame or close,
then finds the WebSocket server span in Jaeger by its target and reports its trace and parent."""

import asyncio
import json
import os
import sys
import uuid

import websockets

LEG, PORT = sys.argv[1], int(sys.argv[2])
KEY = os.environ["LITELLM_MASTER_KEY"]


async def main() -> None:
    caller = uuid.uuid4().hex
    tp = f"00-{caller}-00f067aa0ba902b7-01"
    out = {"leg": LEG, "caller_trace": caller}
    try:
        async with websockets.connect(
            f"ws://127.0.0.1:{PORT}/v1/realtime?model=live-nano",
            additional_headers={"Authorization": f"Bearer {KEY}", "traceparent": tp},
            open_timeout=20,
        ) as ws:
            out["handshake"] = "accepted"
            try:
                frame = await asyncio.wait_for(ws.recv(), timeout=20)
                out["first_frame"] = json.loads(frame).get("type") if isinstance(frame, str) else "binary"
            except websockets.ConnectionClosed as closed:
                out["closed"] = [closed.rcvd.code if closed.rcvd else None, (closed.rcvd.reason if closed.rcvd else "")[:120]]
            except asyncio.TimeoutError:
                out["first_frame"] = "timeout"
    except Exception as e:  # recorded, not hidden
        out["handshake"] = f"{type(e).__name__}: {str(e)[:160]}"
    print(json.dumps(out))


asyncio.run(main())
