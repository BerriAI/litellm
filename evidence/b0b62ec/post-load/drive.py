"""drive.py <port> <seconds> <concurrency> <out.json>: POST chat completions, each with a fresh traceparent, and record
every latency. The first 10 seconds are warmup and left out of the numbers."""

import asyncio
import json
import os
import statistics
import sys
import time
import uuid

import httpx

PORT, SECONDS, CONC, OUT = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
HEADERS = {"Authorization": f"Bearer {os.environ['LITELLM_MASTER_KEY']}", "Content-Type": "application/json"}
PROMPT = "Summarize the following text in one word. " + ("lorem ipsum dolor sit amet " * 60)
WARMUP = 10.0


async def worker(client: httpx.AsyncClient, stop: float, start: float, rows: list) -> None:
    while time.monotonic() < stop:
        headers = dict(HEADERS) if os.environ.get("NO_TRACEPARENT") else {**HEADERS, "traceparent": f"00-{uuid.uuid4().hex}-{uuid.uuid4().hex[:16]}-01", "tracestate": "vendor=caller"}
        body = {"model": "fake", "messages": [{"role": "user", "content": PROMPT}], "metadata": {"tags": ["load"]}}
        t0 = time.monotonic()
        try:
            resp = await client.post(URL, json=body, headers=headers)
            status = resp.status_code
        except httpx.HTTPError as exc:
            status = type(exc).__name__
        t1 = time.monotonic()
        rows.append((t0 - start, t1 - t0, status))


async def main() -> None:
    rows: list = []
    limits = httpx.Limits(max_connections=CONC, max_keepalive_connections=CONC)
    async with httpx.AsyncClient(timeout=60, limits=limits) as client:
        start = time.monotonic()
        stop = start + WARMUP + SECONDS
        await asyncio.gather(*(worker(client, stop, start, rows) for _ in range(CONC)))
    measured = [r for r in rows if r[0] >= WARMUP]
    lat = sorted(r[1] * 1000 for r in measured)
    ok = sum(1 for r in measured if r[2] == 200)
    q = statistics.quantiles(lat, n=100)
    result = {
        "requests": len(measured), "ok": ok, "errors": len(measured) - ok,
        "statuses": sorted({str(r[2]) for r in measured}),
        "rps": round(len(measured) / SECONDS, 1),
        "p50_ms": round(q[49], 1), "p90_ms": round(q[89], 1), "p99_ms": round(q[98], 1), "max_ms": round(lat[-1], 1),
        "body_bytes": len(json.dumps({"model": "fake", "messages": [{"role": "user", "content": PROMPT}]})),
    }
    json.dump(result, open(OUT, "w"))
    print(json.dumps(result))


asyncio.run(main())
