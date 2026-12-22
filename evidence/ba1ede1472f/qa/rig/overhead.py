"""Interleaved A/B latency of GET /v1/models (no provider call) with a caller traceparent, tracestate and baggage on
every request: base, head, base, head..., 30 s each at concurrency 16. usage: overhead.py <base port> <head port> <rounds>"""
import asyncio, json, os, secrets, sys, time
from pathlib import Path
import httpx
bp, hp, rounds = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
R = Path(os.path.expanduser("~/rig-qa87"))
keys = {"base": (R / "keys/base.vkey").read_text().strip(), "head": (R / "keys/head.vkey").read_text().strip()}


async def leg(tree, port, seconds=30, conc=16):
    lat, errs = [], 0
    end = time.time() + seconds
    async with httpx.AsyncClient(timeout=30) as c:
        async def w():
            nonlocal errs
            while time.time() < end:
                ct = secrets.token_hex(16)
                t0 = time.perf_counter()
                try:
                    r = await c.get(f"http://127.0.0.1:{port}/v1/models", headers={"Authorization": f"Bearer {keys[tree]}",
                                    "traceparent": f"00-{ct}-00f067aa0ba902b7-01", "tracestate": "vendor=caller",
                                    "baggage": "user.id=user-from-caller,session.id=s1"})
                    if r.status_code == 200:
                        lat.append((time.perf_counter() - t0) * 1000)
                    else:
                        errs += 1
                except httpx.TransportError:
                    errs += 1
        await asyncio.gather(*(w() for _ in range(conc)))
    lat.sort()
    q = lambda p: round(lat[min(len(lat) - 1, int(len(lat) * p))], 1)
    return {"tree": tree, "n": len(lat), "errors": errs, "rps": round(len(lat) / seconds, 1), "p50": q(0.5), "p99": q(0.99)}


async def main():
    out = []
    for i in range(rounds):
        for tree, port in (("base", bp), ("head", hp)) if i % 2 == 0 else (("head", hp), ("base", bp)):
            r = await leg(tree, port)
            out.append(r)
            print(json.dumps(r), flush=True)
    (R / "out" / "overhead.json").write_text(json.dumps(out, indent=1))


asyncio.run(main())
