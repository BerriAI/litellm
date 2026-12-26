import asyncio
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Final

import httpx

PROXY: Final = os.environ.get("PROXY_URL", "http://127.0.0.1:4000")
BODY: Final = {"model": "claude-perf", "max_tokens": 4096, "stream": True, "messages": [{"role": "user", "content": "hi"}]}


@dataclass(frozen=True, slots=True)
class StreamRecord:
    start: float
    end: float
    status: str
    first_byte_s: float | None
    rust: str | None
    event_times: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Probe:
    start: float
    seconds: float


async def one_stream(client: httpx.AsyncClient, headers: dict[str, str]) -> StreamRecord:
    started: Final = time.time()
    try:
        async with client.stream("POST", f"{PROXY}/v1/messages", headers=headers, json=BODY) as response:
            lines: Final = tuple([(time.time(), line) async for line in response.aiter_lines()])
            return StreamRecord(
                start=started,
                end=time.time(),
                status=str(response.status_code),
                first_byte_s=lines[0][0] - started if lines else None,
                rust=response.headers["x-litellm-rust"] if "x-litellm-rust" in response.headers else None,
                event_times=tuple(at for at, line in lines if line.startswith("data:") and "content_block_delta" in line),
            )
    except httpx.HTTPError as error:
        return StreamRecord(started, time.time(), f"error: {type(error).__name__}", None, None, ())


async def stream_worker(client: httpx.AsyncClient, headers: dict[str, str], deadline: float) -> tuple[StreamRecord, ...]:
    return tuple([await one_stream(client, headers) for _ in iter(lambda: time.time() < deadline, False)])


async def one_probe(client: httpx.AsyncClient) -> Probe:
    started: Final = time.time()
    try:
        _ = await client.get(f"{PROXY}/health/liveliness")
        return Probe(started, time.time() - started)
    except httpx.HTTPError:
        return Probe(started, float("inf"))


async def probe_worker(client: httpx.AsyncClient, deadline: float) -> tuple[Probe, ...]:
    async def paced() -> Probe:
        probe: Final = await one_probe(client)
        await asyncio.sleep(0.2)
        return probe

    return tuple([await paced() for _ in iter(lambda: time.time() < deadline, False)])


async def main(streams: int, duration: float, out: str) -> None:
    deadline: Final = time.time() + duration
    headers: Final = {"Authorization": f"Bearer {os.environ['LITELLM_MASTER_KEY']}", "anthropic-version": "2023-06-01"}
    limits: Final = httpx.Limits(max_connections=streams + 4, max_keepalive_connections=streams + 4)
    async with httpx.AsyncClient(timeout=120, limits=limits) as client, httpx.AsyncClient(timeout=30) as health:
        probing: Final = asyncio.create_task(probe_worker(health, deadline))
        per_worker: Final = await asyncio.gather(*(stream_worker(client, headers, deadline) for _ in range(streams)))
        probes: Final = await probing
    records: Final = [asdict(record) for worker in per_worker for record in worker]
    with open(out, "w") as f:
        json.dump({"streams": records, "probes": [asdict(probe) for probe in probes]}, f)


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]))
