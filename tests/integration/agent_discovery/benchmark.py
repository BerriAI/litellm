import argparse
import asyncio
import json
import math
import os
import random
import statistics
import time

import httpx

SOURCE = "/v1/discovery/sources/support"
DEFINITION = {"provider": "vertex_ai", "region": "us-central1", "project": "demo-project"}


async def window(client, seconds):
    deadline = time.perf_counter() + seconds

    async def stream():
        samples = []
        while time.perf_counter() < deadline:
            start = time.perf_counter()
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "discovery-control", "messages": [{"role": "user", "content": "ping"}]},
            )
            response.raise_for_status()
            assert response.json()["choices"][0]["message"]["content"] == "pong"
            samples.append(1000 * (time.perf_counter() - start))
        return samples

    start = time.perf_counter()
    batches = await asyncio.gather(*(stream() for _ in range(4)))
    elapsed = time.perf_counter() - start
    data = sorted(t for batch in batches for t in batch)
    return {
        "p50_ms": statistics.median(data),
        "requests": len(data),
        "rps": len(data) / elapsed,
        "p99_ms": data[math.ceil(0.99 * len(data)) - 1],
    }


def upper(values):
    rng = random.Random(412)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return means[4749]


async def compare(api, proxy, pairs, *, seconds=12):
    results = []
    for pair in range(pairs):
        obs = {}
        for active in (False, True) if pair % 2 == 0 else (True, False):
            current = (await api.get(SOURCE)).raise_for_status().json()
            response = await api.put(
                SOURCE, params={"expected_revision": current["revision"]}, json={**DEFINITION, "enabled": active}
            )
            before = response.raise_for_status().json()["active_scan"]
            rejected = False
            if active and response.json()["published_at"] is not None:
                sync = await api.post(SOURCE + "/sync")
                assert sync.status_code in {202, 409}, sync.text
                rejected = sync.status_code == 409
            obs[active] = await window(proxy, seconds)
            after = (await api.get(SOURCE)).raise_for_status().json()["active_scan"]
            if rejected and before == after:
                print(
                    json.dumps({"gate": "not established", "reason": "sync rejected and no new scan observed"}),
                    flush=True,
                )
                raise SystemExit(2)
            assert (before != after) == active, (active, before, after)
        results.append(obs)
        print(json.dumps(obs), flush=True)
    p99 = [r[True]["p99_ms"] / r[False]["p99_ms"] - 1 for r in results]
    loss = [1 - r[True]["rps"] / r[False]["rps"] for r in results]
    print(
        json.dumps(
            {
                "p99_delta": statistics.mean(p99),
                "p99_marginal_upper": upper(p99),
                "throughput_loss": statistics.mean(loss),
                "loss_marginal_upper": upper(loss),
                "gate": "not established",
                "scope": "local nonstreaming pilot with separate marginal intervals",
            }
        ),
        flush=True,
    )
    raise SystemExit(2)


async def run(args):
    if os.environ.get("DISCOVERY_TEST_DB") != "disposable":
        raise RuntimeError("disposable database required")
    async with (
        httpx.AsyncClient(base_url="http://127.0.0.1:4874", trust_env=False, timeout=20) as api,
        httpx.AsyncClient(base_url="http://127.0.0.1:4872", trust_env=False, timeout=20) as proxy,
    ):
        assert (await api.get(SOURCE)).status_code == 401
        api.headers["Authorization"] = "Bearer " + os.environ["DISCOVERY_ADMIN_TOKEN"]
        proxy.headers["Authorization"] = "Bearer " + os.environ["LITELLM_MASTER_KEY"]
        (await api.put(SOURCE, json=DEFINITION)).raise_for_status()
        for _ in range(160):
            rows = (await api.get("/v1/discovery/resources")).raise_for_status().json()["data"]
            if rows:
                break
            await asyncio.sleep(0.25)
        assert len(rows) == 100 and all(row["name"].startswith("demo-discovered-") for row in rows)
        assert (await api.get(SOURCE + "/runs")).json()["data"][0]["status"] == "complete"
        agents = await proxy.get("/v1/agents")
        assert agents.is_success and "demo-discovered-" not in agents.text, agents.text[:200]
        print("100 discovered, 0 promoted. Example", rows[0], flush=True)
        print("Proxy warmup", await window(proxy, 3), flush=True)
        if args.pairs:
            await compare(api, proxy, args.pairs)
        if args.hold:
            print("Inspect the local inventory using DISCOVERY_ADMIN_TOKEN", flush=True)
            await asyncio.Event().wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=0)
    parser.add_argument("--hold", action="store_true")
    asyncio.run(run(parser.parse_args()))
