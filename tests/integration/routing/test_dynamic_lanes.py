import asyncio
import hashlib
from pathlib import Path
from typing import Final

import pytest
from fastapi import HTTPException, Request
from integration._support.redis_process import owned_redis
from redis import Redis

from litellm.caching.redis_cache import RedisCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.dynamic_lanes import LanePool, admission


class WaitingRequest(Request):
    def __init__(self):
        super().__init__({"type": "http"})
        self.waiting = asyncio.Event()
        self.arrived = asyncio.Event()

    async def is_disconnected(self) -> bool:
        if self.arrived.is_set():
            self.waiting.set()
        self.arrived.set()
        return False


@pytest.mark.asyncio
async def test_borrow_weighted_slots_and_cancel_waiter(tmp_path: Path):
    with owned_redis(tmp_path) as server:
        cache: Final = RedisCache(host=server.host, port=server.port)
        pool: Final = LanePool(
            backend="redis",
            name="shared",
            models=["a", "b"],
            slots=1,
            group_by="user",
            weights={"gold": 3},
            max_waiting_per_caller=4,
        )
        owner: Final = UserAPIKeyAuth(user_id="owner")

        async def submit(name: str, request: WaitingRequest) -> str:
            async with admission(pool, UserAPIKeyAuth(user_id=name), cache, request):
                return name

        async def enqueue(name: str) -> asyncio.Task[str]:
            request: Final = WaitingRequest()
            task: Final = asyncio.create_task(submit(name, request))
            await asyncio.wait_for(request.waiting.wait(), 5)
            return task

        async with admission(pool, owner, cache, WaitingRequest()):
            abandoned: Final = await enqueue("owner")
            abandoned.cancel()
            with pytest.raises(asyncio.CancelledError):
                await abandoned
            gold: Final = [await enqueue("gold") for _ in range(4)]
            regular: Final = [await enqueue("standard") for _ in range(2)]
            with pytest.raises(HTTPException) as blocked:
                await submit("gold", WaitingRequest())
            assert blocked.value.status_code == 429
        results: Final = [await task for task in asyncio.as_completed([*gold, *regular], timeout=6)]
        assert results == ["gold", "standard", "gold", "gold", "gold", "standard"]


@pytest.mark.asyncio
async def test_failure_releases_and_missing_redis_fails_closed(tmp_path: Path):
    with owned_redis(tmp_path) as server:
        cache: Final = RedisCache(host=server.host, port=server.port)
        pool: Final = LanePool(backend="redis", name="shared", models=["a"], slots=1, wait_seconds=1)
        auth: Final = UserAPIKeyAuth(user_id="caller")
        with pytest.raises(ValueError, match="upstream"):
            async with admission(pool, auth, cache, WaitingRequest()):
                raise ValueError("upstream")
        async with admission(pool, auth, cache, WaitingRequest()):
            with pytest.raises(HTTPException) as full:
                async with admission(pool, auth, cache, WaitingRequest()):
                    pytest.fail("second request exceeded capacity")
            assert full.value.status_code == 429
        server.stop()
        with pytest.raises(HTTPException) as unavailable:
            async with admission(pool, auth, cache, WaitingRequest()):
                pytest.fail("coordination outage admitted a request")
        assert unavailable.value.status_code == 503


@pytest.mark.asyncio
async def test_lost_lease_cancels_stream_owner_after_dispatch_finished(tmp_path: Path, monkeypatch):
    from contextlib import aclosing

    from litellm.proxy import dynamic_lanes, proxy_server

    with owned_redis(tmp_path) as server:
        cache: Final = RedisCache(host=server.host, port=server.port)
        pool: Final = LanePool(backend="redis", name="shared", models=["a"], slots=1)
        routes: Final = {"a": pool}
        monkeypatch.setattr(proxy_server.proxy_config, "dynamic_lane_routes", routes)
        monkeypatch.setattr(proxy_server, "redis_usage_cache", cache)
        monkeypatch.setattr(dynamic_lanes, "_LEASE_MS", 9000)
        opened: Final = asyncio.Event()

        async def stream() -> None:
            async with aclosing(dynamic_lanes.lane_scope()) as scope:
                await anext(scope)
                await asyncio.create_task(dynamic_lanes.admit_chat(WaitingRequest(), "a", UserAPIKeyAuth(), routes))
                opened.set()
                await asyncio.Event().wait()

        task: Final = asyncio.create_task(stream())
        await asyncio.wait_for(opened.wait(), 5)
        server.stop()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)


@pytest.mark.asyncio
async def test_unreplicated_grant_never_dispatches(tmp_path: Path):
    with owned_redis(tmp_path) as server:
        cache: Final = RedisCache(host=server.host, port=server.port)
        pool: Final = LanePool(backend="redis", name="shared", models=["a"], slots=1, required_replicas=1)
        with pytest.raises(HTTPException) as unavailable:
            async with admission(pool, UserAPIKeyAuth(), cache, WaitingRequest()):
                pytest.fail("dispatched without any replica")
        assert unavailable.value.status_code == 503


@pytest.mark.asyncio
async def test_two_slots_rotate_fractional_shares_then_lend_to_one_caller(tmp_path: Path):
    with owned_redis(tmp_path) as server:
        cache: Final = RedisCache(host=server.host, port=server.port)
        pool: Final = LanePool(
            backend="redis",
            name="test",
            models=["a"],
            slots=2,
            group_by="user",
            levels={"priority": 3},
            weights={"first": "priority"},
        )
        arrivals: Final = asyncio.Queue()
        release: Final = asyncio.Queue()

        async def submit(user: str, request: WaitingRequest) -> None:
            async with admission(pool, UserAPIKeyAuth(user_id=user), cache, request):
                arrivals.put_nowait(user)
                await release.get()

        async def queued(user: str) -> asyncio.Task[None]:
            request: Final = WaitingRequest()
            task: Final = asyncio.create_task(submit(user, request))
            await asyncio.wait_for(request.waiting.wait(), 5)
            return task

        auth: Final = UserAPIKeyAuth(user_id="initial")
        async with admission(pool, auth, cache, WaitingRequest()), admission(pool, auth, cache, WaitingRequest()):
            first: Final = [await queued("first") for _ in range(9)]
            second: Final = [await queued("second") for _ in range(3)]

        try:
            users: Final = [await asyncio.wait_for(arrivals.get(), 5), await asyncio.wait_for(arrivals.get(), 5)]
            for _ in range(12 - 2):
                release.put_nowait(None)
                users.append(await asyncio.wait_for(arrivals.get(), 5))
            release.put_nowait(None)
            release.put_nowait(None)
            assert users[:8].count("first") == 6
            assert users.count("first") == 9
            await asyncio.wait_for(asyncio.gather(*first, *second), 5)
        finally:
            for task in (*first, *second):
                task.cancel()
            await asyncio.gather(*first, *second, return_exceptions=True)


@pytest.mark.asyncio
async def test_only_current_writer_with_a_valid_permit_can_admit(tmp_path: Path):
    with owned_redis(tmp_path) as server, Redis(host=server.host, port=server.port, decode_responses=True) as authority:
        cache: Final = RedisCache(host=server.host, port=server.port)
        pool: Final = LanePool(backend="redis", name="shared", models=["a"], slots=1, writer_fence=True)
        tag: Final = hashlib.sha256(pool.name.encode()).hexdigest()
        key: Final = f"dla:v1:{{{tag}}}:writer"
        node: Final = authority.info("server")["run_id"]
        lineage: Final = authority.info("replication")["master_replid"]
        permit: Final = f"{node}:{lineage}"

        async def dispatch() -> bool:
            async with admission(pool, UserAPIKeyAuth(), cache, WaitingRequest()):
                return True

        async def refused() -> None:
            with pytest.raises(HTTPException) as blocked:
                await dispatch()
            assert blocked.value.status_code == 503

        await refused()
        authority.set(key, permit)
        await refused()
        for marker, ttl in ((permit, 1000), (permit, 30000), ("other:" + lineage, 12000), (node + ":other", 12000)):
            authority.set(key, marker, px=ttl)
            await refused()
        authority.set(key, permit, px=12000)
        assert await dispatch()
        authority.delete(key)
        await refused()
