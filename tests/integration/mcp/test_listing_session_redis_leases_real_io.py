import asyncio
import os
import time
import uuid
from typing import Final

import pytest
from redis import Redis

from litellm.caching.redis_cache import RedisCache
from litellm.proxy.mcp_server import catalog


@pytest.mark.asyncio
async def test_redis_listing_session_lease_coordinator_executes_real_lua_scripts() -> None:
    redis_host: Final = os.environ.get("REDIS_HOST", "127.0.0.1")
    redis_port: Final = int(os.environ.get("REDIS_PORT", "6379"))
    namespace: Final = f"mcp_lease_lua_{uuid.uuid4().hex[:8]}"
    redis_cache: Final = RedisCache(host=redis_host, port=redis_port, namespace=namespace)
    coordinator: Final = catalog._RedisToolListingSessionLeaseCoordinator(redis_cache)
    server_url: Final = "https://upstream.local/mcp"
    session_id: Final = f"session-{uuid.uuid4().hex[:8]}"
    lease_key: Final = coordinator._key(server_url, session_id)
    closed_key: Final = redis_cache.check_and_fix_namespace(coordinator._closed_raw_key(server_url, session_id))
    abandoned_session: Final = f"abandoned-{uuid.uuid4().hex[:8]}"
    abandoned_key: Final = coordinator._key(server_url, abandoned_session)
    overlap_session: Final = f"overlap-{uuid.uuid4().hex[:8]}"
    overlap_key: Final = coordinator._key(server_url, overlap_session)

    try:
        await coordinator.hold_active(server_url, session_id, "tok-a", 30.0)
        await coordinator.hold_active(server_url, session_id, "tok-b", 5.0)
        assert await coordinator.remaining_hold_seconds(server_url, session_id) > 25.0

        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            ttl_with_both: Final = int(raw.ttl(lease_key))
            assert ttl_with_both >= 30
            raw.zadd(lease_key, {"idle": time.time() + 600.0})

        await coordinator.release_active(server_url, session_id, "tok-b", 1.0)
        assert 25.0 < await coordinator.remaining_hold_seconds(server_url, session_id) <= 30.0

        await coordinator.release_active(server_url, session_id, "tok-a", 15.0)
        assert 10.0 < await coordinator.remaining_hold_seconds(server_url, session_id) <= 15.0
        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            ttl_idle: Final = int(raw.ttl(lease_key))
            assert 10 <= ttl_idle <= 25

        ephemeral_session: Final = f"ephemeral-{uuid.uuid4().hex[:8]}"
        ephemeral_key: Final = coordinator._key(server_url, ephemeral_session)
        await coordinator.hold_active(server_url, ephemeral_session, "tok-c", 10.0)
        await coordinator.release_active(server_url, ephemeral_session, "tok-c", 0.0)
        assert await coordinator.remaining_hold_seconds(server_url, ephemeral_session) == 0.0
        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            assert raw.exists(ephemeral_key) == 0

        await coordinator.hold_active(server_url, ephemeral_session, "in-flight", 30.0)
        assert await coordinator.reserve_close(server_url, ephemeral_session) > 25.0
        await coordinator.release_active(server_url, ephemeral_session, "in-flight", 0.0)
        claims: Final = await asyncio.gather(
            coordinator.reserve_close(server_url, ephemeral_session),
            coordinator.reserve_close(server_url, ephemeral_session),
        )
        assert min(claims) == 0.0 and max(claims) > 0.0
        assert not await coordinator.hold_active(server_url, ephemeral_session, "late", 30.0)

        await coordinator.release_active(server_url, abandoned_session, "tok-abandoned", 600.0)
        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            assert raw.zscore(abandoned_key, "idle") is not None
        await coordinator.shorten_idle(server_url, abandoned_session, "tok-abandoned", 20.0)
        assert 15.0 < await coordinator.remaining_hold_seconds(server_url, abandoned_session) <= 20.0
        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            assert 15 <= int(raw.ttl(abandoned_key)) <= 26
        await coordinator.release_active(server_url, abandoned_session, "tok-renewed", 600.0)
        await coordinator.shorten_idle(server_url, abandoned_session, "tok-abandoned", 0.0)
        assert await coordinator.remaining_hold_seconds(server_url, abandoned_session) > 590.0
        await coordinator.shorten_idle(server_url, abandoned_session, "tok-renewed", 0.0)
        assert await coordinator.remaining_hold_seconds(server_url, abandoned_session) == 0.0
        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            assert raw.exists(abandoned_key) == 0

        await coordinator.hold_active(server_url, abandoned_session, "slow", 35.0)
        await coordinator.hold_active(server_url, abandoned_session, "retry", 35.0)
        await coordinator.release_active(server_url, abandoned_session, "retry", 600.0)
        await coordinator.release_active(server_url, abandoned_session, "slow", 600.0)
        await coordinator.shorten_idle(server_url, abandoned_session, "slow", 1.0)
        assert await coordinator.remaining_hold_seconds(server_url, abandoned_session) > 590.0

        await coordinator.shorten_idle(server_url, abandoned_session, "retry", 30.0)
        assert 25.0 < await coordinator.remaining_hold_seconds(server_url, abandoned_session) <= 30.0

        for delay in (0.0, 30.0):
            await coordinator.hold_active(server_url, session_id, "original", 65.0)
            await coordinator.hold_active(server_url, session_id, "renewal", 65.0)
            await coordinator.release_active(server_url, session_id, "renewal", 600.0)
            await coordinator.release_active(server_url, session_id, "original", delay)
            assert await coordinator.remaining_hold_seconds(server_url, session_id) > 590.0
        await coordinator.hold_active(server_url, session_id, "final", 65.0)
        await coordinator.release_active(server_url, session_id, "final", 0.0)
        assert await coordinator.remaining_hold_seconds(server_url, session_id) == 0.0

        for final_delay in (30.0, 0.0):
            await coordinator.hold_active(server_url, abandoned_session, "page", 65.0)
            await coordinator.release_active(server_url, abandoned_session, "page", 600.0)
            await coordinator.hold_active(server_url, abandoned_session, "next", 65.0)
            with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
                raw.zremrangebyscore(abandoned_key, "-inf", time.time())
            assert await coordinator.remaining_hold_seconds(server_url, abandoned_session) > 590.0
            await coordinator.release_active(server_url, abandoned_session, "next", final_delay)
            remaining = await coordinator.remaining_hold_seconds(server_url, abandoned_session)
            assert remaining == pytest.approx(final_delay, abs=1.0)

        await coordinator.hold_active(server_url, abandoned_session, "late", 35.0)
        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            raw.zadd(abandoned_key, {"idle": time.time() + 600.0})
            raw.zremrangebyscore(abandoned_key, "-inf", time.time())
        await coordinator.release_active(server_url, abandoned_session, "late", 600.0)
        await coordinator.shorten_idle(server_url, abandoned_session, "late", 1.0)
        assert await coordinator.remaining_hold_seconds(server_url, abandoned_session) > 590.0

        await coordinator.hold_active(server_url, session_id, "1:success", 65.0)
        await coordinator.release_active(server_url, session_id, "1:success", 600.0)
        await coordinator.hold_active(server_url, session_id, "1:late", 65.0)
        await coordinator.release_active(server_url, session_id, "1:late", 600.0)
        await coordinator.shorten_idle(server_url, session_id, "1:late", 30.0)
        assert await coordinator.remaining_hold_seconds(server_url, session_id) > 590.0
        await coordinator.hold_active(server_url, session_id, "2:next", 65.0)
        await coordinator.release_active(server_url, session_id, "2:next", 600.0)
        await coordinator.shorten_idle(server_url, session_id, "2:next", 30.0)
        assert 25.0 < await coordinator.remaining_hold_seconds(server_url, session_id) <= 30.0

        await coordinator.hold_active(server_url, session_id, "3:slow", 65.0)
        await coordinator.hold_active(server_url, session_id, "3:retry", 65.0)
        await coordinator.release_active(server_url, session_id, "3:retry", 600.0)
        await coordinator.hold_active(server_url, session_id, "4:final", 65.0)
        await coordinator.release_active(server_url, session_id, "4:final", 0.4)
        assert await coordinator.remaining_hold_seconds(server_url, session_id) > 60.0
        await coordinator.release_active(server_url, session_id, "3:slow", 0.0)
        assert await coordinator.remaining_hold_seconds(server_url, session_id) <= 0.4

        # Two workers serve the same final aggregate page while a slower peer is still responding.
        for token in ("1:first", "1:retry"):
            await coordinator.hold_active(server_url, overlap_session, token, 65.0)
            await coordinator.release_active(server_url, overlap_session, token, 600.0)
        await coordinator.shorten_idle(server_url, overlap_session, "1:first", 30.0)
        assert await coordinator.remaining_hold_seconds(server_url, overlap_session) > 590.0
        await coordinator.shorten_idle(server_url, overlap_session, "1:retry", 30.0)
        assert 25.0 < await coordinator.remaining_hold_seconds(server_url, overlap_session) <= 30.0

        await coordinator.hold_active(server_url, overlap_session, "2:first", 65.0)
        await coordinator.release_active(server_url, overlap_session, "2:first", 600.0)
        await coordinator.finish_retry(server_url, overlap_session, "2:first", "worker-a", 30.0)
        with Redis(host=redis_host, port=redis_port) as raw:
            initial_size: Final = raw.zcard(overlap_key)
        for index in range(22):
            attempt = f"2:replay-{index}"
            await coordinator.hold_active(server_url, overlap_session, attempt, 65.0)
            await coordinator.release_active(server_url, overlap_session, attempt, 600.0)
            await coordinator.finish_retry(server_url, overlap_session, attempt, "worker-a", 30.0)
        with Redis(host=redis_host, port=redis_port) as raw:
            assert raw.zcard(overlap_key) <= initial_size
        await coordinator.hold_active(server_url, overlap_session, "2:remote", 65.0)
        await coordinator.release_active(server_url, overlap_session, "2:remote", 600.0)
        await coordinator.finish_retry(server_url, overlap_session, "2:remote", "worker-b", 10.0)
        await coordinator.shorten_idle(server_url, overlap_session, "worker-a", 0.0)
        assert 5.0 < await coordinator.remaining_hold_seconds(server_url, overlap_session) <= 10.0

        assert await coordinator.filter_closed(()) == frozenset()
        await coordinator.mark_closed(server_url, session_id, 0.0)
        assert await coordinator.filter_closed(((server_url, session_id),)) == frozenset()

        await coordinator.mark_closed(server_url, session_id, 30.0)
        assert await coordinator.filter_closed(((server_url, session_id), (server_url, "other-session"))) == frozenset(
            {(server_url, session_id)}
        )
        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            assert raw.get(closed_key) == "1"
            assert int(raw.ttl(closed_key)) > 0
    finally:
        with Redis(host=redis_host, port=redis_port) as raw:
            raw.delete(lease_key, closed_key, abandoned_key, overlap_key)


@pytest.mark.asyncio
async def test_redis_final_retry_deadline_is_shared_across_workers() -> None:
    redis_host: Final = os.environ.get("REDIS_HOST", "127.0.0.1")
    redis_port: Final = int(os.environ.get("REDIS_PORT", "6379"))
    namespace: Final = f"mcp_final_retry_deadline_{uuid.uuid4().hex[:8]}"
    redis_cache: Final = RedisCache(host=redis_host, port=redis_port, namespace=namespace)
    coordinator: Final = catalog._RedisToolListingSessionLeaseCoordinator(redis_cache)
    server_url: Final = "https://upstream.local/mcp"
    session_id: Final = f"final-retry-{uuid.uuid4().hex[:8]}"
    lease_key: Final = coordinator._key(server_url, session_id)
    closed_key: Final = redis_cache.check_and_fix_namespace(coordinator._closed_raw_key(server_url, session_id))

    try:
        started_at: Final = time.time()
        await coordinator.hold_active(server_url, session_id, "token-a", 65.0)
        await coordinator.release_active(server_url, session_id, "token-a", 600.0)
        first_remaining: Final = await coordinator.finish_retry(server_url, session_id, "token-a", "worker-a", 3.0)

        await asyncio.sleep(2.15)
        await coordinator.hold_active(server_url, session_id, "token-b", 65.0)
        await coordinator.release_active(server_url, session_id, "token-b", 600.0)
        second_remaining: Final = await coordinator.finish_retry(server_url, session_id, "token-b", "worker-b", 3.0)
        remaining: Final = await coordinator.remaining_hold_seconds(server_url, session_id)

        await asyncio.sleep(max(0.0, started_at + 3.1 - time.time()))
        close_reservation: Final = await coordinator.reserve_close(server_url, session_id)
        late_hold: Final = await coordinator.hold_active(server_url, session_id, "late", 30.0)

        assert first_remaining == pytest.approx(3.0, abs=0.3)
        assert second_remaining == pytest.approx(0.85, abs=0.3)
        assert remaining == pytest.approx(0.85, abs=0.3)
        assert close_reservation == pytest.approx(0.0, abs=0.3)
        assert late_hold is False
    finally:
        with Redis(host=redis_host, port=redis_port) as raw:
            raw.delete(lease_key, closed_key)
