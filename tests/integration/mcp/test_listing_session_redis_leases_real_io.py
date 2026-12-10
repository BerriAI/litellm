import os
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

    try:
        # Overlapping active holds: shorter hold must not shrink TTL of longer hold.
        await coordinator.hold_active(server_url, session_id, "tok-a", 30.0)
        await coordinator.hold_active(server_url, session_id, "tok-b", 5.0)
        assert await coordinator.remaining_hold_seconds(server_url, session_id) > 25.0

        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            ttl_with_both: Final = int(raw.ttl(lease_key))
            assert ttl_with_both >= 30

        # Releasing the shorter hold keeps the longer hold and its TTL intact.
        await coordinator.release_active(server_url, session_id, "tok-b", 1.0)
        assert await coordinator.remaining_hold_seconds(server_url, session_id) > 25.0

        # Releasing the last active hold with positive idle_seconds retains idle lease + TTL.
        await coordinator.release_active(server_url, session_id, "tok-a", 15.0)
        assert 10.0 < await coordinator.remaining_hold_seconds(server_url, session_id) <= 15.0
        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            ttl_idle: Final = int(raw.ttl(lease_key))
            assert 10 <= ttl_idle <= 25

        # Releasing the only hold with idle_seconds == 0 deletes the lease key cleanly.
        ephemeral_session: Final = f"ephemeral-{uuid.uuid4().hex[:8]}"
        ephemeral_key: Final = coordinator._key(server_url, ephemeral_session)
        await coordinator.hold_active(server_url, ephemeral_session, "tok-c", 10.0)
        await coordinator.release_active(server_url, ephemeral_session, "tok-c", 0.0)
        assert await coordinator.remaining_hold_seconds(server_url, ephemeral_session) == 0.0
        with Redis(host=redis_host, port=redis_port, decode_responses=True) as raw:
            assert raw.exists(ephemeral_key) == 0

        # Closed markers: non-positive TTL is a no-op; positive TTL persists and filters.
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
            raw.delete(lease_key, closed_key)
