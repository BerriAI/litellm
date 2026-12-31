from typing import Final

import pytest

from litellm.proxy._types import LiteLLM_AccessGroupTable
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_helpers.access_group_team_sync import (
    invalidate_access_group_caches,
)
from litellm.redis.stores.auth_cache import AuthObject


@pytest.mark.asyncio
async def test_many_groups_reach_a_peer_worker_in_one_batched_broadcast(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A team or model write can rewrite many groups at once. One publish per group could
    pass the publisher's pending cap and silently drop the rest, leaving revoked grants
    cached on peers, so every group must go out in a single batch.
    """
    from litellm.proxy import proxy_server
    from tests.unit.redis.stores.cache_invalidation_double import Worker, channel

    handling: Final = UserApiKeyCache()
    peer: Final = UserApiKeyCache()
    group_ids: Final = tuple(f"ag-{index}" for index in range(1100))
    keys: Final = tuple(AuthObject.access_group(group_id) for group_id in group_ids)
    for cache in (handling, peer):
        for group_id, key in zip(group_ids, keys):
            await cache.async_set_cache(
                key=key, value=LiteLLM_AccessGroupTable(access_group_id=group_id, access_group_name=group_id), ttl=60
            )
    invalidation, fake = channel(Worker(peer))
    monkeypatch.setattr(proxy_server.proxy_config, "cache_invalidation", invalidation)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", handling)

    await invalidate_access_group_caches(group_ids)

    assert fake.bulk == [tuple(key.key for key in keys)]
    assert [await handling.async_get_cache(key=key) for key in keys] == [None] * len(keys)
    assert [await peer.async_get_cache(key=key) for key in keys] == [None] * len(keys)
