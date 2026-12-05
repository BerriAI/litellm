import json
import os
import time
import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.wire import Reply, Request, Wire, wire_server
from litellm.caching.dual_cache import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm.proxy._types import CallInfo, Litellm_EntityType
from redis import Redis


@pytest.fixture
def queue() -> Iterator[tuple[Redis, str]]:
    namespace: Final = f"budget-digest-{uuid.uuid4().hex}"
    with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), decode_responses=True) as client:
        yield client, namespace
        for key in client.scan_iter(f"{namespace}:*"):
            client.delete(key)


def _pod(namespace: str, webhook: Wire) -> SlackAlerting:
    redis_cache: Final = RedisCache(
        host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), namespace=namespace
    )
    return SlackAlerting(
        internal_usage_cache=DualCache(redis_cache=redis_cache),
        alerting=["slack"],
        default_webhook_url=webhook.url,
        alert_type_config={"budget_alerts": {"digest": True, "digest_interval": 0}},
    )


@pytest.mark.asyncio
async def test_a_budget_digest_one_pod_queues_outlives_a_rejection_and_is_posted_once_by_another_pod(
    queue: tuple[Redis, str],
) -> None:
    client, namespace = queue
    replies: Final = [Reply(status=500), Reply(body=b"ok", content_type="text/plain")]

    def answer(request: Request) -> Reply:
        return replies.pop(0)

    team: Final = CallInfo(
        team_id=f"team-{uuid.uuid4().hex}", spend=2, max_budget=1, event_group=Litellm_EntityType.TEAM
    )
    with wire_server(answer) as webhook:
        await _pod(namespace, webhook).budget_alerts("team_budget", team)
        await _pod(namespace, webhook).budget_alerts("team_budget", team.model_copy(update={"spend": 3}))
        (due_key,) = client.scan_iter(f"{namespace}:*:due")
        alerts_key: Final = due_key.removesuffix("due") + "alerts"
        (receipt,) = client.zrange(due_key, 0, -1)
        assert client.hkeys(alerts_key) == [receipt]
        assert min(client.ttl(due_key), client.ttl(alerts_key)) > 0

        rejected: Final = _pod(namespace, webhook)
        await rejected._flush_budget_digests()
        assert client.zscore(due_key, receipt) > time.time()
        await rejected._flush_budget_digests()
        assert client.hkeys(alerts_key) == [receipt]

        client.zadd(due_key, {receipt: 0}, xx=True)
        await _pod(namespace, webhook)._flush_budget_digests()
        assert (client.zcard(due_key), client.hlen(alerts_key)) == (0, 0)

        await _pod(namespace, webhook).budget_alerts("team_budget", team)
        await _pod(namespace, webhook)._flush_budget_digests()
        assert (client.zcard(due_key), client.hlen(alerts_key)) == (0, 0)
        posts: Final = webhook.drain()
    assert [f"*team_id:* `{team.team_id}`" in json.loads(post.body)["text"] for post in posts] == [True, True]
    assert all("Count: `1`" in post.body.decode() and "*spend:* `2.0`" in post.body.decode() for post in posts)
