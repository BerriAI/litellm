import os
from typing import Final
from uuid import uuid4

import pytest
from time_machine import TimeMachineFixture

from litellm.caching.dual_cache import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.integrations.SlackAlerting.budget_delivery import BudgetDelivery, DeliveryOutcome, RateLimited
from litellm.integrations.SlackAlerting.budget_digest import BudgetDigestQueue
from litellm.integrations.SlackAlerting.budget_email import send_budget_reminder

pytestmark = pytest.mark.asyncio(loop_scope="session")


def _worker() -> DualCache:
    return DualCache(redis_cache=RedisCache(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"])))


async def test_retry_after_reaches_a_worker_that_has_never_posted_to_the_webhook(
    time_machine: TimeMachineFixture,
) -> None:
    time_machine.move_to("2026-12-01T12:00:00Z", tick=False)
    first, other = tuple(BudgetDigestQueue(cache, BudgetDelivery(cache)) for cache in (_worker(), _worker()))
    url: Final = f"https://alerts.example.test/{uuid4()}"
    posted: Final[list[str]] = []  # mutable-ok: observe transport attempts

    async def respond(destination: str, text: str) -> DeliveryOutcome:
        posted.append(text)
        return RateLimited(90) if len(posted) == 1 else "sent"

    await first.enqueue("first", url, "first", 0, 2)
    await first.flush((url,), respond, ttl=60)
    await other.enqueue("second", url, "second", 0, 2)
    time_machine.shift(89)
    await other.flush((url,), respond, ttl=60)
    assert posted == ["first"]
    time_machine.shift(1)
    await other.flush((url,), respond, ttl=60)
    assert posted == ["first", "second"]


async def test_pending_email_id_survives_worker_handoff_and_rotates_for_a_new_delivery() -> None:
    key: Final = str(uuid4())
    first, other = _worker(), _worker()
    attempts: Final[list[str]] = []  # mutable-ok: observe SMTP message headers

    async def send(message_id: str) -> bool:
        attempts.append(message_id)
        return len(attempts) > 1

    assert not await send_budget_reminder(first, key, 0, send)
    assert await send_budget_reminder(other, key, 0, send)
    assert await send_budget_reminder(first, key, 0, send)
    assert attempts[0] == attempts[1] and attempts[1] != attempts[2]
