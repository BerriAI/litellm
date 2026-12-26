"""Which of a request's tags count its spend: the ones whose row already existed when the request finished.

``/tag/new`` clears the tag's spend counter, but an earlier request's post-call work can still be running and would put
its cost back. Both facts compared here are fixed once the request finished, so the answer holds whenever it is applied.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Final

from litellm._logging import verbose_proxy_logger


async def tags_counting_spend(
    tags: Sequence[object] | None, finished_at: datetime | None
) -> list[str] | None:  # mutable-ok: the spend counter step and update_cache take a list
    """The ``tags`` to charge in the spend counters and the auth cache. A tag with no row has no budget to count for.
    Every tag is kept when the rows cannot be read, so an outage never drops spend."""
    if tags is None:
        return None
    names: Final = tuple(dict.fromkeys(tag for tag in tags if isinstance(tag, str) and tag))
    created: Final = await _creation_times(names)
    if created is None or finished_at is None:
        return list(names)
    return [name for name in names if name in created and _existed_at(created[name], finished_at)]


async def _creation_times(names: Sequence[str]) -> Mapping[str, datetime | None] | None:
    """When each tag that has a row was created, or None when the rows cannot be read."""
    from litellm.proxy.auth.auth_checks import read_tag_objects_batch
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        return None
    if not names:
        return {}
    try:
        rows: Final = await read_tag_objects_batch(names, prisma_client, user_api_key_cache)
    except Exception as e:  # noqa: BLE001  # spend tracking must not fail on a tag lookup
        verbose_proxy_logger.debug("Counting spend for every tag, their rows could not be read: %s", e)
        return None
    if isinstance(rows, Exception):
        verbose_proxy_logger.debug("Counting spend for every tag, their rows could not be read: %s", rows)
        return None
    return {name: row.created_at for name, row in rows.items()}


def _existed_at(created_at: datetime | None, finished_at: datetime) -> bool:
    """A naive creation time is UTC, as the database stores it. A naive finish time is local, as the logger takes it."""
    if created_at is None:
        return True
    created: Final = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=timezone.utc)
    return created <= finished_at.astimezone(timezone.utc)
