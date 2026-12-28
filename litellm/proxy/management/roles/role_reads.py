"""Role reads of one worker: at most three statements at once, each answering everyone who was waiting for it.

A person is only answered by a statement sent after they asked. A batch takes newcomers until it has a place,
closes, and only then sends its statement.
"""

import asyncio
import contextvars
import os
from datetime import timedelta
from typing import Final, TypeAlias

from litellm.constants import PROXY_DB_LOOKUP_DEADLINE_SECONDS
from litellm.models.role import HeldRole
from litellm.proxy.db.connection_budget import MAX_ROLE_READS, role_read_limit
from litellm.proxy.db.db_lookup_gate import LoopBoundSemaphore
from litellm.repositories.role_repository import HeldByUser, RoleRepository

_PLACES: Final = tuple(LoopBoundSemaphore(count) for count in range(1, MAX_ROLE_READS + 1))
_LIMIT: Final = timedelta(seconds=PROXY_DB_LOOKUP_DEADLINE_SECONDS)
# The wait for a connection and then the statement may each take _LIMIT. A read still out after both is on a dead one.
_PLACE_SECONDS: Final = 2 * _LIMIT.total_seconds()
_Batch: TypeAlias = tuple[set[str], "asyncio.Task[HeldByUser]"]
_FORMING: Final[dict[asyncio.AbstractEventLoop, _Batch]] = {}  # mutable-ok: the batch newcomers join, one per loop


async def _read(repository: RoleRepository, people: set[str]) -> HeldByUser:  # mutable-ok: callers still join
    async with _PLACES[role_read_limit(os.environ) - 1].current():
        del _FORMING[asyncio.get_running_loop()]
        read: Final = asyncio.ensure_future(repository.held_roles(tuple(people), _LIMIT))
        try:
            done, _ = await asyncio.wait((read,), timeout=_PLACE_SECONDS)
            if not done:
                raise asyncio.TimeoutError
            return read.result()
        finally:
            read.cancel()
            read.add_done_callback(_retrieve)


def _retrieve(task: "asyncio.Future[HeldByUser]") -> None:
    if not task.cancelled():
        task.exception()  # nobody may be left to see it


def _form(repository: RoleRepository, loop: asyncio.AbstractEventLoop) -> _Batch:
    people: Final = set[str]()
    # An empty context, so the first caller's tracing and request state stay out of the others' read.
    read: Final = contextvars.Context().run(loop.create_task, _read(repository, people))

    def forget(task: "asyncio.Task[HeldByUser]") -> None:
        if loop in _FORMING and _FORMING[loop][1] is task:  # cancelled before it closed
            del _FORMING[loop]
        _retrieve(task)

    read.add_done_callback(forget)
    _FORMING[loop] = people, read
    return people, read


async def held_roles(repository: RoleRepository, user_id: str) -> tuple[HeldRole, ...]:
    """The roles ``user_id`` holds, from a statement sent after this call. Raises when theirs cannot be read."""
    # Postgres text holds neither NUL nor a lone surrogate, and one such ID would fail the whole statement.
    if "\x00" in user_id or any("\ud800" <= char <= "\udfff" for char in user_id):
        return ()
    loop: Final = asyncio.get_running_loop()
    people, read = _FORMING.get(loop) or _form(repository, loop)
    people.add(user_id)
    # Shielded: a caller who gives up must not end the read for the others.
    held: Final = (await asyncio.shield(read))[user_id]
    if isinstance(held, Exception):
        raise held
    return held
