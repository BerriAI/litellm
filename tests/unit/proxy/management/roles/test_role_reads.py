import asyncio
import contextvars
import gc
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from litellm.proxy.db.connection_budget import RUST_WRITER_CONNECTIONS_ENV_VAR
from litellm.proxy.management.roles import role_reads
from litellm.repositories.role_repository import RoleRepository

pytestmark = pytest.mark.usefixtures("row_stores")

USERS: Final = tuple(f"user-{n}" for n in range(5))


@dataclass(slots=True)
class _Statement:
    people: tuple[str, ...]
    rows: Sequence[Mapping[str, object]]
    done: asyncio.Event = field(default_factory=asyncio.Event)
    failure: Exception | None = None


class _Database:
    """A statement sees the roles as they are when it is sent, and answers when the test says so."""

    def __init__(self) -> None:
        self.roles: dict[str, str | None] = {user_id: f"{user_id}:0" for user_id in USERS}
        self.sent: list[_Statement] = []
        self.running = 0
        self.most_running = 0

    @property
    def writer_db(self) -> "_Database":
        return self

    @asynccontextmanager
    async def tx(self, **limits: object) -> AsyncIterator["_Database"]:
        yield self

    async def execute_raw(self, query: str) -> int:
        return 0

    async def query_raw(self, query: str, user_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        rows: Final = [
            {"user_id": user_id, "role_id": self.roles[user_id], "permissions": None}
            for user_id in user_ids
            if user_id in self.roles
        ]
        statement: Final = _Statement(tuple(user_ids), rows)
        self.sent.append(statement)
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            await statement.done.wait()
        finally:
            self.running -= 1
        if statement.failure is not None:
            raise statement.failure
        return statement.rows

    def waiting(self) -> list[_Statement]:
        return [statement for statement in self.sent if not statement.done.is_set()]

    async def answer_all(self, callers: Sequence["asyncio.Task[tuple[str, ...]]"]) -> None:
        while not all(caller.done() for caller in callers):
            for statement in self.waiting():
                statement.done.set()
            await _turns()


async def _turns() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


async def _roles(database: _Database, user_id: str) -> tuple[str, ...]:
    return tuple(role.role_id for role in await role_reads.held_roles(RoleRepository(database), user_id))


async def _ask(database: _Database, user_id: str) -> "asyncio.Task[tuple[str, ...]]":
    caller: Final = asyncio.ensure_future(_roles(database, user_id))
    await _turns()
    return caller


_USER: Final = st.sampled_from(USERS)
_STEP: Final = st.one_of(
    st.tuples(st.just("ask"), _USER),
    st.tuples(st.just("change"), _USER),
    st.tuples(st.just("leave"), st.integers(0, 30)),
    st.tuples(st.just("answer"), st.integers(0, 2)),
    st.tuples(st.just("fail"), st.integers(0, 2)),
)


@settings(max_examples=300, deadline=None)
@given(st.lists(_STEP, max_size=40))
def test_whatever_the_order_everyone_gets_their_own_roles_read_after_they_asked(
    steps: list[tuple[str, str | int]],
) -> None:
    async def run() -> None:
        database: Final = _Database()
        versions: Final = dict.fromkeys(USERS, 0)
        callers: Final[list[tuple[str, int, int, asyncio.Task[tuple[str, ...]]]]] = []
        left: Final = set[int]()
        for step, argument in steps:
            if step == "ask":
                user_id = str(argument)
                callers.append((user_id, versions[user_id], len(database.sent), await _ask(database, user_id)))
            elif step == "change":
                versions[str(argument)] += 1
                database.roles[str(argument)] = f"{argument}:{versions[str(argument)]}"
            elif step == "leave" and int(argument) < len(callers):
                left.add(int(argument))
                callers[int(argument)][3].cancel()
            elif int(argument) < len(database.waiting()):
                statement = database.waiting()[int(argument)]
                statement.failure = ConnectionError("dropped") if step == "fail" else None
                statement.done.set()
            await _turns()
        await database.answer_all([caller for *_, caller in callers])
        assert database.most_running <= 3
        for number, (user_id, version_when_asked, sent_when_asked, caller) in enumerate(callers):
            if caller.cancelled():
                assert number in left
                continue
            if isinstance(caller.exception(), ConnectionError):
                continue
            (role_id,) = caller.result()
            owner, version = role_id.split(":")
            assert owner == user_id
            assert int(version) >= version_when_asked
            assert any(user_id in statement.people for statement in database.sent[sent_when_asked:])

    asyncio.run(run())


@pytest.mark.parametrize(("writers", "parallel"), [(1, 1), (2, 1), (3, 2), (4, 3), (10, 3)])
def test_role_batches_leave_room_for_auth_when_the_writer_pool_can_spare_it(
    monkeypatch: pytest.MonkeyPatch, writers: int, parallel: int
) -> None:
    monkeypatch.setenv(RUST_WRITER_CONNECTIONS_ENV_VAR, str(writers))

    async def run() -> list[int]:
        database: Final = _Database()
        callers: Final = [await _ask(database, USERS[n % 5]) for n in range(10)]
        running: Final = [len(statement.people) for statement in database.waiting()]
        await database.answer_all(callers)
        return [*running, *(len(statement.people) for statement in database.sent[len(running) :])]

    assert asyncio.run(run()) == [*([1] * parallel), len(USERS)]


def test_a_role_removed_before_the_call_is_not_granted_by_a_read_already_in_flight() -> None:
    async def run() -> tuple[tuple[str, ...], tuple[str, ...]]:
        database: Final = _Database()
        before: Final = await _ask(database, "user-0")
        del database.roles["user-0"]
        after: Final = await _ask(database, "user-0")
        await database.answer_all([before, after])
        return before.result(), after.result()

    assert asyncio.run(run()) == (("user-0:0",), ())


def test_callers_who_give_up_leave_the_read_running_and_no_error_unretrieved() -> None:
    async def run() -> tuple[tuple[str, ...], list[str]]:
        reported: Final[list[str]] = []
        asyncio.get_running_loop().set_exception_handler(lambda loop, context: reported.append(context["message"]))
        database: Final = _Database()
        leaves: Final = asyncio.ensure_future(_roles(database, "user-0"))
        stays: Final = await _ask(database, "user-1")
        leaves.cancel()
        await _turns()
        await database.answer_all([stays])
        alone: Final = await _ask(database, "user-2")
        alone.cancel()
        await _turns()
        database.waiting()[0].failure = ConnectionError("dropped")
        database.waiting()[0].done.set()
        await _turns()
        gc.collect()
        return stays.result(), reported

    assert asyncio.run(run()) == (("user-1:0",), [])


def test_a_read_that_never_comes_back_frees_its_place(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> list[type[BaseException]]:
        database: Final = _Database()
        stuck: Final = [await _ask(database, USERS[n]) for n in range(4)]
        return [type(caller.exception()) for caller in stuck if caller.done()]

    monkeypatch.setattr(role_reads, "_PLACE_SECONDS", 0)
    assert asyncio.run(run()) == [asyncio.TimeoutError] * 4


@pytest.mark.parametrize("user_id", ["nul\x00", "surrogate\ud800"])
def test_an_id_postgres_cannot_hold_has_no_roles_and_joins_no_statement(user_id: str) -> None:
    async def run() -> tuple[tuple[str, ...], tuple[str, ...], list[tuple[str, ...]]]:
        database: Final = _Database()
        unstorable: Final = await _ask(database, user_id)
        other: Final = await _ask(database, "user-0")
        await database.answer_all([unstorable, other])
        return unstorable.result(), other.result(), [statement.people for statement in database.sent]

    assert asyncio.run(run()) == ((), ("user-0:0",), [("user-0",)])


def test_one_persons_unreadable_row_fails_only_them() -> None:
    async def run() -> tuple[type[BaseException], tuple[str, ...]]:
        database: Final = _Database()
        database.roles["user-0"] = None  # a row that does not parse
        first: Final = [await _ask(database, "user-3") for _ in range(3)]
        broken: Final = await _ask(database, "user-0")
        healthy: Final = await _ask(database, "user-1")
        await database.answer_all([*first, broken, healthy])
        return type(broken.exception()), healthy.result()

    broken, healthy = asyncio.run(run())
    assert (broken.__name__, healthy) == ("ValidationError", ("user-1:0",))


def test_the_first_callers_context_stays_out_of_the_read() -> None:
    request: Final = contextvars.ContextVar("request", default="none")

    class Recording(_Database):
        seen = ""

        async def query_raw(self, query: str, user_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
            self.seen = request.get()
            return ()

    async def run() -> str:
        database: Final = Recording()
        request.set("the first caller")
        await _roles(database, "user-0")
        return database.seen

    assert asyncio.run(run()) == "none"


def test_a_loop_that_ends_with_a_batch_waiting_leaves_nothing_behind() -> None:
    async def leave_four_waiting() -> None:
        database: Final = _Database()
        for user_id in USERS[:4]:
            await _ask(database, user_id)

    async def ask() -> tuple[str, ...]:
        database: Final = _Database()
        caller: Final = await _ask(database, "user-0")
        await database.answer_all([caller])
        return caller.result()

    asyncio.run(leave_four_waiting())
    assert asyncio.run(ask()) == ("user-0:0",)
    assert role_reads._FORMING == {}
