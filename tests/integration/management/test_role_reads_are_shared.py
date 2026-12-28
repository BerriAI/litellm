import asyncio
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
from operator import attrgetter
from pathlib import Path
from typing import Final

import psycopg
import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows, write_rows
from integration._support.prisma_clients import connected_proxy_database
from integration._support.process import OwnedState, owned_proxy
from integration._support.sign_in import signed_in
from integration._support.roles import roles_on

from litellm.proxy.proxy_cli import LiteLLMDatabaseConnectionPool
from litellm.repositories.role_repository import RoleRepository

CREATE_ROLE: Final = (
    'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) VALUES (%s, %s, %s, %s, %s)'
)
ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
REMOVE: Final = 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s'
CREATE_USER: Final = 'INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s)'
DELETE_USER: Final = 'DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s'
LOCK: Final = 'LOCK TABLE "LiteLLM_RoleAssignment" IN ACCESS EXCLUSIVE MODE'
WAITING: Final = (
    "SELECT pid FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock' "
    "AND strpos(query, 'LiteLLM_RoleAssignment') > 0"
)
GUARDRAIL: Final = "saved-word-filter"


@pytest.fixture(scope="module")
def proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("roles")
    with owned_proxy(
        session_gateway,
        directory,
        {},
        config=roles_on(directory, _config_with_the_default_pool(directory)),
        state=OwnedState.PRIVATE,
    ) as owned:
        word: Final = {"keyword": "osprey", "action": "BLOCK"}
        params: Final = {"guardrail": "litellm_content_filter", "mode": "pre_call", "blocked_words": [word]}
        owned.post("/guardrails", {"guardrail": {"guardrail_name": GUARDRAIL, "litellm_params": params}})
        yield owned


def _config_with_the_default_pool(directory: Path) -> Path:
    shipped: Final = yaml.safe_load((Path(__file__).parents[1] / "proxy_config.yaml").read_text())
    pool: Final = {"database_connection_pool_limit": LiteLLMDatabaseConnectionPool.database_connection_pool_limit.value}
    path: Final = directory / "config.yaml"
    path.write_text(yaml.safe_dump({**shipped, "general_settings": {**shipped["general_settings"], **pool}}))
    return path


@pytest.fixture
def people(proxy: Gateway) -> Iterator[list[tuple[str, str]]]:
    """Two signed-in users and their keys, one who may test guardrails and one who may read them."""
    with proxy.scenario() as scenario:
        created: Final = []
        for permission in ("guardrail.test", "guardrail.read"):
            user_id = scenario.user(user_role="internal_user")
            role_id = f"role-{uuid.uuid4().hex}"
            write_rows(CREATE_ROLE, (role_id, role_id, [permission], "admin", "admin"), database_url=proxy.database_url)
            write_rows(ASSIGN, (user_id, role_id, "admin"), database_url=proxy.database_url)
            created.append((user_id, signed_in(proxy, scenario, user_id)))
        yield created


def _apply(proxy: Gateway, key: str, calls: int = 1) -> list[int]:
    body: Final = {"guardrail_name": GUARDRAIL, "text": "hello"}
    with ThreadPoolExecutor(calls) as pool:
        sent: Final = [
            pool.submit(proxy.request, "POST", "/guardrails/apply_guardrail", body, key=key) for _ in range(calls)
        ]
        return [each.result().status_code for each in sent]


def _permissions(proxy: Gateway, key: str) -> list[str]:
    return proxy.request("GET", "/management/v1/users/me/permissions", key=key).json()["permissions"]


def _waiting(proxy: Gateway) -> list[int]:
    return [row["pid"] for row in read_rows(WAITING, (), database_url=proxy.database_url)]


def _waiting_until_done(proxy: Gateway, burst: Future[list[int]]) -> Iterator[int]:
    while not burst.done():
        yield len(_waiting(proxy))
        time.sleep(0.2)


def test_two_people_asking_at_once_each_get_only_their_own_roles(proxy: Gateway, people: list[tuple[str, str]]) -> None:
    (tester_id, tester), (_, reader) = people
    with ThreadPoolExecutor(20) as pool:
        answers: Final = list(pool.map(lambda key: _permissions(proxy, key), [tester, reader] * 20))
    assert answers == [["guardrail.test"], ["guardrail.read"]] * 20
    write_rows(REMOVE, (tester_id,), database_url=proxy.database_url)
    assert [_permissions(proxy, tester), _permissions(proxy, reader)] == [[], ["guardrail.read"]]


@pytest.mark.parametrize("stored", ["ARRAY['guardrail.test', NULL]", "ARRAY[ARRAY['guardrail.test']]"])
def test_a_stored_role_that_cannot_be_read_takes_nothing_from_others(
    proxy: Gateway, people: list[tuple[str, str]], stored: str
) -> None:
    (tester_id, tester), (_, reader) = people
    write_rows(
        f'UPDATE "LiteLLM_Role" SET permissions = {stored} WHERE role_id IN '
        '(SELECT role_id FROM "LiteLLM_RoleAssignment" WHERE user_id = %s)',
        (tester_id,),
        database_url=proxy.database_url,
    )
    with ThreadPoolExecutor(20) as pool:
        answers: Final = list(pool.map(lambda key: _permissions(proxy, key), [tester, reader] * 20))
    assert answers == [[], ["guardrail.read"]] * 20


@pytest.mark.asyncio
async def test_one_statement_answers_many_people_and_any_id(proxy: Gateway, people: list[tuple[str, str]]) -> None:
    (tester_id, _), (reader_id, _) = people
    odd: Final = ('a"b', "a,b", "{a}", "a\\b", "NULL", "", "2026-01-01T00:00:00Z", "\u00e9\U0001f600")
    async with connected_proxy_database(proxy.database_url or "") as client:
        repository: Final = RoleRepository(client)
        read: Final = await repository.held_roles((tester_id, reader_id, *odd), timedelta(seconds=5))
        for user_id in odd:
            write_rows(CREATE_USER, (user_id,), database_url=proxy.database_url)
            write_rows(ASSIGN, (user_id, "some-role", "admin"), database_url=proxy.database_url)
        with_roles: Final = await repository.held_roles(odd, timedelta(seconds=5))
        for user_id in odd:
            write_rows(DELETE_USER, (user_id,), database_url=proxy.database_url)
    assert [role.permissions for role in (*read[tester_id], *read[reader_id])] == [
        ("guardrail.test",),
        ("guardrail.read",),
    ]
    assert [read[user_id] for user_id in odd] == [()] * len(odd)
    assert [tuple(map(attrgetter("role_id"), with_roles[user_id])) for user_id in odd] == [("some-role",)] * len(odd)


def test_a_lock_of_six_seconds_is_waited_out(proxy: Gateway, people: list[tuple[str, str]]) -> None:
    (_, tester), _ = people
    assert _apply(proxy, tester) == [200]
    with psycopg.connect(proxy.database_url or "") as other_session, ThreadPoolExecutor(1) as pool:
        other_session.execute(LOCK)
        release: Final = threading.Timer(6, other_session.rollback)
        release.start()
        burst: Final = pool.submit(_apply, proxy, tester, 20)
        assert burst.result() == [200] * 20


def test_behind_a_long_lock_role_reads_hold_three_connections_at_most(
    proxy: Gateway, people: list[tuple[str, str]]
) -> None:
    (_, tester), _ = people
    with psycopg.connect(proxy.database_url or "") as other_session, ThreadPoolExecutor(1) as pool:
        other_session.execute(LOCK)
        burst: Final = pool.submit(_apply, proxy, tester, 20)
        assert 1 <= max(_waiting_until_done(proxy, burst)) <= 3
        assert burst.result() == [401] * 20
        assert eventually(lambda: _waiting(proxy), lambda reads: reads == [], seconds=15) == []
    assert eventually(lambda: _apply(proxy, tester), lambda answers: answers == [200]) == [200]


@pytest.mark.asyncio
async def test_a_blocked_role_read_ends_at_its_limit_and_leaves_the_connection_as_it_was(proxy: Gateway) -> None:
    from litellm.repositories import transactions

    url: Final = proxy.database_url or ""
    async with connected_proxy_database(url, writer_connections=1) as client:
        repository: Final = RoleRepository(client)
        with psycopg.connect(url) as other_session:
            other_session.execute(LOCK)
            with pytest.raises(transactions.QueryFailure) as cancelled:
                await repository.held_roles(("nobody",), timedelta(milliseconds=500))
            assert cancelled.value.sqlstate == "57014"
            assert _waiting(proxy) == []
            other_session.execute('LOCK TABLE "LiteLLM_Role" IN ACCESS EXCLUSIVE MODE')
            pending: Final = asyncio.create_task(repository.get("nobody"))
            await asyncio.sleep(0.8)
            assert not pending.done()
        assert await asyncio.wait_for(pending, timeout=5) is None
        assert await repository.held_roles(("nobody",), timedelta(seconds=2)) == {"nobody": ()}
