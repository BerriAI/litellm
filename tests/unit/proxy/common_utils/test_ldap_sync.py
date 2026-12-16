import asyncio
import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Event
from types import MappingProxyType
from typing import Final

import pytest

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.common_utils.ldap_directory import DirectoryError, DirectoryGroup, DirectoryUser
from litellm.proxy.common_utils.ldap_sync import (
    LDAP_SYNC_JOB_ID,
    LDAPSync,
    initialize_ldap_sync,
    ldap_sync_settings,
    resolve_user_ids,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.proxy.management_helpers.team_roster_sync import ROSTER_TX_TIMEOUT
from tests.unit.proxy.common_utils.test_ldap_directory import (
    ALICE,
    BOB,
    CAROL,
    PEOPLE,
    Connection,
    Entry,
    Slow,
    entry,
    group,
    group_dn,
    person,
)
from tests.unit.proxy.management_helpers.test_team_roster_sync import (
    TEAM,
    _FakePrisma,  # pyright: ignore[reportPrivateUsage]  # reuse the transactional database fake
    _member,  # pyright: ignore[reportPrivateUsage]  # shared roster fixtures
    _team,  # pyright: ignore[reportPrivateUsage]  # shared roster fixtures
    _user,  # pyright: ignore[reportPrivateUsage]  # shared roster fixtures
    _UserRow,  # pyright: ignore[reportPrivateUsage]  # fake user row with extra columns
    _UserTable,  # pyright: ignore[reportPrivateUsage]  # fake user table extended with inserts below
)
from litellm.repositories.user_repository import UserRepository
from litellm.types.proxy.ldap_sync import LDAPSyncSettings

SETTINGS: Final = LDAPSyncSettings(
    enabled=True,
    server_url="ldaps://directory.example.org",
    group_search_base="ou=groups,dc=example,dc=org",
    group_filter="(cn=project-*)",
    user_search_base="ou=people,dc=example,dc=org",
)
BY_USER_ID: Final = SETTINGS.model_copy(update={"litellm_match_field": "user_id", "user_match_attribute": "uid"})
PROVISIONING: Final = SETTINGS.model_copy(update={"provision_users": True, "user_id_attribute": "uid"})
ERIN: Final = f"uid=erin,{PEOPLE}"
FRANK: Final = f"uid=frank,{PEOPLE}"


def users(*identities: str) -> tuple[DirectoryUser, ...]:
    return tuple(DirectoryUser(identity, f"uid={identity},{PEOPLE}") for identity in identities)


def directory_group(*identities: str) -> DirectoryGroup:
    return DirectoryGroup("project-a", "project-a", users(*identities), "cn=project-a,ou=groups,dc=example,dc=org")


class _SkippableLoopClock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loop: Final = asyncio.get_running_loop()
        self._real_time = loop.time
        self.skipped = 0.0
        monkeypatch.setattr(loop, "time", lambda: self._real_time() + self.skipped)

    def skip(self, seconds: float) -> None:
        self.skipped += seconds


class Users:
    def __init__(self, rows: Sequence[LiteLLM_UserTable]) -> None:
        self.rows = rows
        self.db = self
        self.writer_db = self
        self.litellm_usertable = self

    async def find_many(
        self,
        *,
        where: Mapping[str, object] | None = None,
        take: int | None = None,
        skip: int | None = None,
        order: Mapping[str, str] | None = None,
    ) -> Sequence[LiteLLM_UserTable]:
        return self.rows


@pytest.mark.asyncio
async def test_existing_users_match_case_insensitively_without_creating_unknown_users():
    rows: Final = Users([LiteLLM_UserTable(user_id="alice", user_email="Alice@example.org")])
    result: Final = await resolve_user_ids(
        UserRepository(rows),
        directory_group("alice@example.org", "unknown@example.org"),
        SETTINGS,
    )
    assert result == frozenset({"alice"})
    assert len(rows.rows) == 1


@pytest.mark.asyncio
async def test_duplicate_email_accounts_abort_group_matching():
    rows: Final = Users(
        [
            LiteLLM_UserTable(user_id="alice", user_email="Alice@example.org"),
            LiteLLM_UserTable(user_id="other", user_email="alice@example.org"),
        ]
    )
    result: Final = await resolve_user_ids(UserRepository(rows), directory_group("alice@example.org"), SETTINGS)
    assert isinstance(result, DirectoryError)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["user_id", "sso_user_id"])
async def test_configured_identity_field_matches_existing_user(field: str):
    rows: Final = Users([LiteLLM_UserTable(user_id="alice", sso_user_id="z1234")])
    identity: Final = "alice" if field == "user_id" else "z1234"
    result: Final = await resolve_user_ids(
        UserRepository(rows),
        directory_group(identity),
        SETTINGS.model_copy(update={"litellm_match_field": field}),
    )
    assert result == frozenset({"alice"})


class LeaseRedis:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}  # mutable-ok: fake Redis state

    async def async_set_cache(self, key: str, value: object, *, nx: bool, ttl: int) -> bool:
        assert nx and ttl > 0
        if key in self.values:
            return False
        self.values[key] = value
        return True

    async def async_get_cache(self, key: str) -> object | None:
        return self.values.get(key)


class Seats:
    def __init__(self, limit: int | None = None) -> None:
        self.limit = limit

    def user_seat_limit(self) -> int | None:
        return self.limit

    def is_over_limit(self, total_users: int) -> bool:
        return self.limit is not None and total_users > self.limit


def job_for(
    prisma: _FakePrisma,
    connection: Callable[[LDAPSyncSettings], Connection],
    settings: LDAPSyncSettings = SETTINGS,
    redis: LeaseRedis | None = None,
    cache: UserApiKeyCache | None = None,
    seats: Seats | None = None,
) -> LDAPSync:
    lock: Final = PodLockManager(redis or LeaseRedis())  # pyright: ignore[reportArgumentType]  # in-process Redis boundary
    return LDAPSync(
        settings,
        prisma,  # pyright: ignore[reportArgumentType]  # transactional in-process Prisma boundary
        lock,
        cache or UserApiKeyCache(),
        None,
        license_check=seats or Seats(),  # pyright: ignore[reportArgumentType]  # fake LicenseCheck
        litellm_proxy_admin_name="admin",
        connect=connection,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_job_updates_existing_roster_and_revokes_only_removed_members_team_keys():
    prisma: Final = _FakePrisma(
        users=[_user("alice"), _user("bob", TEAM)],
        teams=[_team(_member("bob"))],
        memberships=[(TEAM, "bob")],
        tokens=[{"token": "bob-team-key", "user_id": "bob", "team_id": TEAM}],
    )
    connection: Final = Connection([group(TEAM, member=[ALICE])], [person("alice")])
    await job_for(prisma, connection, BY_USER_ID).run()
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["alice"]
    assert prisma.writer_db.litellm_usertable.rows["bob"].teams == []
    assert prisma.writer_db.litellm_usertable.rows["alice"].teams == [TEAM]
    assert prisma.writer_db.litellm_verificationtoken.rows == []
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice", "bob"}
    assert connection.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("team_exists", [False, True])
async def test_dry_run_leaves_users_teams_memberships_and_keys_untouched(team_exists: bool):
    prisma: Final = _FakePrisma(
        users=[_user("bob", TEAM)],
        teams=[_team(_member("bob"))] if team_exists else [],
        memberships=[(TEAM, "bob")],
        tokens=[{"token": "bob-team-key", "user_id": "bob", "team_id": TEAM}],
    )
    connection: Final = Connection([group(TEAM, member=[])])
    await job_for(prisma, connection, SETTINGS.model_copy(update={"dry_run": True})).run()
    assert prisma.transactions == 0
    assert set(prisma.writer_db.litellm_teamtable.rows) == ({TEAM} if team_exists else set())
    assert prisma.writer_db.litellm_usertable.rows["bob"].teams == [TEAM]
    assert prisma.writer_db.litellm_teammembership.rows == [{"team_id": TEAM, "user_id": "bob", "budget_id": None}]
    assert prisma.writer_db.litellm_verificationtoken.rows == [
        {"token": "bob-team-key", "user_id": "bob", "team_id": TEAM}
    ]


@pytest.mark.asyncio
async def test_second_worker_cannot_sync_while_first_workers_run_holds_the_lock():
    prisma: Final = _FakePrisma(teams=[_team()])
    redis: Final = LeaseRedis()
    entered: Final = Event()
    release: Final = Event()
    second_connection: Final = Connection([group(TEAM, member=[])])

    def held_search() -> Iterator[Mapping[str, object]]:
        entered.set()
        assert release.wait(10), "test did not release the LDAP search"
        yield group(TEAM, member=[])

    first_connection: Final = Connection(held_search())
    running: Final = asyncio.create_task(job_for(prisma, first_connection, redis=redis).run())
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        await job_for(prisma, second_connection, redis=redis).run()
    finally:
        release.set()
        await running
    assert first_connection.closed
    assert not second_connection.closed


@pytest.mark.asyncio
async def test_lock_outlives_a_finished_run_so_other_workers_skip_the_rest_of_the_interval():
    prisma: Final = _FakePrisma(teams=[_team()])
    redis: Final = LeaseRedis()
    first: Final = Connection([group(TEAM, member=[])])
    later: Final = Connection([group(TEAM, member=[])])
    await job_for(prisma, first, redis=redis).run()
    await job_for(prisma, later, redis=redis).run()
    assert first.closed
    assert not later.closed
    assert redis.values


@pytest.mark.asyncio
async def test_failed_run_keeps_the_lock_until_the_next_interval(caplog: pytest.LogCaptureFixture):
    prisma: Final = _FakePrisma(teams=[_team()])
    redis: Final = LeaseRedis()
    failed: Final = Connection([], result_code=50)
    later: Final = Connection([group(TEAM, member=[])])

    await job_for(prisma, failed, redis=redis).run()
    await job_for(prisma, later, redis=redis).run()
    assert "LDAP sync aborted:" in caplog.text
    assert failed.closed
    assert not later.closed


@pytest.mark.asyncio
async def test_bad_group_does_not_prevent_later_healthy_group_from_syncing():
    prisma: Final = _FakePrisma(
        users=[_user("bob", TEAM)],
        teams=[_team(_member("bob"))],
        memberships=[(TEAM, "bob")],
    )
    connection: Final = Connection(
        [group("broken", member=[ALICE, "not a dn"]), group(TEAM, member=[])], [person("alice")]
    )
    await job_for(prisma, connection, SETTINGS.model_copy(update={"allow_empty_groups": True})).run()
    assert set(prisma.writer_db.litellm_teamtable.rows) == {TEAM}
    assert prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles == []
    assert prisma.writer_db.litellm_teammembership.rows == []
    assert prisma.writer_db.litellm_usertable.rows["bob"].teams == []


def slowly_ranged(name: str, release: Event, first: str, rest: str) -> tuple[Entry, tuple[str, str], Slow]:
    dn: Final = group_dn(name)
    follow_up: Final = Slow(release, [entry(dn, **{"member;range=1-*": [rest]})])
    return group(name, **{"member;range=0-0": [first]}), (dn, "member;range=1-*"), follow_up


async def run_past_the_read_budget_once_only_slow_reads_remain(
    job: LDAPSync, clock: _SkippableLoopClock, release: Event, slow: Sequence[Slow]
) -> bool:
    before: Final = asyncio.all_tasks()
    running: Final = asyncio.create_task(job.run())

    def only_slow_reads_remain() -> bool:
        pending_reads: Final = asyncio.all_tasks() - before - {running}
        return all(answer.entered.is_set() for answer in slow) and len(pending_reads) == len(slow)

    try:
        for _ in range(1000):
            if only_slow_reads_remain():
                clock.skip(job.time_budget_seconds + 1)
                await running
                return not any(answer.left.is_set() for answer in slow)
            await asyncio.sleep(0.01)
        pytest.fail("the other group reads never finished while the slow ones were blocked")
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
@pytest.mark.parametrize("nested", [False, True], ids=["ranged_group_listed_first", "group_nesting_a_slow_group"])
async def test_group_read_that_outlasts_the_time_budget_keeps_its_team_while_other_groups_sync(
    nested: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    release: Final = Event()
    listed, key, slow = slowly_ranged("staff" if nested else "big", release, ERIN, FRANK)
    connection: Final = Connection(
        [group("big", member=[group_dn("staff")]) if nested else listed, group(TEAM, member=[ALICE, BOB])],
        [person("alice"), person("bob"), person("erin"), person("frank"), listed],
        ranges={key: slow},
    )
    erin_key: Final = {"token": "erin-big-key", "user_id": "erin", "team_id": "big"}
    prisma: Final = _FakePrisma(
        users=[_user("alice"), _user("carol", TEAM), _user("erin", "big")],
        teams=[_team(_member("carol")), _team(_member("erin")).model_copy(update={"team_id": "big"})],
        memberships=[(TEAM, "carol"), ("big", "erin")],
        tokens=[erin_key],
    )
    job: Final = job_for(prisma, connection, BY_USER_ID)
    job.time_budget_seconds = 60
    await run_past_the_read_budget_once_only_slow_reads_remain(job, _SkippableLoopClock(monkeypatch), release, [slow])
    teams: Final = prisma.writer_db.litellm_teamtable.rows
    assert [member.user_id for member in teams[TEAM].members_with_roles] == ["alice"]
    assert [member.user_id for member in teams["big"].members_with_roles] == ["erin"]
    assert prisma.writer_db.litellm_verificationtoken.rows == [erin_key]
    assert (
        f"LDAP sync skipped group_dn={group_dn('big')}: "
        "LDAP group read did not finish within the sync time budget; retrying next interval"
    ) in caplog.text


@pytest.mark.asyncio
async def test_group_listed_after_slow_groups_that_fill_every_reader_still_syncs(monkeypatch: pytest.MonkeyPatch):
    release: Final = Event()
    slow_groups: Final = tuple(slowly_ranged(f"big-{index}", release, ERIN, FRANK) for index in range(4))
    connection: Final = Connection(
        [*(listed for listed, _, _ in slow_groups), group(TEAM, member=[ALICE])],
        [person("alice"), person("erin"), person("frank")],
        ranges=MappingProxyType({key: slow for _, key, slow in slow_groups}),
    )
    prisma: Final = _FakePrisma(users=[_user("alice")], teams=[_team()])
    job: Final = job_for(prisma, connection, BY_USER_ID)
    job.time_budget_seconds = 60
    await run_past_the_read_budget_once_only_slow_reads_remain(
        job, _SkippableLoopClock(monkeypatch), release, [slow for _, _, slow in slow_groups]
    )
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["alice"]


async def until_set(event: Event) -> None:
    for _ in range(1000):
        if event.is_set():
            return
        await asyncio.sleep(0.01)
    pytest.fail("the slow directory read never started")


@pytest.mark.asyncio
async def test_blocked_directory_read_leaves_the_default_thread_pool_free_for_the_proxy():
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    release: Final = Event()
    listed, key, slow = slowly_ranged("big", release, ERIN, FRANK)
    connection: Final = Connection([listed], [person("erin"), person("frank")], ranges={key: slow})
    running: Final = asyncio.create_task(
        job_for(_FakePrisma(), connection, BY_USER_ID.model_copy(update={"dry_run": True})).run()
    )
    try:
        await until_set(slow.entered)
        assert not await asyncio.to_thread(slow.left.is_set), "the default pool waited for the blocked directory read"
    finally:
        release.set()
        await running


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_member_behind_a_referral_into_another_namespace_keeps_its_team_membership_and_key(
    caplog: pytest.LogCaptureFixture,
):
    zed: Final = "uid=zed,ou=partner,ou=people,dc=example,dc=org"
    prisma: Final = _FakePrisma(
        users=[_user("alice", TEAM), _user("zed", TEAM)],
        teams=[_team(_member("alice"), _member("zed"))],
        memberships=[(TEAM, "alice"), (TEAM, "zed")],
        tokens=[{"token": "zed-team-key", "user_id": "zed", "team_id": TEAM}],
    )
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, zed])],
        [person("alice")],
        references=["ldap://partner.invalid/ou=partner,dc=partner,dc=invalid"],
    )
    await job_for(prisma, connection, BY_USER_ID).run()
    assert prisma.transactions == 0
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == [
        "alice",
        "zed",
    ]
    assert prisma.writer_db.litellm_verificationtoken.rows == [
        {"token": "zed-team-key", "user_id": "zed", "team_id": TEAM}
    ]
    assert (
        "LDAP sync skipped group_dn=cn=t1,ou=groups,dc=example,dc=org: LDAP member entry is in a referred partition"
        in caplog.text
    )


@pytest.mark.asyncio
async def test_failed_snapshot_preserves_every_team_roster():
    prisma: Final = _FakePrisma(users=[_user("bob", TEAM)], teams=[_team(_member("bob"))])
    connection: Final = Connection([group(TEAM, member=[])], result_code=50)
    await job_for(prisma, connection).run()
    assert prisma.transactions == 0
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["bob"]
    assert connection.closed


@pytest.mark.asyncio
async def test_missing_team_is_created_with_defaults_and_only_existing_users(monkeypatch: pytest.MonkeyPatch):
    import litellm
    import litellm.proxy.proxy_server as proxy_server

    prisma: Final = _FakePrisma(users=[_user("alice")])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(litellm, "default_team_params", {"models": ["test-model"], "max_budget": 42})
    connection: Final = Connection([group(TEAM, member=[ALICE])], [person("alice")])
    await job_for(prisma, connection, BY_USER_ID).run()
    assert set(prisma.writer_db.litellm_teamtable.rows) == {TEAM}
    created: Final = prisma.writer_db.litellm_teamtable.rows[TEAM]
    assert created.models == ["test-model"]
    assert created.max_budget == 42
    assert [member.user_id for member in created.members_with_roles] == ["alice"]
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice"}
    assert prisma.writer_db.litellm_usertable.rows["alice"].teams == [TEAM]


@pytest.mark.asyncio
async def test_failed_team_creation_does_not_block_later_groups(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy._types import UI_TEAM_ID

    prisma: Final = _FakePrisma(
        users=[_user("bob", TEAM)],
        teams=[_team(_member("bob"))],
        memberships=[(TEAM, "bob")],
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    connection: Final = Connection([group(UI_TEAM_ID, member=[]), group(TEAM, member=[])])
    await job_for(prisma, connection, SETTINGS.model_copy(update={"allow_empty_groups": True})).run()
    assert set(prisma.writer_db.litellm_teamtable.rows) == {TEAM}
    assert prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles == []
    assert prisma.writer_db.litellm_usertable.rows["bob"].teams == []
    assert prisma.writer_db.litellm_teammembership.rows == []


@pytest.mark.asyncio
async def test_team_write_already_started_finishes_past_the_time_budget(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _FakePrisma(users=[_user("alice")], teams=[_team()])
    connection: Final = Connection([group(TEAM, member=[ALICE]), group("later", member=[ALICE])], [person("alice")])
    job: Final = job_for(prisma, connection, BY_USER_ID)
    job.time_budget_seconds = 60
    clock: Final = _SkippableLoopClock(monkeypatch)
    transaction: Final = prisma.tx

    @asynccontextmanager
    async def slow_transaction(*, timeout: object = None):
        async with transaction(timeout=timeout) as tx:
            clock.skip(61)
            yield tx

    monkeypatch.setattr(prisma, "tx", slow_transaction)
    await job.run()
    assert prisma.transactions == 1
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["alice"]
    assert set(prisma.writer_db.litellm_teamtable.rows) == {TEAM}


@pytest.mark.asyncio
async def test_no_team_write_starts_once_the_time_budget_is_spent(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _FakePrisma(users=[_user("alice")], teams=[_team()])
    connection: Final = Connection([group(TEAM, member=[ALICE])], [person("alice")])
    job: Final = job_for(prisma, connection, BY_USER_ID)
    job.time_budget_seconds = 60
    clock: Final = _SkippableLoopClock(monkeypatch)
    users: Final = prisma.writer_db.litellm_usertable

    find_users: Final = users.find_many

    async def slow_user_lookup(
        where: Mapping[str, object],
        *,
        take: int | None = None,
        skip: int | None = None,
        order: Mapping[str, str] | None = None,
    ):
        result: Final = await find_users(where, take=take, skip=skip, order=order)
        clock.skip(61)
        return result

    monkeypatch.setattr(users, "find_many", slow_user_lookup)
    await job.run()
    assert prisma.transactions == 0
    assert prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles == []


@pytest.mark.asyncio
async def test_read_that_uses_most_of_the_time_budget_leaves_the_team_writes_a_full_window(
    monkeypatch: pytest.MonkeyPatch,
):
    prisma: Final = _FakePrisma(users=[_user("alice")], teams=[_team()])
    connection: Final = Connection([group(TEAM, member=[ALICE])], [person("alice")])
    clock: Final = _SkippableLoopClock(monkeypatch)
    users: Final = prisma.writer_db.litellm_usertable
    find_users: Final = users.find_many

    def slow_connect(settings: LDAPSyncSettings) -> Connection:
        clock.skip(25)
        return connection(settings)

    async def slow_user_lookup(
        where: Mapping[str, object],
        *,
        take: int | None = None,
        skip: int | None = None,
        order: Mapping[str, str] | None = None,
    ):
        result: Final = await find_users(where, take=take, skip=skip, order=order)
        clock.skip(30)
        return result

    monkeypatch.setattr(users, "find_many", slow_user_lookup)
    job: Final = job_for(prisma, slow_connect, BY_USER_ID)
    job.time_budget_seconds = 60
    await job.run()
    assert prisma.transactions == 1
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["alice"]


@pytest.mark.asyncio
async def test_no_team_write_starts_once_the_last_roster_write_could_outlive_the_job_lock(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    prisma: Final = _FakePrisma(users=[_user("alice")], teams=[_team()])
    connection: Final = Connection([group(TEAM, member=[ALICE])], [person("alice")])
    clock: Final = _SkippableLoopClock(monkeypatch)

    def slow_connect(settings: LDAPSyncSettings) -> Connection:
        clock.skip(2)
        return connection(settings)

    job: Final = job_for(prisma, slow_connect, BY_USER_ID)
    job.lease_seconds = int(2 * ROSTER_TX_TIMEOUT.total_seconds()) + 3
    job.time_budget_seconds = 30
    await job.run()
    assert prisma.transactions == 0
    assert prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles == []
    assert "LDAP sync reached its time budget; remaining groups retry next interval" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("group_attributes", "settings_update"),
    [
        ({}, {}),
        ({"member": []}, {}),
        ({"member": [ALICE]}, {"litellm_match_field": "sso_user_id"}),
    ],
    ids=["member_attribute_hidden", "empty_member_list", "no_litellm_user_matches"],
)
async def test_group_resolving_to_no_users_keeps_a_populated_team_by_default(
    group_attributes: Mapping[str, object], settings_update: Mapping[str, object]
):
    prisma: Final = _FakePrisma(
        users=[_user("bob", TEAM)],
        teams=[_team(_member("bob"))],
        memberships=[(TEAM, "bob")],
        tokens=[{"token": "bob-team-key", "user_id": "bob", "team_id": TEAM}],
    )
    connection: Final = Connection([group(TEAM, **group_attributes)], [person("alice")])
    await job_for(prisma, connection, SETTINGS.model_copy(update=dict(settings_update))).run()
    assert prisma.transactions == 0
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["bob"]
    assert prisma.writer_db.litellm_verificationtoken.rows == [
        {"token": "bob-team-key", "user_id": "bob", "team_id": TEAM}
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_allow_empty_groups_removes_every_member_of_an_emptied_group():
    prisma: Final = _FakePrisma(
        users=[_user("bob", TEAM)],
        teams=[_team(_member("bob"))],
        memberships=[(TEAM, "bob")],
        tokens=[{"token": "bob-team-key", "user_id": "bob", "team_id": TEAM}],
    )
    connection: Final = Connection([group(TEAM, member=[])])
    await job_for(prisma, connection, SETTINGS.model_copy(update={"allow_empty_groups": True})).run()
    assert prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles == []
    assert prisma.writer_db.litellm_verificationtoken.rows == []


@pytest.mark.asyncio
async def test_nested_group_members_join_the_parent_team():
    staff: Final = "cn=staff,ou=groups,dc=example,dc=org"
    prisma: Final = _FakePrisma(users=[_user("alice"), _user("bob")], teams=[_team()])
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, staff])], [person("alice"), person("bob"), group("staff", member=[BOB])]
    )
    await job_for(prisma, connection, BY_USER_ID).run()
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == [
        "alice",
        "bob",
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
@pytest.mark.parametrize("object_class", ["groupOfMembers", "groupOfURLs", "groupOfEntries"])
async def test_nested_entry_of_an_unsupported_group_class_is_not_followed(object_class: str):
    nested: Final = "cn=eng,ou=groups,dc=example,dc=org"
    prisma: Final = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", TEAM)],
        teams=[_team(_member("alice"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob")],
    )
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, nested])],
        [person("alice"), person("bob"), group("eng", objectClass=["top", object_class], member=[BOB])],
    )
    await job_for(prisma, connection, BY_USER_ID).run()
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == [
        "alice"
    ]


@pytest.mark.parametrize(
    "general_settings",
    [
        {},
        {"ldap_sync": {"enabled": False}},
        {"ldap_sync": {"enabled": False, "server_url": "not-a-url", "bind_dn": "cn=admin", "interval_minutes": 1}},
    ],
    ids=["absent", "disabled", "disabled_with_invalid_fields"],
)
def test_absent_or_disabled_ldap_sync_has_no_settings(general_settings: Mapping[str, object]):
    assert ldap_sync_settings(general_settings) is None


def test_enabled_ldap_sync_returns_validated_settings():
    assert ldap_sync_settings({"ldap_sync": SETTINGS.model_dump()}) == SETTINGS


class RecordingScheduler:
    def __init__(self) -> None:
        self.jobs: list[Mapping[str, object]] = []  # mutable-ok: records registered jobs

    def add_job(self, func: object, trigger: str, **options: object) -> object:
        self.jobs.append({"trigger": trigger, **options})
        return object()


def test_initialize_registers_one_interval_job():
    scheduler: Final = RecordingScheduler()
    initialize_ldap_sync(
        scheduler,
        SETTINGS,
        _FakePrisma(),  # pyright: ignore[reportArgumentType]  # transactional in-process Prisma boundary
        PodLockManager(LeaseRedis()),  # pyright: ignore[reportArgumentType]  # in-process Redis boundary
        UserApiKeyCache(),
        None,  # pyright: ignore[reportArgumentType]  # proxy logging is unused at registration
        Seats(),  # pyright: ignore[reportArgumentType]  # fake LicenseCheck
        "admin",
    )
    assert [(job["trigger"], job["id"], job["minutes"]) for job in scheduler.jobs] == [
        ("interval", LDAP_SYNC_JOB_ID, SETTINGS.interval_minutes)
    ]


def test_initialize_requires_shared_redis():
    with pytest.raises(ValueError, match="shared Redis"):
        initialize_ldap_sync(
            RecordingScheduler(),
            SETTINGS,
            _FakePrisma(),  # pyright: ignore[reportArgumentType]  # transactional in-process Prisma boundary
            PodLockManager(None),
            UserApiKeyCache(),
            None,  # pyright: ignore[reportArgumentType]  # proxy logging is unused at registration
            Seats(),  # pyright: ignore[reportArgumentType]  # fake LicenseCheck
            "admin",
        )


@pytest.mark.asyncio
async def test_configured_ldap_and_litellm_identity_fields_create_and_fill_the_team(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy import proxy_server

    alice: Final = _UserRow.model_validate(
        {"user_id": "alice", "user_email": "alice@example.com", "sso_user_id": "z-alice"}
    )
    prisma: Final = _FakePrisma(users=[alice, _user("bob")])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    settings: Final = SETTINGS.model_copy(
        update={
            "group_id_attribute": "entryUUID",
            "group_name_attribute": "description",
            "user_match_attribute": "employeeNumber",
            "litellm_match_field": "sso_user_id",
        }
    )
    connection: Final = Connection(
        [group(member=[ALICE], entryUUID=[TEAM], description=["Project A"])],
        [person("alice", employeeNumber=["z-alice"])],
    )
    await job_for(prisma, connection, settings).run()
    created: Final = prisma.writer_db.litellm_teamtable.rows[TEAM]
    assert created.team_alias == "Project A"
    assert [member.user_id for member in created.members_with_roles] == ["alice"]
    assert prisma.writer_db.litellm_usertable.rows["bob"].teams == []


class _InsertingUserTable(_UserTable):
    def __init__(self, prisma: "ProvisioningPrisma", rows: Sequence[_UserRow]) -> None:
        super().__init__(prisma.ledger, rows)
        self.prisma = prisma

    async def count(self, where: Mapping[str, object] | None = None) -> int:
        return len(self.rows) if where is None else 0

    async def create_many(self, data: Sequence[Mapping[str, object]]) -> int:
        self.prisma.on_insert()
        self.rows.update({str(row["user_id"]): _UserRow.model_validate(row) for row in data})
        return len(data)


class _UncountableUserTable(_InsertingUserTable):
    async def count(self, where: Mapping[str, object] | None = None) -> int:
        raise RuntimeError("database unavailable")


class ProvisioningPrisma(_FakePrisma):
    """The roster fake plus the user inserts and seat count `bulk_create_users` issues."""

    def __init__(self, *rows: _UserRow, user_table: type[_InsertingUserTable] = _InsertingUserTable) -> None:
        members: Final = tuple(row.user_id for row in rows if TEAM in row.teams)
        super().__init__(
            users=rows,
            teams=[_team(*(_member(user_id) for user_id in members))],
            memberships=[(TEAM, user_id) for user_id in members],
        )
        self.on_insert: Callable[[], None] = lambda: None
        self.writer_db.litellm_usertable = user_table(self, rows)

    def created(self) -> Mapping[str, Mapping[str, object]]:
        return {
            user_id: {**row.model_dump(), "metadata": json.loads(str(row.model_dump()["metadata"]))}
            for user_id, row in self.writer_db.litellm_usertable.rows.items()
            if "metadata" in row.model_dump()
        }

    def roster(self) -> list[str | None]:
        return [member.user_id for member in self.writer_db.litellm_teamtable.rows[TEAM].members_with_roles]


def existing(uid: str, *teams: str) -> _UserRow:
    return _UserRow(user_id=uid, user_email=f"{uid}@example.org", teams=list(teams))


def provisioning_logs(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if "provision" in record.getMessage()]


@pytest.fixture
def info_logs(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger=verbose_proxy_logger.name)
    return caplog


@pytest.mark.asyncio
async def test_missing_users_are_not_created_unless_provisioning_is_enabled():
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection([group(TEAM, member=[ALICE, CAROL])], [person("alice"), person("carol")])
    await job_for(prisma, connection, BY_USER_ID).run()
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice"}
    assert prisma.roster() == ["alice"]


@pytest.mark.asyncio
async def test_provisioned_user_is_created_without_a_key_and_joins_its_team_in_the_same_run(
    info_logs: pytest.LogCaptureFixture,
):
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection([group(TEAM, member=[ALICE, CAROL])], [person("alice"), person("carol")])
    await job_for(prisma, connection, PROVISIONING).run()
    created: Final = prisma.created()
    assert set(created) == {"carol"}
    assert created["carol"]["user_email"] == "carol@example.org"
    assert created["carol"]["user_role"] == "internal_user"
    assert created["carol"]["metadata"] == {"created_via": "ldap_sync"}
    assert prisma.writer_db.litellm_verificationtoken.rows == []
    assert prisma.roster() == ["alice", "carol"]
    assert prisma.writer_db.litellm_usertable.rows["carol"].teams == [TEAM]
    assert provisioning_logs(info_logs) == ["LDAP sync provisioning created=1 skipped=0"]


@pytest.mark.asyncio
async def test_provisioned_user_role_follows_the_default_internal_user_role(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "default_internal_user_params", {"user_role": "internal_user_viewer"})
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection([group(TEAM, member=[ALICE, CAROL])], [person("alice"), person("carol")])
    await job_for(prisma, connection, PROVISIONING).run()
    assert prisma.created()["carol"]["user_role"] == "internal_user_viewer"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("updates", "expected"),
    [
        ({}, {"user_id": "carol", "user_email": "carol@example.org", "sso_user_id": None}),
        (
            {"litellm_match_field": "user_id", "user_match_attribute": "uid", "user_id_attribute": None},
            {"user_id": "carol", "user_email": None, "sso_user_id": None},
        ),
        (
            {"litellm_match_field": "user_id", "user_match_attribute": "uid", "user_email_attribute": "mail"},
            {"user_id": "carol", "user_email": "carol@example.org", "sso_user_id": None},
        ),
        (
            {"litellm_match_field": "sso_user_id", "user_match_attribute": "employeeNumber"},
            {"user_id": "carol", "user_email": None, "sso_user_id": "e-carol"},
        ),
    ],
    ids=["user_email", "user_id", "user_id_with_email", "sso_user_id"],
)
async def test_provisioned_user_carries_the_matched_field_so_later_runs_find_it(
    updates: Mapping[str, object], expected: Mapping[str, object], info_logs: pytest.LogCaptureFixture
):
    settings: Final = LDAPSyncSettings.model_validate({**PROVISIONING.model_dump(), **updates})
    prisma: Final = ProvisioningPrisma(
        _UserRow(user_id="alice", user_email="alice@example.org", sso_user_id="e-alice", teams=[TEAM])
    )
    directory: Final = [person("alice", employeeNumber=["e-alice"]), person("carol", employeeNumber=["e-carol"])]
    await job_for(prisma, Connection([group(TEAM, member=[ALICE, CAROL])], directory), settings).run()
    created: Final = prisma.created()
    assert {key: created["carol"].get(key) for key in expected} == expected
    assert prisma.roster() == ["alice", "carol"]

    await job_for(prisma, Connection([group(TEAM, member=[ALICE, CAROL])], directory), settings).run()
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice", "carol"}
    assert provisioning_logs(info_logs) == ["LDAP sync provisioning created=1 skipped=0"]


@pytest.mark.asyncio
async def test_dry_run_reports_users_it_would_create_and_writes_nothing(info_logs: pytest.LogCaptureFixture):
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection([group(TEAM, member=[ALICE, CAROL])], [person("alice"), person("carol")])
    await job_for(prisma, connection, PROVISIONING.model_copy(update={"dry_run": True})).run()
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice"}
    assert prisma.transactions == 0
    assert provisioning_logs(info_logs) == []
    assert "LDAP sync dry_run would_create=1 user_ids=['carol']" in info_logs.text


@pytest.mark.asyncio
async def test_batch_over_the_seat_limit_creates_nobody_and_existing_users_still_sync(caplog: pytest.LogCaptureFixture):
    uids: Final = tuple(f"user{index:03d}" for index in range(501))
    prisma: Final = ProvisioningPrisma(existing("alice"))
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, *(f"uid={uid},{PEOPLE}" for uid in uids)])],
        [person("alice"), *(person(uid) for uid in uids)],
    )
    await job_for(prisma, connection, PROVISIONING, seats=Seats(limit=501)).run()
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice"}
    assert prisma.roster() == ["alice"]
    assert (
        "LDAP sync skipped provisioning: 501 new users would exceed the license seat limit; existing users still sync"
        in caplog.text
    )


@pytest.mark.asyncio
async def test_batch_within_the_seat_limit_is_created(caplog: pytest.LogCaptureFixture):
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection([group(TEAM, member=[ALICE, CAROL])], [person("alice"), person("carol")])
    await job_for(prisma, connection, PROVISIONING, seats=Seats(limit=2)).run()
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice", "carol"}


@pytest.mark.asyncio
async def test_provision_filter_keeps_only_entries_the_directory_matches():
    dave: Final = f"uid=dave,{PEOPLE}"
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, CAROL, dave])],
        [person("alice"), person("carol", employeeType=["staff"]), person("dave", employeeType=["contractor"])],
    )
    settings: Final = PROVISIONING.model_copy(update={"provision_filter": "(employeeType=staff)"})
    await job_for(prisma, connection, settings).run()
    assert set(prisma.created()) == {"carol"}
    assert prisma.roster() == ["alice", "carol"]


@pytest.mark.asyncio
async def test_provision_filter_with_a_referral_in_the_people_base_creates_only_the_users_it_matches(
    info_logs: pytest.LogCaptureFixture,
):
    dave: Final = f"uid=dave,{PEOPLE}"
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, CAROL, dave])],
        [person("alice"), person("carol"), person("dave", description=["disabled"])],
        references=["ldap://partner.invalid/ou=partner,dc=partner,dc=invalid"],
    )
    settings: Final = PROVISIONING.model_copy(update={"provision_filter": "(!(description=disabled))"})
    await job_for(prisma, connection, settings).run()
    assert set(prisma.created()) == {"carol"}
    assert prisma.roster() == ["alice", "carol"]
    assert provisioning_logs(info_logs) == ["LDAP sync provisioning created=1 skipped=0"]


@pytest.mark.asyncio
async def test_failed_provision_filter_search_skips_provisioning_and_existing_users_still_sync(
    caplog: pytest.LogCaptureFixture,
):
    prisma: Final = ProvisioningPrisma(existing("alice"))
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, CAROL])],
        [person("alice"), person("carol", employeeType=["staff"])],
        failing={"(employeeType=staff)": 50},
    )
    settings: Final = PROVISIONING.model_copy(update={"provision_filter": "(employeeType=staff)"})
    await job_for(prisma, connection, settings).run()
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice"}
    assert prisma.roster() == ["alice"]
    assert (
        "LDAP sync skipped provisioning: provision_filter search failed "
        "(LDAP member search did not complete successfully); existing users still sync"
    ) in caplog.text


@pytest.mark.asyncio
async def test_rows_that_conflict_with_existing_users_are_skipped_and_counted(info_logs: pytest.LogCaptureFixture):
    dave: Final = f"uid=dave,{PEOPLE}"
    prisma: Final = ProvisioningPrisma(
        existing("alice", TEAM), _UserRow(user_id="carol", user_email="someone-else@example.org")
    )
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, CAROL, dave])], [person("alice"), person("carol"), person("dave")]
    )
    await job_for(prisma, connection, PROVISIONING).run()
    assert set(prisma.created()) == {"dave"}
    assert prisma.writer_db.litellm_usertable.rows["carol"].user_email == "someone-else@example.org"
    assert prisma.roster() == ["alice", "dave"]
    assert provisioning_logs(info_logs) == ["LDAP sync provisioning created=1 skipped=1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("updates", "owner"),
    [
        (
            {"litellm_match_field": "user_id", "user_match_attribute": "uid", "user_email_attribute": "mail"},
            _UserRow(user_id="carol-old", user_email="Carol@example.org"),
        ),
        ({}, _UserRow(user_id="carol", user_email="someone-else@example.org")),
    ],
    ids=["email_taken", "user_id_taken"],
)
async def test_candidate_that_conflicts_with_another_user_does_not_count_toward_the_seat_limit(
    updates: Mapping[str, object], owner: _UserRow, info_logs: pytest.LogCaptureFixture
):
    settings: Final = PROVISIONING.model_copy(update=dict(updates))
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM), owner)
    dave: Final = f"uid=dave,{PEOPLE}"
    erin: Final = f"uid=erin,{PEOPLE}"
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, CAROL, dave, erin])],
        [person("alice"), person("carol"), person("dave"), person("erin")],
    )
    await job_for(prisma, connection, settings, seats=Seats(limit=4)).run()
    assert set(prisma.created()) == {"dave", "erin"}
    assert provisioning_logs(info_logs) == ["LDAP sync provisioning created=2 skipped=1"]
    assert set(prisma.roster()) == {"alice", "dave", "erin"}


@pytest.mark.asyncio
async def test_candidates_that_cannot_form_a_valid_user_are_skipped_and_counted(
    monkeypatch: pytest.MonkeyPatch, info_logs: pytest.LogCaptureFixture
):
    monkeypatch.setattr(litellm, "default_internal_user_params", {"user_role": "not-a-role"})
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection([group(TEAM, member=[ALICE, CAROL])], [person("alice"), person("carol")])
    await job_for(prisma, connection, PROVISIONING).run()
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice"}
    assert provisioning_logs(info_logs) == ["LDAP sync provisioning created=0 skipped=1"]


@pytest.mark.asyncio
async def test_candidates_without_a_single_valued_user_id_are_not_created(caplog: pytest.LogCaptureFixture):
    dave: Final = f"uid=dave,{PEOPLE}"
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, CAROL, dave])],
        [person("alice"), person("carol"), person("dave", employeeNumber=["e-dave"])],
    )
    await job_for(prisma, connection, PROVISIONING.model_copy(update={"user_id_attribute": "employeeNumber"})).run()
    assert set(prisma.created()) == {"e-dave"}
    assert "LDAP sync cannot provision 1 users without a single-valued employeeNumber" in caplog.text


@pytest.mark.asyncio
async def test_members_of_a_group_that_failed_to_read_are_not_provisioned():
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group("broken", member=[CAROL, "not a dn"]), group(TEAM, member=[ALICE])], [person("alice"), person("carol")]
    )
    await job_for(prisma, connection, PROVISIONING).run()
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice"}


@pytest.mark.asyncio
async def test_provisioning_after_a_partial_read_counts_only_the_groups_read_in_full(
    monkeypatch: pytest.MonkeyPatch, info_logs: pytest.LogCaptureFixture
):
    dave: Final = f"uid=dave,{PEOPLE}"
    release: Final = Event()
    listed, key, slow = slowly_ranged("big", release, dave, FRANK)
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [listed, group(TEAM, member=[ALICE, CAROL])],
        [person("alice"), person("carol"), person("dave"), person("frank")],
        ranges={key: slow},
    )
    job: Final = job_for(prisma, connection, PROVISIONING, seats=Seats(limit=2))
    job.time_budget_seconds = 60
    await run_past_the_read_budget_once_only_slow_reads_remain(job, _SkippableLoopClock(monkeypatch), release, [slow])
    assert set(prisma.created()) == {"carol"}
    assert prisma.roster() == ["alice", "carol"]
    assert provisioning_logs(info_logs) == ["LDAP sync provisioning created=1 skipped=0"]


@pytest.mark.asyncio
async def test_provision_filter_search_does_not_wait_behind_reads_cut_off_at_the_time_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    release: Final = Event()
    slow_groups: Final = tuple(slowly_ranged(f"big-{index}", release, ERIN, FRANK) for index in range(4))
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [*(listed for listed, _, _ in slow_groups), group(TEAM, member=[ALICE, CAROL])],
        [person("alice"), person("carol", employeeType=["staff"]), person("erin"), person("frank")],
        ranges=MappingProxyType({key: slow for _, key, slow in slow_groups}),
    )
    settings: Final = PROVISIONING.model_copy(update={"provision_filter": "(employeeType=staff)"})
    job: Final = job_for(prisma, connection, settings)
    job.time_budget_seconds = 60
    finished_while_cut_off_reads_were_blocked: Final = await run_past_the_read_budget_once_only_slow_reads_remain(
        job, _SkippableLoopClock(monkeypatch), release, [slow for _, _, slow in slow_groups]
    )
    assert finished_while_cut_off_reads_were_blocked
    assert set(prisma.created()) == {"carol"}
    assert prisma.roster() == ["alice", "carol"]


@pytest.mark.asyncio
async def test_provisioning_stops_between_chunks_once_the_time_budget_is_spent(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    uids: Final = tuple(f"user{index:03d}" for index in range(501))
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, *(f"uid={uid},{PEOPLE}" for uid in uids)])],
        [person("alice"), *(person(uid) for uid in uids)],
    )
    job: Final = job_for(prisma, connection, PROVISIONING)
    job.time_budget_seconds = 60
    clock: Final = _SkippableLoopClock(monkeypatch)
    prisma.on_insert = lambda: clock.skip(61)
    await job.run()
    assert len(prisma.created()) == 500
    assert prisma.roster() == ["alice"]
    assert (
        "LDAP sync reached its time budget while provisioning; remaining users are created next interval"
        in caplog.text
    )


@pytest.mark.asyncio
async def test_failed_seat_count_skips_provisioning_and_existing_users_still_sync(caplog: pytest.LogCaptureFixture):
    prisma: Final = ProvisioningPrisma(existing("alice"), user_table=_UncountableUserTable)
    connection: Final = Connection([group(TEAM, member=[ALICE, CAROL])], [person("alice"), person("carol")])
    await job_for(prisma, connection, PROVISIONING, seats=Seats(limit=10)).run()
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice"}
    assert prisma.roster() == ["alice"]
    assert "LDAP sync skipped provisioning (RuntimeError); existing users still sync" in caplog.text


@pytest.mark.asyncio
async def test_provisioning_that_reaches_half_the_time_budget_leaves_the_rest_to_team_sync(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    uids: Final = tuple(f"user{index:03d}" for index in range(501))
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, *(f"uid={uid},{PEOPLE}" for uid in uids)])],
        [person("alice"), *(person(uid) for uid in uids)],
    )
    job: Final = job_for(prisma, connection, PROVISIONING)
    job.time_budget_seconds = 60
    clock: Final = _SkippableLoopClock(monkeypatch)
    prisma.on_insert = lambda: clock.skip(31)
    await job.run()
    assert len(prisma.created()) == 500
    assert set(prisma.roster()) == {"alice", *uids[:500]}
    assert (
        "LDAP sync reached its time budget while provisioning; remaining users are created next interval" in caplog.text
    )


@pytest.mark.asyncio
async def test_user_in_two_selected_groups_is_created_once(info_logs: pytest.LogCaptureFixture):
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group("project-b", member=[CAROL]), group(TEAM, member=[ALICE, CAROL])], [person("alice"), person("carol")]
    )
    await job_for(prisma, connection, PROVISIONING).run()
    assert set(prisma.created()) == {"carol"}
    assert provisioning_logs(info_logs) == ["LDAP sync provisioning created=1 skipped=0"]
    assert prisma.roster() == ["alice", "carol"]


@pytest.mark.asyncio
async def test_group_that_ignored_member_values_logs_their_count_and_three_sorted_examples_only_at_debug(
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.DEBUG, logger=verbose_proxy_logger.name)
    ghosts: Final = [f"uid={uid},{PEOPLE}" for uid in ("zed", "dave", "frank", "erin")]
    prisma: Final = _FakePrisma(users=[_user("alice")], teams=[_team()])
    connection: Final = Connection([group(TEAM, member=[ALICE, *ghosts])], [person("alice")])
    await job_for(prisma, connection, BY_USER_ID).run()
    assert [
        (record.levelname, record.getMessage()) for record in caplog.records if "ignored_member" in record.getMessage()
    ] == [
        ("INFO", "LDAP sync group_dn=cn=t1,ou=groups,dc=example,dc=org ignored_members=4"),
        (
            "DEBUG",
            "LDAP sync group_dn=cn=t1,ou=groups,dc=example,dc=org ignored_member_examples="
            "['uid=dave,ou=people,dc=example,dc=org', 'uid=erin,ou=people,dc=example,dc=org', "
            "'uid=frank,ou=people,dc=example,dc=org']",
        ),
    ]
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["alice"]
