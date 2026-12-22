import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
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
from litellm.redis.lock_scripts import EXTEND_IF_OWNER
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
DRY_RUN: Final = BY_USER_ID.model_copy(update={"dry_run": True})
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
        self.values: dict[str, tuple[str, float]] = {}  # mutable-ok: fake Redis state

    def _live(self, key: str) -> str | None:
        stored: Final = self.values.get(key)
        return stored[0] if stored is not None and asyncio.get_running_loop().time() < stored[1] else None

    async def async_set_cache(self, key: str, value: object, *, nx: bool, ttl: int) -> bool:
        assert nx and ttl > 0
        if self._live(key) is not None:
            return False
        self.values[key] = (json.dumps(value), asyncio.get_running_loop().time() + ttl)
        return True

    async def async_get_cache(self, key: str) -> object | None:
        live: Final = self._live(key)
        return json.loads(live) if live is not None else None

    def async_register_script(self, script: str) -> Callable[..., Awaitable[int]]:
        async def owner_only(keys: Sequence[str], args: Sequence[object]) -> int:
            if self._live(keys[0]) != args[0]:
                return 0
            if script == EXTEND_IF_OWNER:
                self.values[keys[0]] = (str(args[0]), asyncio.get_running_loop().time() + int(str(args[1])) / 1000)
                return 1
            assert '"del"' in script
            del self.values[keys[0]]
            return 1

        return owner_only

    def hand_to_another_pod(self, cronjob_id: str) -> None:
        self.values[PodLockManager.get_redis_lock_key(cronjob_id)] = (json.dumps("another-pod"), math.inf)

    def expiry(self, cronjob_id: str) -> float:
        return self.values[PodLockManager.get_redis_lock_key(cronjob_id)][1]


class RenewalFailsAfterRedisAppliedIt(LeaseRedis):
    def __init__(self) -> None:
        super().__init__()
        self.renewals = 0

    def async_register_script(self, script: str) -> Callable[..., Awaitable[int]]:
        owner_only: Final = super().async_register_script(script)

        async def first_renewal_reply_is_lost(keys: Sequence[str], args: Sequence[object]) -> int:
            answer: Final = await owner_only(keys, args)
            if script == EXTEND_IF_OWNER:
                self.renewals += 1
                if self.renewals == 1:
                    raise ConnectionError("connection reset before the reply")
            return answer

        return first_renewal_reply_is_lost


class FirstRenewalReachesRedisLate(LeaseRedis):
    def __init__(self) -> None:
        super().__init__()
        self.renewals = 0
        self.first_renewal_reaches_redis = asyncio.Event()
        self.first_renewal_applied = asyncio.Event()

    def async_register_script(self, script: str) -> Callable[..., Awaitable[int]]:
        owner_only: Final = super().async_register_script(script)

        async def reaches_redis_late(keys: Sequence[str], args: Sequence[object]) -> int:
            await self.first_renewal_reaches_redis.wait()
            answer: Final = await owner_only(keys, args)
            self.first_renewal_applied.set()
            return answer

        async def first_renewal_reaches_redis_late(keys: Sequence[str], args: Sequence[object]) -> int:
            if script != EXTEND_IF_OWNER:
                return await owner_only(keys, args)
            self.renewals += 1
            if self.renewals > 1:
                return await owner_only(keys, args)
            in_flight: Final = asyncio.ensure_future(reaches_redis_late(keys, args))
            return await asyncio.shield(in_flight)

        return first_renewal_reaches_redis_late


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


async def until(check: Callable[[], bool], failure: str) -> None:
    for _ in range(1000):
        if check():
            return
        await asyncio.sleep(0.01)
    pytest.fail(failure)


async def let_time_pass(clock: _SkippableLoopClock, seconds: float) -> None:
    for _ in range(math.ceil(seconds / 60)):
        clock.skip(60)
        await asyncio.sleep(0.01)


def roster(prisma: _FakePrisma) -> list[str | None]:
    return [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_team_is_updated_while_slow_groups_fill_every_directory_reader():
    release: Final = Event()
    slow_groups: Final = tuple(slowly_ranged(f"big-{index}", release, ERIN, FRANK) for index in range(4))
    connection: Final = Connection(
        [*(listed for listed, _, _ in slow_groups), group(TEAM, member=[ALICE])],
        [person("alice"), person("erin"), person("frank")],
        ranges=MappingProxyType({key: slow for _, key, slow in slow_groups}),
    )
    prisma: Final = _FakePrisma(users=[_user("alice")], teams=[_team()])
    running: Final = asyncio.create_task(job_for(prisma, connection, BY_USER_ID).run())
    try:
        await until(lambda: roster(prisma) == ["alice"], "the team waited for the slow group reads")
        assert not any(slow.left.is_set() for _, _, slow in slow_groups)
    finally:
        release.set()
        await running


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_group_read_that_takes_longer_than_ten_minutes_still_updates_its_team(monkeypatch: pytest.MonkeyPatch):
    clock: Final = _SkippableLoopClock(monkeypatch)
    release: Final = Event()
    listed, key, slow = slowly_ranged(TEAM, release, ERIN, FRANK)
    connection: Final = Connection([listed], [person("erin"), person("frank")], ranges={key: slow})
    prisma: Final = _FakePrisma(users=[_user("erin"), _user("frank")], teams=[_team()])
    running: Final = asyncio.create_task(job_for(prisma, connection, BY_USER_ID).run())
    try:
        await until(slow.entered.is_set, "the slow directory read never started")
        await let_time_pass(clock, 601)
    finally:
        release.set()
        await running
    assert roster(prisma) == ["erin", "frank"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
@pytest.mark.parametrize("nested", [False, True], ids=["ranged_group_listed_first", "group_nesting_a_slow_group"])
async def test_group_read_still_running_after_an_hour_keeps_its_team_while_other_groups_sync(
    nested: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    clock: Final = _SkippableLoopClock(monkeypatch)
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
    running: Final = asyncio.create_task(job_for(prisma, connection, BY_USER_ID).run())
    try:
        await until(slow.entered.is_set, "the slow directory read never started")
        await let_time_pass(clock, 3601)
        await running
        assert not slow.left.is_set()
    finally:
        release.set()
        await running
    assert roster(prisma) == ["alice"]
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows["big"].members_with_roles] == ["erin"]
    assert prisma.writer_db.litellm_verificationtoken.rows == [erin_key]
    assert (
        f"LDAP sync skipped group_dn={group_dn('big')}: "
        "LDAP group read did not finish within 1 hour; retrying next interval"
    ) in caplog.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
@pytest.mark.parametrize("cut_off", [True, False], ids=["read_still_running_after_an_hour", "team_update_skipped"])
async def test_group_that_did_not_sync_is_read_first_on_the_next_run(cut_off: bool, monkeypatch: pytest.MonkeyPatch):
    clock: Final = _SkippableLoopClock(monkeypatch)
    quick: Final = Event()
    quick.set()
    last: Final = Event()
    if not cut_off:
        last.set()
    quick_groups: Final = tuple(slowly_ranged(f"quick-{index}", quick, ERIN, FRANK) for index in range(4))
    nobody_in_litellm: Final = (f"uid=dave,{PEOPLE}", f"uid=zed,{PEOPLE}")
    listed_last, last_key, slow_last = slowly_ranged(TEAM, last, *((ERIN, FRANK) if cut_off else nobody_in_litellm))
    connection: Final = Connection(
        [*(listed for listed, _, _ in quick_groups), listed_last],
        [person("erin"), person("frank")],
        ranges=MappingProxyType({**{key: slow for _, key, slow in quick_groups}, last_key: slow_last}),
    )
    prisma: Final = _FakePrisma(
        users=[_user("erin"), _user("frank"), _user("carol", TEAM)],
        teams=[_team(_member("carol"))],
        memberships=[(TEAM, "carol")],
    )
    job: Final = job_for(prisma, connection, DRY_RUN)
    first: Final = asyncio.create_task(job.run())
    try:
        await until(slow_last.entered.is_set, "the last group read never started")
        await let_time_pass(clock, 3601)
        await first
    finally:
        last.set()
        await first
    await until(slow_last.left.is_set, "the last group read never returned")
    quick.clear()
    last.clear()
    for slow in (slow_last, *(slow for _, _, slow in quick_groups)):
        slow.entered.clear()
        slow.left.clear()
    clock.skip(job.lease_seconds + 1)
    second: Final = asyncio.create_task(job.run())
    try:
        await until(slow_last.entered.is_set, "the group that did not sync waited behind groups that did")
    finally:
        quick.set()
        last.set()
        await second


@pytest.mark.asyncio
async def test_second_worker_skips_while_a_run_past_its_first_lease_keeps_renewing_the_job_lock(
    monkeypatch: pytest.MonkeyPatch, info_logs: pytest.LogCaptureFixture
):
    clock: Final = _SkippableLoopClock(monkeypatch)
    redis: Final = LeaseRedis()
    release: Final = Event()
    listed, key, slow = slowly_ranged("big", release, ERIN, FRANK)
    first: Final = Connection([listed], [person("erin"), person("frank")], ranges={key: slow})
    second: Final = Connection([group(TEAM, member=[])])
    job: Final = job_for(_FakePrisma(), first, DRY_RUN, redis=redis)
    running: Final = asyncio.create_task(job.run())
    try:
        await until(slow.entered.is_set, "the slow directory read never started")
        await let_time_pass(clock, job.lease_seconds + 60)
        await job_for(_FakePrisma(), second, redis=redis).run()
    finally:
        release.set()
        await running
    assert not second.sessions
    assert "LDAP sync skipped: a run is already in progress or finished this interval" in info_logs.text


async def sync_while_a_read_takes(clock: _SkippableLoopClock, redis: LeaseRedis, seconds: float) -> float:
    release: Final = Event()
    listed, key, slow = slowly_ranged("big", release, ERIN, FRANK)
    connection: Final = Connection([listed], [person("erin"), person("frank")], ranges={key: slow})
    running: Final = asyncio.create_task(job_for(_FakePrisma(), connection, DRY_RUN, redis=redis).run())
    try:
        await until(slow.entered.is_set, "the slow directory read never started")
        first_lease_ends: Final = redis.expiry(LDAP_SYNC_JOB_ID)
        await let_time_pass(clock, seconds)
    finally:
        release.set()
        await running
    return first_lease_ends


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "redis",
    [LeaseRedis, RenewalFailsAfterRedisAppliedIt],
    ids=["renewed", "renewal_failed_after_redis_applied_it"],
)
async def test_run_that_renewed_its_job_lock_leaves_the_next_interval_to_any_worker(
    monkeypatch: pytest.MonkeyPatch, redis: type[LeaseRedis]
):
    clock: Final = _SkippableLoopClock(monkeypatch)
    lock_store: Final = redis()
    first_lease_ends: Final = await sync_while_a_read_takes(clock, lock_store, 700)
    within_interval: Final = Connection([group(TEAM, member=[])])
    next_interval: Final = Connection([group(TEAM, member=[])])
    clock.skip(first_lease_ends - 600 - asyncio.get_running_loop().time())
    await job_for(_FakePrisma(), within_interval, DRY_RUN, redis=lock_store).run()
    clock.skip(first_lease_ends - asyncio.get_running_loop().time())
    await job_for(_FakePrisma(), next_interval, DRY_RUN, redis=lock_store).run()
    assert not within_interval.sessions
    assert next_interval.sessions


@pytest.mark.asyncio
async def test_renewal_still_on_its_way_to_redis_when_the_run_ends_cannot_take_the_next_interval(
    monkeypatch: pytest.MonkeyPatch,
):
    clock: Final = _SkippableLoopClock(monkeypatch)
    redis: Final = FirstRenewalReachesRedisLate()
    release: Final = Event()
    listed, key, slow = slowly_ranged("big", release, ERIN, FRANK)
    connection: Final = Connection([listed], [person("erin"), person("frank")], ranges={key: slow})
    running: Final = asyncio.create_task(job_for(_FakePrisma(), connection, DRY_RUN, redis=redis).run())
    try:
        await until(slow.entered.is_set, "the slow directory read never started")
        first_lease_ends: Final = redis.expiry(LDAP_SYNC_JOB_ID)
        await let_time_pass(clock, 700)
        await until(lambda: redis.renewals == 1, "the run never renewed its job lock")
    finally:
        release.set()
    _ = await asyncio.wait({running}, timeout=1.0)
    redis.first_renewal_reaches_redis.set()
    await running
    await redis.first_renewal_applied.wait()
    next_interval: Final = Connection([group(TEAM, member=[])])
    clock.skip(first_lease_ends - asyncio.get_running_loop().time())
    await job_for(_FakePrisma(), next_interval, DRY_RUN, redis=redis).run()
    assert next_interval.sessions


@pytest.mark.asyncio
async def test_run_longer_than_its_interval_lets_the_next_tick_after_it_sync(monkeypatch: pytest.MonkeyPatch):
    clock: Final = _SkippableLoopClock(monkeypatch)
    redis: Final = LeaseRedis()
    _ = await sync_while_a_read_takes(clock, redis, DRY_RUN.interval_minutes * 60 + 100)
    next_tick: Final = Connection([group(TEAM, member=[])])
    await job_for(_FakePrisma(), next_tick, DRY_RUN, redis=redis).run()
    assert next_tick.sessions


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_no_team_is_updated_after_the_job_lock_is_lost(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    clock: Final = _SkippableLoopClock(monkeypatch)
    redis: Final = LeaseRedis()
    release: Final = Event()
    listed, key, slow = slowly_ranged(TEAM, release, ERIN, FRANK)
    connection: Final = Connection([listed], [person("erin"), person("frank")], ranges={key: slow})
    prisma: Final = _FakePrisma(users=[_user("erin"), _user("frank")], teams=[_team()])
    job: Final = job_for(prisma, connection, BY_USER_ID, redis=redis)
    running: Final = asyncio.create_task(job.run())
    try:
        await until(slow.entered.is_set, "the slow directory read never started")
        redis.hand_to_another_pod(LDAP_SYNC_JOB_ID)
        await let_time_pass(clock, job.lease_seconds / 3 + 60)
    finally:
        release.set()
        await running
    assert roster(prisma) == []
    assert "LDAP sync lost its job lock; teams not yet updated retry next interval" in caplog.text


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
        await until(slow.entered.is_set, "the slow directory read never started")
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
async def test_no_team_write_starts_when_the_job_lock_could_expire_before_it_finishes(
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
    await job.run()
    assert prisma.transactions == 0
    assert prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles == []
    assert f"LDAP sync cannot update team_id={TEAM} before its job lock expires; retrying next interval" in caplog.text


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
async def test_provision_filter_search_does_not_wait_behind_slow_reads_that_fill_every_directory_reader():
    release: Final = Event()
    slow_groups: Final = tuple(slowly_ranged(f"big-{index}", release, ERIN, FRANK) for index in range(4))
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [*(listed for listed, _, _ in slow_groups), group(TEAM, member=[ALICE, CAROL])],
        [person("alice"), person("carol", employeeType=["staff"]), person("erin"), person("frank")],
        ranges=MappingProxyType({key: slow for _, key, slow in slow_groups}),
    )
    settings: Final = PROVISIONING.model_copy(update={"provision_filter": "(employeeType=staff)"})
    running: Final = asyncio.create_task(job_for(prisma, connection, settings).run())
    try:
        await until(lambda: prisma.roster() == ["alice", "carol"], "provisioning waited for the slow group reads")
        assert not any(slow.left.is_set() for _, _, slow in slow_groups)
    finally:
        release.set()
        await running
    assert set(prisma.created()) == {"carol"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_team_is_updated_while_another_groups_provision_filter_search_is_still_running():
    filter_release: Final = Event()
    filtered: Final = Slow(filter_release, [person("carol", employeeType=["staff"])])
    team_release: Final = Event()
    listed, key, team_read = slowly_ranged(TEAM, team_release, ERIN, FRANK)
    prisma: Final = ProvisioningPrisma(existing("alice"), existing("erin"), existing("frank"))
    connection: Final = Connection(
        [group("project-b", member=[ALICE, CAROL]), listed],
        [person("alice"), person("carol", employeeType=["staff"]), person("erin"), person("frank")],
        failing={"employeeType=staff": filtered},
        ranges={key: team_read},
    )
    settings: Final = PROVISIONING.model_copy(update={"provision_filter": "(employeeType=staff)"})
    running: Final = asyncio.create_task(job_for(prisma, connection, settings).run())
    try:
        await until(filtered.entered.is_set, "the provision_filter search never started")
        team_release.set()
        await until(lambda: prisma.roster() == ["erin", "frank"], "the team waited for another group's filter search")
        assert not filtered.left.is_set()
    finally:
        filter_release.set()
        team_release.set()
        await running
    assert set(prisma.created()) == {"carol"}


@pytest.mark.asyncio
async def test_provisioning_stops_between_chunks_once_the_job_lock_could_expire(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    uids: Final = tuple(f"user{index:03d}" for index in range(501))
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, *(f"uid={uid},{PEOPLE}" for uid in uids)])],
        [person("alice"), *(person(uid) for uid in uids)],
    )
    job: Final = job_for(prisma, connection, PROVISIONING)
    clock: Final = _SkippableLoopClock(monkeypatch)
    prisma.on_insert = lambda: clock.skip(job.lease_seconds)
    await job.run()
    assert len(prisma.created()) == 500
    assert prisma.roster() == ["alice"]
    assert (
        "LDAP sync cannot provision more users before its job lock expires; remaining users are created next interval"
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
async def test_user_two_groups_found_missing_before_either_wrote_is_created_and_counted_once(
    info_logs: pytest.LogCaptureFixture,
):
    release: Final = Event()
    filtered: Final = Slow(release, [person("carol", employeeType=["staff"])])
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group("project-b", member=[CAROL]), group(TEAM, member=[ALICE, CAROL])],
        [person("alice"), person("carol", employeeType=["staff"])],
        failing={"employeeType=staff": filtered},
    )
    settings: Final = PROVISIONING.model_copy(update={"provision_filter": "(employeeType=staff)"})
    running: Final = asyncio.create_task(job_for(prisma, connection, settings).run())
    try:
        await until(
            lambda: filtered.entered.is_set() and sum(session.unbound for session in connection.sessions) == 3,
            "both group reads should finish while the first provision_filter search is held",
        )
    finally:
        release.set()
        await running
    assert set(prisma.created()) == {"carol"}
    assert provisioning_logs(info_logs) == ["LDAP sync provisioning created=1 skipped=0"]
    assert prisma.roster() == ["alice", "carol"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "object_classes",
    [
        ["top", "person", "organizationalPerson", "contact"],
        ["Top", "Person", "OrganizationalPerson", "Contact"],
        ["top", "person", "organizationalPerson", "user", "computer"],
    ],
    ids=["contact", "contact_in_another_case", "computer"],
)
async def test_existing_users_matched_to_contacts_or_computers_keep_their_teams_and_others_are_never_provisioned(
    object_classes: list[str],
):
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM), existing("kim", TEAM), existing("zoe"))
    not_accounts: Final = ("kim", "zoe", "pat")
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, CAROL, *(f"uid={uid},{PEOPLE}" for uid in not_accounts)])],
        [person("alice"), person("carol"), *(person(uid, objectClass=object_classes) for uid in not_accounts)],
    )
    await job_for(prisma, connection, PROVISIONING).run()
    assert set(prisma.created()) == {"carol"}
    assert sorted(user_id for user_id in prisma.roster() if user_id is not None) == ["alice", "carol", "kim", "zoe"]


@pytest.mark.asyncio
async def test_account_that_shares_its_mail_with_a_contact_is_still_provisioned():
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    contact: Final = person(
        "zz-nina", mail=["nina@example.org"], objectClass=["top", "person", "organizationalPerson", "contact"]
    )
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, f"uid=nina,{PEOPLE}", f"uid=zz-nina,{PEOPLE}"])],
        [person("alice"), person("nina"), contact],
    )
    await job_for(prisma, connection, PROVISIONING).run()
    assert set(prisma.created()) == {"nina"}


@pytest.mark.asyncio
async def test_seat_check_for_each_group_counts_users_created_for_earlier_groups(caplog: pytest.LogCaptureFixture):
    prisma: Final = ProvisioningPrisma(existing("alice", TEAM))
    connection: Final = Connection(
        [group("project-b", member=[CAROL]), group(TEAM, member=[ALICE, f"uid=dave,{PEOPLE}"])],
        [person("alice"), person("carol"), person("dave")],
    )
    await job_for(prisma, connection, PROVISIONING, seats=Seats(limit=2)).run()
    assert len(prisma.created()) == 1
    assert (
        "LDAP sync skipped provisioning: 1 new users would exceed the license seat limit; existing users still sync"
        in caplog.text
    )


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
