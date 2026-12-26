import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from threading import Event
from typing import Final

import pytest

from litellm.constants import APSCHEDULER_MISFIRE_GRACE_TIME
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.common_utils.ldap_directory import DirectoryError, DirectoryGroup
from litellm.proxy.common_utils.ldap_sync import (
    LDAP_SYNC_JOB_ID,
    LDAPSync,
    initialize_ldap_sync,
    ldap_sync_settings,
    resolve_user_ids,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.repositories.user_repository import UserRepository
from litellm.types.proxy.ldap_sync import CronScheduleTrigger, LDAPSyncSettings, ldap_cron_trigger
from tests.unit.proxy.common_utils.test_ldap_directory import ALICE, DISABLED_FILTER, Connection, entry, group, user
from tests.unit.proxy.rust_auth_stores import RustAuthStores
from tests.unit.proxy.management_helpers.test_team_roster_sync import (
    TEAM,
    _FakePrisma,  # pyright: ignore[reportPrivateUsage]  # reuse the transactional database fake
    _member,  # pyright: ignore[reportPrivateUsage]  # shared roster fixtures
    _team,  # pyright: ignore[reportPrivateUsage]  # shared roster fixtures
    _user,  # pyright: ignore[reportPrivateUsage]  # shared roster fixtures
)

FIXED_NOW: Final = datetime(2026, 12, 17, 1, 0, 0, tzinfo=timezone.utc)

SETTINGS: Final = LDAPSyncSettings(
    enabled=True,
    server_url="ldaps://directory.example.org",
    group_search_base="ou=groups,dc=example,dc=org",
    group_filter="(cn=project-*)",
    user_search_base="ou=people,dc=example,dc=org",
)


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
    users: Final = Users([LiteLLM_UserTable(user_id="alice", user_email="Alice@example.org")])
    result: Final = await resolve_user_ids(
        UserRepository(users),
        DirectoryGroup("project-a", "project-a", ("alice@example.org", "unknown@example.org")),
        SETTINGS,
    )
    assert result == frozenset({"alice"})
    assert len(users.rows) == 1


@pytest.mark.asyncio
async def test_duplicate_email_accounts_abort_group_matching():
    users: Final = Users(
        [
            LiteLLM_UserTable(user_id="alice", user_email="Alice@example.org"),
            LiteLLM_UserTable(user_id="other", user_email="alice@example.org"),
        ]
    )
    result: Final = await resolve_user_ids(
        UserRepository(users), DirectoryGroup("project-a", "project-a", ("alice@example.org",)), SETTINGS
    )
    assert isinstance(result, DirectoryError)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["user_id", "sso_user_id"])
async def test_configured_identity_field_matches_existing_user(field: str):
    users: Final = Users([LiteLLM_UserTable(user_id="alice", sso_user_id="z1234")])
    identity: Final = "alice" if field == "user_id" else "z1234"
    result: Final = await resolve_user_ids(
        UserRepository(users),
        DirectoryGroup("project-a", "project-a", (identity,)),
        SETTINGS.model_copy(update={"litellm_match_field": field}),
    )
    assert result == frozenset({"alice"})


class LeaseRedis:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}  # mutable-ok: fake Redis state
        self.ttls: list[int] = []  # mutable-ok: records lease TTLs requested by the job

    async def async_set_cache(self, key: str, value: object, *, nx: bool = False, ttl: int) -> bool:
        assert ttl > 0
        self.ttls.append(ttl)
        if nx and key in self.values:
            return False
        self.values[key] = value
        return True

    async def async_get_cache(self, key: str) -> object | None:
        return self.values.get(key)

    async def async_delete_cache(self, key: str) -> int:
        return 1 if self.values.pop(key, None) is not None else 0

    def async_register_script(self, script: str) -> Callable[..., Awaitable[int]]:
        async def run_script(*, keys: Sequence[str], args: Sequence[str]) -> int:
            key: Final = keys[0]
            expected_owner: Final = json.loads(args[0])
            if self.values.get(key) != expected_owner:
                return 0
            if "del" in script:
                self.values.pop(key, None)
                return 1
            ttl: Final = int(args[1])
            assert ttl > 0
            self.ttls.append(ttl)
            return 1

        return run_script


def job_for(
    prisma: _FakePrisma,
    connection: Connection,
    settings: LDAPSyncSettings = SETTINGS,
    redis: LeaseRedis | None = None,
    cache: UserApiKeyCache | None = None,
    clock: Callable[[], datetime] = lambda: FIXED_NOW,
) -> LDAPSync:
    lock: Final = PodLockManager(redis or LeaseRedis())  # pyright: ignore[reportArgumentType]  # in-process Redis boundary
    return LDAPSync(
        settings,
        prisma,  # pyright: ignore[reportArgumentType]  # transactional in-process Prisma boundary
        lock,
        cache or UserApiKeyCache(),
        None,
        directory_connection=connection,
        clock=clock,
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
    connection: Final = Connection([group(TEAM, member=[ALICE])], {ALICE: [user("alice")]})
    await job_for(prisma, connection, SETTINGS.model_copy(update={"litellm_match_field": "user_id"})).run()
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
    connection: Final = Connection([group("broken", member=[ALICE]), group(TEAM, member=[])])
    await job_for(prisma, connection, SETTINGS.model_copy(update={"allow_empty_groups": True})).run()
    assert set(prisma.writer_db.litellm_teamtable.rows) == {TEAM}
    assert prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles == []
    assert prisma.writer_db.litellm_teammembership.rows == []
    assert prisma.writer_db.litellm_usertable.rows["bob"].teams == []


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
    from litellm.proxy import proxy_server

    prisma: Final = _FakePrisma(users=[_user("alice")])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(litellm, "default_team_params", {"models": ["test-model"], "max_budget": 42})
    connection: Final = Connection([group(TEAM, member=[ALICE])], {ALICE: [user("alice")]})
    await job_for(prisma, connection, SETTINGS.model_copy(update={"litellm_match_field": "user_id"})).run()
    assert set(prisma.writer_db.litellm_teamtable.rows) == {TEAM}
    created: Final = prisma.writer_db.litellm_teamtable.rows[TEAM]
    assert created.models == ["test-model"]
    assert created.max_budget == 42
    assert [member.user_id for member in created.members_with_roles] == ["alice"]
    assert set(prisma.writer_db.litellm_usertable.rows) == {"alice"}
    assert prisma.writer_db.litellm_usertable.rows["alice"].teams == [TEAM]


@pytest.mark.asyncio
async def test_group_reusing_a_deleted_teams_chatgpt_login_owner_id_is_not_recreated(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.chatgpt.subscription_login import CHATGPT_OWNER_TEAM_ID_KEY

    prisma: Final = _FakePrisma(
        users=[_user("alice")],
        credentials=[{"credential_name": "old-team-chatgpt", "credential_info": {CHATGPT_OWNER_TEAM_ID_KEY: TEAM}}],
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    connection: Final = Connection([group(TEAM, member=[ALICE])], {ALICE: [user("alice")]})
    await job_for(prisma, connection, SETTINGS.model_copy(update={"litellm_match_field": "user_id"})).run()
    assert prisma.writer_db.litellm_teamtable.rows == {}
    assert prisma.writer_db.litellm_usertable.rows["alice"].teams == []


@pytest.mark.asyncio
async def test_failed_team_creation_does_not_block_later_groups(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy import proxy_server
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
    connection: Final = Connection(
        [group(TEAM, member=[ALICE]), group("later", member=[ALICE])], {ALICE: [user("alice")]}
    )
    job: Final = job_for(
        prisma,
        connection,
        SETTINGS.model_copy(update={"litellm_match_field": "user_id", "max_run_seconds": 60}),
    )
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
    connection: Final = Connection([group(TEAM, member=[ALICE])], {ALICE: [user("alice")]})
    job: Final = job_for(
        prisma,
        connection,
        SETTINGS.model_copy(update={"litellm_match_field": "user_id", "max_run_seconds": 60}),
    )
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
    connection: Final = Connection([group(TEAM, **group_attributes)], {ALICE: [user("alice")]})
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
@pytest.mark.parametrize("object_class", ["groupOfMembers", "groupOfURLs", "groupOfEntries"])
async def test_nested_group_of_any_class_keeps_the_team_and_its_keys(object_class: str):
    nested: Final = "cn=eng,ou=groups,dc=example,dc=org"
    prisma: Final = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", TEAM)],
        teams=[_team(_member("alice"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob")],
        tokens=[{"token": "bob-team-key", "user_id": "bob", "team_id": TEAM}],
    )
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, nested])],
        {ALICE: [user("alice")], nested: [entry(nested, mail=["eng"], objectClass=["top", object_class])]},
    )
    await job_for(prisma, connection, SETTINGS.model_copy(update={"litellm_match_field": "user_id"})).run()
    assert prisma.transactions == 0
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == [
        "alice",
        "bob",
    ]
    assert prisma.writer_db.litellm_verificationtoken.rows == [
        {"token": "bob-team-key", "user_id": "bob", "team_id": TEAM}
    ]


@pytest.mark.asyncio
async def test_configurable_max_run_seconds_allows_runs_longer_than_ten_minutes_on_daily_cron(
    monkeypatch: pytest.MonkeyPatch,
):
    prisma: Final = _FakePrisma(users=[_user("alice")], teams=[_team()])
    redis: Final = LeaseRedis()
    connection: Final = Connection([group(TEAM, member=[ALICE])], {ALICE: [user("alice")]})
    settings: Final = SETTINGS.model_copy(
        update={"litellm_match_field": "user_id", "schedule": "0 1 * * *", "max_run_seconds": 1800}
    )
    job: Final = job_for(prisma, connection, settings, redis=redis)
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
        clock.skip(900)
        return result

    monkeypatch.setattr(users, "find_many", slow_user_lookup)
    await job.run()
    assert redis.ttls == [86399]
    assert prisma.transactions == 1
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["alice"]


@pytest.mark.asyncio
async def test_short_cron_clamps_run_budget_below_half_of_the_lease(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _FakePrisma(users=[_user("alice")], teams=[_team()])
    redis: Final = LeaseRedis()
    connection: Final = Connection([group(TEAM, member=[ALICE])], {ALICE: [user("alice")]})
    settings: Final = SETTINGS.model_copy(
        update={"litellm_match_field": "user_id", "schedule": "*/5 * * * *", "max_run_seconds": 600}
    )
    job: Final = job_for(prisma, connection, settings, redis=redis)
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
        clock.skip(150)
        return result

    monkeypatch.setattr(users, "find_many", slow_user_lookup)
    await job.run()
    assert redis.ttls == [299]
    assert prisma.transactions == 0
    assert prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles == []


@pytest.mark.asyncio
async def test_delayed_run_just_before_next_tick_skips_without_locking_out_the_next_tick():
    prisma: Final = _FakePrisma(teams=[_team()], users=[_user("alice")])
    connection: Final = Connection([group(TEAM, member=[ALICE])], {ALICE: [user("alice@example.com")]})
    redis: Final = LeaseRedis()
    five_min: Final = SETTINGS.model_copy(update={"schedule": "*/5 * * * *"})
    late_job: Final = job_for(
        prisma,
        connection,
        five_min,
        redis=redis,
        clock=lambda: datetime(2026, 12, 17, 0, 4, 59, 500_000, tzinfo=timezone.utc),
    )
    await late_job.run()
    assert redis.ttls == []
    assert redis.values == {}
    assert prisma.transactions == 0

    on_time_job: Final = job_for(
        prisma,
        connection,
        five_min,
        redis=redis,
        clock=lambda: datetime(2026, 12, 17, 0, 5, 0, tzinfo=timezone.utc),
    )
    await on_time_job.run()
    assert redis.ttls == [299]
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["alice"]


@pytest.mark.asyncio
async def test_slow_write_renews_short_lease_and_releases_after_overrun(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.common_utils.ldap_sync as ldap_sync_module

    prisma: Final = _FakePrisma(teams=[_team()], users=[_user("alice")])
    connection: Final = Connection([group(TEAM, member=[ALICE])], {ALICE: [user("alice@example.com")]})
    redis: Final = LeaseRedis()
    clock: Final = _SkippableLoopClock(monkeypatch)
    one_min: Final = SETTINGS.model_copy(update={"schedule": "* * * * *"})
    job: Final = job_for(prisma, connection, one_min, redis=redis)
    renewed: Final = asyncio.Event()

    async def fake_wait_for_stop(stop: asyncio.Event, timeout: float) -> bool:
        if timeout == 29.5:
            renewed.set()
            return False
        await stop.wait()
        return True

    original_tx: Final = prisma.tx

    @asynccontextmanager
    async def slow_tx(*, timeout: object = None):
        async with original_tx(timeout=timeout) as tx:
            await renewed.wait()
            await asyncio.sleep(0)
            clock.skip(65)
            yield tx

    monkeypatch.setattr(ldap_sync_module, "_wait_for_stop", fake_wait_for_stop)
    monkeypatch.setattr(prisma, "tx", slow_tx)
    await job.run()
    assert redis.ttls == [59, 60]
    assert redis.values == {}
    assert [member.user_id for member in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles] == ["alice"]


@pytest.mark.parametrize(
    "general_settings",
    [
        {},
        {"ldap_sync": {"enabled": False}},
        {"ldap_sync": {"enabled": False, "server_url": "not-a-url", "bind_dn": "cn=admin", "schedule": "not-a-cron"}},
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
        self.triggers: list[CronScheduleTrigger] = []  # mutable-ok: records registered cron triggers

    def add_job(self, func: object, trigger: CronScheduleTrigger, **options: object) -> object:
        self.triggers.append(trigger)
        self.jobs.append({"trigger": trigger, **options})
        return object()


def test_initialize_registers_one_utc_cron_job_without_immediate_startup_run():
    scheduler: Final = RecordingScheduler()
    daily: Final = SETTINGS.model_copy(update={"schedule": "0 1 * * *"})
    initialize_ldap_sync(
        scheduler,
        daily,
        _FakePrisma(),  # pyright: ignore[reportArgumentType]  # transactional in-process Prisma boundary
        PodLockManager(LeaseRedis()),  # pyright: ignore[reportArgumentType]  # in-process Redis boundary
        UserApiKeyCache(),
        None,  # pyright: ignore[reportArgumentType]  # proxy logging is unused at registration
    )
    assert len(scheduler.jobs) == 1
    registered: Final = scheduler.jobs[0]
    assert registered["id"] == LDAP_SYNC_JOB_ID
    assert registered["replace_existing"] is True
    assert registered["max_instances"] == 1
    assert registered["coalesce"] is True
    assert registered["misfire_grace_time"] == APSCHEDULER_MISFIRE_GRACE_TIME
    assert "next_run_time" not in registered
    assert scheduler.triggers[0].get_next_fire_time(None, datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc)) == (
        datetime(2026, 12, 18, 1, 0, 0, tzinfo=timezone.utc)
    )


@pytest.mark.parametrize(
    ("audit_logging", "warnings"),
    [
        (
            False,
            [
                "LDAP sync will deactivate disabled users without writing audit log entries, because audit logging "
                "is off. Audit logging needs an enterprise license and litellm_settings.store_audit_logs: true"
            ],
        ),
        (True, []),
    ],
)
def test_initialize_warns_when_deactivations_will_not_be_audited(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, audit_logging: bool, warnings: Sequence[str]
):
    import litellm
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "premium_user", audit_logging)
    monkeypatch.setattr(litellm, "store_audit_logs", audit_logging)
    initialize_ldap_sync(
        RecordingScheduler(),
        SETTINGS.model_copy(update={"disabled_user_filter": DISABLED_FILTER}),
        _FakePrisma(),  # pyright: ignore[reportArgumentType]  # transactional in-process Prisma boundary
        PodLockManager(LeaseRedis()),  # pyright: ignore[reportArgumentType]  # in-process Redis boundary
        UserApiKeyCache(),
        None,  # pyright: ignore[reportArgumentType]  # proxy logging is unused at registration
    )
    assert [record.getMessage() for record in caplog.records if "audit log entries" in record.message] == warnings


def test_initialize_requires_shared_redis():
    with pytest.raises(ValueError, match="shared Redis"):
        initialize_ldap_sync(
            RecordingScheduler(),
            SETTINGS,
            _FakePrisma(),  # pyright: ignore[reportArgumentType]  # transactional in-process Prisma boundary
            PodLockManager(None),
            UserApiKeyCache(),
            None,  # pyright: ignore[reportArgumentType]  # proxy logging is unused at registration
        )


@pytest.mark.asyncio
async def test_configured_ldap_and_litellm_identity_fields_create_and_fill_the_team(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy import proxy_server
    from tests.unit.proxy.management_helpers.test_team_roster_sync import (
        _UserRow,  # pyright: ignore[reportPrivateUsage]  # fake user row with extra columns
    )

    alice: Final = _UserRow.model_validate(
        {"user_id": "alice", "user_email": "alice@example.com", "sso_user_id": "z-alice"}
    )
    prisma: Final = _FakePrisma(users=[alice, _user("bob")])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    settings: Final = SETTINGS.model_copy(
        update={
            "group_id_attribute": "entryUUID",
            "group_name_attribute": "description",
            "user_match_attribute": "uid",
            "litellm_match_field": "sso_user_id",
        }
    )
    connection: Final = Connection(
        [group(member=[ALICE], entryUUID=[TEAM], description=["Project A"])],
        {ALICE: [user("alice@example.org", uid=["z-alice"])]},
    )
    await job_for(prisma, connection, settings).run()
    created: Final = prisma.writer_db.litellm_teamtable.rows[TEAM]
    assert created.team_alias == "Project A"
    assert [member.user_id for member in created.members_with_roles] == ["alice"]
    assert prisma.writer_db.litellm_usertable.rows["bob"].teams == []


def _fire_days_in_window(trigger: CronScheduleTrigger, start: datetime, end: datetime) -> tuple[int, ...]:
    nxt: Final = trigger.get_next_fire_time(None, start)
    if nxt is None or nxt >= end:
        return ()
    return (nxt.day, *_fire_days_in_window(trigger, nxt + timedelta(microseconds=1), end))


@pytest.mark.parametrize(
    ("expression", "expected_days"),
    [
        ("0 1 * * 0", (20,)),
        ("0 1 * * 7", (20,)),
        ("0 1 * * 0,6", (20, 26)),
        ("0 1 * * 1-5", (21, 22, 23, 24, 25)),
        ("0 1 * * */2", (20, 22, 24, 26)),
        ("0 1 * * 1-5/2", (21, 23, 25)),
        ("0 1 * * 1/2", (21, 23, 25)),
        ("0 1 * * 7/2", (20,)),
        ("0 1 * * 7/1", (20,)),
        ("0 1 * * 5-7", (20, 25, 26)),
        ("0 1 * * mon-fri", (21, 22, 23, 24, 25)),
        ("0 1 * * fri-sun", (20, 25, 26)),
        ("0 1 * * sun-tue", (20, 21, 22)),
    ],
)
def test_cron_trigger_uses_standard_posix_weekday_numbering(expression: str, expected_days: tuple[int, ...]) -> None:
    trigger: Final = ldap_cron_trigger(expression)
    week_start: Final = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)  # Sunday
    week_end: Final = datetime(2026, 12, 27, 0, 0, tzinfo=timezone.utc)
    assert _fire_days_in_window(trigger, week_start, week_end) == expected_days


@pytest.mark.parametrize("expression", ["0 1 * * 8", "0 1 * * 5-1", "0 1 * * */0", "0 1 * * 1,,2", "0 1 * * foo"])
def test_cron_trigger_rejects_invalid_posix_weekdays(expression: str) -> None:
    with pytest.raises(ValueError, match="schedule"):
        LDAPSyncSettings(**{**SETTINGS.model_dump(), "schedule": expression})


DEPROVISIONING: Final = SETTINGS.model_copy(update={"disabled_user_filter": DISABLED_FILTER})


def _disabled_alice_prisma(monkeypatch: pytest.MonkeyPatch, *extra_users: LiteLLM_UserTable) -> _FakePrisma:
    import litellm
    from litellm.proxy import proxy_server

    prisma: Final = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", TEAM), *extra_users],
        teams=[_team(_member("alice"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob")],
        tokens=[
            {"token": "alice-personal-key", "user_id": "alice", "blocked": None, "metadata": {}},
            {"token": "alice-team-key", "user_id": "alice", "team_id": TEAM, "blocked": False, "metadata": {}},
            {"token": "bob-key", "user_id": "bob", "blocked": None, "metadata": {}},
        ],
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm, "store_audit_logs", True)
    return prisma


def _key_blocks(prisma: _FakePrisma) -> Mapping[object, object]:
    return {row["token"]: row["blocked"] for row in prisma.writer_db.litellm_verificationtoken.rows}


def _disabled_alice_connection(**options: int) -> Connection:
    alice: Final = entry(ALICE, mail=["Alice@Example.com"], objectClass=["person"])
    bob: Final = entry("uid=bob,ou=people,dc=example,dc=org", mail=["bob@example.com"], objectClass=["person"])
    return Connection(
        [group(TEAM, member=[ALICE, "uid=bob,ou=people,dc=example,dc=org"])],
        {ALICE: [alice], "uid=bob,ou=people,dc=example,dc=org": [bob]},
        disabled=[
            alice,
            entry("uid=gone,ou=people,dc=example,dc=org", mail=["gone@example.com"], objectClass=["person"]),
        ],
        **options,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_disabled_directory_account_is_deactivated_with_every_owned_key_blocked_and_audited(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING).run()
    users: Final = prisma.writer_db.litellm_usertable.rows
    assert users["alice"].model_dump().get("metadata") == {"scim_active": False}
    assert users["bob"].model_dump().get("metadata") is None
    assert set(users) == {"alice", "bob"}, "a disabled directory account with no LiteLLM user must not create one"
    assert _key_blocks(prisma) == {"alice-personal-key": True, "alice-team-key": True, "bob-key": None}
    audited: Final = [row for row in rust_auth_stores.audit_log.rows if row["table_name"] == "LiteLLM_UserTable"]
    assert [(row["object_id"], row["action"], row["changed_by"]) for row in audited] == [
        ("alice", "updated", "ldap_sync")
    ]
    assert json.loads(str(audited[0]["updated_values"])) == {"metadata": {"scim_active": False}}


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_deactivation_keeps_the_users_other_metadata(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    users: Final = prisma.writer_db.litellm_usertable.rows
    users["alice"] = users["alice"].model_copy(update={"metadata": {"department": "research"}})
    await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING).run()
    assert users["alice"].model_dump()["metadata"] == {"department": "research", "scim_active": False}


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_disabled_accounts_are_ignored_unless_a_disabled_user_filter_is_configured(
    monkeypatch: pytest.MonkeyPatch,
):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    connection: Final = _disabled_alice_connection()
    await job_for(prisma, connection, SETTINGS).run()
    assert prisma.writer_db.litellm_usertable.rows["alice"].model_dump().get("metadata") is None
    assert _key_blocks(prisma) == {"alice-personal-key": None, "alice-team-key": False, "bob-key": None}
    assert all(search_filter != DISABLED_FILTER for _, search_filter in connection.paged_searches)


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_dry_run_logs_the_disabled_user_without_deactivating_or_blocking_keys(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, rust_auth_stores: RustAuthStores
):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    with caplog.at_level("INFO", logger="LiteLLM Proxy"):
        await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING.model_copy(update={"dry_run": True})).run()
    assert prisma.writer_db.litellm_usertable.rows["alice"].model_dump().get("metadata") is None
    assert _key_blocks(prisma) == {"alice-personal-key": None, "alice-team-key": False, "bob-key": None}
    assert rust_auth_stores.audit_log.rows == []
    assert "LDAP sync dry_run deactivate user_id=alice" in caplog.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
@pytest.mark.parametrize("failure", [{"disabled_result_code": 4}, {"result_code": 50}, {"shared_result_code": 4}])
async def test_incomplete_directory_read_deactivates_nobody(
    monkeypatch: pytest.MonkeyPatch, failure: Mapping[str, int]
):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    await job_for(prisma, _disabled_alice_connection(**failure), DEPROVISIONING).run()
    assert prisma.writer_db.litellm_usertable.rows["alice"].model_dump().get("metadata") is None
    assert _key_blocks(prisma) == {"alice-personal-key": None, "alice-team-key": False, "bob-key": None}


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_user_whose_email_an_enabled_account_also_carries_stays_active(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    bob_dn: Final = "uid=bob,ou=people,dc=example,dc=org"
    rehired: Final = entry("uid=alice2,ou=people,dc=example,dc=org", mail=["alice@example.com"], objectClass=["person"])
    bob: Final = entry(bob_dn, mail=["bob@example.com"], objectClass=["person"])
    alice: Final = entry(ALICE, mail=["Alice@Example.com"], objectClass=["person"])
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, bob_dn])],
        {ALICE: [alice], bob_dn: [bob]},
        disabled=[alice, bob],
        enabled=[rehired],
    )
    await job_for(prisma, connection, DEPROVISIONING).run()
    users: Final = prisma.writer_db.litellm_usertable.rows
    assert users["alice"].model_dump().get("metadata") is None
    assert users["bob"].model_dump().get("metadata") == {"scim_active": False}
    assert _key_blocks(prisma) == {"alice-personal-key": None, "alice-team-key": False, "bob-key": True}
    assert [record.getMessage() for record in caplog.records if "left user_id=" in record.message] == [
        "LDAP sync left user_id=alice active: an account the disabled_user_filter does not select has the same mail"
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_disabled_users_past_the_per_run_limit_are_deactivated_on_the_next_run(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.common_utils import ldap_sync

    monkeypatch.setattr(ldap_sync, "DEACTIVATIONS_PER_RUN", 1)
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    bob_dn: Final = "uid=bob,ou=people,dc=example,dc=org"
    alice: Final = entry(ALICE, mail=["alice@example.com"], objectClass=["person"])
    bob: Final = entry(bob_dn, mail=["bob@example.com"], objectClass=["person"])
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, bob_dn])], {ALICE: [alice], bob_dn: [bob]}, disabled=[alice, bob]
    )
    users: Final = prisma.writer_db.litellm_usertable.rows
    await job_for(prisma, connection, DEPROVISIONING).run()
    assert [users[user_id].model_dump().get("metadata") for user_id in ("alice", "bob")] == [
        {"scim_active": False},
        None,
    ]
    await job_for(prisma, connection, DEPROVISIONING).run()
    assert [users[user_id].model_dump().get("metadata") for user_id in ("alice", "bob")] == [
        {"scim_active": False},
        {"scim_active": False},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_dry_run_lists_disabled_users_past_the_per_run_limit_on_the_next_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from litellm.proxy.common_utils import ldap_sync

    monkeypatch.setattr(ldap_sync, "DEACTIVATIONS_PER_RUN", 1)
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    bob_dn: Final = "uid=bob,ou=people,dc=example,dc=org"
    alice: Final = entry(ALICE, mail=["alice@example.com"], objectClass=["person"])
    bob: Final = entry(bob_dn, mail=["bob@example.com"], objectClass=["person"])
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, bob_dn])], {ALICE: [alice], bob_dn: [bob]}, disabled=[alice, bob]
    )
    job: Final = job_for(prisma, connection, DEPROVISIONING.model_copy(update={"dry_run": True}))
    disabled: Final = frozenset({"alice@example.com", "bob@example.com"})
    with caplog.at_level("INFO", logger="LiteLLM Proxy"):
        await job.deprovision_disabled(disabled, DEPROVISIONING, asyncio.get_running_loop().time() + 60)
        await job.deprovision_disabled(disabled, DEPROVISIONING, asyncio.get_running_loop().time() + 60)
    assert [record.getMessage() for record in caplog.records if "dry_run deactivate" in record.message] == [
        "LDAP sync dry_run deactivate user_id=alice",
        "LDAP sync dry_run deactivate user_id=bob",
    ]
    users: Final = prisma.writer_db.litellm_usertable.rows
    assert [users[user_id].model_dump().get("metadata") for user_id in ("alice", "bob")] == [None, None]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_user_skipped_for_a_shared_identity_does_not_keep_later_users_from_being_deactivated(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.proxy.common_utils import ldap_sync

    monkeypatch.setattr(ldap_sync, "DEACTIVATIONS_PER_RUN", 1)
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    bob_dn: Final = "uid=bob,ou=people,dc=example,dc=org"
    alice: Final = entry(ALICE, mail=["alice@example.com"], objectClass=["person"])
    bob: Final = entry(bob_dn, mail=["bob@example.com"], objectClass=["person"])
    rehired: Final = entry("uid=alice2,ou=people,dc=example,dc=org", mail=["alice@example.com"], objectClass=["person"])
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, bob_dn])],
        {ALICE: [alice], bob_dn: [bob]},
        disabled=[alice, bob],
        enabled=[rehired],
    )
    job: Final = job_for(prisma, connection, DEPROVISIONING)
    users: Final = prisma.writer_db.litellm_usertable.rows
    disabled: Final = frozenset({"alice@example.com", "bob@example.com"})
    await job.deprovision_disabled(disabled, DEPROVISIONING, asyncio.get_running_loop().time() + 60)
    assert [users[user_id].model_dump().get("metadata") for user_id in ("alice", "bob")] == [None, None]
    await job.deprovision_disabled(disabled, DEPROVISIONING, asyncio.get_running_loop().time() + 60)
    assert [users[user_id].model_dump().get("metadata") for user_id in ("alice", "bob")] == [
        None,
        {"scim_active": False},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_users_the_directory_answered_for_are_deactivated_when_a_later_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.proxy.common_utils import ldap_sync

    monkeypatch.setattr(ldap_sync, "SHARED_CHECK_BATCH", 1)
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    bob_dn: Final = "uid=bob,ou=people,dc=example,dc=org"
    alice: Final = entry(ALICE, mail=["alice@example.com"], objectClass=["person"])
    bob: Final = entry(bob_dn, mail=["bob@example.com"], objectClass=["person"])
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, bob_dn])],
        {ALICE: [alice], bob_dn: [bob]},
        disabled=[alice, bob],
        unanswered_identities=["bob@example.com"],
    )
    await job_for(prisma, connection, DEPROVISIONING).run()
    users: Final = prisma.writer_db.litellm_usertable.rows
    assert [users[user_id].model_dump().get("metadata") for user_id in ("alice", "bob")] == [
        {"scim_active": False},
        None,
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_user_the_directory_cannot_answer_for_does_not_keep_later_users_from_being_deactivated(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.proxy.common_utils import ldap_sync

    monkeypatch.setattr(ldap_sync, "DEACTIVATIONS_PER_RUN", 1)
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    bob_dn: Final = "uid=bob,ou=people,dc=example,dc=org"
    alice: Final = entry(ALICE, mail=["alice@example.com"], objectClass=["person"])
    bob: Final = entry(bob_dn, mail=["bob@example.com"], objectClass=["person"])
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, bob_dn])],
        {ALICE: [alice], bob_dn: [bob]},
        disabled=[alice, bob],
        unanswered_identities=["alice@example.com"],
    )
    job: Final = job_for(prisma, connection, DEPROVISIONING)
    users: Final = prisma.writer_db.litellm_usertable.rows
    disabled: Final = frozenset({"alice@example.com", "bob@example.com"})
    await job.deprovision_disabled(disabled, DEPROVISIONING, asyncio.get_running_loop().time() + 60)
    assert [users[user_id].model_dump().get("metadata") for user_id in ("alice", "bob")] == [None, None]
    await job.deprovision_disabled(disabled, DEPROVISIONING, asyncio.get_running_loop().time() + 60)
    assert [users[user_id].model_dump().get("metadata") for user_id in ("alice", "bob")] == [
        None,
        {"scim_active": False},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_unanswered_lookup_does_not_keep_the_rest_of_its_batch_from_being_deactivated(
    monkeypatch: pytest.MonkeyPatch,
):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    bob_dn: Final = "uid=bob,ou=people,dc=example,dc=org"
    alice: Final = entry(ALICE, mail=["alice@example.com"], objectClass=["person"])
    bob: Final = entry(bob_dn, mail=["bob@example.com"], objectClass=["person"])
    connection: Final = Connection(
        [group(TEAM, member=[ALICE, bob_dn])],
        {ALICE: [alice], bob_dn: [bob]},
        disabled=[alice, bob],
        unanswered_identities=["alice@example.com"],
    )
    await job_for(prisma, connection, DEPROVISIONING).run()
    users: Final = prisma.writer_db.litellm_usertable.rows
    assert [users[user_id].model_dump().get("metadata") for user_id in ("alice", "bob")] == [
        None,
        {"scim_active": False},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_slow_disabled_user_lookup_leaves_time_for_the_team_roster_sync(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _disabled_alice_prisma(monkeypatch, _user("carol", TEAM))
    prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles.append(_member("carol"))
    clock: Final = _SkippableLoopClock(monkeypatch)
    users: Final = prisma.writer_db.litellm_usertable
    find_users: Final = users.find_many
    lookups: Final[list[object]] = []

    async def first_lookup_takes_40_seconds(where: Mapping[str, object], **options: object) -> object:
        lookups.append(where)
        result: Final = await find_users(where, **options)
        if len(lookups) == 1:
            clock.skip(40)
        return result

    monkeypatch.setattr(users, "find_many", first_lookup_takes_40_seconds)
    await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING.model_copy(update={"max_run_seconds": 60})).run()
    roster: Final = prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles
    assert [member.user_id for member in roster] == ["alice", "bob"]
    assert users.rows["alice"].model_dump().get("metadata") is None, "the disabled users' half of the budget was spent"


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_failed_disabled_user_search_still_syncs_team_rosters(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _disabled_alice_prisma(monkeypatch, _user("carol", TEAM))
    prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles.append(_member("carol"))
    await job_for(prisma, _disabled_alice_connection(disabled_result_code=4), DEPROVISIONING).run()
    roster: Final = prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles
    assert [member.user_id for member in roster] == ["alice", "bob"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_two_litellm_users_matching_one_disabled_identity_both_stay_active(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _disabled_alice_prisma(
        monkeypatch, LiteLLM_UserTable(user_id="alice-duplicate", user_email="ALICE@example.com")
    )
    await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING).run()
    users: Final = prisma.writer_db.litellm_usertable.rows
    assert users["alice"].model_dump().get("metadata") is None
    assert users["alice-duplicate"].model_dump().get("metadata") is None
    assert _key_blocks(prisma)["alice-personal-key"] is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_already_deactivated_user_is_not_written_or_audited_again(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    job: Final = job_for(prisma, _disabled_alice_connection(), DEPROVISIONING, clock=lambda: FIXED_NOW)
    await job.run()
    writes_after_first_run: Final = prisma.ledger.statements.count("usertable.deactivate")
    await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING).run()
    assert prisma.ledger.statements.count("usertable.deactivate") == writes_after_first_run == 1
    assert len([row for row in rust_auth_stores.audit_log.rows if row["table_name"] == "LiteLLM_UserTable"]) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_key_block_interrupted_midway_is_finished_by_the_next_run(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    tokens: Final = prisma.writer_db.litellm_verificationtoken
    working_update: Final = tokens.update
    updates: Final[list[object]] = []  # mutable-ok: counts key updates so the second one can fail

    async def update_failing_on_second_key(where: Mapping[str, object], data: Mapping[str, object]) -> object:
        updates.append(where)
        if len(updates) == 2:
            raise ConnectionError("database connection reset")
        return await working_update(where, data)

    monkeypatch.setattr(tokens, "update", update_failing_on_second_key)
    await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING).run()
    assert list(_key_blocks(prisma).values()).count(True) == 1
    assert prisma.writer_db.litellm_usertable.rows["alice"].model_dump().get("metadata") is None

    await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING).run()
    assert _key_blocks(prisma) == {"alice-personal-key": True, "alice-team-key": True, "bob-key": None}
    assert prisma.writer_db.litellm_usertable.rows["alice"].model_dump().get("metadata") == {"scim_active": False}


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_metadata_saved_after_the_user_was_read_survives_deactivation(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _disabled_alice_prisma(monkeypatch)
    users: Final = prisma.writer_db.litellm_usertable
    tokens: Final = prisma.writer_db.litellm_verificationtoken
    working_update: Final = tokens.update

    async def update_while_an_admin_edits_alice(where: Mapping[str, object], data: Mapping[str, object]) -> object:
        users.rows["alice"] = users.rows["alice"].model_copy(update={"metadata": {"department": "research"}})
        return await working_update(where, data)

    monkeypatch.setattr(tokens, "update", update_while_an_admin_edits_alice)
    await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING).run()
    assert users.rows["alice"].model_dump()["metadata"] == {"department": "research", "scim_active": False}


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_failed_disabled_user_lookup_still_syncs_team_rosters(monkeypatch: pytest.MonkeyPatch):
    prisma: Final = _disabled_alice_prisma(monkeypatch, _user("carol", TEAM))
    prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles.append(_member("carol"))
    users: Final = prisma.writer_db.litellm_usertable
    working_find_many: Final = users.find_many
    lookups: Final[list[object]] = []  # mutable-ok: counts user lookups so only the first one fails

    async def find_many_failing_once(where: Mapping[str, object], **options: object) -> object:
        lookups.append(where)
        if len(lookups) == 1:
            raise ConnectionError("database connection reset")
        return await working_find_many(where, **options)

    monkeypatch.setattr(users, "find_many", find_many_failing_once)
    await job_for(prisma, _disabled_alice_connection(), DEPROVISIONING).run()
    roster: Final = prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles
    assert [member.user_id for member in roster] == ["alice", "bob"]
    assert users.rows["alice"].model_dump().get("metadata") is None
