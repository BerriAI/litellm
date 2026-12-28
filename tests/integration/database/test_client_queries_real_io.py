import asyncio
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Final

import psycopg
import pytest
from psycopg import sql
from pydantic import BaseModel

from litellm.proxy.utils import hash_token_if_needed
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.transactions import ForeignKeyViolation, QueryFailure, UniqueViolation
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.auth_accounts import refused_writes
from tests.integration._support.client import eventually
from tests.integration._support.database import private_schema, read_rows, write_rows
from tests.integration._support.database_relay import dropped_connection_relay, plaintext_database_url
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "lifecycle", "connection", "capacity"),
    [
        ("57P01", True, False, False),
        ("57P02", True, False, False),
        ("57P05", True, False, False),
        ("57P03", True, True, False),
        ("53300", False, True, True),
    ],
)
async def test_database_outages_distinguish_a_lost_session_from_a_refused_connection(
    writer: str, state: str, lifecycle: bool, connection: bool, capacity: bool
) -> None:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, db_write_never_sent
    from litellm.repositories.rows import ConfigRowsRepository

    name: Final = uuid.uuid4().hex
    condition: Final = sql.SQL("NEW.param_name = {}").format(sql.Literal(name))
    async with connected_proxy_database(writer) as client:
        settings: Final = ConfigRowsRepository(client)
        with refused_writes("LiteLLM_Config", condition, sqlstate=state), pytest.raises(QueryFailure) as failure:
            await settings.insert(name, "1")
        error: Final = failure.value
        assert error.sqlstate == state
        assert PrismaDBExceptionHandler.is_database_service_unavailable_error(error)
        assert not PrismaDBExceptionHandler.is_permanent_database_fault(error)
        assert PrismaDBExceptionHandler.is_database_lifecycle_error(error) is lifecycle
        assert PrismaDBExceptionHandler.is_database_connection_error(error) is connection
        assert PrismaDBExceptionHandler.is_database_capacity_error(error) is capacity
        assert db_write_never_sent(error) is connection
        assert await settings.record_by_param_name(name, use_writer=True) is None


@pytest.mark.asyncio
async def test_a_writer_checkout_timeout_is_a_capacity_failure_before_any_write(writer: str) -> None:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, db_write_never_sent
    from litellm.repositories import transactions
    from litellm.repositories.rows import ConfigRowsRepository

    committed, waiting = uuid.uuid4().hex, uuid.uuid4().hex
    async with connected_proxy_database(writer, writer_connections=1) as client:
        async with transactions.transaction(client, timeout_ms=30000) as active:
            await ConfigRowsRepository(active).insert(committed, "1")
            with pytest.raises(QueryFailure) as failure:
                async with transactions.transaction(client, max_wait_ms=100) as blocked:
                    await ConfigRowsRepository(blocked).insert(waiting, "2")

        settings: Final = ConfigRowsRepository(client)
        assert await settings.record_by_param_name(committed, use_writer=True) is not None
        assert await settings.record_by_param_name(waiting, use_writer=True) is None
        assert db_write_never_sent(failure.value)
        assert not PrismaDBExceptionHandler.is_database_transport_error(failure.value)
        assert PrismaDBExceptionHandler.is_database_service_unavailable_error(failure.value)
        assert PrismaDBExceptionHandler.is_database_capacity_error(failure.value)
        assert PrismaDBExceptionHandler.database_unavailable_message(
            failure.value
        ) == PrismaDBExceptionHandler.database_unavailable_message(TimeoutError())
        assert (await settings.insert(waiting, "2")).param_value == 2
        with pytest.raises(UniqueViolation) as duplicate:
            await settings.insert(waiting, "3")
        assert not PrismaDBExceptionHandler.is_database_capacity_error(duplicate.value)


@pytest.mark.asyncio
async def test_cancelling_a_blocked_query_rolls_back_the_whole_transaction_and_releases_the_writer(writer: str) -> None:
    from litellm.repositories import transactions
    from litellm.repositories.rows import ConfigRowsRepository

    first, blocked = uuid.uuid4().hex, uuid.uuid4().hex
    async with connected_proxy_database(writer, writer_connections=1) as client:
        settings: Final = ConfigRowsRepository(client)
        await settings.insert(blocked, "1")

        async def change_both() -> None:
            async with transactions.transaction(client, timeout_ms=30000) as tx:
                changes: Final = ConfigRowsRepository(tx)
                await changes.insert(first, "2")
                await changes.update_rows_param_value_by_param_name(blocked, "3")

        with psycopg.connect(writer) as holder:
            holder.execute('SELECT 1 FROM "LiteLLM_Config" WHERE param_name = %s FOR UPDATE', (blocked,))

            def waiting_for_row() -> bool:
                return bool(
                    read_rows(
                        "SELECT 1 FROM pg_stat_activity WHERE %s::integer = ANY(pg_blocking_pids(pid))",
                        (str(holder.info.backend_pid),),
                        database_url=writer,
                    )
                )

            task: Final = asyncio.create_task(change_both())
            try:
                await asyncio.to_thread(eventually, waiting_for_row, bool)
            finally:
                task.cancel()
                holder.rollback()
                await asyncio.gather(task, return_exceptions=True)
            assert task.cancelled()

        assert await settings.record_by_param_name(first, use_writer=True) is None
        original: Final = await settings.record_by_param_name(blocked, use_writer=True)
        assert original is not None and original.param_value == 1
        with pytest.raises(UniqueViolation) as failure:
            await settings.insert(blocked, "4")
        assert failure.value.sqlstate == "23505"
        assert failure.value.constraint


@pytest.mark.asyncio
async def test_conflicting_key_inserts_keep_one_budget_and_do_not_overwrite_the_winner(writer: str) -> None:
    owner, budget, alias = (uuid.uuid4().hex for _ in range(3))
    token: Final = "-".join(("sk", uuid.uuid4().hex))
    now: Final = datetime.now(timezone.utc)
    write_rows(
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id,created_by,updated_by) VALUES (%s,%s,%s)',
        (budget, owner, owner),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        values: Final = {
            "token": token,
            "user_id": owner,
            "budget_id": budget,
            "budget_reset_at": now - timedelta(days=1),
            "budget_duration": "1d",
            "expires": now + timedelta(days=1),
        }
        first, second = await asyncio.gather(
            client.insert_data({**values, "key_alias": alias}, "key"),
            client.insert_data({**values, "key_alias": alias + "2"}, "key"),
        )
        assert first.key_alias == second.key_alias and first.key_alias in (alias, alias + "2")
        assert first.litellm_budget_table.budget_id == second.litellm_budget_table.budget_id == budget
        assert first.token == hash_token_if_needed(token)
        due: Final = await client.get_data(table_name="key", query_type="find_all", expires=now, reset_at=now)
        assert [key.token for key in due if key.user_id == owner] == [first.token]
        assert await client.get_data(table_name="key", query_type="find_all", token=[]) == []
        (found,) = await client.get_data(table_name="key", query_type="find_all", token=[token])
        assert found.litellm_budget_table.budget_id == budget
        updated: Final = await client.update_data(token=token, data={"spend": 2.75})
        assert updated["data"]["spend"] == 2.75
        assert updated["data"]["settings_updated_at"] is not None
        assert await client.delete_data(tokens=[token], user_id=uuid.uuid4().hex) == {"deleted_keys": 0}
        assert await client.delete_data(tokens=[token, first.token], user_id=owner) == {"deleted_keys": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", (False, True))
@pytest.mark.parametrize("kind", ("key", "team"))
async def test_an_invalid_model_list_preserves_key_and_team_rows(writer: str, kind: str, existing: bool) -> None:
    from prisma.errors import MissingRequiredValueError

    owner: Final = uuid.uuid4().hex
    key: Final = kind == "key"
    identity: Final = {"token": owner} if key else {"team_id": owner}
    initial: Final = {"spend": 2.0, "models": ["first"]}
    invalid: Final = {"spend": 4.0, "models": [None]}
    async with connected_proxy_database(writer) as client:
        if existing:
            await client.insert_data({**identity, **initial}, "key" if key else "team")
        if not existing:
            with pytest.raises(MissingRequiredValueError):
                await client.insert_data({**identity, **invalid}, "key" if key else "team")
        elif key:
            with pytest.raises(MissingRequiredValueError):
                await client.update_data(token=client.hash_token(owner), data=invalid)
        else:
            with pytest.raises(MissingRequiredValueError):
                await client.update_data(team_id=owner, data={**identity, **invalid})
        rows: Final = (
            read_rows(
                'SELECT spend, models FROM "LiteLLM_VerificationToken" WHERE token = %s',
                (client.hash_token(owner),),
                database_url=writer,
            )
            if key
            else read_rows(
                'SELECT spend, models FROM "LiteLLM_TeamTable" WHERE team_id = %s', (owner,), database_url=writer
            )
        )
    assert rows == ([initial] if existing else [])


@pytest.mark.asyncio
async def test_update_data_key_branch_stamps_settings_updated_at(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    original: Final = datetime(2017, 1, 1, tzinfo=timezone.utc)
    async with connected_proxy_database(writer) as client:
        await client.insert_data({"token": owner, "models": ["old"], "settings_updated_at": original}, "key")
        token: Final = client.hash_token(owner)
        before: Final = datetime.now(timezone.utc)
        result: Final = await client.update_data(token=token, data={"models": ["second", "first"]})
        after: Final = datetime.now(timezone.utc)

    updated: Final = result["data"]["settings_updated_at"]
    assert result["data"]["models"] == ["second", "first"]
    assert isinstance(updated, datetime) and updated.utcoffset() == timedelta(0)
    assert before.replace(microsecond=before.microsecond // 1000 * 1000) <= updated <= after
    with psycopg.connect(writer) as observer:
        assert observer.execute(
            'SELECT models, settings_updated_at FROM "LiteLLM_VerificationToken" WHERE token = %s', (token,)
        ).fetchall() == [(["second", "first"], updated.replace(tzinfo=None))]


@pytest.mark.asyncio
async def test_key_expiry_and_team_window_overrides_keep_the_requested_instant(writer: str) -> None:
    identity: Final = uuid.uuid4().hex
    instant: Final = "2020-01-01T05:00:00.123678+05:00"
    expected: Final = datetime(2020, 1, 1, 0, 0, 0, 124000, tzinfo=timezone.utc)
    async with connected_proxy_database(writer) as client:
        key: Final = await client.insert_data({"token": identity, "expires": instant}, "key")
        await client.insert_data({"team_id": identity}, "team")
        result: Final = await client.update_data(
            team_id=identity,
            data={"team_id": identity},
            update_key_values={"budget_reset_at": instant, "max_parallel_requests": 2.75},
        )
    assert key.expires == result["data"].budget_reset_at == expected
    assert result["data"].max_parallel_requests == 2


@pytest.mark.asyncio
async def test_an_empty_team_override_does_not_refresh_the_update_time(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    timestamp: Final = datetime(2017, 1, 1, tzinfo=timezone.utc)
    async with connected_proxy_database(writer) as client:
        await client.insert_data({"team_id": owner, "updated_at": timestamp, "team_alias": "first"}, "team")
        result: Final = await client.update_data(
            team_id=owner, data={"team_id": owner, "team_alias": "next"}, update_key_values={}
        )
    assert result["data"].team_alias == "first"
    assert result["data"].updated_at == timestamp


@pytest.mark.asyncio
async def test_an_invalid_team_override_prevents_the_create_even_without_a_conflict(writer: str) -> None:
    from prisma.errors import MissingRequiredValueError

    owner: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        with pytest.raises(MissingRequiredValueError):
            await client.update_data(team_id=owner, data={"team_id": owner}, update_key_values={"models": [None]})
    assert read_rows('SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (owner,), database_url=writer) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", (True, False))
async def test_missing_team_model_preserves_the_foreign_key_failure_and_the_original_row(
    writer: str, existing: bool
) -> None:
    owner: Final = uuid.uuid4().hex
    start: Final = {"team_id": owner, "spend": 7.0}
    invalid: Final = {"team_id": owner, "spend": 8.0, "model_id": -1}
    async with connected_proxy_database(writer) as client:
        if existing:
            await client.insert_data(start, "team")
        write: Final = (
            client.update_data(team_id=owner, data=invalid) if existing else client.insert_data(invalid, "team")
        )
        with pytest.raises(ForeignKeyViolation) as failure:
            await write
    assert (failure.value.sqlstate, failure.value.constraint) == ("23503", "LiteLLM_TeamTable_model_id_fkey")
    assert read_rows(
        'SELECT team_id, spend FROM "LiteLLM_TeamTable" WHERE team_id = %s', (owner,), database_url=writer
    ) == ([start] if existing else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", (True, False))
async def test_a_team_upsert_cannot_change_an_unrelated_owner(writer: str, existing: bool) -> None:
    from prisma.errors import DataError

    owner, other = uuid.uuid4().hex, uuid.uuid4().hex
    start: Final = {"team_id": owner, "spend": 7.0}
    conflicting: Final = {"team_id": other, "spend": 10.0}
    async with connected_proxy_database(writer) as client:
        if existing:
            await client.insert_data(start, "team")
        with pytest.raises(DataError):
            await client.update_data(
                team_id=owner,
                data=start if existing else conflicting,
                update_key_values=conflicting if existing else {},
            )
    assert read_rows(
        'SELECT team_id, spend FROM "LiteLLM_TeamTable" WHERE team_id IN (%s, %s)', (owner, other), database_url=writer
    ) == ([start] if existing else [])


@pytest.mark.asyncio
async def test_custom_user_updates_apply_to_the_existing_row_only(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    create: Final = {
        "user_id": owner,
        "user_alias": "before",
        "spend": 8.5,
        "max_budget": 9.5,
        "max_parallel_requests": 7,
        "tpm_limit": 12,
        "rpm_limit": 3,
        "teams": ["a"],
        "models": ["first"],
    }
    changes: Final = {
        "user_alias": {"set": None},
        "spend": {"increment": 0.25},
        "max_budget": {"decrement": 1.5},
        "rollover_max_budget": {"set": 5.25},
        "rollover_credit": {"increment": 1},
        "max_parallel_requests": {"divide": 2},
        "tpm_limit": {"increment": 3},
        "rpm_limit": {"multiply": 5},
        "teams": {"push": ["b", "a"]},
        "models": {"set": ["second"]},
        "policies": {"push": "policy"},
        "allowed_cache_controls": {"push": "control"},
    }
    async with connected_proxy_database(writer) as client:
        first: Final = await client.update_data(table_name="user", data=create, update_key_values_custom_query=changes)
        assert first["data"].spend == 8.5 and first["data"].teams == ["a"]
        updated: Final = await client.update_data(
            table_name="user", data=create, update_key_values_custom_query=changes
        )
        user: Final = updated["data"]
        assert user.user_alias is None
        assert (user.spend, user.max_budget, user.rollover_max_budget, user.rollover_credit) == (8.75, 8, 5.25, None)
        assert (user.max_parallel_requests, user.tpm_limit, user.rpm_limit) == (3, 15, 15)
        assert user.teams == ["a", "b", "a"] and user.models == ["second"]
        assert user.policies == ["policy"] and user.allowed_cache_controls == ["control"]
        await client.update_data(
            table_name="user",
            data=create,
            update_key_values={"user_alias": "preferred"},
            update_key_values_custom_query={"spend": {"increment": 1}},
        )
    assert read_rows(
        'SELECT spend, user_alias, teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer
    ) == [{"spend": 8.75, "user_alias": "preferred", "teams": ["a", "b", "a"]}]


@pytest.mark.asyncio
async def test_concurrent_user_increments_and_appends_preserve_each_change(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    values: Final = {"user_id": owner, "spend": 2.5, "teams": []}
    members: Final = tuple(uuid.uuid4().hex for _ in range(6))
    async with connected_proxy_database(writer) as client:
        await client.update_data(table_name="user", data=values)
        changes: Final = await asyncio.gather(
            *(
                client.update_data(
                    user_id=owner,
                    data=values,
                    update_key_values_custom_query={"spend": {"increment": 0.25}, "teams": {"push": member}},
                )
                for member in members
            )
        )
    assert sorted(change["data"].spend for change in changes) == [2.75, 3, 3.25, 3.5, 3.75, 4]
    (row,) = read_rows('SELECT spend, teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer)
    assert row["spend"] == 4 and isinstance(row["teams"], list) and sorted(row["teams"]) == sorted(members)


@pytest.mark.asyncio
async def test_a_lost_create_reply_cannot_turn_a_new_user_into_a_duplicate(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    with dropped_connection_relay(plaintext_database_url(writer), b"COMMIT\x00", on_reply=True) as (relay, url):
        async with connected_proxy_database(url) as client:
            relay.arm_once()
            with pytest.raises(QueryFailure) as lost:
                await client.insert_data({"user_id": owner}, "user", allow_existing_user=False)
            assert relay.dropped.is_set() and not lost.value.requeue_safe
    assert read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer) == [
        {"user_id": owner}
    ]


@pytest.mark.asyncio
async def test_a_lost_key_delete_reply_cannot_report_zero_deleted(writer: str) -> None:
    token: Final = "-".join(("sk", uuid.uuid4().hex))
    with dropped_connection_relay(plaintext_database_url(writer), b"COMMIT\x00", on_reply=True) as (relay, url):
        async with connected_proxy_database(url) as client:
            key: Final = await client.insert_data({"token": token}, "key")
            relay.arm_once()
            with pytest.raises(QueryFailure) as lost:
                await client.delete_data(tokens=[token])
            assert relay.dropped.is_set() and not lost.value.requeue_safe
    assert (
        read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE token = %s', (key.token,), database_url=writer)
        == []
    )


@pytest.mark.asyncio
async def test_a_lost_user_commit_reply_does_not_repeat_the_increment(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    values: Final = {"user_id": owner, "spend": 1.5, "teams": ["first"]}
    with dropped_connection_relay(plaintext_database_url(writer), b"COMMIT\x00", on_reply=True) as (relay, url):
        async with connected_proxy_database(url) as client:
            await client.update_data(user_id=owner, data=values)
            relay.arm_once()
            with pytest.raises(QueryFailure) as lost:
                await client.update_data(
                    user_id=owner,
                    data=values,
                    update_key_values_custom_query={"spend": {"increment": 0.5}, "teams": {"push": "added"}},
                )
            assert relay.dropped.is_set() and not lost.value.requeue_safe
    assert read_rows(
        'SELECT spend, teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer
    ) == [{"spend": 2, "teams": ["first", "added"]}]


@pytest.mark.asyncio
async def test_rejected_input_reports_one_failure_per_write(writer: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    from prisma.errors import DataError, FieldNotFoundError, MissingRequiredValueError

    owner: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        await client.insert_data({"token": owner, "spend": 2.0}, "key")
        alerts: Final = AsyncMock()
        monkeypatch.setattr(client.proxy_logging_obj, "failure_handler", alerts)
        with pytest.raises(DataError):
            await client.update_data(token=client.hash_token(owner), data={"spend": "1.5"})
        with pytest.raises(FieldNotFoundError):
            await client.insert_data({"user_id": owner, "spend": "1.5"}, "user")
        with pytest.raises(MissingRequiredValueError):
            await client.insert_data({"team_id": owner, "models": [None]}, "team")
        assert tuple(report.kwargs["call_type"] for report in alerts.call_args_list) == (
            "update_data",
            "insert_data",
            "insert_data",
        )
        assert read_rows(
            'SELECT spend FROM "LiteLLM_VerificationToken" WHERE token = %s',
            (client.hash_token(owner),),
            database_url=writer,
        ) == [{"spend": 2}]


@pytest.mark.asyncio
async def test_a_rolled_back_user_increment_retries_once(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    values: Final = {"user_id": owner, "spend": 1.5}
    async with connected_proxy_database(writer) as client:
        await client.update_data(user_id=owner, data=values)
        write_rows("CREATE SEQUENCE user_update_attempts", ())
        try:
            condition: Final = sql.SQL("NEW.user_id = {} AND nextval('user_update_attempts') = 1").format(
                sql.Literal(owner)
            )
            with refused_writes("LiteLLM_UserTable", condition, at_commit=True, sqlstate="40001"):
                updated: Final = await client.update_data(
                    user_id=owner, data=values, update_key_values_custom_query={"spend": {"increment": 0.5}}
                )
            assert read_rows("SELECT last_value FROM user_update_attempts", ()) == [{"last_value": 2}]
            assert updated["data"].spend == 2
        finally:
            write_rows("DROP SEQUENCE user_update_attempts", ())
    assert read_rows('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer) == [
        {"spend": 2}
    ]


@pytest.mark.asyncio
async def test_empty_user_updates_leave_the_row_untouched_but_identity_assignments_refresh_it(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    initial: Final = datetime(2018, 1, 1, tzinfo=timezone.utc)
    async with connected_proxy_database(writer) as client:
        await client.update_data(
            user_id=owner, data={"user_id": owner, "updated_at": initial, "user_alias": "saved"}, update_key_values={}
        )
        create: Final = {"user_id": owner, "user_alias": "different"}
        explicit: Final = await client.update_data(
            user_id=owner, data=create, update_key_values={}, update_key_values_custom_query={"spend": {"increment": 1}}
        )
        custom: Final = await client.update_data(user_id=owner, data=create, update_key_values_custom_query={})
        for result in (explicit, custom):
            user: Final = result["data"]
            assert (user.user_alias, user.spend, user.updated_at) == ("saved", 0, initial)
        refreshed: Final = await client.update_data(user_id=owner, data=create, update_key_values={"user_id": owner})
        assert refreshed["data"].updated_at != initial and refreshed["data"].user_alias == "saved"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("strict", "create", "update", "override"))
async def test_bad_team_lists_cannot_create_or_partially_update_a_user(writer: str, mode: str) -> None:
    from prisma.errors import MissingRequiredValueError

    owner: Final = uuid.uuid4().hex
    existing: Final = mode in ("update", "override")
    initial: Final = {"user_id": owner, "teams": ["first"], "user_alias": "before"}
    invalid: Final = {"teams": [None], "user_alias": "after"}
    async with connected_proxy_database(writer) as client:
        if existing:
            await client.update_data(user_id=owner, data=initial)
        if mode == "strict":
            with pytest.raises(MissingRequiredValueError):
                await client.insert_data({"user_id": owner, **invalid}, "user", allow_existing_user=False)
        else:
            create: Final = initial if mode == "override" else {"user_id": owner, **invalid}
            with pytest.raises(MissingRequiredValueError):
                await client.update_data(
                    user_id=owner, data=create, update_key_values=invalid if mode == "override" else None
                )
    assert read_rows(
        'SELECT user_id, teams, user_alias FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer
    ) == ([initial] if existing else [])


@pytest.mark.asyncio
async def test_user_inserts_and_overrides_keep_time_offsets_and_json_values(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    values: Final = {"max_parallel_requests": 2.75, "budget_reset_at": "2020-01-01T04:00:00+04:00"}
    async with connected_proxy_database(writer) as client:
        created: Final = await client.insert_data({"user_id": owner, **values}, "user", allow_existing_user=False)
        result: Final = await client.update_data(
            user_id=owner,
            data={"user_id": owner},
            update_key_values={"budget_reset_at": "2020-01-01T01:00:00-01:00", "metadata": {"set": 1}},
        )
    assert created.max_parallel_requests == 2
    assert created.budget_reset_at == datetime(2020, 1, 1, tzinfo=timezone.utc)
    assert result["data"].budget_reset_at == datetime(2020, 1, 1, 2, tzinfo=timezone.utc)
    assert result["data"].metadata == {"set": 1}


@pytest.mark.asyncio
async def test_user_upsert_requires_an_identifier_in_the_create_record(writer: str) -> None:
    from prisma.errors import MissingRequiredValueError

    owner: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        with pytest.raises(MissingRequiredValueError):
            await client.update_data(user_id=owner, data={"spend": 3.0})
    assert read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer) == []


@pytest.mark.asyncio
async def test_user_timestamp_strings_round_at_the_column_but_datetimes_use_client_precision(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    values: Final = {
        "user_id": owner,
        "budget_reset_at": "2020-01-01T01:00:00.999500+01:00",
        "created_at": datetime(2020, 1, 1, 0, 0, 0, 999500, tzinfo=timezone.utc),
        "tpm_limit": "-00000000000000000000009",
    }
    async with connected_proxy_database(writer) as client:
        row: Final = await client.insert_data(values, "user", allow_existing_user=False)
    assert row.budget_reset_at == datetime(2020, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
    assert row.created_at == datetime(2020, 1, 1, 0, 0, 0, 999000, tzinfo=timezone.utc)
    assert row.tpm_limit == -9


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    (
        {"max_parallel_requests": 2**31},
        {"budget_reset_at": "2020-01-01 12:00:00Z"},
        {"spend": 10**25},
        {"metadata": "NaN"},
    ),
)
async def test_bad_user_insert_values_leave_no_record(writer: str, invalid: dict[str, object]) -> None:
    from prisma.errors import DataError

    owner: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        with pytest.raises(DataError):
            await client.insert_data({"user_id": owner, **invalid}, "user", allow_existing_user=False)
    assert read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", (True, False))
async def test_a_user_upsert_cannot_write_under_a_different_identifier(writer: str, existing: bool) -> None:
    from prisma.errors import DataError

    owner, other = uuid.uuid4().hex, uuid.uuid4().hex
    initial: Final = {"user_id": owner, "spend": 7.0}
    conflict: Final = {"user_id": other, "spend": 10.0}
    async with connected_proxy_database(writer) as client:
        if existing:
            await client.update_data(user_id=owner, data=initial)
        with pytest.raises(DataError):
            await client.update_data(
                user_id=owner, data=initial if existing else conflict, update_key_values=conflict if existing else {}
            )
    assert read_rows(
        'SELECT user_id, spend FROM "LiteLLM_UserTable" WHERE user_id IN (%s, %s)', (owner, other), database_url=writer
    ) == ([initial] if existing else [])


@pytest.mark.asyncio
async def test_custom_assignments_keep_int_bigint_and_timestamp_conversions_distinct(writer: str) -> None:
    owner: Final = uuid.uuid4().hex
    create: Final = {"user_id": owner, "max_parallel_requests": 7, "tpm_limit": 3}
    async with connected_proxy_database(writer) as client:
        await client.update_data(user_id=owner, data=create)
        result: Final = await client.update_data(
            user_id=owner,
            data=create,
            update_key_values_custom_query={
                "max_parallel_requests": {"multiply": -1.75},
                "tpm_limit": {"increment": "+12"},
                "budget_reset_at": {"set": "2020-01-01T04:00:00+04:00"},
            },
        )
    user: Final = result["data"]
    assert (user.max_parallel_requests, user.tpm_limit) == (-7, 15)
    assert user.budget_reset_at == datetime(2020, 1, 1, tzinfo=timezone.utc)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    (
        {"teams": [None]},
        {"teams": [3]},
        {"user_alias": 12},
        {"tpm_limit": 3.0},
        {"budget_reset_at": "2020-01-01"},
        {"spend": {"divide": 0}},
    ),
)
async def test_invalid_custom_user_values_never_commit_other_fields(writer: str, bad: dict[str, object]) -> None:
    from prisma.errors import DataError

    owner: Final = uuid.uuid4().hex
    values: Final = {"user_id": owner, "spend": 1.5, "teams": ["first"]}
    async with connected_proxy_database(writer) as client:
        await client.update_data(user_id=owner, data=values)
        with pytest.raises(DataError):
            await client.update_data(
                user_id=owner,
                data=values,
                update_key_values_custom_query={"user_email": "changed@example.invalid", **bad},
            )
    assert read_rows(
        'SELECT spend, user_email, teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer
    ) == [{"spend": 1.5, "user_email": None, "teams": ["first"]}]


@pytest.mark.asyncio
async def test_a_malformed_custom_json_update_cannot_change_the_user(writer: str) -> None:
    from prisma.errors import DataError

    owner: Final = uuid.uuid4().hex
    values: Final = {"user_id": owner, "spend": 1.5}
    async with connected_proxy_database(writer) as client:
        await client.update_data(table_name="user", data=values)
        with pytest.raises(DataError):
            await client.update_data(
                table_name="user",
                data=values,
                update_key_values_custom_query={"spend": 9, "metadata": {"set": {"value": "wrong"}}},
            )
    assert read_rows(
        'SELECT spend, metadata FROM "LiteLLM_UserTable" WHERE user_id = %s', (owner,), database_url=writer
    ) == [{"spend": 1.5, "metadata": {}}]


@pytest.mark.asyncio
async def test_user_upsert_and_spend_listing_preserve_missing_aliases_and_null_reset_dates(writer: str) -> None:
    owner, other, external = (uuid.uuid4().hex for _ in range(3))
    email: Final = owner + "@example.invalid"
    async with connected_proxy_database(writer) as client:
        user: Final = {
            "user_id": owner,
            "user_email": email,
            "sso_user_id": external,
            "spend": 13.75,
            "budget_duration": "2d",
        }
        await client.update_data(data=user, table_name="user")
        changed: Final = await client.update_data(
            data={**user, "user_email": "other@example.invalid"}, table_name="user", update_key_values={"spend": 11.0}
        )
        assert changed["data"].user_email == email and changed["data"].spend == 11
        await client.update_data(user_id=other, data={"user_id": other, "spend": 1.5})
        now: Final = datetime.now(timezone.utc)
        due: Final = await client.get_data(table_name="user", query_type="find_all", reset_at=now)
        assert {row.user_id for row in due} & {owner, other} == {owner}
        (page,) = await client.get_data(table_name="user", query_type="find_all", limit=1, offset=0)
        assert (page["user_id"], page["key_aliases"]) == (owner, [None])
        by_external: Final = await client.get_data(table_name="user", key_val={"sso_user_id": external})
        assert by_external.user_id == owner and by_external.organization_memberships == []
        (by_email,) = await client.get_data(table_name="user", query_type="find_all", key_val={"user_email": email})
        assert by_email.user_id == owner
        (both,) = await client.get_data(
            table_name="user", query_type="find_all", key_val={"user_id": owner, "user_email": email}
        )
        assert both.user_id == owner
        assert (
            await client.get_data(
                table_name="user", query_type="find_all", key_val={"user_id": other, "user_email": email}
            )
            == []
        )
        assert (await client.get_generic_data(key="user_email", value=email, table_name="users")).user_id == owner


class _BudgetBatchItem(BaseModel, frozen=True):
    budget_id: str
    created_by: str
    updated_by: str
    budget_reset_at: str
    allowed_models: tuple[str | int, ...]


class _EndUserBatchItem(BaseModel, frozen=True):
    user_id: str
    blocked: bool | str


@pytest.mark.asyncio
async def test_invalid_model_in_a_budget_batch_rolls_back_earlier_writes(writer: str) -> None:
    from prisma.errors import DataError

    first: Final = _BudgetBatchItem(
        budget_id=uuid.uuid4().hex,
        created_by="owner",
        updated_by="owner",
        budget_reset_at="2020-01-01T04:00:00.654789+04:00",
        allowed_models=("one",),
    )
    last: Final = first.model_copy(update={"budget_id": uuid.uuid4().hex, "allowed_models": (7,)})
    async with connected_proxy_database(writer) as client:
        with pytest.raises(DataError):
            await client.update_data(query_type="update_many", table_name="budget", data_list=[first, last])
        assert not read_rows(
            'SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id IN (%s, %s)',
            (first.budget_id, last.budget_id),
            database_url=writer,
        )
        await client.update_data(query_type="update_many", table_name="budget", data_list=[first])
    assert read_rows(
        'SELECT to_jsonb(budget_reset_at) AS reset_at, allowed_models FROM "LiteLLM_BudgetTable" WHERE budget_id = %s',
        (first.budget_id,),
        database_url=writer,
    ) == [{"reset_at": "2020-01-01T00:00:00.655", "allowed_models": ["one"]}]


@pytest.mark.asyncio
async def test_an_invalid_end_user_flag_cannot_commit_an_earlier_unblock(writer: str) -> None:
    from prisma.errors import FieldNotFoundError

    owner: Final = _EndUserBatchItem(user_id=uuid.uuid4().hex, blocked=True)
    other: Final = _EndUserBatchItem(user_id=uuid.uuid4().hex, blocked="false")
    async with connected_proxy_database(writer) as client:
        await client.update_data(query_type="update_many", table_name="enduser", data_list=[owner])
        with pytest.raises(FieldNotFoundError):
            await client.update_data(
                query_type="update_many",
                table_name="enduser",
                data_list=[owner.model_copy(update={"blocked": False}), other],
            )
    assert read_rows(
        'SELECT user_id, blocked FROM "LiteLLM_EndUserTable" WHERE user_id IN (%s, %s)',
        (owner.user_id, other.user_id),
        database_url=writer,
    ) == [owner.model_dump()]


@pytest.mark.asyncio
async def test_a_notification_with_a_missing_model_is_rejected_before_it_is_visible(writer: str) -> None:
    from prisma.errors import MissingRequiredValueError

    request: Final = uuid.uuid4().hex
    note: Final = {"request_id": request, "user_id": request, "status": "pending", "justification": "access"}
    async with connected_proxy_database(writer) as client:
        with pytest.raises(MissingRequiredValueError):
            await client.insert_data({**note, "models": [None]}, "user_notification")
        assert not read_rows(
            'SELECT request_id FROM "LiteLLM_UserNotifications" WHERE request_id = %s', (request,), database_url=writer
        )
        kept: Final = await client.insert_data({**note, "models": ["one"]}, "user_notification")
    assert kept.models == ["one"]


@pytest.mark.asyncio
async def test_spend_inserts_preserve_the_instant_and_validate_a_duplicate_request(writer: str) -> None:
    from prisma.errors import MissingRequiredValueError

    request: Final = uuid.uuid4().hex
    common: Final = {"request_id": request, "call_type": "completion", "endTime": "2020-01-01T01:00:00Z"}
    async with connected_proxy_database(writer) as client:
        await client.insert_data({**common, "startTime": "2020-01-01T03:00:00+03:00", "total_tokens": 3.75}, "spend")
        with pytest.raises(MissingRequiredValueError):
            await client.insert_data(common, "spend")
    assert read_rows(
        'SELECT to_jsonb("startTime") AS started, total_tokens FROM "LiteLLM_SpendLogs" WHERE request_id = %s',
        (request,),
        database_url=writer,
    ) == [{"started": "2020-01-01T00:00:00", "total_tokens": 3}]


@pytest.mark.asyncio
async def test_invalid_spend_cannot_create_a_charge(writer: str) -> None:
    from prisma.errors import FieldNotFoundError

    request: Final = uuid.uuid4().hex
    now: Final = datetime.now(timezone.utc)
    payload: Final = {"request_id": request, "call_type": "completion", "startTime": now, "endTime": now}
    async with connected_proxy_database(writer) as client:
        with pytest.raises(FieldNotFoundError):
            await client.insert_data({**payload, "spend": "1.5"}, "spend")
    assert not read_rows(
        'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (request,), database_url=writer
    )


class _UserBatchItem(BaseModel, frozen=True):
    user_id: str
    sso_user_id: str
    spend: float


@pytest.mark.asyncio
async def test_failed_last_upsert_rolls_back_the_batch_and_duplicate_ids_keep_input_order(writer: str) -> None:
    prefix, external = (uuid.uuid4().hex for _ in range(2))
    first: Final = _UserBatchItem(user_id=prefix + "a", sso_user_id=external, spend=1.0)
    second: Final = _UserBatchItem(user_id=prefix + "b", sso_user_id=external, spend=2.0)
    async with connected_proxy_database(writer) as client:
        with pytest.raises(UniqueViolation) as failure:
            await client.update_data(query_type="update_many", table_name="user", data_list=[second, first])
        assert failure.value.sqlstate == "23505"
        assert await client.get_data(user_id=first.user_id) is None
        await client.update_data(
            query_type="update_many", table_name="user", data_list=[first, first.model_copy(update={"spend": 3.75})]
        )
        assert (await client.get_data(user_id=first.user_id)).spend == 3.75


@pytest.mark.asyncio
async def test_requests_keep_the_original_payload_and_health_checks_keep_structured_details(writer: str) -> None:
    request, owner = (uuid.uuid4().hex for _ in range(2))
    now: Final = datetime.now(timezone.utc)
    async with connected_proxy_database(writer) as client:
        spend: Final = {
            "request_id": request,
            "call_type": "completion",
            "startTime": now,
            "endTime": now,
            "spend": 0.25,
            "model": request,
        }
        await client.insert_data(spend, "spend")
        again: Final = await client.insert_data({**spend, "spend": 1.0}, "spend")
        assert again.spend == 0.25
        (logged,) = await client.get_data(
            table_name="spend", query_type="find_all", key_val={"key": "model", "value": request}
        )
        assert logged.request_id == request
        note: Final = {
            "request_id": request,
            "user_id": owner,
            "models": [],
            "justification": "request",
            "status": "pending",
        }
        await client.insert_data(note, "user_notification")
        kept: Final = await client.insert_data({**note, "status": "approved"}, "user_notification")
        assert kept.status == "pending"
        saved: Final = await client.save_health_check_result(
            request, "healthy", healthy_count=2, details={"scope": [owner]}
        )
        assert saved is not None and saved.healthy_count == 2
    assert read_rows(
        'SELECT details FROM "LiteLLM_HealthCheckTable" WHERE model_name = %s', (request,), database_url=writer
    ) == [{"details": {"scope": [owner]}}]


def _seed_reset_rows(writer: str, name: str, team: str, due: datetime) -> None:
    write_rows(
        'INSERT INTO "LiteLLM_UserTable" (user_id,budget_duration,budget_reset_at) VALUES (%s,%s,%s)',
        (name, "1d", due),
        database_url=writer,
    )
    write_rows(
        'INSERT INTO "LiteLLM_TeamTable" (team_id,budget_duration,budget_reset_at) VALUES (%s,%s,%s)',
        (name, "1d", due),
        database_url=writer,
    )
    write_rows(
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id,created_by,updated_by,budget_duration,budget_reset_at) '
        "VALUES (%s,%s,%s,%s,%s)",
        (name, name, name, "1d", due),
        database_url=writer,
    )
    write_rows(
        'INSERT INTO "LiteLLM_VerificationToken" (token,team_id,budget_duration,budget_reset_at) VALUES (%s,%s,%s,%s)',
        (name, team, "1d", due),
        database_url=writer,
    )


@pytest.mark.asyncio
async def test_a_bounded_read_selects_the_same_owners_regardless_of_insertion_order() -> None:
    names: Final = ("page-d", "page-a", "page-f", "page-b", "page-e", "page-c")
    ordered: Final = sorted(names)
    boundary: Final = datetime(2025, 1, 2, tzinfo=timezone.utc)
    with migrated_database() as writer:
        for name in names:
            _seed_reset_rows(writer, name, names[0], datetime(2025, 1, 1))
        async with connected_proxy_database(writer) as client:
            teams: Final = await client.get_data(table_name="team", query_type="find_all")
            assert [r.team_id for r in teams] == ordered
            for limit, expected in ((0, []), (1, ordered[:1]), (3, ordered[:3]), (8, ordered), (-3, ordered[-3:])):
                users: Final = await client.get_data(
                    table_name="user", query_type="find_all", reset_at=boundary, limit=limit
                )
                assert [r.user_id for r in users] == expected
                budgets: Final = await client.get_data(
                    table_name="budget", query_type="find_all", reset_at=boundary, limit=limit
                )
                assert [r.budget_id for r in budgets] == expected
                due: Final = await client.get_data(
                    table_name="team", query_type="find_all", reset_at=boundary, limit=limit
                )
                assert [r.team_id for r in due] == expected
                keys: Final = await client.get_data(
                    table_name="key", query_type="find_all", reset_at=boundary, expires=boundary, limit=limit
                )
                assert [r.token for r in keys] == expected
                teammates: Final = await client.get_data(
                    table_name="key", query_type="find_all", team_id=names[0], limit=limit
                )
                assert [r.token for r in teammates] == expected


@pytest.mark.asyncio
async def test_a_submillisecond_cutoff_selects_only_overdue_budgets(writer: str) -> None:
    owner, later = uuid.uuid4().hex, uuid.uuid4().hex
    stamp: Final = datetime(2025, 2, 3, 4, 5, 6, 120000)
    for name, due in ((owner, stamp), (later, stamp + timedelta(milliseconds=1))):
        _seed_reset_rows(writer, name, name, due)
    async with connected_proxy_database(writer) as client:
        for shift, expected in ((0, set()), (1, {owner}), (999, {owner}), (1000, {owner}), (1001, {owner, later})):
            cutoff: Final = stamp + timedelta(microseconds=shift)
            rows: Final = await client.get_data(table_name="user", query_type="find_all", reset_at=cutoff)
            assert {r.user_id for r in rows} & {owner, later} == expected
            teams: Final = await client.get_data(table_name="team", query_type="find_all", reset_at=cutoff)
            assert {r.team_id for r in teams} & {owner, later} == expected
            budgets: Final = await client.get_data(
                table_name="budget", query_type="find_all", reset_at=cutoff.replace(tzinfo=timezone.utc)
            )
            assert {r.budget_id for r in budgets} & {owner, later} == expected
            windows: Final = await BudgetRepository(client).due_tier_windows(
                (owner, later), due_before=cutoff.replace(tzinfo=timezone.utc)
            )
            assert set(windows) == expected
            keys: Final = await client.get_data(
                table_name="key", query_type="find_all", reset_at=cutoff, expires=cutoff
            )
            assert {r.token for r in keys} & {owner, later} == expected


@pytest.mark.asyncio
async def test_user_filter_keeps_the_instant_and_both_bounds(writer: str) -> None:
    owner, other = uuid.uuid4().hex, uuid.uuid4().hex
    instant: Final = datetime(2025, 4, 3, 1, 2, 3, 120000, tzinfo=timezone.utc)
    offset: Final = instant.astimezone(timezone(timedelta(hours=-5)))
    write_rows(
        'INSERT INTO "LiteLLM_UserTable" (user_id,budget_reset_at) VALUES (%s,%s),(%s,%s)',
        (owner, instant.replace(tzinfo=None), other, instant.replace(tzinfo=None) + timedelta(milliseconds=1)),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        for value in (instant.replace(tzinfo=None), offset, offset.isoformat()):
            rows: Final = await client.get_data(
                table_name="user", query_type="find_all", key_val={"user_id": owner, "budget_reset_at": value}
            )
            assert [row.user_id for row in rows] == [owner]
        between: Final = offset.replace(microsecond=120999)
        for value in (between, between.isoformat()):
            exact: Final = await client.get_data(
                table_name="user", query_type="find_all", key_val={"user_id": owner, "budget_reset_at": value}
            )
            assert exact == []
            before: Final = await client.get_data(
                table_name="user",
                query_type="find_all",
                key_val={"user_id": {"in": [owner, other]}, "budget_reset_at": {"lt": value}},
            )
            assert [row.user_id for row in before] == [owner]
        window: Final = await client.get_data(
            table_name="user",
            query_type="find_all",
            key_val={
                "user_id": {"in": [owner, other]},
                "budget_reset_at": {"gt": offset, "lte": offset + timedelta(milliseconds=1)},
            },
        )
        assert [row.user_id for row in window] == [other]


@pytest.mark.asyncio
async def test_user_filter_combines_alternatives_without_broadening_the_result(writer: str) -> None:
    import json

    owner, other, marker = (uuid.uuid4().hex for _ in range(3))
    email: Final = f"{marker}@example.invalid"
    write_rows(
        'INSERT INTO "LiteLLM_UserTable" (user_id,user_email,models,metadata) VALUES (%s,%s,%s,%s),(%s,%s,%s,%s)',
        (
            owner,
            email,
            [owner, other],
            json.dumps({"owner": owner}),
            other,
            email,
            [other],
            json.dumps({"owner": other}),
        ),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        rows: Final = await client.get_data(
            table_name="user",
            query_type="find_all",
            key_val={
                "user_email": {"contains": marker.upper(), "mode": "insensitive"},
                "OR": [{"user_id": {"in": []}}, {"models": {"hasEvery": [owner, other]}}],
                "NOT": {"user_id": other},
            },
        )
        assert [row.user_id for row in rows] == [owner]
        by_json: Final = await client.get_generic_data(
            "metadata", {"path": ["owner"], "equals": json.dumps(other)}, "users"
        )
        assert by_json.user_id == other
        assert (
            await client.get_data(
                table_name="user", query_type="find_all", key_val={"user_id": owner, "user_alias": {"not": other}}
            )
            == []
        )


@pytest.mark.asyncio
async def test_user_filter_applies_the_requested_case_mode_to_both_range_bounds(writer: str) -> None:
    selected, other = uuid.uuid4().hex, uuid.uuid4().hex
    write_rows(
        'INSERT INTO "LiteLLM_UserTable" (user_id, user_alias) VALUES (%s, %s), (%s, %s)',
        (selected, "Alpha", other, "Bravo"),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        rows: Final = await client.get_data(
            table_name="user",
            query_type="find_all",
            key_val={
                "user_id": {"in": [selected, other]},
                "user_alias": {"mode": "insensitive", "gte": "ALPHA", "lte": "alpha", "not": {"gt": "aLpHa"}},
            },
        )
        assert [row.user_id for row in rows] == [selected]


@pytest.mark.asyncio
async def test_user_filter_distinguishes_sql_null_json_null_and_missing_paths(writer: str) -> None:
    empty, literal, absent, nested = (uuid.uuid4().hex for _ in range(4))
    write_rows(
        'INSERT INTO "LiteLLM_UserTable" (user_id, budget_limits) VALUES (%s, NULL), (%s, %s), (%s, %s), (%s, %s)',
        (empty, literal, "null", absent, "{}", nested, '{"limit":null}'),
        database_url=writer,
    )

    async with connected_proxy_database(writer) as client:

        async def matching(predicate: dict[str, object]) -> set[str]:
            rows: Final = await client.get_data(
                table_name="user",
                query_type="find_all",
                key_val={"user_id": {"in": [empty, literal, absent, nested]}, "budget_limits": predicate},
            )
            return {row.user_id for row in rows}

        assert await matching({"equals": "DbNull"}) == {empty}
        assert await matching({"equals": "JsonNull"}) == {literal}
        assert await matching({"equals": "AnyNull"}) == {empty, literal}
        assert await matching({"not": "null"}) == {absent, nested}
        assert await matching({"path": ["limit"], "equals": "null"}) == {nested}
        assert await matching({"path": ["limit"], "not": "DbNull"}) == {nested}


@pytest.mark.asyncio
async def test_json_filters_keep_only_compatible_values_even_under_negation(writer: str) -> None:
    smaller, larger, text, array = (uuid.uuid4().hex for _ in range(4))
    write_rows(
        'INSERT INTO "LiteLLM_UserTable" (user_id, metadata) VALUES (%s, %s), (%s, %s), (%s, %s), (%s, %s)',
        (smaller, '{"n":1}', larger, '{"n":7}', text, '{"n":"7"}', array, '{"n":[7]}'),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:

        async def matching(criteria: dict[str, object]) -> set[str]:
            rows: Final = await client.get_data(
                table_name="user",
                query_type="find_all",
                key_val={"user_id": {"in": [smaller, larger, text, array]}, **criteria},
            )
            return {row.user_id for row in rows}

        above: Final = {"metadata": {"path": ["n"], "gt": "5"}}
        assert await matching(above) == {larger}
        assert await matching({"NOT": above}) == {smaller}
        assert await matching({"metadata": {"path": ["n"], "array_starts_with": "7"}}) == {array}
        assert await matching({"NOT": {"metadata": {"path": ["n"], "string_contains": "1"}}}) == {text}


@pytest.mark.asyncio
async def test_invalid_json_range_bounds_leave_the_client_usable(writer: str) -> None:
    from prisma.errors import DataError

    owner: Final = uuid.uuid4().hex
    write_rows('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s)', (owner,), database_url=writer)
    async with connected_proxy_database(writer) as client:
        for bound in ("null", "true", "[]", "{}"):
            with pytest.raises(DataError):
                await client.get_data(
                    table_name="user", query_type="find_all", key_val={"metadata": {"path": ["owner"], "lt": bound}}
                )
            user: Final = await client.get_generic_data("user_id", owner, "users")
            assert user.user_id == owner


@pytest.mark.asyncio
async def test_read_validation_distinguishes_unknown_fields_nulls_and_invalid_operands(writer: str) -> None:
    from prisma.errors import DataError, FieldNotFoundError, MissingRequiredValueError

    async with connected_proxy_database(writer) as client:
        with pytest.raises(FieldNotFoundError):
            await client.get_generic_data("budget_reset_at", "invalid", "users")
        with pytest.raises(FieldNotFoundError):
            await client.get_generic_data("unknown_filter", "invalid", "users")
        with pytest.raises(FieldNotFoundError):
            await client.get_generic_data("models", [], "users")
        with pytest.raises(MissingRequiredValueError):
            await client.get_data(table_name="user", query_type="find_all", key_val={"user_id": {"in": [None]}})
        with pytest.raises(DataError):
            await client.get_generic_data("spend", {"equals": "1.5"}, "users")


@pytest.mark.asyncio
async def test_generic_filters_find_only_the_matching_key_config_and_charge(writer: str) -> None:
    marker: Final = uuid.uuid4().hex
    write_rows(
        'INSERT INTO "LiteLLM_VerificationToken" (token,key_alias) VALUES (%s,%s)',
        (marker, f"prefix-{marker}"),
        database_url=writer,
    )
    write_rows(
        'INSERT INTO "LiteLLM_Config" (param_name) VALUES (%s)',
        (marker,),
        database_url=writer,
    )
    write_rows(
        'INSERT INTO "LiteLLM_SpendLogs" (request_id,call_type,"startTime","endTime",model) VALUES (%s,%s,now(),now(),%s)',
        (marker, "test", marker),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        key: Final = await client.get_generic_data("key_alias", {"endsWith": marker}, "keys")
        assert key.token == marker
        config: Final = await client.get_generic_data("param_name", {"startsWith": marker}, "config")
        assert config.param_name == marker
        charges: Final = await client.get_data(
            table_name="spend", query_type="find_all", key_val={"key": "model", "value": {"in": [marker]}}
        )
        assert [charge.request_id for charge in charges] == [marker]


@pytest.mark.asyncio
async def test_json_null_filter_skips_missing_paths_for_keys_configs_and_spend(writer: str) -> None:
    import json

    marker, neighbor = uuid.uuid4().hex, uuid.uuid4().hex
    present: Final = json.dumps({marker: None})
    write_rows(
        'INSERT INTO "LiteLLM_VerificationToken" (token, metadata) VALUES (%s, %s), (%s, %s)',
        (neighbor, "{}", marker, present),
        database_url=writer,
    )
    write_rows(
        'INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES (%s, %s), (%s, %s)',
        (neighbor, "{}", marker, present),
        database_url=writer,
    )
    write_rows(
        'INSERT INTO "LiteLLM_SpendLogs" (request_id, call_type, "startTime", "endTime", metadata) '
        "VALUES (%s, %s, now(), now(), %s), (%s, %s, now(), now(), %s)",
        (neighbor, "test", "{}", marker, "test", present),
        database_url=writer,
    )
    predicate: Final = {"path": [marker], "equals": "null"}
    async with connected_proxy_database(writer) as client:
        key: Final = await client.get_generic_data("metadata", predicate, "keys")
        config: Final = await client.get_generic_data("param_value", predicate, "config")
        charges: Final = await client.get_data(
            table_name="spend", query_type="find_all", key_val={"key": "metadata", "value": predicate}
        )
        assert key.token == marker
        assert config.param_name == marker
        assert [charge.request_id for charge in charges] == [marker]


@pytest.mark.asyncio
async def test_unsupported_client_filters_cannot_silently_return_an_unrelated_row(writer: str) -> None:
    from prisma.errors import FieldNotFoundError, MissingRequiredValueError, UnknownRelationalFieldError

    async with connected_proxy_database(writer) as client:
        with pytest.raises(FieldNotFoundError):
            await client.get_data(table_name="user", query_type="find_all", expires=datetime.now(timezone.utc))
        with pytest.raises(UnknownRelationalFieldError):
            await client.get_data(table_name="team", query_type="find_all", user_id=uuid.uuid4().hex)
        with pytest.raises(FieldNotFoundError):
            await client.get_data(table_name="user_notification", user_id=uuid.uuid4().hex)
        with pytest.raises(MissingRequiredValueError):
            await client.delete_data(tokens=[None])


@pytest.mark.asyncio
async def test_grant_conflicts_and_stale_memberships_roll_back_all_four_records(writer: str) -> None:
    from fastapi import HTTPException

    from litellm.proxy.management_helpers.mcp_auth_profile_key_grants import GrantedKeyWriter
    from litellm.proxy.management_helpers.object_permission_utils import ObjectPermissionUpsert
    from litellm.repositories.rows import AccessGroupRowsRepository

    owner, group_id, server, profile, token, existing, budget = (uuid.uuid4().hex for _ in range(7))
    async with connected_proxy_database(writer) as client:
        groups: Final = AccessGroupRowsRepository(client)
        await groups.insert_group(
            {"access_group_id": group_id, "access_group_name": group_id, "created_by": owner, "updated_by": owner}
        )

        async def create(identity: str, allowance: str, value: str, assignments: tuple[str, ...]) -> None:
            grant: Final = GrantedKeyWriter(
                client,
                ObjectPermissionUpsert(
                    object_permission_id=identity, record={"object_permission_id": identity, "mcp_servers": [server]}
                ),
                {server: profile},
                {"budget_id": allowance, "created_by": owner, "updated_by": owner},
                assignments,
            )
            key: Final = await grant({"token": value, "budget_id": allowance, "access_group_ids": list(assignments)})
            assert key.object_permission_id == identity
            assert key.litellm_budget_table is not None and key.litellm_budget_table.budget_id == allowance

        await create(existing, budget, token, (group_id,))
        assert read_rows(
            'SELECT mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id=%s',
            (existing,),
            database_url=writer,
        ) == [{"mcp_auth_profiles": {server: profile}}]
        for value, assignments in ((token, (group_id,)), (uuid.uuid4().hex, (group_id, uuid.uuid4().hex))):
            permission, allowance = uuid.uuid4().hex, uuid.uuid4().hex
            with pytest.raises(HTTPException) as failure:
                await create(permission, allowance, value, assignments)
            assert failure.value.status_code == 409
            assert not read_rows(
                'SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id=%s '
                'UNION ALL SELECT object_permission_id FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id=%s '
                'UNION ALL SELECT token FROM "LiteLLM_VerificationToken" WHERE budget_id=%s',
                (allowance, permission, allowance),
                database_url=writer,
            )
        group: Final = await groups.record_by_access_group_id(group_id, use_writer=True)
        assert group is not None and group.assigned_key_ids == [token]


@pytest.mark.asyncio
async def test_manual_claim_collision_is_a_conflict_while_registration_keeps_the_winner(
    writer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy._types import (
        CreateJWTKeyMappingRequest,
        LitellmUserRoles,
        UpdateJWTKeyMappingRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.jwt_key_mapping_endpoints import (
        create_jwt_key_mapping,
        update_jwt_key_mapping,
    )
    from litellm.repositories.jwt_key_mapping_repository import JWTKeyMappingRepository

    claim, owner = uuid.uuid4().hex, uuid.uuid4().hex
    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id=owner)
    async with connected_proxy_database(writer) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        one, two = await asyncio.gather(
            client.insert_data({"token": uuid.uuid4().hex}, "key"),
            client.insert_data({"token": uuid.uuid4().hex}, "key"),
        )
        first, second = one.token, two.token
        request: Final = CreateJWTKeyMappingRequest(jwt_claim_name="sub", jwt_claim_value=claim, token=first)
        created: Final = await create_jwt_key_mapping(request, admin)
        with pytest.raises(HTTPException) as duplicate:
            await create_jwt_key_mapping(request.model_copy(update={"token": second}), admin)
        assert duplicate.value.status_code == 409
        repository: Final = JWTKeyMappingRepository(client)
        result: Final = await repository.insert("sub", claim, second, jwt_issuer=None, written_by=owner)
        assert not result.created and result.token == first
        with pytest.raises(HTTPException) as missing:
            await update_jwt_key_mapping(UpdateJWTKeyMappingRequest(id=created.id, token=uuid.uuid4().hex * 2), admin)
        assert missing.value.status_code == 400
        assert await repository.mapped_token("sub", claim, None) == first
        updated: Final = await update_jwt_key_mapping(UpdateJWTKeyMappingRequest(id=created.id, is_active=False), admin)
        assert not updated.is_active and await repository.mapped_token("sub", claim, None) is None


@pytest.mark.asyncio
async def test_expiry_alerts_respect_opt_in_and_exclude_blocked_ownerless_and_past_keys(writer: str) -> None:
    from litellm.repositories.rows import KeyLookupRowsRepository

    owner: Final = uuid.uuid4().hex
    now: Final = datetime.now(timezone.utc).replace(microsecond=0)
    day: Final = timedelta(days=1)
    opt_in: Final = {"metadata": {"key_expiry_alert_days": 4}}
    async with connected_proxy_database(writer) as client:

        async def add(days: int, **options: object) -> str:
            row: Final = await client.insert_data(
                {"token": uuid.uuid4().hex, "user_id": owner, "expires": now + days * day, **options}, "key"
            )
            return row.token

        ordinary, extended = await add(1), await add(4, **opt_in)
        rejected: Final = {
            await add(0),
            await add(2),
            await add(5, **opt_in),
            await add(1, blocked=True),
            await add(1, user_id=None),
        }
        due: Final = await KeyLookupRowsRepository(client).keys_due_for_alert(
            now.astimezone(timezone(timedelta(hours=5))), now + 4 * day, now + day
        )
        selected: Final = frozenset(row["token"] for row in due)
        assert {ordinary, extended} <= selected
        assert selected.isdisjoint(rejected)


@pytest.mark.asyncio
async def test_discovered_tools_remain_listed_when_the_owner_lookup_fails() -> None:
    from psycopg import sql

    from litellm.proxy.db.tool_registry_writer import list_tools

    tool_name: Final = uuid.uuid4().hex
    with private_schema("LiteLLM_ToolTable") as (connection, schema, url):
        connection.execute(
            sql.SQL('INSERT INTO {}."LiteLLM_ToolTable" (tool_id, tool_name, key_hash) VALUES (%s, %s, %s)').format(
                sql.Identifier(schema)
            ),
            (uuid.uuid4().hex, tool_name, uuid.uuid4().hex),
        )
        async with connected_proxy_database(url) as client:
            tools: Final = await list_tools(client)
        assert [(tool.tool_name, tool.user) for tool in tools] == [(tool_name, None)]


@pytest.mark.asyncio
async def test_unavailable_access_groups_contribute_no_models_to_team_info() -> None:
    from litellm.proxy.proxy_server import _fetch_team_access_group_models

    with private_schema() as (_, _, url):
        async with connected_proxy_database(url) as client:
            assert await _fetch_team_access_group_models(uuid.uuid4().hex, (uuid.uuid4().hex,), client) == ()


@pytest.mark.asyncio
async def test_unavailable_sso_membership_is_distinct_from_an_unknown_user() -> None:
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.ui_sso import resolve_claude_sso_team

    with private_schema() as (_, _, url):
        async with connected_proxy_database(url) as client:
            with pytest.raises(HTTPException) as failed:
                await resolve_claude_sso_team(prisma_client=client, user_id=uuid.uuid4().hex, team_id=uuid.uuid4().hex)
        assert failed.value.status_code == 503
        assert failed.value.detail == "User membership is temporarily unavailable"


@pytest.mark.asyncio
async def test_unavailable_legacy_sso_settings_report_the_error_after_saving_the_dedicated_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from fastapi import HTTPException
    from psycopg import sql

    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import SSOConfig, update_sso_settings

    with private_schema("LiteLLM_SSOConfig") as (connection, schema, url):
        async with connected_proxy_database(url) as client:
            monkeypatch.setattr(proxy_server, "prisma_client", client)
            monkeypatch.setattr(proxy_server, "store_model_in_db", True)
            monkeypatch.setattr(proxy_server.proxy_config, "get_config", AsyncMock(return_value={}))
            monkeypatch.setattr(proxy_server, "create_config_audit_log", AsyncMock())
            with pytest.raises(HTTPException) as failed:
                await update_sso_settings(SSOConfig(), UserAPIKeyAuth())
        assert failed.value.status_code == 500
        assert failed.value.detail == {"error": "Error updating environment_variables: Database read failed"}
        assert connection.execute(
            sql.SQL('SELECT id FROM {}."LiteLLM_SSOConfig"').format(sql.Identifier(schema))
        ).fetchall() == [("sso_config",)]


@pytest.mark.asyncio
async def test_repeating_a_secret_manager_delete_emits_one_audit_row_per_removed_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from psycopg import sql

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import config_override_endpoints as overrides
    from litellm.proxy.management_helpers.audit_logs import drain_audit_tasks

    actor, prior = uuid.uuid4().hex, uuid.uuid4().hex
    admin: Final = UserAPIKeyAuth(user_id=actor, user_role=LitellmUserRoles.PROXY_ADMIN)
    monkeypatch.setattr(litellm, "store_audit_logs", True)
    monkeypatch.setattr(litellm, "_key_management_system", None)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    for key in (*overrides.HASHICORP_ENV_VAR_MAPPING.values(), *overrides.CYBERARK_ENV_VAR_MAPPING.values()):
        monkeypatch.delenv(key, raising=False)

    with private_schema("LiteLLM_ConfigOverrides", "LiteLLM_AuditLog") as (connection, schema, url):
        async with connected_proxy_database(url) as client:
            monkeypatch.setattr(proxy_server, "prisma_client", client)
            for name, delete in (
                ("hashicorp_vault", overrides.delete_hashicorp_vault_config),
                ("cyberark", overrides.delete_cyberark_config),
            ):
                connection.execute(
                    sql.SQL(
                        """INSERT INTO {}."LiteLLM_ConfigOverrides" (config_type, config_value, updated_at)
                        VALUES (%s, jsonb_build_object('region', %s::text), NOW())"""
                    ).format(sql.Identifier(schema)),
                    (name, prior),
                )
                assert (await delete(admin, actor))["status"] == "success"
                assert (await delete(admin, actor))["status"] == "success"
            await drain_audit_tasks()

        assert (
            connection.execute(
                sql.SQL('SELECT config_type FROM {}."LiteLLM_ConfigOverrides"').format(sql.Identifier(schema))
            ).fetchall()
            == []
        )
        assert connection.execute(
            sql.SQL(
                """SELECT object_id, action, before_value->'config' ? 'region', position(%s in before_value::text) = 0
                   FROM {}."LiteLLM_AuditLog" WHERE changed_by = %s ORDER BY object_id"""
            ).format(sql.Identifier(schema)),
            (prior, actor),
        ).fetchall() == [("cyberark", "deleted", True, True), ("hashicorp_vault", "deleted", True, True)]


@pytest.mark.asyncio
async def test_failed_user_read_emits_one_database_event_and_an_alert_then_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from psycopg import sql

    from tests.integration._support.prisma_clients import recorded_database_events

    alerted: Final = asyncio.Event()
    user_id: Final = uuid.uuid4().hex

    async def capture_alert(**_fields: object) -> None:
        alerted.set()

    with private_schema() as (connection, schema, url):
        async with connected_proxy_database(url) as client:
            with recorded_database_events() as events:
                monkeypatch.setattr(client.proxy_logging_obj, "service_logging_obj", events)
                monkeypatch.setattr(client.proxy_logging_obj, "alerting_handler", capture_alert)
                with pytest.raises(QueryFailure):
                    await client.get_generic_data("user_id", user_id, "users")
                await asyncio.wait_for(alerted.wait(), timeout=5)
                assert events.async_service_failure_hook.await_count == 1
                assert events.spans("find_first", failed=True) == ("postgres.select LiteLLM_UserTable",)
                connection.execute(
                    sql.SQL(
                        'CREATE TABLE {}."LiteLLM_UserTable" (LIKE public."LiteLLM_UserTable" INCLUDING ALL)'
                    ).format(sql.Identifier(schema))
                )
                assert await client.get_generic_data("user_id", user_id, "users") is None
                assert events.spans("find_first") == ("postgres.select LiteLLM_UserTable",)
                assert events.async_service_failure_hook.await_count == 1
