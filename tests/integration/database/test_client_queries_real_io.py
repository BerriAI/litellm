import asyncio
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from pydantic import BaseModel

from litellm.proxy.utils import hash_token_if_needed
from litellm.repositories.transactions import QueryFailure
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database import private_schema, read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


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
        await client.update_data(user_id=other, data={"spend": 1.5})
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
        with pytest.raises(QueryFailure) as failure:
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
