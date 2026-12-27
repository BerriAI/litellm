import json
from collections.abc import Iterator
from typing import Final

import pytest

from litellm.repositories import rows, transactions
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
async def test_a_deleted_permission_cursor_stops_the_scan_and_a_missing_target_aborts_the_whole_batch(
    writer: str,
) -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _compute_and_batch_updates

    write_rows(
        """INSERT INTO "LiteLLM_TeamTable" (team_id,team_member_permissions)
           VALUES ('permissions-a','{read}'), ('permissions-b','{read}'), ('permissions-c','{write}')""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        teams: Final = rows.TeamRowsRepository(client)
        page: Final = await teams.permission_page(None, 2)
        assert [item.team_id for item in page] == ["permissions-a", "permissions-b"]
        assert [item.team_id for item in await teams.permission_page(page[-1].team_id, 2)] == ["permissions-c"]
        assert await teams.delete_by_team_id(page[-1].team_id) is not None
        assert not await teams.permission_page(page[-1].team_id, 2)
        with pytest.raises(RuntimeError, match="Team disappeared"):
            await _compute_and_batch_updates(client, page, {"write"})
        fresh: Final = await teams.records_by_team_id_in(("permissions-a", "permissions-c"))
        assert {item.team_id: item.team_member_permissions for item in fresh} == {
            "permissions-a": ["read"],
            "permissions-c": ["write"],
        }
        assert await _compute_and_batch_updates(client, fresh, {"write"}) == 1
        changed: Final = await teams.record_by_team_id("permissions-a")
        assert changed is not None and changed.team_member_permissions == ["read", "write"]


@pytest.mark.asyncio
async def test_alias_upsert_retains_an_existing_id_and_uses_the_sequence_when_the_target_disappears(
    writer: str,
) -> None:
    async with connected_proxy_database(writer) as client:
        models: Final = rows.ModelRowsRepository(client)
        data: Final = json.dumps({"source": "target"})
        created: Final = await models.create_team_aliases(data, "first")
        changed: Final = await models.upsert_team_aliases('{"other":"model"}', "second", created.id)
        assert changed.id == created.id
        assert changed.created_by == changed.updated_by == "second"
        assert changed.model_aliases == {"other": "model"}
        missing: Final = created.id + 1000
        added: Final = await models.upsert_team_aliases(data, "third", missing)
        assert added.id not in (created.id, missing)
        assert added.model_aliases == created.model_aliases


@pytest.mark.asyncio
async def test_scim_preserves_subject_case_email_patterns_and_ambiguous_identities(writer: str) -> None:
    from litellm.proxy.management_endpoints.scim.scim_v2 import _identity_rows_for_values, _users_named_by_member_value

    write_rows(
        """INSERT INTO "LiteLLM_UserTable" (user_id,user_email,sso_user_id)
           VALUES ('scim-a','aXb','subject'),('scim-b','a_b','other'),('scim-c',NULL,'A_B')""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        assert not await _users_named_by_member_value("SUBJECT", client)
        assert await _users_named_by_member_value(" subject ", client) == ("scim-a",)
        assert set(await _users_named_by_member_value("A_B", client, take=None)) == {"scim-a", "scim-b", "scim-c"}
        assert len(await _users_named_by_member_value("A_B", client)) == 2
        matched: Final = await _identity_rows_for_values((" A_B ", " A_B "), client)
        assert {item.user_id for item in matched} == {"scim-b", "scim-c"}


@pytest.mark.asyncio
async def test_user_bulk_changes_and_role_defaults_roll_back_on_the_same_connection(writer: str) -> None:
    from litellm.repositories.chunked_in import write_in_chunks

    write_rows(
        """INSERT INTO "LiteLLM_UserTable" (user_id,user_alias,max_budget) VALUES
           ('bulk-u','old',8),('bulk-v',NULL,9)""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer, writer_connections=1) as client:

        async def apply_changes() -> None:
            async with transactions.transaction(client) as tx:
                users: Final = rows.UserRowsRepository(tx)
                await users.lock_all_users()
                await users.patch_all_users({"user_alias": None, "models": ["public"], "metadata": '{"color":"blue"}'})
                count: Final = await write_in_chunks(
                    ("bulk-u", "bulk-u", "bulk-v"),
                    lambda ids: users.patch_user_windows(ids, {"max_budget": 5}),
                    atomicity="caller_transaction",
                    chunk_size=1,
                )
                assert count == 2
                saved: Final = await users.record_by_user_id("bulk-u")
                assert saved is not None
                assert saved.user_alias is None and saved.max_budget == 5
                assert saved.models == ["public"] and saved.metadata == {"color": "blue"}
                raise RuntimeError("abort bulk")

        with pytest.raises(RuntimeError, match="abort bulk"):
            await apply_changes()
        older: Final = await rows.UserRowsRepository(client).record_by_user_id("bulk-u")
        assert older is not None and (older.user_alias, older.max_budget) == ("old", 8)


@pytest.mark.asyncio
async def test_a_failed_scim_role_change_rolls_back_the_team_keys_and_both_archives(writer: str) -> None:
    from litellm.models.team import LiteLLM_TeamTable
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints.scim.scim_v2 import _write_scim_member_roles_tx
    from litellm.proxy.management_endpoints.team_endpoints import delete_validated_team_rows

    write_rows(
        """WITH team AS (
             INSERT INTO "LiteLLM_TeamTable" (team_id,team_alias,members_with_roles)
             VALUES ('drop-group','admins','[{"user_id":"role-user","role":"user"}]')
           ), member AS (
             INSERT INTO "LiteLLM_UserTable" (user_id,user_role,teams)
             VALUES ('role-user','proxy_admin','{first,drop-group,last}')
           ), membership AS (
             INSERT INTO "LiteLLM_TeamMembership" (team_id,user_id) VALUES ('drop-group','role-user')
           ), keys AS (
             INSERT INTO "LiteLLM_VerificationToken" (token,team_id,user_id)
             VALUES ('roster-key','drop-group','role-user'),('other-key','drop-group','other')
             RETURNING token
           )
           INSERT INTO "LiteLLM_JWTKeyMapping" (id,jwt_claim_name,jwt_claim_value,token)
           SELECT 'roster-claim','sub','role-user',token FROM keys WHERE token='roster-key'""",
        (),
        database_url=writer,
    )

    async def fail_after_write(tx: transactions.QueryTransaction, members: tuple[str, ...]) -> None:
        assert members == ("role-user",)
        await _write_scim_member_roles_tx(tx, members, admin_group="admins")
        member: Final = await rows.UserRowsRepository(tx).record_by_user_id("role-user")
        assert member is not None and member.teams == ["first", "last"] and member.user_role != "proxy_admin"
        assert await rows.TeamRowsRepository(tx).record_by_team_id("drop-group") is None
        keys: Final = await rows.KeyLookupRowsRepository(tx).records_by_team_id_in(["drop-group"])
        assert [row.token for row in keys] == ["other-key"]
        raise RuntimeError("abort group deletion")

    async with connected_proxy_database(writer) as client:
        with pytest.raises(RuntimeError, match="abort group deletion"):
            await delete_validated_team_rows(
                teams=(LiteLLM_TeamTable(team_id="drop-group"),),
                prisma_client=client,
                user_api_key_dict=UserAPIKeyAuth(user_id="group-editor"),
                litellm_changed_by=None,
                before_commit=fail_after_write,
            )

    assert read_rows(
        """SELECT u.user_role, u.teams,
                (SELECT COUNT(*) FROM "LiteLLM_DeletedTeamTable" WHERE team_id=t.team_id) AS team_archives,
                (SELECT COUNT(*) FROM "LiteLLM_DeletedVerificationToken" WHERE token=k.token) AS key_archives
           FROM "LiteLLM_TeamTable" t JOIN "LiteLLM_TeamMembership" m USING (team_id)
           JOIN "LiteLLM_UserTable" u USING (user_id)
           JOIN "LiteLLM_VerificationToken" k ON k.team_id=t.team_id AND k.user_id=u.user_id
           JOIN "LiteLLM_JWTKeyMapping" j ON j.token=k.token
           WHERE t.team_id='drop-group' AND j.id='roster-claim'""",
        (),
        database_url=writer,
    ) == [{"user_role": "proxy_admin", "teams": ["first", "drop-group", "last"], "team_archives": 0, "key_archives": 0}]


@pytest.mark.asyncio
async def test_bulk_key_archives_keep_each_identity_and_json_document(writer: str) -> None:
    from litellm.models.verification_token import LiteLLM_VerificationToken
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints.key_management_endpoints import persist_deleted_verification_tokens

    async with connected_proxy_database(writer) as client:
        keys: Final = tuple(
            LiteLLM_VerificationToken(token=name, key_id=name, org_id="archive-org", metadata={"key": name})
            for name in ("first-archive", "second-archive")
        )
        await persist_deleted_verification_tokens(
            keys, client, UserAPIKeyAuth(user_id="archive-editor"), litellm_changed_by="actor"
        )
    result: Final = read_rows(
        """SELECT id, token, key_id, organization_id, deleted_by, litellm_changed_by, metadata
           FROM "LiteLLM_DeletedVerificationToken" WHERE deleted_by='archive-editor' ORDER BY token""",
        (),
        database_url=writer,
    )
    assert len(result) == 2 and result[0]["id"] != result[1]["id"]
    for record, key in zip(result, keys, strict=True):
        assert record["token"] == record["key_id"] == key.token
        assert record["metadata"] == key.metadata
        assert (record["organization_id"], record["litellm_changed_by"]) == ("archive-org", "actor")
