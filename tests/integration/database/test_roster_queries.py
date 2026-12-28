import asyncio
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
async def test_scim_single_and_batch_reads_agree_on_subject_case_and_literal_emails(writer: str) -> None:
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
        single: Final = await _users_named_by_member_value("A_B", client, take=None)
        assert set(single) == {"scim-b", "scim-c"}
        assert set(await _users_named_by_member_value("A_B", client)) == set(single)
        matched: Final = await _identity_rows_for_values((" A_B ", " A_B "), client)
        assert {item.user_id for item in matched} == set(single)


@pytest.mark.asyncio
@pytest.mark.parametrize(("local", "neighbor"), [("one_two", "oneXtwo"), ("a%b", "axyb"), ("x\\y", "xy")])
async def test_login_and_duplicate_checks_match_the_same_literal_address(
    writer: str, local: str, neighbor: str
) -> None:
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.internal_user_endpoints import _check_duplicate_user_email

    address: Final = f"{local}@example.invalid"
    async with connected_proxy_database(writer) as client:
        users: Final = rows.UserRowsRepository(client)
        await users.create_user_record({"user_id": neighbor, "user_email": f"{neighbor}@example.invalid"})
        assert await users.login_by_email(address) is None
        await _check_duplicate_user_email(address, client)
        await users.create_user_record({"user_id": local, "user_email": address})
        found: Final = await users.login_by_email(address.upper())
        assert found is not None and found.user_id == local
        with pytest.raises(HTTPException) as duplicate:
            await _check_duplicate_user_email(address.upper(), client)
        assert duplicate.value.status_code == 409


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


@pytest.mark.asyncio
async def test_roster_removal_evicts_the_claim_visible_in_the_same_transaction(writer: str) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_helpers.team_roster_sync import _remove_members
    from litellm.redis.stores.auth_cache import AuthObject

    write_rows(
        """WITH added AS (
               INSERT INTO "LiteLLM_VerificationToken" (token,user_id,team_id)
               VALUES ('roster-local','roster-owner','roster-team')
               RETURNING token
           )
           INSERT INTO "LiteLLM_JWTKeyMapping" (id,token,jwt_claim_name,jwt_claim_value,jwt_issuer)
           SELECT 'roster-mapping', token, 'sub', 'previous', 'issuer' FROM added""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer, writer_connections=1) as client:
        async with transactions.transaction(client) as tx:
            await rows.JwtKeyMappingRowsRepository(tx).change_mapping("roster-mapping", {"jwt_claim_value": "current"})
            result: Final = await _remove_members(tx, "roster-team", ["roster-owner"], UserAPIKeyAuth(user_id="actor"))
            assert result.jwt_mapping_cache_keys == (AuthObject.jwt_key_mapping("sub", "current", "issuer").key,)
    assert not read_rows(
        """SELECT id FROM "LiteLLM_JWTKeyMapping" WHERE id='roster-mapping'""", (), database_url=writer
    )


@pytest.mark.asyncio
async def test_deleting_keys_captures_active_and_inactive_claims_before_the_cascade(writer: str) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_helpers.bulk_user_deletion import _delete_user_keys
    from litellm.redis.stores.auth_cache import AuthObject

    write_rows(
        """WITH added AS (
               INSERT INTO "LiteLLM_VerificationToken" (token,user_id,team_id,metadata)
               VALUES ('local-one','delete-owner','local-team','{"scope":"one"}'),
                      ('local-two','delete-owner','other-team','{"scope":"two"}'),
                      ('local-moved','delete-owner','local-team','{"scope":"keep"}')
               RETURNING token
           )
           INSERT INTO "LiteLLM_JWTKeyMapping" (id,token,jwt_claim_name,jwt_claim_value,jwt_issuer,is_active)
           SELECT m.id, added.token, 'sub', m.id, m.issuer, m.enabled FROM added
           JOIN (VALUES ('one','local-one','',true),('disabled','local-one','issuer',false),
                        ('two','local-two','issuer',true),('kept','local-moved','issuer',true))
             AS m(id,token,issuer,enabled) ON added.token=m.token""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer, writer_connections=1) as client:
        async with transactions.transaction(client) as tx:
            write_rows(
                """UPDATE "LiteLLM_VerificationToken" SET user_id='keep-owner' WHERE token='local-moved'""",
                (),
                database_url=writer,
            )
            removed: Final = await rows.KeyLookupRowsRepository(tx).remove_keys_for_team_users(
                "local-team", ["delete-owner"]
            )
            assert len(removed) == 1 and removed[0].key.metadata == {"scope": "one"}
            assert set(removed[0].claims) == {("sub", "one", ""), ("sub", "disabled", "issuer")}
            deleted: Final = await _delete_user_keys(
                tx, frozenset(("delete-owner",)), UserAPIKeyAuth(user_id="editor"), None
            )
            assert tuple(row.token for row in deleted.keys) == ("local-two",)
            assert deleted.jwt_mapping_cache_keys == (AuthObject.jwt_key_mapping("sub", "two", "issuer").key,)
    assert read_rows(
        """SELECT j.id, k.token FROM "LiteLLM_VerificationToken" k
           JOIN "LiteLLM_JWTKeyMapping" j USING(token) WHERE k.token IN ('local-one','local-two','local-moved')""",
        (),
        database_url=writer,
    ) == [{"id": "kept", "token": "local-moved"}]
    assert read_rows(
        """SELECT token,metadata,deleted_by FROM "LiteLLM_DeletedVerificationToken" WHERE token='local-two'""",
        (),
        database_url=writer,
    ) == [{"token": "local-two", "metadata": {"scope": "two"}, "deleted_by": "editor"}]


@pytest.mark.asyncio
async def test_duplicate_bulk_users_leave_no_partial_insert_and_roster_adds_are_idempotent(writer: str) -> None:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    existing: Final = {"user_id": "bulk-duplicate", "user_alias": "first", "teams": ["first", "last"]}
    incoming: Final = {"user_id": "bulk-late", "user_alias": "second", "teams": [], "metadata": '{"source":"sync"}'}
    async with connected_proxy_database(writer) as client:
        users: Final = rows.UserRowsRepository(client)
        assert await users.create_users((existing,)) == 1
        with pytest.raises(transactions.UniqueViolation) as rejected:
            await users.create_users((incoming, {**existing, "user_alias": "wrong"}))
        assert rejected.value.sqlstate == "23505"
        assert not PrismaDBExceptionHandler.is_database_infrastructure_error(rejected.value)
        assert await users.record_by_user_id("bulk-late") is None
        saved: Final = await users.create_user_record(incoming)
        assert saved.metadata == {"source": "sync"}
        ids: Final = ("bulk-duplicate", "bulk-late")
        assert await users.append_team_if_missing(ids, "last") == 1
        assert await users.append_team_if_missing(ids, "last") == 0
        assert not await users.missing_team(ids, "last")
        assert await users.detach_team("last", ["bulk-duplicate"]) == 1
        retained: Final = await users.record_by_user_id("bulk-duplicate")
        assert retained is not None and (retained.user_alias, retained.teams) == ("first", ["first"])


@pytest.mark.asyncio
async def test_budget_assignment_protects_shared_caps_and_disconnects_only_the_selected_member(writer: str) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints.common_utils import upsert_budget_and_membership

    async with connected_proxy_database(writer, writer_connections=1) as client:
        async with transactions.transaction(client) as tx:
            budgets: Final = rows.BudgetRowsRepository(tx)
            members: Final = rows.TeamMembershipRowsRepository(tx)
            actor: Final = UserAPIKeyAuth(user_id="editor")
            assert (
                await budgets.create_member_budgets(
                    (
                        {
                            "budget_id": "shared-cap",
                            "created_by": "editor",
                            "updated_by": "editor",
                            "allowed_models": ["a"],
                        },
                        {
                            "budget_id": "other-cap",
                            "created_by": "editor",
                            "updated_by": "editor",
                            "allowed_models": ["b"],
                        },
                    )
                )
                == 2
            )
            assert await members.link_budget("a", "left", "shared-cap") == 1
            assert await members.link_budget("b", "right", "shared-cap") == 1
            assert await members.insert_membership("a", "left", "other-cap") is None
            shared: Final = frozenset(await members.shared_budget_ids(["shared-cap", "other-cap"]))
            assert shared == {"shared-cap"}
            await upsert_budget_and_membership(
                tx,
                user_id="a",
                team_id="left",
                existing_budget_id="shared-cap",
                user_api_key_dict=actor,
                budget_patch={"max_budget": 23},
                shared_budget_ids=shared,
            )
            changed: Final = await members.record_by_user_id_and_team_id_with_budget("a", "left")
            assert changed is not None and changed.budget_id != "shared-cap"
            assert changed.litellm_budget_table is not None and changed.litellm_budget_table.max_budget == 23
            assert await members.unlink_budget("a", "left") == 1
        current: Final = rows.TeamMembershipRowsRepository(client)
        other: Final = await current.record_by_user_id_and_team_id_with_budget("b", "right")
        assert other is not None and other.budget_id == "shared-cap" and other.litellm_budget_table is not None
        assert other.litellm_budget_table.max_budget is None
        detached: Final = await current.record_by_user_id_and_team_id("a", "left")
        assert detached is not None and detached.budget_id is None


@pytest.mark.asyncio
async def test_concurrent_invites_keep_the_first_users_profile_when_the_update_is_empty(writer: str) -> None:
    async with connected_proxy_database(writer) as client:
        users: Final = rows.UserRowsRepository(client)
        candidates: Final = ("a", "b", "c", "d")
        records: Final = await asyncio.gather(
            *(
                users.upsert_user({"user_id": "invite-race", "user_alias": alias, "teams": [alias]}, {})
                for alias in candidates
            )
        )
        stored: Final = await users.record_by_user_id("invite-race")
        assert stored is not None and stored.user_alias in candidates
        assert stored.teams == [stored.user_alias]
        assert all((row.user_alias, row.teams) == (stored.user_alias, stored.teams) for row in records)


@pytest.mark.asyncio
async def test_failed_team_creation_rolls_back_aliases_permissions_budgets_and_access_groups(writer: str) -> None:
    from litellm.proxy._types import BudgetNewRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.budget_management_endpoints import new_budget
    from litellm.proxy.management_helpers.access_group_team_sync import reconcile_team_access_group_membership
    from litellm.proxy.management_helpers.object_permission_utils import set_object_permission

    group_id: Final = "creation-group"
    team_id: Final = "creation-team"
    async with connected_proxy_database(writer, writer_connections=1) as client:
        groups: Final = rows.AccessGroupRowsRepository(client)
        await groups.insert_group({"access_group_id": group_id, "access_group_name": group_id})

        async def create_team_twice() -> None:
            async with transactions.transaction(client) as tx:
                alias: Final = await rows.ModelRowsRepository(tx).create_team_aliases(
                    json.dumps({"local": "remote"}), "creation-author"
                )
                permission: Final = await set_object_permission(
                    {"object_permission": {"agents": ["creation-agent"]}}, tx
                )
                budget: Final = await new_budget(
                    BudgetNewRequest(budget_id="creation-budget", max_budget=11),
                    UserAPIKeyAuth(user_id="creation-author"),
                    transaction=tx,
                )
                teams: Final = rows.TeamRowsRepository(tx)
                team: Final = await teams.create_team(
                    {
                        "team_id": team_id,
                        "model_id": alias.id,
                        "object_permission_id": permission["object_permission_id"],
                        "access_group_ids": [group_id],
                        "metadata": {"team_member_budget_id": budget.budget_id},
                    }
                )
                assert team.litellm_model_table is not None
                assert team.litellm_model_table.model_aliases == alias.model_aliases
                assert await reconcile_team_access_group_membership(tx, team_id) == (group_id,)
                assert await reconcile_team_access_group_membership(tx, team_id) == (group_id,)
                mirrored: Final = await rows.AccessGroupRowsRepository(tx).record_by_access_group_id(group_id)
                assert mirrored is not None and mirrored.assigned_team_ids == [team_id]
                await teams.create_team({"team_id": team_id})

        with pytest.raises(transactions.UniqueViolation) as duplicate:
            await create_team_twice()
        assert duplicate.value.sqlstate == "23505"
        original: Final = await groups.record_by_access_group_id(group_id)
        assert original is not None and original.assigned_team_ids == []
        assert not read_rows(
            """SELECT 1 FROM "LiteLLM_ModelTable" WHERE created_by = %s
               UNION ALL SELECT 1 FROM "LiteLLM_BudgetTable" WHERE budget_id = %s
               UNION ALL SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE %s = ANY(agents)
               UNION ALL SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = %s""",
            ("creation-author", "creation-budget", "creation-agent", team_id),
            database_url=writer,
        )


@pytest.mark.asyncio
async def test_guarded_team_edits_match_nullable_cap_and_organization_and_return_the_written_row(writer: str) -> None:
    async with connected_proxy_database(writer) as client:
        teams: Final = rows.TeamRowsRepository(client)
        team: Final = await teams.create_team({"team_id": "cas-team"})
        assert await teams.update_team_settings(team.team_id, {"max_budget": 5}, True, 0, None) is None
        assert await teams.update_team_settings(team.team_id, {"max_budget": 6}, True, None, "org") is None
        first: Final = await teams.update_team_settings(team.team_id, {"max_budget": 7}, True, None, None)
        assert first is not None and first.max_budget == 7
        assert await teams.update_team_settings(team.team_id, {"max_budget": 9}, True, None, None) is None
        second: Final = await teams.update_team_settings(team.team_id, {"team_alias": "new"}, False, None, None)
        assert second is not None and (second.team_alias, second.max_budget) == ("new", 7)


@pytest.mark.asyncio
async def test_project_assignment_rejects_stale_fields_and_normalizes_null_models(writer: str) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import LiteLLM_VerificationToken
    from litellm.proxy.management_endpoints.key_management_endpoints import _write_guarded_project_assignment

    write_rows(
        """INSERT INTO "LiteLLM_ProjectTable" (project_id,created_by,updated_by)
           VALUES ('guarded-project','creator','creator')""",
        (),
        database_url=writer,
    )
    token: Final = "guarded-assignment"
    async with connected_proxy_database(writer, writer_connections=1) as client:
        keys: Final = rows.KeyLookupRowsRepository(client)
        await keys.insert_with_budget({"token": token})
        write_rows(
            'UPDATE "LiteLLM_VerificationToken" SET models=NULL WHERE token=%s',
            (token,),
            database_url=writer,
        )
        snapshot: Final = LiteLLM_VerificationToken(token=token, models=[])
        data: Final = {"project_id": "guarded-project", "token": token}
        for changed in (
            {"models": ["other"]},
            {"max_budget": 0},
            {"team_id": "other"},
            {"object_permission_id": "other"},
        ):
            with pytest.raises(HTTPException, match="updated concurrently") as conflict:
                async with transactions.transaction(client) as tx:
                    await _write_guarded_project_assignment(tx, token, snapshot.model_copy(update=changed), data)
            assert conflict.value.status_code == 400
        async with transactions.transaction(client) as tx:
            assert await _write_guarded_project_assignment(tx, token, snapshot, data) is not None
        with pytest.raises(HTTPException, match="updated concurrently"):
            async with transactions.transaction(client) as tx:
                await _write_guarded_project_assignment(tx, token, snapshot, data)
        stored: Final = await keys.record_by_token(token)
        assert stored is not None and stored.project_id == "guarded-project"


@pytest.mark.asyncio
async def test_key_rotation_cascades_claims_and_preserves_the_grace_row_across_retries(writer: str) -> None:
    from litellm.proxy.management_endpoints.key_management_endpoints import _insert_deprecated_key

    old: Final = "rotation-original"
    new: Final = "rotation-renewed"
    async with connected_proxy_database(writer, writer_connections=1) as client:
        keys: Final = rows.KeyLookupRowsRepository(client)
        grace: Final = rows.DeprecatedVerificationTokenRowsRepository(client)
        await keys.insert_with_budget({"token": old, "key_alias": "initial"})
        await keys.insert_with_budget({"token": "occupied"})
        write_rows(
            """INSERT INTO "LiteLLM_JWTKeyMapping" (id,token,jwt_claim_name,jwt_claim_value)
               VALUES ('rotation-claim',%s,'sub','rotation-subject')""",
            (old,),
            database_url=writer,
        )

        async def rotate_to_occupied_token() -> None:
            async with transactions.transaction(client) as tx:
                await _insert_deprecated_key(tx, old, "occupied", 60)
                await rows.KeyLookupRowsRepository(tx).rotate_key(old, {"key_alias": "lost"}, "occupied")

        with pytest.raises(transactions.UniqueViolation) as duplicate:
            await rotate_to_occupied_token()
        assert duplicate.value.sqlstate == "23505"
        assert await grace.record_by_token(old) is None
        unchanged: Final = await keys.record_by_token(old)
        assert unchanged is not None and unchanged.key_alias == "initial"
        async with transactions.transaction(client) as tx:
            rotated: Final = await rows.KeyLookupRowsRepository(tx).rotate_key(old, {"key_alias": "next"}, new)
            assert rotated is not None and (rotated.token, rotated.key_alias) == (new, "next")
            await _insert_deprecated_key(tx, old, new, 60)
        assert await keys.record_by_token(old) is None
        assert read_rows(
            'SELECT token FROM "LiteLLM_JWTKeyMapping" WHERE id=%s', ("rotation-claim",), database_url=writer
        ) == [{"token": new}]
        first: Final = await grace.record_by_token(old)
        assert first is not None and first.active_token_id == new
        async with transactions.transaction(client) as tx:
            await _insert_deprecated_key(tx, old, new, 120)
        extended: Final = await grace.record_by_token(old)
        assert extended is not None and (extended.id, extended.created_at) == (first.id, first.created_at)
        assert extended.revoke_at > first.revoke_at


@pytest.mark.asyncio
async def test_customer_writes_include_relations_and_identify_the_conflicting_customer(writer: str) -> None:
    async with connected_proxy_database(writer) as client:
        permissions: Final = await rows.ObjectPermissionRowsRepository(client).insert_permission({"agents": ["agent"]})
        budget: Final = await rows.BudgetRowsRepository(client).insert_values(
            {"budget_id": "linked-customer", "created_by": "creator", "updated_by": "creator", "max_budget": 23}
        )
        customers: Final = rows.EndUserRowsRepository(client)
        customer: Final = await customers.create_end_user(
            {
                "user_id": "linked-customer",
                "alias": "Customer Label",
                "budget_id": budget.budget_id,
                "object_permission_id": permissions.object_permission_id,
                "blocked": True,
            }
        )
        assert customer.litellm_budget_table is not None and customer.litellm_budget_table.max_budget == 23
        assert customer.object_permission is not None and customer.object_permission.agents == ["agent"]
        with pytest.raises(transactions.UniqueViolation) as duplicate:
            await customers.create_end_user({"user_id": customer.user_id})
        assert (duplicate.value.sqlstate, duplicate.value.constraint) == ("23505", "LiteLLM_EndUserTable_pkey")
        (by_alias,) = await customers.end_user_page("oMer lab", 2, 0)
        assert by_alias.user_id == customer.user_id and by_alias.blocked
        assert await customers.unblock_users([customer.user_id, customer.user_id, "absent"]) == 1
        edited: Final = await customers.change_end_user(customer.user_id, {"alias": None, "budget_id": None})
        assert edited is not None and edited.litellm_budget_table is None and not edited.blocked
        assert edited.object_permission is not None and edited.object_permission.agents == ["agent"]
        assert not await customers.end_user_page("oMer lab", 2, 0)
