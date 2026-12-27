import uuid
from collections.abc import Iterator
from typing import Final

import pytest

from litellm.proxy._types import LiteLLMRoutes, SpecialModelNames, UserAPIKeyAuth
from litellm.repositories import rows
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database import write_rows
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
async def test_startup_distinguishes_absent_arrays_ui_keys_and_exact_management_route_lists(writer: str) -> None:
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
    from litellm.proxy.auth.legacy_empty_models_check import LegacyEmptyModelsCounts, count_legacy_empty_models_rows

    write_rows(
        """INSERT INTO "LiteLLM_VerificationToken" (token,team_id,models,allowed_routes,access_group_ids)
           SELECT gen_random_uuid()::text,team,models,allowed,groups FROM (VALUES
             (NULL,'{}'::text[],'{}'::text[],'{}'::text[]),
             (NULL,ARRAY[%s::text],'{}','{}'),
             ('shared','{}','{}','{}'),
             (%s,'{}','{}','{}'),
             (%s,'{}','{}','{allowed}'),
             (NULL,'{}',ARRAY[%s::text],'{}'),
             (NULL,'{}',ARRAY[%s::text],'{}'),
             (NULL,'{}',ARRAY[%s::text,%s::text],'{allowed}'),
             ('shared','{}','{}','{allowed}'),
             (NULL,'{}',NULL,'{}'),
             (NULL,'{}','{}',NULL),
             (NULL,NULL,'{}','{}')
           ) AS data(team,models,allowed,groups)""",
        (
            SpecialModelNames.all_team_models.value,
            UI_SESSION_TOKEN_TEAM_ID,
            UI_SESSION_TOKEN_TEAM_ID,
            LiteLLMRoutes.management_routes.name,
            LiteLLMRoutes.info_routes.name,
            LiteLLMRoutes.management_routes.name,
            LiteLLMRoutes.info_routes.name,
        ),
        database_url=writer,
    )
    write_rows(
        """INSERT INTO "LiteLLM_TeamTable" (team_id,models,access_group_ids)
           VALUES ('ordinary','{}','{}'),('grouped','{}','{allowed}'),('missing',NULL,'{}'),
                  ('empty','{}',NULL),('explicit','{latest}','{}')""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer, writer_connections=1) as client:
        assert await count_legacy_empty_models_rows(client) == LegacyEmptyModelsCounts(1, 1, 1, 1, 2, 1)
        (team,) = await rows.TeamRowsRepository(client).model_alias_warnings(("latest", "other"), 100)
        assert (team["team_id"], team["models"]) == ("explicit", ["latest"])


@pytest.mark.asyncio
async def test_directory_matching_uses_the_selected_identity_and_respects_the_writer_pin(writer: str) -> None:
    from litellm.proxy.common_utils.ldap_directory import DirectoryGroup
    from litellm.proxy.common_utils.ldap_sync import resolve_user_ids
    from litellm.repositories.user_repository import UserRepository
    from litellm.types.proxy.ldap_sync import LDAPSyncSettings

    settings: Final = LDAPSyncSettings(
        enabled=True,
        server_url="ldaps://directory.example.org",
        group_search_base="ou=groups,dc=example,dc=org",
        group_filter="(cn=project-*)",
        user_search_base="ou=people,dc=example,dc=org",
    )
    write_rows(
        """INSERT INTO "LiteLLM_UserTable" (user_id,sso_user_id)
           VALUES ('member','external'),('external','different')""",
        (),
        database_url=writer,
    )
    group: Final = DirectoryGroup("project", "project", ("external", "absent", "external"))
    with migrated_database() as replica:
        async with connected_proxy_database(writer, replica) as client:
            pinned: Final = UserRepository(client, use_writer=True)
            by_user: Final = settings.model_copy(update={"litellm_match_field": "user_id"})
            by_sso: Final = settings.model_copy(update={"litellm_match_field": "sso_user_id"})
            assert await resolve_user_ids(pinned, group, by_user) == frozenset({"external"})
            assert await resolve_user_ids(pinned, group, by_sso) == frozenset({"member"})
            assert await resolve_user_ids(UserRepository(client), group, by_user) == frozenset()
            assert await resolve_user_ids(UserRepository(client), group, by_sso) == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize("resource", ["files", "batches"])
async def test_paging_keeps_the_owner_and_provider_scope_in_both_directions_even_with_timestamp_ties(
    writer: str, resource: str
) -> None:
    from litellm.proxy.pass_through_endpoints.managed_id_codec import new_managed_id
    from litellm.proxy.pass_through_endpoints.managed_id_rewriter import list_passthrough_ids_from_db

    owner, other, team = (uuid.uuid4().hex for _ in range(3))
    auth: Final = UserAPIKeyAuth(user_id=owner, team_id=team)
    mine, shared, hidden = (new_managed_id("openai", uuid.uuid4().hex) for _ in range(3))
    foreign: Final = new_managed_id("azure", uuid.uuid4().hex)
    if resource == "files":
        write_rows(
            """INSERT INTO "LiteLLM_ManagedFileTable"
                  (id,unified_file_id,created_by,team_id,flat_model_file_ids,model_mappings,updated_at)
               SELECT gen_random_uuid()::text,managed,creator,team,ARRAY['_passthrough_provider:' || provider],'{}',NOW()
                 FROM (VALUES (%s,%s,NULL,'openai'),(%s,%s,%s,'openai'),(%s,%s,NULL,'openai'),(%s,%s,NULL,'azure'))
                  AS t(managed,creator,team,provider)""",
            (mine, owner, shared, other, team, hidden, other, foreign, owner),
            database_url=writer,
        )
    else:
        write_rows(
            """INSERT INTO "LiteLLM_ManagedObjectTable"
                  (id,unified_object_id,model_object_id,created_by,team_id,file_purpose,file_object,updated_at)
               SELECT gen_random_uuid()::text,managed,'passthrough:' || provider || ':' || managed,creator,team,'batch','{}',NOW()
                 FROM (VALUES (%s,%s,NULL,'openai'),(%s,%s,%s,'openai'),(%s,%s,NULL,'openai'),(%s,%s,NULL,'azure'))
                  AS t(managed,creator,team,provider)""",
            (mine, owner, shared, other, team, hidden, other, foreign, owner),
            database_url=writer,
        )
    async with connected_proxy_database(writer) as client:

        async def page(**params: str) -> tuple[str, bool]:
            result: Final = await list_passthrough_ids_from_db(
                "openai", f"/openai/v1/{resource}", auth, client, {"limit": "1", **params}
            )
            assert result is not None and len(result["data"]) == 1
            assert result["first_id"] == result["last_id"] == result["data"][0]["id"]
            assert result["first_id"] is not None
            return result["first_id"], result["has_more"]

        if resource == "files":
            negative: Final = await list_passthrough_ids_from_db(
                "openai", "/openai/v1/files", auth, client, {"limit": "-2"}
            )
            assert negative is not None and negative["data"] == [] and negative["has_more"] is True
        first, more = await page()
        second, done = await page(after=first)
        assert more and not done and {first, second} == {mine, shared}
        assert await page(before=second) == (first, False)
        assert await page(after=hidden) == (first, True)
        assert await page(after=foreign) == (first, True)


@pytest.mark.asyncio
async def test_passthrough_batch_replay_updates_the_snapshot_without_minting_another_id(writer: str) -> None:
    from litellm.proxy.pass_through_endpoints.managed_id_rewriter import (
        list_passthrough_ids_from_db,
        rewrite_response_ids,
    )

    owner: Final = UserAPIKeyAuth(user_id=uuid.uuid4().hex)
    raw: Final = "batch_" + uuid.uuid4().hex
    route: Final = "/openai/v1/batches"
    async with connected_proxy_database(writer) as client:
        created: Final = await rewrite_response_ids(
            "openai", "POST", route, {"id": raw, "status": "queued"}, owner, client, None
        )
        updated: Final = await rewrite_response_ids(
            "openai", "POST", route, {"id": raw, "status": "running"}, owner, client, None
        )
        assert created["id"] == updated["id"] and created["id"] != raw
        page: Final = await list_passthrough_ids_from_db("openai", route, owner, client)
        assert page is not None
        (item,) = page["data"]
        assert (item["id"], item["status"]) == (created["id"], "running")
