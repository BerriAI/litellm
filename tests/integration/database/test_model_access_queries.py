import asyncio
import json
import uuid
from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from pydantic import JsonValue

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


@pytest.mark.asyncio
async def test_classifier_queries_agree_with_in_process_checks_for_wrapped_and_plain_json(writer: str) -> None:
    from litellm.router_strategy.auto_router.auto_router_model_naming import (
        GATED_AUTO_ROUTER_CAPABILITIES,
        OPERATOR_CLASSIFIER_PROMPT_FIELDS,
        claimed_capabilities,
    )
    from litellm.router_strategy.complexity_router.config import (
        DEFAULT_JEV_INSTRUCTIONS,
        LLM_CLASSIFIER_TYPES,
        ComplexityTier,
    )

    cases: Final[tuple[Mapping[str, object], ...]] = (
        {},
        {"classifier_type": "capability"},
        {"classifier_type": "llm_v2"},
        {"classifier_type": "heuristic_v2"},
        {"classifier_type": "hybrid", "local_heuristic": "heuristic_v2"},
        {"classifier_type": "heuristic_first", "local_heuristic": "heuristic_v2", "classification_prompt": "custom"},
        {"classifier_type": "custom", "tiers": {tier.value: {} for tier in ComplexityTier}},
        {"classifier_type": "custom", "tiers": {"operator": {}}},
        {"classifier_type": "custom", "tier_definitions": []},
        {"classifier_type": "llm_v2", "classification_examples": []},
        {"classifier_type": "llm_v2", "classification_prompt": None},
        {"classifier_type": "llm_v2", "classifier_llm_config": {"system_prompt": "custom"}},
        {
            "classifier_type": "oss_classifier",
            "opensource_classifier_config": {"instructions": DEFAULT_JEV_INSTRUCTIONS},
        },
        {"classifier_type": "jev", "jev_classifier_config": {"instructions": "custom"}},
        {"classifier_type": "heuristic", "classification_prompt": "ignored"},
    )
    ids: Final = tuple(uuid.uuid4().hex for _ in cases)
    for wrapped in (False, True):
        records: Final = tuple(
            {"id": key, "model": {"model": key, "complexity_router_config": config}}
            for key, config in zip(ids, cases, strict=True)
        )
        write_rows(
            """INSERT INTO "LiteLLM_ProxyModelTable" (model_id,model_name,litellm_params,created_by,updated_by)
               SELECT id, id, CASE WHEN %s::boolean THEN to_jsonb(model::text) ELSE model END, id, id
               FROM jsonb_to_recordset(%s::jsonb) AS entry(id text,model jsonb)
               ON CONFLICT (model_id) DO UPDATE SET litellm_params = EXCLUDED.litellm_params""",
            (str(wrapped), json.dumps(records)),
            database_url=writer,
        )
        async with connected_proxy_database(writer) as client:
            for capability in GATED_AUTO_ROUTER_CAPABILITIES:
                expected: Final = {
                    key for key, config in zip(ids, cases, strict=True) if capability in claimed_capabilities(config)
                }
                assert expected
                for excluded in ("", min(expected)):
                    found: Final = await rows.ProxyModelRowsRepository(client).routers_claiming_capability(
                        excluded,
                        capability.key,
                        tuple(tier.value for tier in ComplexityTier),
                        tuple(sorted(LLM_CLASSIFIER_TYPES)),
                        OPERATOR_CLASSIFIER_PROMPT_FIELDS,
                        DEFAULT_JEV_INSTRUCTIONS,
                    )
                    assert {row["model"] for row in found if row["model"] in ids} == expected - {excluded}


@pytest.mark.asyncio
async def test_two_writers_competing_for_the_last_router_slot_commit_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy.auth.litellm_license import LicenseCheck
    from litellm.proxy.management_endpoints.model_management_endpoints import _auto_router_capability_slot

    monkeypatch.delenv("LITELLM_LICENSE", raising=False)
    monkeypatch.setattr(proxy_server, "_license_check", LicenseCheck())
    params: Final = {
        "model": "auto_router/complexity_router",
        "complexity_router_config": {"classifier_type": "capability"},
    }
    with migrated_database() as url:
        async with connected_proxy_database(url) as client:

            async def claim(model_id: str) -> int:
                try:
                    async with _auto_router_capability_slot(client, effective_params=params, model_id=model_id) as tx:
                        assert tx is not None
                        await rows.ProxyModelRowsRepository(tx).insert_deployment(
                            {
                                "model_id": model_id,
                                "model_name": model_id,
                                "litellm_params": json.dumps(params),
                                "created_by": model_id,
                                "updated_by": model_id,
                            }
                        )
                except HTTPException as failure:
                    return failure.status_code
                return 200

            statuses: Final = await asyncio.gather(claim(uuid.uuid4().hex), claim(uuid.uuid4().hex))
            assert sorted(statuses) == [200, 403]
            assert len(await rows.ProxyModelRowsRepository(client).records()) == 1


@pytest.mark.asyncio
async def test_budget_pages_match_the_count_sort_durations_numerically_and_keep_unlimited_first(writer: str) -> None:
    from datetime import datetime, timezone

    from litellm.proxy.list_api.list_framework import AnyOf, Compare, IsNull, QueryPlan, SortKey, Within
    from litellm.proxy.management_endpoints.management_v1.budgets import BudgetListExecutor, BudgetListItem

    write_rows(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id,max_budget,budget_duration,created_at,created_by,updated_by,tpm_limit)
           SELECT id,cap,duration,ts,'owner','owner',9007199254740993 FROM (VALUES
              ('a_50%%',10,'10d',TIMESTAMP '2026-05-01'),
              ('b_50%%',10,'２d',TIMESTAMP '2026-05-01'),
              ('c_50%%',NULL,'daily',TIMESTAMP '2026-05-01'),
              ('d_50%%',20,'daily',TIMESTAMP '2026-04-30 23:59:59.999'),
              ('xx50x',50,'daily',TIMESTAMP '2026-05-01')
           ) AS budgets(id,cap,duration,ts)""",
        (),
        database_url=writer,
    )
    where: Final = (
        AnyOf(clauses=(Compare(field="budget_id", op="contains", value="_50%"),)),
        Compare(field="created_at", op="gte", value=datetime.fromisoformat("2026-05-01T09:00:00+09:00")),
    )
    order: Final = (
        SortKey(field="max_budget", descending=True),
        SortKey(field="budget_duration", descending=False),
        SortKey(field="budget_id", descending=False),
    )
    async with connected_proxy_database(writer) as client:
        listing: Final = BudgetListExecutor(client)
        assert await listing.count(where) == 3
        assert await listing.count((*where, IsNull(field="max_budget", negated=False))) == 1
        assert await listing.count((*where, Within(field="budget_duration", values=("daily", "10d")))) == 2
        front: Final = await listing.find_many(QueryPlan(where=where, order=order, take=2, skip=0))
        back: Final = await listing.find_many(QueryPlan(where=where, order=order, take=2, skip=2))
        assert [item.budget_id for item in (*front, *back)] == ["c_50%", "b_50%", "a_50%"]
        assert front[0].created_at == datetime(2026, 5, 1, tzinfo=timezone.utc)
        assert front[0].tpm_limit == 9007199254740993
        page: Final = await rows.BudgetRowsRepository(client).listed_budgets((), ("budget_id",), 1, 0, "", "")
        assert page[0].keys() == BudgetListItem.model_fields.keys()


@pytest.mark.asyncio
async def test_roster_pages_keep_literal_search_targets_and_apply_both_role_filters(writer: str) -> None:
    from litellm.proxy.list_api.list_framework import AnyOf, Compare, list_filters

    write_rows(
        """INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles)
           VALUES ('page-team',%s::jsonb), ('outside-team',%s::jsonb)""",
        (
            json.dumps(
                (
                    {"user_id": "z", "role": "user", "user_email": "One_50%"},
                    {"user_id": "a", "role": "user", "user_email": "Two_50%"},
                    {"user_id": "id_50%", "role": "user", "user_email": "ThreeX50Y"},
                    {"user_id": "b", "role": "admin", "user_email": "Four_50%"},
                )
            ),
            json.dumps(({"user_id": "outside", "role": "user", "user_email": "Five_50%"},)),
        ),
        database_url=writer,
    )
    where: Final = (
        Compare(field="role", op="eq", value="user"),
        AnyOf(clauses=(Compare(field="user_email", op="contains", value="_50%"),)),
    )
    async with connected_proxy_database(writer) as client:
        teams: Final = rows.TeamRowsRepository(client)
        assert await teams.count_roster("page-team", list_filters(where)) == 2
        page: Final = await teams.roster_page("page-team", list_filters(where), ("-spend", "position"), 1, 1)
        assert [item["user_id"] for item in page] == ["a"]
        conflicting: Final = list_filters((*where, Compare(field="role", op="eq", value="admin")))
        assert await teams.count_roster("page-team", conflicting) == 0
        assert not await teams.roster_page("page-team", conflicting, ("position",), 2, 0)


@pytest.mark.asyncio
async def test_identity_pages_limit_recent_visible_matching_events_before_deduplication(writer: str) -> None:
    from datetime import datetime, timezone

    write_rows(
        """INSERT INTO "LiteLLM_SpendLogs" (request_id,call_type,api_key,team_id,"user",end_user,"startTime","endTime")
           SELECT id,'chat','key',team,owner,identity,ts,ts FROM (VALUES
              ('a','own','me','old',TIMESTAMP '2026-05-02'),
              ('b','own','me','alpha',TIMESTAMP '2026-05-02'),
              ('c','shared','peer','z_50%%',TIMESTAMP '2026-05-02'),
              ('d','shared','peer','z_50%%',TIMESTAMP '2026-05-02'),
              ('e','private','other','hidden',TIMESTAMP '2026-05-02'),
              ('f','shared','peer','',TIMESTAMP '2026-05-02'),
              ('g','shared','peer','later',TIMESTAMP '2026-05-02 00:00:00.001')
           ) AS logs(id,team,owner,identity,ts)""",
        (),
        database_url=writer,
    )
    moment: Final = datetime(2026, 5, 2, tzinfo=timezone.utc)
    async with connected_proxy_database(writer) as client:
        logs: Final = rows.SpendLogRowsRepository(client)

        async def values(
            *,
            owner: str | None = "me",
            teams: tuple[str, ...] = ("shared",),
            all_rows: bool = False,
            scan: int = 3,
            end_user: bool = True,
            search: str | None = None,
            skip: int = 0,
        ) -> list[object]:
            page: Final = await logs.recent_identities(
                moment, moment, end_user, search, all_rows, owner, teams, scan, 5, skip
            )
            return [item["value"] for item in page]

        assert await values() == ["alpha", "z_50%"]
        assert await values(scan=2) == ["z_50%"]
        assert await values(skip=1) == ["z_50%"]
        assert await values(teams=()) == ["alpha", "old"]
        assert await values(owner=None, teams=()) == []
        assert await values(end_user=False, scan=10) == ["me", "peer"]
        assert await values(all_rows=True, scan=10) == ["alpha", "hidden", "old", "z_50%"]
        assert await values(search=r"%Z\_50\%%", scan=1) == ["z_50%"]


@pytest.fixture(scope="module")
def sorted_teams_database() -> Iterator[str]:
    with migrated_database() as url:
        write_rows(
            """INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by)
               VALUES ('scope-budget','owner','owner')""",
            (),
            database_url=url,
        )
        write_rows(
            """INSERT INTO "LiteLLM_OrganizationTable" (organization_id, organization_alias,budget_id,created_by,updated_by,models)
               SELECT id,id,'scope-budget','owner','owner','{}' FROM (VALUES ('org-1'),('org-2')) AS orgs(id)""",
            (),
            database_url=url,
        )
        write_rows(
            """INSERT INTO "LiteLLM_TeamTable" (team_id,team_alias,organization_id)
               VALUES ('a','Alpha','org-1'), ('b','Beta','org-1'), ('c','Alpha','org-2')""",
            (),
            database_url=url,
        )
        yield url


@pytest.mark.parametrize(
    ("where", "expected"),
    (
        ({}, ("a", "b", "c")),
        ({"OR": []}, ()),
        ({"AND": []}, ("a", "b", "c")),
        ({"team_id": "a"}, ("a",)),
        ({"team_alias": {"contains": "ALPHA", "mode": "insensitive"}}, ("a", "c")),
        ({"team_id": {"startsWith": "b"}}, ("b",)),
        ({"organization_id": {"in": ["org-1"]}}, ("a", "b")),
        (
            {
                "OR": [{"team_id": "b"}, {"team_alias": {"contains": "alpha", "mode": "insensitive"}}],
                "AND": [{"OR": [{"organization_id": "org-1"}, {"team_id": "c"}]}],
                "team_id": {"in": ["a", "c"]},
            },
            ("a", "c"),
        ),
        ({"team_id": "a' OR 1=1 --"}, ()),
    ),
)
@pytest.mark.asyncio
async def test_team_filters_preserve_search_and_authorization_intersection(
    sorted_teams_database: str, where: dict[str, JsonValue], expected: tuple[str, ...]
) -> None:
    from litellm.proxy.management_helpers.team_list_sorting import sorted_team_ids

    async with connected_proxy_database(sorted_teams_database) as client:
        ids: Final = await sorted_team_ids(client, where=where, sort_by="keys_count", descending=False, skip=0, take=5)
        assert ids == expected
        teams: Final = rows.TeamRowsRepository(client)
        assert await teams.count_listed_teams(where) == len(expected)
        page: Final = await teams.listed_teams(where, {"team_id": "asc"}, 5, 0)
        assert tuple(row.team_id for row in page) == expected


@pytest.mark.asyncio
async def test_user_filters_intersect_organization_scope_selected_ids_and_nullable_search_fields(
    sorted_teams_database: str,
) -> None:
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
    from litellm.proxy.management_endpoints.internal_user_endpoints import _check_duplicate_user_email
    from litellm.proxy.management_helpers.user_list_sorting import sorted_user_ids

    db: Final = sorted_teams_database
    write_rows(
        """INSERT INTO "LiteLLM_UserTable" (user_id,user_alias,user_email,teams,sso_user_id)
           VALUES ('u1','Alpha','test_1@example.invalid','{a}','s1'),
                  ('u2','Alpha',NULL,'{b}','s2'),
                  ('u3','Alpha',NULL,'{a}','s3')""",
        (),
        database_url=db,
    )
    write_rows(
        """INSERT INTO "LiteLLM_OrganizationMembership" (user_id,organization_id)
           VALUES ('u1','org-1'),('u2','org-1'),('u3','org-2')""",
        (),
        database_url=db,
    )
    write_rows(
        """INSERT INTO "LiteLLM_VerificationToken" (token,team_id,user_id)
           VALUES (gen_random_uuid()::text,%s,'u1'),(gen_random_uuid()::text,NULL,'u2')""",
        (UI_SESSION_TOKEN_TEAM_ID,),
        database_url=db,
    )
    scope: Final = {"organization_memberships": {"some": {"organization_id": {"in": ["org-1"]}}}}
    term: Final = {"contains": "ALP", "mode": "insensitive"}
    query: Final = {**scope, "OR": ({"user_email": term}, {"user_alias": term})}
    async with connected_proxy_database(db) as client:
        users: Final = rows.UserRowsRepository(client)
        assert await users.count_listed_users(query) == 2
        assert await users.count_listed_users({**scope, "OR": ({"user_email": term}, {"user_id": term})}) == 0
        assert await users.count_listed_users({**query, "sso_user_id": {"in": []}}) == 0
        assert await users.count_listed_users({**query, "teams": {"has": "a"}}) == 1
        selected: Final = {"AND": (query, {"user_id": {"in": ["u2", "u3"]}})}
        page: Final = await users.listed_users(selected, {"user_id": "asc"}, 10, 0)
        assert [item.user_id for item in page] == ["u2"]
        ids: Final = await sorted_user_ids(
            client,
            sort_by="key_count",
            descending=True,
            skip=0,
            take=2,
            role=None,
            user_ids=None,
            user_email=None,
            team=None,
            sso_user_ids=None,
            organization_ids="org-1",
            search="alpha",
        )
        assert ids == ("u2", "u1")
        await _check_duplicate_user_email("testX1@example.invalid", client)
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as conflict:
            await _check_duplicate_user_email(" TEST_1@example.invalid ", client)
        assert conflict.value.status_code == 409


@pytest.fixture(scope="module")
def key_directory() -> Iterator[str]:
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID

    with migrated_database() as url:
        write_rows(
            """INSERT INTO "LiteLLM_ProjectTable" (project_id,created_by,updated_by)
               VALUES ('linked','creator','creator')""",
            (),
            database_url=url,
        )
        write_rows(
            """INSERT INTO "LiteLLM_VerificationToken"
               (token, user_id, team_id, created_by, key_alias, agent_id, project_id, access_group_ids, expires, blocked)
               VALUES
               ('a','Alice',NULL,'other','First alias',NULL,NULL,'{}',NULL,FALSE),
               ('b','other','admin','other','Second alias','agent','linked','{group}',NULL,NULL),
               ('c','other','member','Alice','Third alias','agent',NULL,'{group}',now()-interval '2 days',NULL),
               ('d',NULL,'member','other','Fourth','agent','linked','{}',now()+interval '2 days',FALSE),
               ('e','other','former','Alice','Fifth alias','agent','linked','{group}',NULL,TRUE),
               ('f','other',NULL,'Alice','Sixth',NULL,NULL,'{}',now()-interval '2 days',TRUE),
               ('g','other','member','other','Seventh alias','agent',NULL,'{}',NULL,FALSE),
               ('h',NULL,'admin','other','Eighth',NULL,NULL,'{}',NULL,NULL),
               ('i','Alice',%s,'Alice','Hidden',NULL,NULL,'{}',NULL,FALSE),
               ('j','Alice','personal','other','',NULL,NULL,'{}',NULL,FALSE),
               ('k','','member','other',NULL,NULL,NULL,'{}',NULL,NULL)""",
            (UI_SESSION_TOKEN_TEAM_ID,),
            database_url=url,
        )
        write_rows(
            """INSERT INTO "LiteLLM_BudgetTable" (budget_id,created_by,updated_by)
               VALUES ('directory-budget','owner','owner')""",
            (),
            database_url=url,
        )
        write_rows(
            """INSERT INTO "LiteLLM_OrganizationTable" (organization_id,organization_alias,budget_id,created_by,updated_by)
               VALUES ('directory-org','directory','directory-budget','owner','owner')""",
            (),
            database_url=url,
        )
        write_rows(
            """UPDATE "LiteLLM_VerificationToken" SET organization_id='directory-org' WHERE token IN ('a','g')""",
            (),
            database_url=url,
        )
        yield url


@pytest.mark.asyncio
async def test_key_visibility_and_global_filters_agree_on_the_page_and_count(key_directory: str) -> None:
    from litellm.proxy.management_endpoints.key_management_endpoints import list_key_helper

    async with connected_proxy_database(key_directory) as client:

        async def visible(
            *,
            team: str | None = None,
            exclude: str | None = None,
            organization: str | None = None,
            creator: bool = False,
            admins: tuple[str, ...] = ("admin",),
            members: tuple[str, ...] | None = ("member", "admin"),
            agent: str | None = None,
            project: str | None = None,
            group: str | None = None,
            alias: str | None = None,
            partial: bool = False,
            token: str | None = None,
            search: str | None = None,
            owner: str | None = "Alice",
        ) -> list[str]:
            page: Final = await list_key_helper(
                prisma_client=client,
                page=1,
                size=20,
                user_id=owner,
                team_id=team,
                organization_id=organization,
                key_alias=alias,
                key_hash=token,
                exclude_team_id=exclude,
                sort_by="token",
                sort_order="asc",
                admin_team_ids=list(admins),
                member_team_ids=list(members) if members is not None else None,
                include_created_by_keys=creator,
                agent_id=agent,
                project_id=project,
                access_group_id=group,
                use_substring_matching=partial,
                use_key_alias_substring_matching=partial,
                search=search,
            )
            tokens: Final = [key for key in page["keys"] if isinstance(key, str)]
            assert page["total_count"] == len(tokens)
            return tokens

        assert await visible() == ["a", "b", "d", "h", "j"]
        assert await visible(team="member") == ["d"]
        assert await visible(team="admin") == ["b", "h"]
        assert await visible(owner=None) == ["b", "d", "h"]
        assert await visible(exclude="personal") == ["b", "d", "h"]
        assert await visible(creator=True) == ["a", "b", "c", "d", "f", "h", "j"]
        assert await visible(creator=True, members=(), admins=()) == ["a", "f", "j"]
        assert await visible(creator=True, members=None, admins=()) == ["a", "c", "e", "f", "j"]
        assert await visible(organization="directory-org", admins=(), members=()) == ["a"]
        assert await visible(organization="directory-org", admins=(), members=None, creator=True) == [
            "a",
            "c",
            "e",
            "f",
        ]
        assert await visible(creator=True, exclude="personal", admins=(), members=None, alias="Sixth", token="f") == [
            "f"
        ]
        assert await visible(creator=True, exclude="personal", admins=(), members=None, alias="Sixth", token="c") == []
        assert await visible(creator=True, agent="agent") == ["b", "c", "d"]
        assert await visible(creator=True, project="linked") == ["b", "d"]
        assert await visible(creator=True, group="group") == ["b", "c"]
        assert await visible(creator=True, project="linked", group="group") == ["b"]
        assert await visible(alias="Second alias") == ["b"]
        assert await visible(alias="ALIAS") == []
        assert await visible(alias="ALIAS", partial=True) == ["a", "b"]
        assert await visible(owner="LIC", admins=(), members=()) == []
        assert await visible(owner="LIC", admins=(), members=(), partial=True) == ["a", "j"]
        assert await visible(token="d") == ["d"]
        assert await visible(token="e") == []
        assert await visible(search="b") == ["b"]
        assert await visible(search="aLIAS") == ["a", "b"]
        assert await visible(search="Fifth") == []


@pytest.mark.asyncio
async def test_key_status_excludes_revoked_keys_from_live_status_but_expiration_filters_them(
    key_directory: str,
) -> None:
    from litellm.proxy.management_endpoints.key_management_endpoints import list_key_helper

    async with connected_proxy_database(key_directory) as client:

        async def visible(status: str | None, expires: str | None = None) -> list[str]:
            page: Final = await list_key_helper(
                prisma_client=client,
                page=1,
                size=20,
                user_id=None,
                team_id=None,
                organization_id=None,
                key_alias=None,
                key_hash=None,
                status=status,
                expires_filter=expires,
                sort_by="token",
                sort_order="asc",
            )
            tokens: Final = [key for key in page["keys"] if isinstance(key, str)]
            assert page["total_count"] == len(tokens)
            return tokens

        assert await visible("active") == ["a", "b", "d", "g", "h", "j", "k"]
        assert await visible("expired") == ["c"]
        assert await visible("revoked") == ["e", "f"]
        assert await visible("revoked", "active") == ["e"]
        assert await visible("revoked", "expired") == ["f"]
        assert await visible(None, "expired") == ["c", "f"]
        assert await visible(None, "active") == ["a", "b", "d", "e", "g", "h", "j", "k"]
        assert await visible(None, "unrecognized") == await visible(None)
        assert await visible("deleted") == []


@pytest.mark.asyncio
async def test_archived_key_pages_keep_grants_and_exact_filters_in_both_results_and_totals(writer: str) -> None:
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
    from litellm.models.verification_token import LiteLLM_DeletedVerificationToken
    from litellm.proxy.management_endpoints.key_management_endpoints import list_key_helper

    write_rows(
        """INSERT INTO "LiteLLM_DeletedVerificationToken" (id, token, key_alias, team_id, user_id, created_by)
           VALUES ('old', 'same', 'target', 'left', 'other', 'owner'),
                  ('new', 'same', 'target', 'current', 'other', 'owner'),
                  ('unrelated', 'different', 'target', 'current', 'other', 'owner'),
                  ('renamed', 'same', 'another', 'current', 'other', 'owner'),
                  ('session', 'same', 'target', %s, 'owner', 'owner')""",
        (UI_SESSION_TOKEN_TEAM_ID,),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:

        async def page(members: list[str] | None, number: int = 1) -> tuple[list[str | None], int]:
            result: Final = await list_key_helper(
                prisma_client=client,
                page=number,
                size=1,
                user_id="owner",
                team_id=None,
                organization_id=None,
                key_alias="target",
                key_hash="same",
                member_team_ids=members,
                include_created_by_keys=True,
                status="deleted",
                return_full_object=True,
                sort_by="token",
                sort_order="asc",
            )
            ids: Final = [key.id for key in result["keys"] if isinstance(key, LiteLLM_DeletedVerificationToken)]
            assert len(ids) == len(result["keys"])
            return ids, result["total_count"]

        assert await page(None) == (["new"], 2)
        assert await page(None, 2) == (["old"], 2)
        assert await page([]) == ([], 0)
        assert await page(["current"]) == (["new"], 1)
        assert await page(["left"]) == (["old"], 1)
        assert await page(["left"], 2) == ([], 1)


@pytest.mark.asyncio
async def test_alias_queries_deny_missing_identity_and_do_not_leak_session_tokens(key_directory: str) -> None:
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID

    async with connected_proxy_database(key_directory) as client:
        keys: Final = rows.KeyLookupRowsRepository(client)
        assert await keys.count_visible_aliases(UI_SESSION_TOKEN_TEAM_ID, False, None, (), None, None) == 0
        assert await keys.visible_aliases(UI_SESSION_TOKEN_TEAM_ID, False, None, (), None, None, 10, 0) == []
        assert await keys.count_visible_aliases(UI_SESSION_TOKEN_TEAM_ID, True, None, (), None, None) == 8
        assert (
            await keys.count_visible_aliases(UI_SESSION_TOKEN_TEAM_ID, False, "Alice", ["member"], "ALIAS", None) == 3
        )
        assert await keys.visible_aliases(
            UI_SESSION_TOKEN_TEAM_ID, False, "Alice", ["member"], "ALIAS", None, 1, 1
        ) == ["Seventh alias"]
        assert (
            await keys.visible_aliases(UI_SESSION_TOKEN_TEAM_ID, False, "Alice", ["member"], None, "former", 5, 0) == []
        )


@pytest.mark.asyncio
async def test_model_search_filters_before_paging_and_limits_byok_decryption_to_member_teams(writer: str) -> None:
    from litellm.proxy.proxy_server import ProxyConfig, _byok_row_outside_caller_teams, _fetch_db_models_for_search

    prefix: Final = uuid.uuid4().hex
    write_rows(
        """INSERT INTO "LiteLLM_ProxyModelTable" (model_id,model_name,litellm_params,model_info,blocked,created_by,updated_by)
           SELECT prefix || id, prefix || name, jsonb_build_object('model', 'openai/search-fixture'),
                  jsonb_build_object('team_id', team), blocked, prefix, prefix
             FROM (SELECT %s::text AS prefix) AS seed CROSS JOIN (VALUES
                  ('1','Paused', NULL, true), ('2','Loaded', NULL, false), ('3','Mine', 'member', false),
                  ('4','Theirs', 'outside', false), ('5','Shared', NULL, false)) AS v(id, name, team, blocked)""",
        (prefix,),
        database_url=writer,
    )
    async with connected_proxy_database(writer, writer_connections=1) as client:

        async def search(
            *, blocked: bool | None = None, size: int = 10, name: str | None = None, sort: str | None = None
        ) -> tuple[list[str], int]:
            found, count = await _fetch_db_models_for_search(
                client,
                ProxyConfig(),
                prefix.upper(),
                {prefix + "2"},
                1,
                1,
                size,
                sort,
                lambda info: _byok_row_outside_caller_teams(info, {"member"}),
                model_name=name,
                blocked=blocked,
            )
            return [str(model["model_name"]) for model in found], count

        assert await search(blocked=False, size=2) == ([prefix + "Mine"], 3)
        assert await search(blocked=False, size=1) == ([], 3)
        assert await search(blocked=False, size=1, sort="model_name") == ([prefix + "Mine", prefix + "Shared"], 3)
        assert await search(blocked=True) == ([prefix + "Paused"], 1)
        assert await search(name=prefix + "Mine") == ([prefix + "Mine"], 1)
        assert await search(name=prefix + "mine") == ([], 0)
        assert await search(name=prefix + "Theirs") == ([], 1)


@pytest.mark.asyncio
async def test_apply_search_filter_scopes_byok_to_caller_teams(writer: str) -> None:
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.proxy_server import ProxyConfig, _apply_search_filter_to_models

    prefix: Final = uuid.uuid4().hex
    write_rows(
        """INSERT INTO "LiteLLM_UserTable" (user_id,teams) VALUES (%s,ARRAY['member'])""",
        (prefix,),
        database_url=writer,
    )
    write_rows(
        """INSERT INTO "LiteLLM_ProxyModelTable" (model_id,model_name,litellm_params,model_info,created_by,updated_by)
           SELECT prefix || team, prefix || team, jsonb_build_object('model','openai/search-fixture'),
                  jsonb_build_object('team_id', team), prefix, prefix
             FROM (SELECT %s::text AS prefix) AS seed CROSS JOIN (VALUES ('member'), ('outside')) AS v(team)""",
        (prefix,),
        database_url=writer,
    )
    routed: Final[list[dict[str, object]]] = [
        {"model_name": prefix + "public", "model_info": {}},
        *(
            {
                "model_name": prefix + "router-" + team,
                "model_info": {"id": prefix + "loaded-" + team, "team_id": team, "db_model": True},
            }
            for team in ("member", "outside")
        ),
    ]
    async with connected_proxy_database(writer, writer_connections=1) as client:

        async def visible(role: LitellmUserRoles) -> tuple[set[str], int | None]:
            found, total = await _apply_search_filter_to_models(
                routed, prefix, client, ProxyConfig(), UserAPIKeyAuth(user_id=prefix, user_role=role)
            )
            return {str(row["model_name"]).removeprefix(prefix) for row in found}, total

        public: Final = {"public", "router-member", "member"}
        assert await visible(LitellmUserRoles.INTERNAL_USER) == (public, 4)
        assert await visible(LitellmUserRoles.PROXY_ADMIN) == (public | {"router-outside", "outside"}, 5)


@pytest.mark.asyncio
async def test_apply_search_filter_bounds_db_fetch_by_page_and_cap(writer: str) -> None:
    from litellm.proxy.proxy_server import _SORTED_SEARCH_DB_FETCH_CAP, ProxyConfig, _apply_search_filter_to_models

    prefix: Final = uuid.uuid4().hex
    count: Final = _SORTED_SEARCH_DB_FETCH_CAP + 1
    write_rows(
        """INSERT INTO "LiteLLM_ProxyModelTable" (model_id,model_name,litellm_params,model_info,created_by,updated_by)
           SELECT prefix || n, prefix || n, jsonb_build_object('model','openai/search-fixture'), '{}', prefix, prefix
             FROM (SELECT %s::text AS prefix) AS seed CROSS JOIN generate_series(1, %s) AS n""",
        (prefix, count),
        database_url=writer,
    )
    async with connected_proxy_database(writer, writer_connections=1) as client:

        async def size(page: int, sort: str | None) -> tuple[int, int | None]:
            found, total = await _apply_search_filter_to_models(
                [{"model_name": prefix}], prefix, client, ProxyConfig(), page=page, size=3, sort_by=sort
            )
            return len(found), total

        assert await size(1, None) == (3, count + 1)
        assert await size(2, None) == (6, count + 1)
        assert await size(1, "model_name") == (_SORTED_SEARCH_DB_FETCH_CAP + 1, count + 1)


@pytest.mark.asyncio
async def test_apply_search_filter_honours_exact_model_name_in_db_query(writer: str) -> None:
    from litellm.proxy.proxy_server import ProxyConfig, _apply_search_filter_to_models

    prefix: Final = uuid.uuid4().hex
    write_rows(
        """INSERT INTO "LiteLLM_ProxyModelTable" (model_id,model_name,litellm_params,model_info,created_by,updated_by)
           SELECT prefix || suffix, prefix || suffix, jsonb_build_object('model','openai/search-fixture'), '{}', prefix, prefix
             FROM (SELECT %s::text AS prefix) AS seed CROSS JOIN (VALUES ('One'), ('OneMore')) AS v(suffix)""",
        (prefix,),
        database_url=writer,
    )
    async with connected_proxy_database(writer, writer_connections=1) as client:

        async def search(term: str, name: str | None) -> tuple[list[str], int | None]:
            found, total = await _apply_search_filter_to_models([], term, client, ProxyConfig(), model_name=name)
            return [str(row["model_name"]) for row in found], total

        name: Final = prefix + "One"
        assert await search(name.lower(), name) == ([name], 1)
        assert await search(prefix + "other", name) == ([], 0)
        assert await search(name.lower(), None) == ([name, name + "More"], 2)


@pytest.mark.asyncio
async def test_registry_loads_an_exact_name_before_trying_the_requested_deployment_id(
    writer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.registry_read_through import _resync_model_deployments
    from litellm.repositories.model_repository import ModelRepository

    prefix: Final = uuid.uuid4().hex
    write_rows(
        """INSERT INTO "LiteLLM_ProxyModelTable" (model_id,model_name,litellm_params,model_info,created_by,updated_by)
           SELECT prefix || id, prefix || name, jsonb_build_object('model','openai/registry-fixture'),
                  jsonb_build_object('id',prefix || id), prefix, prefix
             FROM (SELECT %s::text AS prefix) AS seed
             CROSS JOIN (VALUES ('a','shared'), ('b','shared'), ('shared','other'), ('c','unrelated')) AS t(id,name)""",
        (prefix,),
        database_url=writer,
    )
    router: Final = Router(model_list=[])
    async with connected_proxy_database(writer) as client:
        models: Final = ModelRepository(client)
        matching: Final = await models.find_by_name(prefix + "shared")
        assert sorted(row.model_id for row in matching) == [prefix + "a", prefix + "b"]
        assert await models.find_by_name(prefix + "c") == []
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(proxy_server, "store_model_in_db", True)
        monkeypatch.setattr(proxy_server, "llm_router", router)
        monkeypatch.setattr(proxy_server, "llm_model_list", None)
        assert await _resync_model_deployments(prefix + "shared")
        assert router.registry().has_deployment(prefix + "a")
        assert router.registry().has_deployment(prefix + "b")
        assert not router.registry().has_deployment(prefix + "shared")
        assert not router.registry().has_deployment(prefix + "c")
        assert await _resync_model_deployments(prefix + "c")
        assert router.registry().has_deployment(prefix + "c")
        assert not await _resync_model_deployments(prefix + "missing")
