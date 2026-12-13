import uuid
from collections.abc import Mapping, Sequence
from typing import Final

import pytest
from pydantic import TypeAdapter

from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.change_requests.agent_resource import AgentResource
from litellm.proxy.change_requests.engine import ChangeRequests
from litellm.proxy.change_requests.types import Proposal, ProposeRequest, Refusal
from litellm.repositories.table_repositories import TeamRepository
from tests.integration._support.database import write_rows
from tests.integration.management._change_request_routed_world import new_agent, routed_world
from tests.integration.management._change_request_world import (
    ADMIN,
    BASE_URL,
    CARD_JSON,
    agent_rows,
    isolated_world,
    team_roster,
)

ANA: Final = UserAPIKeyAuth(user_id="ana", user_role=LitellmUserRoles.INTERNAL_USER)
TESS: Final = UserAPIKeyAuth(user_id="tess", user_role=LitellmUserRoles.INTERNAL_USER)
BEN: Final = UserAPIKeyAuth(user_id="ben", user_role=LitellmUserRoles.INTERNAL_USER)
CROWD: Final = 101


def _statuses(results: Sequence[Proposal | Refusal]) -> Sequence[int | str]:
    return [result.status_code if isinstance(result, Refusal) else result.status for result in results]


@pytest.mark.asyncio
async def test_by_default_a_team_admin_cannot_deploy_or_reject(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        proposal: Final = await world.propose_create(await world.team(admin="tess"))
        deployed: Final = await world.deploy(proposal, TESS)
        rejected: Final = await world.engine.reject(TESS, proposal.id, None, BASE_URL)
        written: Final = agent_rows(proposal.resource_id)
    assert _statuses([deployed, rejected]) == [403, 403]
    assert written == []


@pytest.mark.asyncio
async def test_with_team_admins_approving_an_admin_decides_their_own_teams_proposals_and_not_their_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        own_team: Final = await world.team(admin="tess")
        other_team: Final = await world.team(admin="uma")
        own: Final = await world.propose_create(own_team)
        to_reject: Final = await world.propose_create(own_team)
        other: Final = await world.propose_create(other_team)
        mine: Final = await world.propose_create(own_team, user_id="tess")
        results: Final = [
            await world.deploy(own, TESS),
            await world.engine.reject(TESS, to_reject.id, "not now", BASE_URL),
            await world.deploy(other, TESS),
            await world.deploy(mine, TESS),
            await world.deploy(to_reject, BEN),
        ]
        written: Final = [agent_rows(proposal.resource_id) for proposal in (own, other, mine)]
    assert _statuses(results) == ["deployed", "rejected", 403, 403, 403]
    assert isinstance(results[0], Proposal)
    assert (results[0].version, results[0].decided_by) == (1, "tess")
    assert [len(rows) for rows in written] == [1, 0, 0]


@pytest.mark.asyncio
async def test_a_team_admin_who_decides_a_create_again_is_told_it_is_already_decided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uma: Final = UserAPIKeyAuth(user_id="uma", user_role=LitellmUserRoles.INTERNAL_USER)
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        proposal: Final = await world.propose_create(await world.team(admin="tess"))
        results: Final = [
            await world.deploy(proposal, TESS),
            await world.deploy(proposal, TESS),
            await world.engine.reject(TESS, proposal.id, None, BASE_URL),
            await world.deploy(proposal, uma),
        ]
        written: Final = agent_rows(proposal.resource_id)
    assert _statuses(results) == ["deployed", 409, 409, 403]
    assert len(written) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("deploy", [True, False], ids=("deploy", "reject"))
async def test_a_create_deployed_during_the_team_admin_check_is_already_decided(
    monkeypatch: pytest.MonkeyPatch, deploy: bool
) -> None:
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        proposal: Final = await world.propose_create(await world.team(admin="tess"))

        async def team_after_root_deploys(team_id: str) -> LiteLLM_TeamTable:
            winner: Final = await world.deployed(proposal)
            assert winner.decided_by == "root"
            team: Final = await team_roster(world.client, team_id)
            assert team is not None
            return team

        engine: Final = ChangeRequests(
            world.client, {"agent": AgentResource(world.client)}, team_after_root_deploys, team_admins_approve=True
        )
        result: Final = (
            await engine.deploy(TESS, proposal.id, BASE_URL)
            if deploy
            else await engine.reject(TESS, proposal.id, None, BASE_URL)
        )
        written: Final = agent_rows(proposal.resource_id)
    assert result == Refusal(status_code=409, detail=f"Change request {proposal.id} is already decided")
    assert [row["version"] for row in written] == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [False, True])
async def test_an_existing_agent_from_before_versioning_still_needs_a_proxy_admin(
    monkeypatch: pytest.MonkeyPatch, deleted: bool
) -> None:
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        team: Final = await world.team(admin="tess")
        agent_id: Final = await world.admin_agent()
        write_rows('UPDATE "LiteLLM_AgentsTable" SET version = 0 WHERE agent_id = %s', (agent_id,))
        write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s', (agent_id,))
        proposal: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=agent_id, change={"agent_name": "renamed"}), team
        )
        if deleted:
            write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,))
        deployed: Final = await world.deploy(proposal, TESS)
        rejected: Final = await world.engine.reject(TESS, proposal.id, None, BASE_URL)
        written: Final = agent_rows(agent_id)
    assert proposal.made_from == 0
    assert _statuses([deployed, rejected]) == [403, 403]
    assert [row["version"] for row in written] == ([] if deleted else [0])


@pytest.mark.asyncio
async def test_a_team_admin_decides_a_create_but_a_change_to_an_existing_agent_needs_a_proxy_admin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renamed: Final = f"renamed-{uuid.uuid4().hex}"
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        team: Final = await world.team(admin="tess")
        agent_id: Final = await world.admin_agent()
        update: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=agent_id, change={"agent_name": renamed}), team
        )
        delete: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=agent_id, change=None), team
        )
        create: Final = await world.propose_create(team)
        before: Final = agent_rows(agent_id)
        refused: Final = [
            await world.deploy(update, TESS),
            await world.engine.reject(TESS, update.id, None, BASE_URL),
            await world.deploy(delete, TESS),
        ]
        untouched: Final = agent_rows(agent_id)
        created: Final = await world.deploy(create, TESS)
        updated: Final = await world.deploy(update, ADMIN)
        after: Final = agent_rows(agent_id)
    assert _statuses(refused) == [403, 403, 403]
    assert untouched == before
    assert _statuses([created, updated]) == ["deployed", "deployed"]
    assert [row["agent_name"] for row in after] == [renamed]


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY])
async def test_a_view_only_user_who_administers_a_team_cannot_decide_its_proposals(
    monkeypatch: pytest.MonkeyPatch, role: LitellmUserRoles
) -> None:
    viewer: Final = UserAPIKeyAuth(user_id="tess", user_role=role)
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        proposal: Final = await world.propose_create(await world.team(admin="tess"))
        refused: Final = [
            await world.deploy(proposal, viewer),
            await world.engine.reject(viewer, proposal.id, None, BASE_URL),
        ]
        written: Final = agent_rows(proposal.resource_id)
        still: Final = await world.engine.get(ADMIN, proposal.id, BASE_URL)
    assert _statuses(refused) == [403, 403]
    assert written == []
    assert isinstance(still, Proposal)
    assert still.status == "proposed"


@pytest.mark.asyncio
@pytest.mark.parametrize(("approving", "reads_own_team"), [(True, True), (False, False)])
async def test_a_team_admin_reads_and_lists_their_own_teams_proposals_only_when_team_admins_approve(
    monkeypatch: pytest.MonkeyPatch, approving: bool, reads_own_team: bool
) -> None:
    async with isolated_world(monkeypatch, team_admins_approve=approving) as world:
        own_team: Final = await world.team(admin="tess")
        other_team: Final = await world.team(admin="uma")
        own: Final = await world.propose_create(own_team)
        other: Final = await world.propose_create(other_team)
        ids: Final = {own.id, other.id}
        read: Final = [await world.engine.get(TESS, proposal.id, BASE_URL) for proposal in (own, other)]
        by_member: Final = await world.engine.get(BEN, own.id, BASE_URL)
        listed: Final = {proposal.id for proposal in await world.engine.list(TESS, None, BASE_URL)} & ids
        listed_for_member: Final = {proposal.id for proposal in await world.engine.list(BEN, None, BASE_URL)} & ids
    assert [isinstance(result, Proposal) for result in read] == [reads_own_team, False]
    assert isinstance(by_member, Refusal)
    assert listed == ({own.id} if reads_own_team else set())
    assert listed_for_member == set()


@pytest.mark.asyncio
async def test_a_team_reviewer_sees_the_upstream_and_hidden_fields_in_both_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value: Final = uuid.uuid4().hex
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        team: Final = await world.team(admin="tess")
        request: Final = ProposeRequest(
            resource_type="agent",
            change={
                "agent_name": f"review-{uuid.uuid4().hex}",
                "agent_card_params": CARD_JSON,
                "static_headers": {"X-Example": value},
                "extra_headers": ["X-Request"],
            },
        )
        proposal: Final = await world.propose(request, team)
        detail: Final = await world.engine.get(TESS, proposal.id, BASE_URL)
        listed: Final = await world.engine.list(TESS, "proposed", BASE_URL)
        preview: Final = next(item for item in listed if item.id == proposal.id)
    assert isinstance(detail, Proposal) and detail == preview
    assert detail.config is not None
    card: Final = detail.config["agent_card_params"]
    assert isinstance(card, dict) and card["url"] == CARD_JSON["url"]
    assert detail.hidden_changes == ("static_headers", "extra_headers")
    assert detail.config["static_headers"] is None and value not in detail.model_dump_json()
    assert proposal.config is not None and proposal.config["agent_card_params"] != card


@pytest.mark.asyncio
async def test_team_review_marks_a_card_url_that_may_contain_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    secret: Final = uuid.uuid4().hex
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        request: Final = ProposeRequest(
            resource_type="agent",
            change={
                "agent_name": f"review-{uuid.uuid4().hex}",
                "agent_card_params": {**CARD_JSON, "url": f"https://93.184.215.14/a2a?token={secret}"},
            },
        )
        proposal: Final = await world.propose(request, await world.team(admin="tess"))
        detail: Final = await world.engine.get(TESS, proposal.id, BASE_URL)
        refused: Final = await world.deploy(proposal, TESS)
        approved: Final = await world.deploy(proposal, ADMIN)
    assert isinstance(detail, Proposal) and detail.config is not None
    card: Final = detail.config["agent_card_params"]
    assert isinstance(card, dict) and card["url"] == "REDACTED_BY_LITELM"
    assert secret not in detail.model_dump_json()
    assert _statuses([refused, approved]) == [403, "deployed"]


@pytest.mark.asyncio
async def test_team_review_scope_excludes_view_only_roster_admins_and_existing_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    viewer: Final = TESS.model_copy(update={"user_role": LitellmUserRoles.INTERNAL_USER_VIEW_ONLY})
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        team: Final = await world.team(admin="tess")
        new: Final = await world.propose_create(team)
        edit: Final = await world.propose(
            ProposeRequest(
                resource_type="agent", resource_id=await world.admin_agent(), change={"agent_name": "renamed"}
            ),
            team,
        )
        reads: Final = [
            await world.engine.get(viewer, new.id, BASE_URL),
            await world.engine.get(TESS, edit.id, BASE_URL),
        ]
        queue: Final = await world.engine.list(viewer, "proposed", BASE_URL)
        eligible: Final = await world.engine.list(TESS, "proposed", BASE_URL)
    assert _statuses(reads) == [404, 404]
    assert not {new.id, edit.id}.intersection(item.id for item in queue)
    assert [item.id for item in eligible if item.team_id == team] == [new.id]


@pytest.mark.asyncio
async def test_a_recreated_team_does_not_inherit_its_predecessors_proposals(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        team: Final = await world.team(admin="uma")
        original: Final = await world.propose_create(team)
        write_rows('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team,))
        replacement: Final = await TeamRepository(world.client, use_writer=True).table.create(
            data={"team_id": team, "members_with_roles": '[{"role":"admin","user_id":"tess"}]'}
        )
        write_rows(
            'UPDATE "LiteLLM_TeamTable" SET created_at = %s WHERE team_id = %s',
            (original.created_at.replace(tzinfo=None), replacement.team_id),
        )
        actions: Final = [
            await world.engine.get(TESS, original.id, BASE_URL),
            await world.deploy(original, TESS),
            await world.engine.reject(TESS, original.id, None, BASE_URL),
        ]
        listed: Final = await world.engine.list(TESS, None, BASE_URL)
        written: Final = agent_rows(original.resource_id)
    assert _statuses(actions) == [404, 403, 403]
    assert original.id not in {item.id for item in listed}
    assert written == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "decided_status"),
    [({}, 403), ({"change_request_approvers": ["proxy_admin", "team_admin"]}, 200)],
    ids=("default", "team_admin_listed"),
)
async def test_the_routes_let_a_team_admin_decide_and_list_only_when_the_setting_lists_team_admin(
    monkeypatch: pytest.MonkeyPatch, settings: Mapping[str, object], decided_status: int
) -> None:
    roster: Final = [{"user_id": "ana", "role": "user"}, {"user_id": "tess", "role": "admin"}]
    async with routed_world(monkeypatch, settings) as world:
        team: Final = await world.team(roster)
        deleted_team: Final = await world.team(roster)
        ana: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
        ana_on_deleted_team: Final = ana.model_copy(update={"team_id": deleted_team})
        tess: Final = UserAPIKeyAuth(user_id="tess", user_role=LitellmUserRoles.INTERNAL_USER)
        async with world.signed_in(ana) as as_ana, world.signed_in(ana_on_deleted_team) as as_ana_there:
            proposed: Final = await as_ana.post(
                "/v1/change_requests", json={"resource_type": "agent", "change": new_agent()}
            )
            orphaned: Final = await as_ana_there.post(
                "/v1/change_requests", json={"resource_type": "agent", "change": new_agent()}
            )
        write_rows('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', (deleted_team,))
        async with world.signed_in(tess) as as_tess:
            decided: Final = await as_tess.post(
                f"/v1/change_requests/{proposed.json()['id']}/decide", json={"deploy": True}
            )
            listed: Final = await as_tess.get("/v1/change_requests")
    assert (proposed.status_code, orphaned.status_code) == (200, 200)
    assert decided.status_code == decided_status
    assert listed.status_code == 200
    listed_ids: Final = {proposal.id for proposal in TypeAdapter(list[Proposal]).validate_json(listed.content)}
    assert orphaned.json()["id"] not in listed_ids
    assert (proposed.json()["id"] in listed_ids) is (decided_status == 200)
    if decided_status == 200:
        assert (decided.json()["status"], decided.json()["decided_by"]) == ("deployed", "tess")


@pytest.mark.asyncio
@pytest.mark.parametrize("as_admin", [False, True], ids=("member", "team_admin"))
async def test_the_newest_page_holds_only_what_the_caller_may_read_however_many_newer_rows_another_team_has(
    monkeypatch: pytest.MonkeyPatch, as_admin: bool
) -> None:
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        author_id: Final = f"member-{uuid.uuid4().hex}"
        admin_id: Final = f"admin-{uuid.uuid4().hex}"
        author: Final = ANA.model_copy(update={"user_id": author_id})
        admin: Final = TESS.model_copy(update={"user_id": admin_id})
        caller: Final = admin if as_admin else author
        team: Final = await world.team(admin=admin_id, members=({"user_id": author_id, "role": "user"},))
        other_team: Final = await world.team(admin="uma")
        mine: Final = await world.propose_create(team, user_id=author_id)
        write_rows(
            "UPDATE \"LiteLLM_ResourceVersion\" SET created_at = now() - interval '1 hour' WHERE id = %s", (mine.id,)
        )
        crowd: Final = f"cr-crowd-{uuid.uuid4().hex}-"
        write_rows(
            'INSERT INTO "LiteLLM_ResourceVersion" '
            "(id, resource_type, resource_id, made_from, from_proposal, status, team_id, created_by, created_at) "
            "SELECT %s || n::text, 'agent', %s || n::text, NULL, TRUE, 'proposed', %s, 'ben', now() - interval '30 minutes' "
            "FROM generate_series(1, %s) AS n",
            (crowd, crowd, other_team, CROWD),
        )
        world.cleanup.callback(write_rows, 'DELETE FROM "LiteLLM_ResourceVersion" WHERE id LIKE %s', (f"{crowd}%",))
        listed: Final = await world.engine.list(caller, None, BASE_URL)
        write_rows(
            'UPDATE "LiteLLM_ResourceVersion" SET team_id = %s, review_team_id = %s, created_by = %s WHERE team_id = %s',
            (team, team, author_id, other_team),
        )
        full: Final = await world.engine.list(caller, "proposed", BASE_URL)
        own: Final = await world.propose_create(team, user_id=admin_id)
        write_rows(
            "UPDATE \"LiteLLM_ResourceVersion\" SET created_at = now() - interval '1 hour' WHERE id = %s", (own.id,)
        )
        personal: Final = await world.engine.list(admin, "proposed", BASE_URL, mine=True)
        rejected: Final = await world.engine.list(caller, "rejected", BASE_URL)
        await world.engine.withdraw(author, mine.id, BASE_URL)
        withdrawn: Final = await world.engine.list(caller, "withdrawn", BASE_URL)
    assert mine.id in {proposal.id for proposal in listed}
    assert not [proposal for proposal in listed if proposal.team_id == other_team]
    assert [proposal.id for proposal in personal if proposal.team_id == team] == [own.id]
    assert len(full) == 100
    assert mine.id not in {proposal.id for proposal in full}
    assert not [proposal for proposal in rejected if proposal.team_id == team]
    assert mine.id in {proposal.id for proposal in withdrawn}


@pytest.mark.asyncio
async def test_listing_proposals_for_more_teams_than_postgres_can_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix: Final = f"cr-roster-{uuid.uuid4().hex}-"
    caller: Final = TESS.model_copy(update={"user_id": prefix})
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        write_rows(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles, admins, members, models) '
            "SELECT %s || n::text, jsonb_build_array(jsonb_build_object('user_id', %s::text, 'role', 'admin')), "
            "'{}', '{}', '{}' FROM generate_series(1, 32768) AS n",
            (prefix, prefix),
        )
        world.cleanup.callback(write_rows, 'DELETE FROM "LiteLLM_TeamTable" WHERE team_id LIKE %s', (f"{prefix}%",))
        team: Final = await world.team(admin=prefix)
        proposal: Final = await world.propose_create(team)
        listed: Final = await world.engine.list(caller, "proposed", BASE_URL)
    assert [row.id for row in listed] == [proposal.id]


@pytest.mark.asyncio
async def test_removing_the_admin_from_the_roster_takes_effect_before_the_next_read_or_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        team: Final = await world.team(admin="tess")
        proposal: Final = await world.propose_create(team)
        before: Final = await world.engine.get(TESS, proposal.id, BASE_URL)
        write_rows('UPDATE "LiteLLM_TeamTable" SET members_with_roles = %s WHERE team_id = %s', ("[]", team))
        after: Final = await world.engine.get(TESS, proposal.id, BASE_URL)
        listed: Final = await world.engine.list(TESS, None, BASE_URL)
        deployed: Final = await world.deploy(proposal, TESS)
        rejected: Final = await world.engine.reject(TESS, proposal.id, None, BASE_URL)
        written: Final = agent_rows(proposal.resource_id)
    assert _statuses([before, after, deployed, rejected]) == ["proposed", 404, 403, 403]
    assert proposal.id not in {row.id for row in listed}
    assert written == []


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_team", [False, True])
async def test_creating_a_proposal_returns_a_conflict_if_the_team_disappears(
    monkeypatch: pytest.MonkeyPatch,
    replace_team: bool,
) -> None:
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()

        async def remove_after_lookup(team_id: str) -> LiteLLM_TeamTable | None:
            roster: Final = await team_roster(world.client, team_id)
            write_rows('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,))
            if replace_team:
                write_rows('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s)', (team_id,))
            return roster

        engine: Final = ChangeRequests(world.client, {"agent": AgentResource(world.client)}, remove_after_lookup)
        request: Final = ProposeRequest.model_validate({"resource_type": "agent", "change": new_agent()})
        result: Final = await engine.propose(ANA.model_copy(update={"team_id": team}), request, BASE_URL)
        assert isinstance(result, Refusal) and result.status_code == 409
        assert not [item for item in await engine.list(ADMIN, None, BASE_URL) if item.team_id == team]
