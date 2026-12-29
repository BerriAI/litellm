import asyncio
import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from litellm.proxy import proxy_server
from litellm.proxy.auth.auth_checks import get_team_object
from litellm.proxy.auth.host.steps.team_member_add import add_team_member
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
from litellm.proxy.utils import ProxyLogging
from litellm.redis.stores.auth_cache import AuthObject
from tests.unit.proxy.rust_auth_stores import RustAuthStores

TEAM: Final = {
    "team_id": "team-a",
    "team_alias": "Team A",
    "members_with_roles": [{"user_id": "old", "user_email": "old@corp.invalid", "role": "admin"}],
}


class _OrganizationWriter:
    """The writer connection, recording who the step adds to the team's organization and who was on the team by then."""

    def __init__(self, stores: RustAuthStores, error: Exception | None = None, inserted: int = 1) -> None:
        self._stores: Final = stores
        self._error: Final = error
        self._inserted: Final = inserted
        self.added: tuple[tuple[object, ...], ...] = ()

    async def execute_raw(self, query: str, *args: object) -> int:
        assert 'INSERT INTO "LiteLLM_OrganizationMembership"' in query
        assert self._stores.team_membership.adds == []
        if self._error is not None:
            raise self._error
        self.added = (*self.added, args)
        return self._inserted


async def _add(cache: UserApiKeyCache | None = None, writer: object = None) -> None:
    """Runs the step with a Prisma client that has no table, so any statement it sent through Prisma would fail
    unless ``writer`` takes it."""
    user_api_key_cache: Final = cache or UserApiKeyCache()
    await add_team_member(
        SimpleNamespace(writer_db=writer),  # pyright: ignore[reportArgumentType]  # the step must not reach Prisma
        user_api_key_cache,
        ProxyLogging(user_api_key_cache=user_api_key_cache),
        "default_user_id",
        "new",
        "team-a",
    )


@pytest.mark.asyncio
async def test_a_user_is_added_through_the_repository_and_the_rows_the_add_changed_leave_the_cache(
    rust_auth_stores: RustAuthStores,
) -> None:
    rust_auth_stores.team.rows["team-a"] = TEAM
    cache: Final = UserApiKeyCache()
    changed: Final = (
        AuthObject.team("team-a"),
        AuthObject.team_alias("Team A"),
        AuthObject.user("new"),
        AuthObject.team_membership_reservation(user_id="new", team_id="team-a"),
        AuthObject.team_membership(team_id="team-a", user_id="new"),
    )
    bystander: Final = AuthObject.user("bystander")
    for key in (*changed, bystander):
        await cache.async_set_cache(key=key, value={"cached": key.key})

    await _add(cache)

    assert rust_auth_stores.team_membership.adds == [("new", "team-a", None)]
    assert [await cache.async_get_cache(key=key) for key in (*changed, bystander)] == [
        *(None for _ in changed),
        {"cached": "bystander"},
    ]


@pytest.mark.asyncio
async def test_the_team_a_member_was_just_added_to_stays_readable_for_auth_while_the_replica_lags(
    rust_auth_stores: RustAuthStores,
) -> None:
    rust_auth_stores.team.writer = {"team-a": TEAM}

    async def commit_the_roster_once_added() -> None:
        if rust_auth_stores.team_membership.adds:
            rust_auth_stores.team.writer = {
                "team-a": {
                    **TEAM,
                    "members_with_roles": [*TEAM["members_with_roles"], {"user_id": "new", "role": "user"}],
                }
            }

    rust_auth_stores.team.during_writer_read = commit_the_roster_once_added
    cache: Final = UserApiKeyCache()

    await _add(cache)

    team: Final = await get_team_object(
        team_id="team-a",
        prisma_client=MagicMock(db=RoutingPrismaWrapper(writer=MagicMock(), reader=MagicMock())),
        user_api_key_cache=cache,
        for_auth=True,
        auth_user_id="new",
    )
    assert (team.team_id, [member.user_id for member in team.members_with_roles]) == ("team-a", ["new"])


@pytest.mark.asyncio
async def test_the_audit_log_records_the_roster_the_add_stored_not_the_one_read_before_its_lock(
    rust_auth_stores: RustAuthStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    old: Final = {"user_id": "old", "user_email": "old@corp.invalid", "role": "admin"}
    racer: Final = {"user_id": "racer", "user_email": "racer@corp.invalid", "role": "user"}
    rust_auth_stores.team.rows["team-a"] = TEAM
    rust_auth_stores.team_membership.roster_before = (old, racer)
    rust_auth_stores.team_membership.roster_email = "new@corp.invalid"
    recorded: Final[list[tuple[object, object]]] = []  # mutable-ok: collects what the audit writer is handed

    async def record(*, before_value: str, after_value: str, **_: object) -> None:
        recorded.append((json.loads(before_value), json.loads(after_value)))

    monkeypatch.setattr("litellm.store_audit_logs", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.management_helpers.audit_logs.create_object_audit_log", record)

    await _add()
    await asyncio.sleep(0)

    new: Final = {"user_id": "new", "user_email": "new@corp.invalid", "role": "user"}
    assert recorded == [
        (
            {"team_alias": "Team A", "members_with_roles": [old, racer]},
            {"team_alias": "Team A", "members_with_roles": [old, racer, new]},
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "linked"), [({"team-default": {"budget_id": "team-default"}}, "team-default"), ({}, None)]
)
async def test_a_member_is_linked_to_the_teams_default_member_budget_while_that_budget_exists(
    rust_auth_stores: RustAuthStores, stored: dict[str, dict[str, object]], linked: str | None
) -> None:
    rust_auth_stores.team.rows["team-a"] = {**TEAM, "metadata": {"team_member_budget_id": "team-default"}}
    rust_auth_stores.budget.rows.update(stored)

    await _add()

    assert rust_auth_stores.team_membership.adds == [("new", "team-a", linked)]
    assert rust_auth_stores.team_membership.own_budgets == {}


@pytest.mark.asyncio
async def test_a_default_member_budget_the_replica_has_not_received_yet_is_still_linked(
    rust_auth_stores: RustAuthStores,
) -> None:
    rust_auth_stores.team.rows["team-a"] = {**TEAM, "metadata": {"team_member_budget_id": "team-default"}}
    rust_auth_stores.budget.writer = {"team-default": {"budget_id": "team-default"}}

    await _add()

    assert rust_auth_stores.team_membership.adds == [("new", "team-a", "team-default")]


@pytest.mark.asyncio
async def test_a_member_of_a_team_with_default_member_models_gets_its_own_budget_in_the_member_adds_transaction(
    rust_auth_stores: RustAuthStores,
) -> None:
    rust_auth_stores.team.rows["team-a"] = {
        **TEAM,
        "default_team_member_models": ["gpt-4o"],
        "metadata": {"team_member_budget_id": "team-default"},
    }
    before: Final = datetime.now(timezone.utc).timestamp()

    rust_auth_stores.budget.rows["team-default"] = {"budget_id": "team-default", "budget_duration": "30d"}

    await _add()

    ((user_id, team_id, budget_id),) = rust_auth_stores.team_membership.adds
    models, duration, reset_at, created_by, updated_by = rust_auth_stores.team_membership.own_budgets[str(budget_id)]
    assert (user_id, team_id, uuid.UUID(str(budget_id)).version) == ("new", "team-a", 4)
    assert (tuple(models), duration, created_by, updated_by) == (
        ("gpt-4o",),
        "30d",
        "default_user_id",
        "default_user_id",
    )
    assert reset_at is not None and reset_at > before


@pytest.mark.asyncio
async def test_an_add_that_does_not_land_keeps_the_cached_user_and_adds_no_budget(
    rust_auth_stores: RustAuthStores,
) -> None:
    rust_auth_stores.team.rows["team-a"] = {**TEAM, "default_team_member_models": ["gpt-4o"]}
    rust_auth_stores.team_membership.add_outcome = "already_member"
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(key=AuthObject.user("new"), value={"cached": "user"})

    await _add(cache)

    assert rust_auth_stores.team_membership.own_budgets == {}
    assert await cache.async_get_cache(key=AuthObject.user("new")) == {"cached": "user"}


@pytest.mark.asyncio
async def test_an_add_that_fails_raises_what_the_repository_raised(rust_auth_stores: RustAuthStores) -> None:
    rust_auth_stores.team.rows["team-a"] = {**TEAM, "default_team_member_models": ["gpt-4o"]}
    outage: Final = ConnectionError("database unreachable")
    rust_auth_stores.team_membership.add_error = outage

    with pytest.raises(ConnectionError) as raised:
        await _add()

    assert raised.value is outage


@pytest.mark.asyncio
async def test_a_user_the_roster_already_lists_is_not_added_again(rust_auth_stores: RustAuthStores) -> None:
    rust_auth_stores.team.rows["team-a"] = {
        **TEAM,
        "default_team_member_models": ["gpt-4o"],
        "members_with_roles": [{"user_id": "new", "role": "user"}],
    }
    await _add()

    assert (rust_auth_stores.team_membership.adds, rust_auth_stores.team_membership.own_budgets) == ([], {})


@pytest.mark.asyncio
@pytest.mark.parametrize(("outcome", "gone"), [("team_missing", "Team=team-a"), ("user_missing", "User=new")])
async def test_an_add_whose_team_or_user_was_deleted_meanwhile_is_refused_naming_what_is_gone(
    rust_auth_stores: RustAuthStores, outcome: str, gone: str
) -> None:
    rust_auth_stores.team.rows["team-a"] = TEAM
    rust_auth_stores.team_membership.add_outcome = outcome  # pyright: ignore[reportAttributeAccessIssue]  # parametrized over the literal's values

    with pytest.raises(HTTPException) as refused:
        await _add()

    assert (refused.value.status_code, refused.value.detail) == (
        404,
        {"error": f"{gone} was deleted while this member add was running"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [True, False])
async def test_strict_membership_adds_the_user_to_the_teams_organization_before_the_team(
    rust_auth_stores: RustAuthStores, monkeypatch: pytest.MonkeyPatch, strict: bool
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)
    rust_auth_stores.team.rows["team-a"] = {**TEAM, "organization_id": "org-1"}
    writer: Final = _OrganizationWriter(rust_auth_stores)

    await _add(writer=writer)

    assert writer.added == ((("team-a", ["new"], "internal_user"),) if strict else ())
    assert rust_auth_stores.team_membership.adds == [("new", "team-a", None)]


@pytest.mark.asyncio
async def test_a_user_whose_organization_membership_fails_stays_off_the_team(
    rust_auth_stores: RustAuthStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)
    rust_auth_stores.team.rows["team-a"] = {**TEAM, "organization_id": "org-1"}
    outage: Final = ConnectionError("database unreachable")

    with pytest.raises(ConnectionError) as raised:
        await _add(writer=_OrganizationWriter(rust_auth_stores, outage))

    assert raised.value is outage
    assert rust_auth_stores.team_membership.adds == []


@pytest.mark.asyncio
async def test_strict_membership_costs_a_user_already_on_the_team_no_statement(
    rust_auth_stores: RustAuthStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)
    rust_auth_stores.team.rows["team-a"] = {
        **TEAM,
        "organization_id": "org-1",
        "members_with_roles": [{"user_id": "new", "role": "user"}],
    }
    writer: Final = _OrganizationWriter(rust_auth_stores)

    await _add(writer=writer)

    assert writer.added == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(("already_in_the_organization", "cached"), [(False, None), (True, {"cached": "user"})])
async def test_an_add_that_does_not_land_drops_the_cached_user_only_when_it_added_an_organization_membership(
    rust_auth_stores: RustAuthStores,
    monkeypatch: pytest.MonkeyPatch,
    already_in_the_organization: bool,
    cached: dict[str, str] | None,
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)
    rust_auth_stores.team.rows["team-a"] = {**TEAM, "organization_id": "org-1"}
    rust_auth_stores.team_membership.add_outcome = "already_member"
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(key=AuthObject.user("new"), value={"cached": "user"})

    await _add(cache, _OrganizationWriter(rust_auth_stores, inserted=0 if already_in_the_organization else 1))

    assert await cache.async_get_cache(key=AuthObject.user("new")) == cached
