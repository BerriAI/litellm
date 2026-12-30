import asyncio
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Final

import pytest

import litellm
from litellm.models.end_user import LiteLLM_EndUserTable
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.models.team import LiteLLM_TeamTableCachedObj
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ProjectTableCachedObj
from litellm.proxy.auth.host import identity as auth_identity
from litellm.proxy.auth.host.facts import EndUserRow
from litellm.proxy.auth.host.python import PythonAuthHost
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.rust_bridge._rust import RustDenial, RustIdentity, RustKeyContext, RustTeamGrant
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from tests.unit.proxy.rust_auth_stores import (
    FakeOrganizationStore,
    FakeTeamStore,
    RustAuthStores,
    install_rust_auth_stores,
)


class _Outcome:
    def __init__(self, identity: RustIdentity | None = None, denial: RustDenial | None = None) -> None:
        self.identity = identity
        self.denial = denial


@pytest.fixture
def project_outcome(
    auth_host: Callable[..., PythonAuthHost],
) -> Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]]:
    async def run(identity: RustIdentity) -> UserAPIKeyAuth:
        return await auth_identity.project(_Outcome(identity=identity), auth_host("jwt"))  # pyright: ignore[reportArgumentType]  # outcome double

    return run


NO_END_USER: Final = EndUserRow(end_user_id=None, end_user=None, params={})


def _context(
    key: UserAPIKeyAuth,
    *,
    end_user: EndUserRow = NO_END_USER,
    owner: LiteLLM_UserTable | None = None,
    team: RustTeamGrant | None = None,
    project: LiteLLM_ProjectTableCachedObj | None = None,
) -> RustKeyContext:
    return RustKeyContext(key, end_user, owner=owner, team=team or RustTeamGrant.NoTeam(), project=project)


@pytest.mark.asyncio
async def test_no_master_key_reports_the_key_after_the_pass_through_override(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    token: Final = await project_outcome(RustIdentity.NoMasterKey(token="from-header"))

    assert (token.api_key, token.user_role) == ("from-header", LitellmUserRoles.INTERNAL_USER)


@pytest.mark.asyncio
async def test_virtual_key_is_marked_and_named_by_its_hash(
    auth_host: Callable[..., PythonAuthHost],
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    host: Final = auth_host()
    context: Final = _context(UserAPIKeyAuth(token="hashed", user_id="u", team_id="t"))

    token: Final = await auth_identity.project(_Outcome(identity=RustIdentity.VirtualKey(context=context)), host)  # pyright: ignore[reportArgumentType]  # outcome double

    assert (token.api_key, token.user_id, token.team_id) == ("hashed", "u", "t")
    assert token.via_virtual_key is True
    assert host.call().request.state.requires_key_model_check is True


@pytest.mark.asyncio
async def test_keyless_team_permission_never_reaches_a_key_without_a_team(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    stale: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-1")
    context: Final = _context(UserAPIKeyAuth(token="hashed", team_object_permission=stale))

    token: Final = await project_outcome(RustIdentity.VirtualKey(context=context))

    assert token.team_object_permission is None


@pytest.mark.asyncio
async def test_loaded_team_permission_and_metadata_replace_the_keys_copy(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    stale: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-stale")
    fresh: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-fresh")
    key: Final = UserAPIKeyAuth(token="hashed", team_id="t", team_object_permission=stale, team_metadata={"v": 1})
    team: Final = LiteLLM_TeamTableCachedObj(team_id="t", object_permission=fresh, metadata={"v": 2})

    token: Final = await project_outcome(
        RustIdentity.VirtualKey(context=_context(key, team=RustTeamGrant.Loaded(team=team)))
    )

    assert (token.team_object_permission, token.team_metadata) == (fresh, {"v": 2})


@pytest.mark.asyncio
async def test_unloadable_team_keeps_the_keys_metadata_with_the_permission_it_names(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-1")
    key: Final = UserAPIKeyAuth(token="hashed", team_id="t", team_metadata={"guardrails": ["g"]})

    token: Final = await project_outcome(
        RustIdentity.VirtualKey(context=_context(key, team=RustTeamGrant.KeyCopy(object_permission=permission))),
    )

    assert (token.team_object_permission, token.team_metadata) == (permission, {"guardrails": ["g"]})


@pytest.mark.asyncio
async def test_owner_budget_and_project_values_reach_the_virtual_key(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    owner: Final = LiteLLM_UserTable(user_id="u", model_max_budget={"gpt-a": 1.0})
    project_row: Final = LiteLLM_ProjectTableCachedObj(project_id="p", project_alias="alias", metadata={"m": 1})
    context: Final = _context(UserAPIKeyAuth(token="hashed", user_id="u"), owner=owner, project=project_row)

    token: Final = await project_outcome(RustIdentity.VirtualKey(context=context))

    assert (token.user_model_max_budget, token.project_alias, token.project_metadata) == (
        {"gpt-a": 1.0},
        "alias",
        {"m": 1},
    )


@pytest.mark.asyncio
async def test_known_end_user_limits_and_permission_reach_the_virtual_key(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-eu")
    end_user: Final = EndUserRow(
        end_user_id="eu",
        end_user=LiteLLM_EndUserTable(user_id="eu", blocked=False, object_permission=permission),
        params={"end_user_id": "eu", "end_user_tpm_limit": 7},
    )
    context: Final = _context(UserAPIKeyAuth(token="hashed"), end_user=end_user)

    token: Final = await project_outcome(RustIdentity.VirtualKey(context=context))

    assert (token.end_user_id, token.end_user_tpm_limit) == ("eu", 7)
    assert token.end_user_object_permission == permission


@pytest.mark.asyncio
async def test_cached_admin_takes_the_end_users_limits_without_touching_the_cached_key(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-eu")
    cached: Final = UserAPIKeyAuth(token="hashed", user_role=LitellmUserRoles.PROXY_ADMIN, end_user_rpm_limit=3)
    end_user: Final = EndUserRow(
        end_user_id="eu",
        end_user=LiteLLM_EndUserTable(user_id="eu", blocked=False, object_permission=permission),
        params={"end_user_id": "eu", "end_user_tpm_limit": 7, "end_user_max_budget": 1.5},
    )

    token: Final = await project_outcome(RustIdentity.CachedAdmin(key=cached, end_user=end_user))

    assert (
        token.user_role,
        token.end_user_id,
        token.end_user_tpm_limit,
        token.end_user_rpm_limit,
        token.end_user_max_budget,
        token.end_user_object_permission,
    ) == (LitellmUserRoles.PROXY_ADMIN, "eu", 7, 3, 1.5, permission)
    assert (cached.end_user_id, cached.end_user_tpm_limit, cached.end_user_object_permission) == (None, None, None)


@pytest.mark.asyncio
async def test_unknown_end_user_limits_are_dropped_without_a_default_budget(
    monkeypatch: pytest.MonkeyPatch, project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]]
) -> None:
    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
    end_user: Final = EndUserRow(end_user_id="eu", end_user=None, params={"end_user_id": "eu", "end_user_tpm_limit": 7})
    context: Final = _context(UserAPIKeyAuth(token="hashed"), end_user=end_user)

    token: Final = await project_outcome(RustIdentity.VirtualKey(context=context))

    assert token.end_user_tpm_limit is None


@pytest.mark.asyncio
async def test_mapped_jwt_keeps_its_claims_and_fills_a_missing_email(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    token: Final = await project_outcome(
        RustIdentity.MappedJwtKey(
            claims={"sub": "u"},
            end_user_id="eu",
            user_email="u@example.com",
            context=_context(UserAPIKeyAuth(token="hashed", user_id="u")),
        ),
    )

    assert (token.jwt_claims, token.user_email, token.end_user_id) == ({"sub": "u"}, "u@example.com", "eu")
    assert token.via_virtual_key is True


@pytest.mark.asyncio
async def test_master_key_is_named_by_its_alias_never_the_key(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    end_user: Final = EndUserRow(end_user_id="eu", end_user=None, params={"end_user_id": "eu"})

    token: Final = await project_outcome(RustIdentity.MasterKey(hash="master-hash", end_user=end_user))

    assert token.api_key != "sk-master"
    assert (token.user_role, token.user_id, token.end_user_id) == (
        LitellmUserRoles.PROXY_ADMIN,
        "default_user_id",
        "eu",
    )
    assert token.via_virtual_key is True


@pytest.mark.asyncio
async def test_master_key_cached_by_one_end_user_carries_none_of_their_limits_to_the_next(
    auth_host: Callable[..., PythonAuthHost],
) -> None:
    host: Final = auth_host("jwt")
    small: Final = EndUserRow(
        end_user_id="small",
        end_user=LiteLLM_EndUserTable(user_id="small", blocked=False),
        params={"end_user_id": "small", "end_user_rpm_limit": 3, "end_user_max_budget": 2.0},
    )
    large: Final = EndUserRow(
        end_user_id="large",
        end_user=LiteLLM_EndUserTable(user_id="large", blocked=False),
        params={"end_user_id": "large"},
    )

    already_running: Final = asyncio.all_tasks()
    first: Final = await auth_identity.project(
        _Outcome(identity=RustIdentity.MasterKey(hash="master-hash", end_user=small)),  # pyright: ignore[reportArgumentType]  # outcome double
        host,
    )
    _ = await asyncio.gather(*(asyncio.all_tasks() - already_running))
    cached: Final = await host.user_api_key_cache.async_get_cache(
        key=AuthObject.virtual_key("master-hash"), model_type=UserAPIKeyAuth
    )
    assert cached is not None, "the master key was never cached"
    second: Final = await auth_identity.project(
        _Outcome(identity=RustIdentity.CachedAdmin(key=cached, end_user=large)),  # pyright: ignore[reportArgumentType]  # outcome double
        host,
    )

    assert (second.end_user_id, second.end_user_rpm_limit, second.end_user_max_budget) == ("large", None, None)
    assert (first.end_user_id, first.end_user_rpm_limit, first.end_user_max_budget) == ("small", 3, 2.0)


@pytest.mark.asyncio
async def test_jwt_proxy_admin_is_projected_as_an_admin_with_its_claims(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
    jwt_identity: Callable[..., RustIdentity.Jwt],
) -> None:
    user: Final = LiteLLM_UserTable(user_id="u", user_role="internal_user", tpm_limit=5)

    token: Final = await project_outcome(jwt_identity(is_proxy_admin=True, user=user))

    assert (token.user_role, token.user_id, token.jwt_claims, token.user_tpm_limit) == (
        LitellmUserRoles.PROXY_ADMIN,
        "u",
        {"sub": "u"},
        None,
    )


@pytest.mark.asyncio
async def test_a_key_auto_registered_without_the_key_checks_carries_the_jwt_and_the_keys_project(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    token: Final = await project_outcome(
        RustIdentity.AutoRegisteredJwt(
            claims={"sub": "u"},
            end_user_id="eu",
            user_email="u@example.com",
            org_id="jwt-org",
            user=LiteLLM_UserTable(user_id="u", model_max_budget={"gpt-a": 2.0}),
            key=UserAPIKeyAuth(token="hashed", user_id="owner", project_id="p"),
            project=LiteLLM_ProjectTableCachedObj(project_id="p", project_alias="alias", metadata={"tier": "gold"}),
        )
    )

    assert (
        token.api_key,
        token.user_id,
        token.jwt_claims,
        token.end_user_id,
        token.user_email,
        token.org_id,
        token.user_model_max_budget,
        token.project_alias,
        token.project_metadata,
    ) == ("hashed", "owner", {"sub": "u"}, "eu", "u@example.com", "jwt-org", {"gpt-a": 2.0}, "alias", {"tier": "gold"})


@pytest.mark.asyncio
@pytest.mark.parametrize(("key_owner", "expected"), [("u", 2), ("someone-else", None), (None, None)])
async def test_a_key_auto_registered_without_the_key_checks_carries_only_its_own_owners_parallel_request_cap(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]], key_owner: str | None, expected: int | None
) -> None:
    token: Final = await project_outcome(
        RustIdentity.AutoRegisteredJwt(
            claims={"sub": "u"},
            end_user_id=None,
            user_email=None,
            org_id=None,
            user=LiteLLM_UserTable(user_id="u", max_parallel_requests=2),
            key=UserAPIKeyAuth(token="hashed", user_id=key_owner, max_parallel_requests=7),
            project=None,
        )
    )

    assert (token.user_id, token.user_max_parallel_requests, token.max_parallel_requests) == (key_owner, expected, 7)


@pytest.mark.asyncio
async def test_a_mapped_key_without_an_owner_takes_the_model_budget_of_the_user_the_policy_loaded(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    token: Final = await project_outcome(
        RustIdentity.AutoRegisteredJwtKey(
            claims={"sub": "u"},
            end_user_id=None,
            user_email=None,
            org_id=None,
            user=LiteLLM_UserTable(user_id="u", model_max_budget={"gpt-a": 2.0}),
            context=_context(UserAPIKeyAuth(token="hashed")),
        )
    )

    assert token.user_model_max_budget == {"gpt-a": 2.0}


@pytest.mark.asyncio
async def test_a_key_created_for_a_jwt_takes_the_jwt_org(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    owner: Final = LiteLLM_UserTable(user_id="u", model_max_budget={"gpt-a": 1.0})

    token: Final = await project_outcome(
        RustIdentity.AutoRegisteredJwtKey(
            claims={"sub": "u"},
            end_user_id=None,
            user_email="u@example.com",
            org_id="jwt-org",
            user=None,
            context=_context(UserAPIKeyAuth(token="hashed", user_id="u", org_id="key-org"), owner=owner),
        ),
    )

    assert (token.org_id, token.api_key, token.jwt_claims, token.user_model_max_budget) == (
        "jwt-org",
        "hashed",
        {"sub": "u"},
        {"gpt-a": 1.0},
    )


@pytest.mark.asyncio
async def test_an_auto_registered_key_the_core_passes_no_org_for_keeps_its_own(
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
) -> None:
    token: Final = await project_outcome(
        RustIdentity.AutoRegisteredJwtKey(
            claims={"sub": "u"},
            end_user_id=None,
            user_email=None,
            org_id=None,
            user=None,
            context=_context(UserAPIKeyAuth(token="hashed", user_id="u", org_id="key-org")),
        ),
    )

    assert token.org_id == "key-org"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strict", "grant", "expected"),
    [
        pytest.param(
            True,
            RustTeamGrant.Loaded(team=LiteLLM_TeamTableCachedObj(team_id="t", organization_id="team-org")),
            ("team-org", None),
            id="team-loaded",
        ),
        pytest.param(
            True,
            RustTeamGrant.Loaded(team=LiteLLM_TeamTableCachedObj(team_id="t")),
            (None, None),
            id="team-with-no-organization",
        ),
        pytest.param(True, RustTeamGrant.KeyCopy(object_permission=None), ("key-org", 5), id="team-unreadable"),
        pytest.param(
            False,
            RustTeamGrant.Loaded(team=LiteLLM_TeamTableCachedObj(team_id="t", organization_id="team-org")),
            ("key-org", 5),
            id="setting-off",
        ),
    ],
)
async def test_under_strict_membership_a_virtual_key_is_in_its_loaded_teams_organization(
    monkeypatch: pytest.MonkeyPatch,
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
    strict: bool,
    grant: RustTeamGrant,
    expected: tuple[str | None, int | None],
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)
    key: Final = UserAPIKeyAuth(token="hashed", team_id="t", org_id="key-org", organization_rpm_limit=5)

    token: Final = await project_outcome(RustIdentity.VirtualKey(context=_context(key, team=grant)))

    assert (token.org_id, token.organization_rpm_limit) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("strict", "expected"), [(True, "team-org"), (False, "key-org")])
async def test_a_jwt_mapped_to_a_team_key_is_in_the_teams_organization_under_strict_membership(
    monkeypatch: pytest.MonkeyPatch,
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
    strict: bool,
    expected: str,
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)
    team: Final = LiteLLM_TeamTableCachedObj(team_id="t", organization_id="team-org")
    key: Final = UserAPIKeyAuth(token="hashed", team_id="t", org_id="key-org")

    token: Final = await project_outcome(
        RustIdentity.MappedJwtKey(
            claims={"sub": "u"},
            end_user_id=None,
            user_email=None,
            context=_context(key, team=RustTeamGrant.Loaded(team=team)),
        )
    )

    assert (token.org_id, token.jwt_claims) == (expected, {"sub": "u"})


@pytest.mark.asyncio
async def test_under_strict_membership_a_virtual_key_carries_the_fields_of_its_teams_organization(
    monkeypatch: pytest.MonkeyPatch, project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]]
) -> None:
    organization: Final = {
        "organization_id": "team-org",
        "organization_alias": "Teams",
        "budget_id": "b",
        "models": [],
        "created_by": "a",
        "updated_by": "a",
        "metadata": {"bucket": "teams"},
        "litellm_budget_table": {"max_budget": 9.0, "tpm_limit": 8, "rpm_limit": 7},
    }
    install_rust_auth_stores(
        monkeypatch, RustAuthStores(organization=FakeOrganizationStore(rows={"team-org": organization}))
    )
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)
    team: Final = LiteLLM_TeamTableCachedObj(team_id="t", organization_id="team-org")
    key: Final = UserAPIKeyAuth(token="hashed", team_id="t", org_id="key-org", organization_alias="Keys")

    token: Final = await project_outcome(
        RustIdentity.VirtualKey(context=_context(key, team=RustTeamGrant.Loaded(team=team)))
    )

    assert (
        token.org_id,
        token.organization_alias,
        token.organization_metadata,
        token.organization_max_budget,
        token.organization_tpm_limit,
        token.organization_rpm_limit,
    ) == ("team-org", "Teams", {"bucket": "teams"}, 9.0, 8, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize("key_checks", [True, False], ids=["key-checks", "no-key-checks"])
@pytest.mark.parametrize(("strict", "expected"), [(True, "team-org"), (False, "jwt-org")])
async def test_a_team_key_created_for_a_jwt_is_in_its_teams_organization_from_its_first_request(
    monkeypatch: pytest.MonkeyPatch,
    project_outcome: Callable[[RustIdentity], Awaitable[UserAPIKeyAuth]],
    strict: bool,
    expected: str,
    key_checks: bool,
) -> None:
    team: Final = LiteLLM_TeamTableCachedObj(team_id="t", organization_id="team-org")
    install_rust_auth_stores(monkeypatch, RustAuthStores(team=FakeTeamStore(rows={"t": team})))
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)
    key: Final = UserAPIKeyAuth(token="hashed", team_id="t", org_id="jwt-org")
    claims: Final = {"sub": "u"}

    token: Final = await project_outcome(
        RustIdentity.AutoRegisteredJwtKey(
            claims=claims,
            end_user_id=None,
            user_email=None,
            org_id="jwt-org",
            user=None,
            context=_context(key, team=RustTeamGrant.Loaded(team=team)),
        )
        if key_checks
        else RustIdentity.AutoRegisteredJwt(
            claims=claims, end_user_id=None, user_email=None, org_id="jwt-org", user=None, key=key, project=None
        )
    )

    assert token.org_id == expected
