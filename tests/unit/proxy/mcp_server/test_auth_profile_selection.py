import asyncio
import logging
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import numpy
import pytest
from fastapi import HTTPException

from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import CacheAudit, cache_audit
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.auth.auth_profile_grants import OmittedCustomAuthGrants
from litellm.proxy.mcp_server.auth_profile_selection import (
    AmbiguousProfile,
    GrantOutcome,
    GrantSource,
    IncompleteProfile,
    MissingProfile,
    RejectedToken,
    UnreadableProfiles,
    UnsupportedProfileHost,
    ServerResolutions,
    UnusableProfile,
    hold_last_grant_read,
    raise_unusable_profile,
    resolve_effective_server,
    resolve_effective_servers,
    resolve_usable_server,
    select_auth_profile,
    shared_grant_memo,
    unusable_profile_detail,
    unusable_profile_status,
    with_auth_profile,
)
from litellm.proxy.mcp_server.auth_profiles import parse_auth_profiles
from litellm.proxy.mcp_server.contracts import copy_caller
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.types.agents import AgentResponse
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.auth_profile import ClientCredentialsAuthProfile, StaticAuthProfile
from litellm.types.mcp_server.auth_profile_grants import ProfileGrants, UnreadableGrants
from litellm.types.mcp_server.mcp_server_manager import MCPOAuthIdentityBinding, MCPServer
from tests.unit.proxy.rust_auth_stores import (
    FakeTeamStore,
    RustAuthStores,
    RustStoreRows,
    install_rust_auth_stores,
)

_BUILD: Final = {"id": "Build", "auth_type": "basic", "auth_value": "build-credential"}
_OPS: Final = {
    "id": "ops",
    "auth_type": "oauth2",
    "oauth2_flow": "client_credentials",
    "client_id": "ops-client",
    "client_secret": "ops-secret",
    "token_url": "https://issuer.example/token",
    "scopes": ["read", "write"],
    "token_endpoint_auth_method": "client_secret_basic",
}
_NO_CREDENTIAL: Final = {"id": "empty", "auth_type": "basic"}
_PROFILES: Final = (_BUILD, _OPS, _NO_CREDENTIAL)


@pytest.fixture(autouse=True)
def _tokens_are_obtainable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_mcp_server_manager, "profile_token_failure", AsyncMock(return_value=None))


@dataclass
class _Source:
    outcome: tuple[ProfileGrants, ...] | UnreadableGrants
    calls: list[UserAPIKeyAuth | None] = field(default_factory=list)  # mutable-ok: the test counts reads

    async def __call__(self, caller: UserAPIKeyAuth | None) -> tuple[ProfileGrants, ...] | UnreadableGrants:
        self.calls.append(caller)
        for _ in range(3):  # a read that takes several event-loop turns, so resolutions overlap
            await asyncio.sleep(0)
        return self.outcome


class _ForbiddenSource:
    async def __call__(self, caller: UserAPIKeyAuth | None) -> tuple[ProfileGrants, ...] | UnreadableGrants:
        raise AssertionError("the grants were read")


def _grants(by_server: Mapping[str, str] = MappingProxyType({})) -> ProfileGrants:
    return MappingProxyType(dict(by_server))


def _server(
    server_id: str = "tickets",
    profiles: Sequence[Mapping[str, object]] = _PROFILES,
    overrides: Mapping[str, object] = MappingProxyType({}),
) -> MCPServer:
    parsed: Final = parse_auth_profiles(server_id, tuple(profiles))
    assert isinstance(parsed, tuple)
    return MCPServer.model_validate(
        {
            "server_id": server_id,
            "name": server_id,
            "transport": MCPTransport.http,
            "url": "https://tickets.example.com/mcp",
            "auth_type": MCPAuth.bearer_token,
            "authentication_token": "default-credential",
            "additional_auth": parsed or None,
            **overrides,
        }
    )


def _selected_id(server: MCPServer, carriers: Sequence[ProfileGrants]) -> str | None:
    selected: Final = select_auth_profile(server, carriers)
    return selected.id if isinstance(selected, (StaticAuthProfile, ClientCredentialsAuthProfile)) else None


@pytest.mark.parametrize(
    "carriers",
    (
        (),
        (_grants(),),
        (_grants({"other": "Build"}),),
        (_grants({"tickets": "default"}),),
        (_grants({"tickets": "DeFaUlT"}),),
        (_grants({"tickets": "default"}), _grants({"tickets": "ops"})),
    ),
)
def test_no_grant_or_the_default_grant_selects_the_default_credential(carriers: Sequence[ProfileGrants]) -> None:
    assert select_auth_profile(_server(), carriers) is None


@pytest.mark.parametrize(
    ("granted", "expected"),
    (("Build", "Build"), ("build", "Build"), ("BUILD", "Build"), ("OPS", "ops"), ("ops", "ops")),
)
def test_a_named_grant_matches_the_profile_ignoring_case(granted: str, expected: str) -> None:
    assert _selected_id(_server(), (_grants({"tickets": granted}),)) == expected


@pytest.mark.parametrize(
    "granted",
    (
        pytest.param("missing", id="unknown"),
        pytest.param("Buil", id="prefix"),
        pytest.param("\u212aey", id="kelvin-sign"),
        pytest.param("bu\u0131ld", id="dotless-i"),
        pytest.param("", id="empty"),
    ),
)
def test_a_grant_to_an_unknown_profile_is_missing_never_the_default(granted: str) -> None:
    profiles: Final = ({"id": "key", "auth_type": "basic", "auth_value": "v"}, {"id": "build", "auth_type": "basic"})
    assert select_auth_profile(_server(profiles=profiles), (_grants({"tickets": granted}),)) == MissingProfile(
        "tickets", granted
    )


@pytest.mark.parametrize("granted", ("Build", "ops", ""))
def test_a_named_grant_on_a_server_with_no_profiles_is_missing_never_the_default(granted: str) -> None:
    server: Final = _server(profiles=())
    assert server.additional_auth is None
    assert select_auth_profile(server, (_grants({"tickets": granted}),)) == MissingProfile("tickets", granted)
    assert select_auth_profile(server, (_grants({"tickets": "default"}),)) is None


_INCOMPLETE_CLIENT_CREDENTIALS: Final = {
    "id": "half",
    "auth_type": "oauth2",
    "oauth2_flow": "client_credentials",
    "client_id": "half-client",
    "token_url": "https://issuer.example/token",
}


@pytest.mark.parametrize(
    "granted", ("EMPTY", "empty", "HALF", "half"), ids=("static-upper", "static", "oauth-upper", "oauth")
)
def test_a_selected_profile_without_its_secret_is_incomplete_never_the_default(granted: str) -> None:
    server: Final = _server(profiles=(*_PROFILES, _INCOMPLETE_CLIENT_CREDENTIALS))
    assert select_auth_profile(server, (_grants({"tickets": granted}),)) == IncompleteProfile("tickets", granted)


@pytest.mark.parametrize("token_url", ("/oauth/token", "https://issuer.example/token#frag"))
def test_a_selected_oauth_profile_with_invalid_token_url_is_incomplete_never_the_default(token_url: str) -> None:
    bad_oauth: Final = {
        "id": "badurl",
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "client_id": "badurl-client",
        "client_secret": "badurl-secret",
        "token_url": token_url,
    }
    server: Final = _server(profiles=(*_PROFILES, bad_oauth))
    assert select_auth_profile(server, (_grants({"tickets": "badurl"}),)) == IncompleteProfile("tickets", "badurl")


@pytest.mark.parametrize(
    ("carriers", "expected"),
    (
        ((_grants({"tickets": "Build"}), _grants({"tickets": "ops"}), _grants({"tickets": "empty"})), "Build"),
        ((_grants({"other": "ops"}), _grants({"tickets": "ops"}), _grants({"tickets": "Build"})), "ops"),
        ((_grants(), _grants(), _grants({"tickets": "Build"})), "Build"),
        ((_grants({"tickets": "default"}), _grants({"tickets": "ops"})), None),
    ),
)
def test_the_first_carrier_naming_the_server_wins(carriers: Sequence[ProfileGrants], expected: str | None) -> None:
    assert _selected_id(_server(), carriers) == expected


def test_unreadable_stored_profiles_make_a_named_grant_unusable_and_leave_other_callers_alone() -> None:
    server: Final = _server(profiles=(), overrides={"auth_profiles_unreadable": True})
    assert select_auth_profile(server, (_grants({"tickets": "Build"}),)) == UnreadableProfiles("tickets", "Build")
    assert select_auth_profile(server, (_grants({"tickets": "default"}),)) is None
    assert select_auth_profile(server, ()) is None


_UNSUPPORTED_HOSTS: Final = {
    "stdio": {"transport": MCPTransport.stdio, "url": None, "command": "run-tickets"},
    "bring your own key": {"is_byok": True},
    "openapi": {"spec_path": "https://tickets.example.com/openapi.json"},
    "true passthrough": {"auth_type": MCPAuth.true_passthrough},
}


@pytest.mark.parametrize("host", _UNSUPPORTED_HOSTS.values(), ids=_UNSUPPORTED_HOSTS.keys())
def test_a_named_grant_on_a_host_that_cannot_apply_profiles_is_unusable_never_the_default(
    host: Mapping[str, object],
) -> None:
    server: Final = _server().model_copy(update=host)
    assert select_auth_profile(server, (_grants({"tickets": "Build"}),)) == UnsupportedProfileHost("tickets", "Build")
    assert select_auth_profile(server, (_grants({"tickets": "missing"}),)) == UnsupportedProfileHost(
        "tickets", "missing"
    )
    unreadable: Final = server.model_copy(update={"auth_profiles_unreadable": True})
    assert select_auth_profile(unreadable, (_grants({"tickets": "Build"}),)) == UnsupportedProfileHost(
        "tickets", "Build"
    )


@pytest.mark.parametrize("host", _UNSUPPORTED_HOSTS.values(), ids=_UNSUPPORTED_HOSTS.keys())
@pytest.mark.parametrize("carriers", ((), (_grants({"tickets": "default"}),), (_grants({"tickets": "DEFAULT"}),)))
def test_no_grant_or_the_default_grant_on_such_a_host_selects_the_default_credential(
    host: Mapping[str, object], carriers: Sequence[ProfileGrants]
) -> None:
    assert select_auth_profile(_server().model_copy(update=host), carriers) is None


def test_two_profiles_whose_ids_match_the_grant_ignoring_case_are_ambiguous_never_first_wins() -> None:
    first: Final = StaticAuthProfile.model_validate({"id": "Ops", "auth_type": "basic", "auth_value": "one"})
    second: Final = StaticAuthProfile.model_validate({"id": "ops", "auth_type": "basic", "auth_value": "two"})
    server: Final = _server(profiles=(), overrides={"additional_auth": (first, second)})
    assert select_auth_profile(server, (_grants({"tickets": "OPS"}),)) == AmbiguousProfile("tickets", "OPS")
    assert select_auth_profile(server, (_grants({"tickets": "default"}),)) is None


_DEFAULT_TEXT_FIELDS: Final = (
    "client_id",
    "client_secret",
    "token_url",
    "configured_token_url",
    "authorization_url",
    "configured_authorization_url",
    "registration_url",
    "configured_registration_url",
    "audience",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "aws_region_name",
    "aws_service_name",
    "aws_role_name",
    "aws_session_name",
    "client_private_key",
    "client_private_key_id",
    "token_exchange_endpoint",
    "id_jag_resource_token_endpoint",
    "id_jag_resource_client_id",
    "id_jag_resource_client_secret",
)
_DEFAULT_CREDENTIALS: Final = MappingProxyType(
    {
        **{name: f"default-{name}" for name in _DEFAULT_TEXT_FIELDS},
        "oauth2_flow": "client_credentials",
        "scopes": ["default-scope"],
        "token_endpoint_auth_method": "client_secret_post",
        "delegate_auth_to_upstream": True,
        "upstream_resource": "https://tickets.example.com/mcp",
        "static_headers": {
            "Authorization": "Bearer default-static-header",
            "X-Api-Key": "default-static-key",
            "X-API-Version": "2024-01",
        },
        "extra_headers": ["Authorization", "X-Api-Key", "X-Tenant-Id"],
        "env_vars": [{"name": "TOKEN", "value": "default-env-var", "scope": "global"}],
    }
)
_CLEARED_BY_EVERY_PROFILE: Final = (
    *(
        name
        for name in _DEFAULT_TEXT_FIELDS
        if name not in ("client_id", "client_secret", "token_url", "configured_token_url")
    ),
    "env_vars",
)


@pytest.mark.parametrize("granted", ("Build", "ops"), ids=("static", "client-credentials"))
def test_a_selected_profile_leaves_no_default_credential_on_the_applied_server(granted: str) -> None:
    server: Final = _server(overrides=_DEFAULT_CREDENTIALS)
    selected: Final = select_auth_profile(server, (_grants({"tickets": granted}),))
    assert isinstance(selected, (StaticAuthProfile, ClientCredentialsAuthProfile))
    applied: Final = with_auth_profile(server, selected)
    assert {name: getattr(applied, name) for name in _CLEARED_BY_EVERY_PROFILE} == dict.fromkeys(
        _CLEARED_BY_EVERY_PROFILE
    )
    assert applied.upstream_resource == "https://tickets.example.com/mcp"
    assert applied.static_headers is None
    assert applied.extra_headers is None
    assert applied.env_vars is None
    assert applied.delegate_auth_to_upstream is False
    assert applied.auth_profile_id == selected.id
    assert applied.uses_auth_profile and not server.uses_auth_profile
    assert "default-" not in str(applied.model_dump())
    assert applied.model_fields_set <= set(MCPServer.model_fields)


def test_a_static_profile_replaces_the_default_credential_and_clears_the_oauth_client() -> None:
    server: Final = _server(overrides=_DEFAULT_CREDENTIALS)
    selected: Final = select_auth_profile(server, (_grants({"tickets": "Build"}),))
    assert isinstance(selected, StaticAuthProfile)
    applied: Final = with_auth_profile(server, selected)
    assert (applied.auth_type, applied.authentication_token) == (MCPAuth.basic, "build-credential")
    oauth_fields: Final = (
        "oauth2_flow",
        "client_id",
        "client_secret",
        "token_url",
        "configured_token_url",
        "scopes",
        "token_endpoint_auth_method",
    )
    assert {name: getattr(applied, name) for name in oauth_fields} == dict.fromkeys(oauth_fields)


def test_a_client_credentials_profile_supplies_the_oauth_fields_and_drops_the_default_token() -> None:
    server: Final = _server(overrides={"delegate_auth_to_upstream": True, "audience": "default-audience"})
    selected: Final = select_auth_profile(server, (_grants({"tickets": "OPS"}),))
    assert isinstance(selected, ClientCredentialsAuthProfile)
    applied: Final = with_auth_profile(server, selected)
    assert (applied.admin_trusted_oauth_urls, server.admin_trusted_oauth_urls) == (
        {"token_url": "https://issuer.example/token"},
        {},
    )
    assert (
        applied.auth_type,
        applied.oauth2_flow,
        applied.client_id,
        applied.client_secret,
        applied.effective_token_url,
        applied.configured_token_url,
        applied.scopes,
        applied.token_endpoint_auth_method,
        applied.authentication_token,
        applied.audience,
        applied.auth_profile_id,
    ) == (
        MCPAuth.oauth2,
        "client_credentials",
        "ops-client",
        "ops-secret",
        "https://issuer.example/token",
        "https://issuer.example/token",
        ["read", "write"],
        "client_secret_basic",
        None,
        None,
        "ops",
    )
    assert applied.has_client_credentials


@pytest.mark.parametrize("granted", ("Build", "ops"), ids=("static", "client-credentials"))
def test_an_applied_server_still_satisfies_the_model_validators(granted: str) -> None:
    binding: Final = MCPOAuthIdentityBinding(
        mode="enforce", issuer="https://issuer.example", audiences=["gateway"], principal_claim="email"
    )
    server: Final = _server(overrides={"auth_type": MCPAuth.oauth2, "oauth_identity_binding": binding})
    selected: Final = select_auth_profile(server, (_grants({"tickets": granted}),))
    assert isinstance(selected, (StaticAuthProfile, ClientCredentialsAuthProfile))
    applied: Final = with_auth_profile(server, selected)
    assert applied.oauth_identity_binding is None
    MCPServer.model_validate(applied.model_dump())


def test_applying_no_profile_returns_the_identical_server() -> None:
    server: Final = _server()
    assert with_auth_profile(server, None) is server


_REFUSAL_CASES: Final = (
    MissingProfile("tickets-server-id", "granted-profile-id"),
    IncompleteProfile("tickets-server-id", "granted-profile-id"),
    UnreadableProfiles("tickets-server-id", "granted-profile-id"),
    UnsupportedProfileHost("tickets-server-id", "granted-profile-id"),
    AmbiguousProfile("tickets-server-id", "granted-profile-id"),
    RejectedToken("tickets-server-id", "granted-profile-id"),
)


@pytest.mark.parametrize(
    ("unusable", "expected_status"),
    (
        (MissingProfile("tickets-server-id", "granted-profile-id"), 500),
        (IncompleteProfile("tickets-server-id", "granted-profile-id"), 500),
        (UnsupportedProfileHost("tickets-server-id", "granted-profile-id"), 500),
        (AmbiguousProfile("tickets-server-id", "granted-profile-id"), 500),
        (RejectedToken("tickets-server-id", "granted-profile-id"), 500),
        (RejectedToken("tickets-server-id", "granted-profile-id", is_outage=True), 503),
        (UnreadableProfiles("tickets-server-id", "granted-profile-id"), 503),
        (UnreadableGrants(), 503),
    ),
    ids=lambda case: (
        case
        if isinstance(case, int)
        else f"{type(case).__name__}{'_outage' if getattr(case, 'is_outage', False) else ''}"
    ),
)
def test_every_unusable_profile_raises_its_status_and_detail(unusable: UnusableProfile, expected_status: int) -> None:
    with pytest.raises(HTTPException) as raised:
        raise_unusable_profile(unusable)
    assert raised.value.status_code == expected_status
    assert raised.value.detail == unusable_profile_detail(unusable)


def _logged_refusal(unusable: UnusableProfile, caplog: pytest.LogCaptureFixture) -> str:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"), pytest.raises(HTTPException):
        raise_unusable_profile(unusable)
    return " ".join(record.getMessage() for record in caplog.records if record.levelno == logging.WARNING)


@pytest.mark.parametrize("unusable", _REFUSAL_CASES, ids=lambda case: type(case).__name__)
def test_the_refusal_log_names_the_server_and_profile_while_the_503_does_not(
    unusable: UnusableProfile, caplog: pytest.LogCaptureFixture
) -> None:
    logged: Final = _logged_refusal(unusable, caplog)
    assert "tickets-server-id" in logged and "granted-profile-id" in logged


def test_the_log_for_unreadable_grants_says_why(caplog: pytest.LogCaptureFixture) -> None:
    assert "grants could not be read" in _logged_refusal(UnreadableGrants(), caplog)


@pytest.mark.asyncio
async def test_resolving_a_server_applies_the_granted_profile() -> None:
    resolved: Final = await resolve_effective_server(_server(), None, _Source((_grants({"tickets": "Build"}),)))
    assert isinstance(resolved, MCPServer) and resolved.auth_profile_id == "Build"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tag", "is_outage"),
    (("misconfigured", False), ("upstream_unavailable", True)),
)
async def test_a_client_credentials_profile_whose_token_cannot_be_obtained_is_unusable(
    monkeypatch: pytest.MonkeyPatch, tag: str, is_outage: bool
) -> None:
    monkeypatch.setattr(global_mcp_server_manager, "profile_token_failure", AsyncMock(return_value=tag))
    resolved: Final = await resolve_effective_server(_server(), None, _Source((_grants({"tickets": "ops"}),)))
    assert resolved == RejectedToken("tickets", "ops", is_outage=is_outage)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "refusal"),
    (("missing", MissingProfile("tickets", "missing")), ("empty", IncompleteProfile("tickets", "empty"))),
)
async def test_resolving_a_server_reports_why_the_granted_profile_is_unusable(
    granted: str, refusal: MissingProfile | IncompleteProfile
) -> None:
    resolved: Final = await resolve_effective_server(_server(), None, _Source((_grants({"tickets": granted}),)))
    assert resolved == refusal


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("supplied_id", ["link", "other", None])
async def test_db_free_custom_auth_omitting_assignments_keeps_only_the_plain_server(
    monkeypatch: pytest.MonkeyPatch, supplied_id: str | None, fresh: bool
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "database_url_configured", False)
    caller: Final = _custom_auth_caller(supplied_id=supplied_id, fresh=fresh)
    plain: Final = _server("plain", profiles=())
    with shared_grant_memo():
        assert await resolve_effective_server(plain, caller) is plain
        assert isinstance(await resolve_effective_server(_server(), caller), UnreadableGrants)
    assert isinstance(
        await resolve_effective_server(plain.model_copy(update={"auth_profiles_unreadable": True}), caller),
        UnreadableGrants,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("supplied_id", ["link", "other"])
@pytest.mark.parametrize(
    "fields, expected",
    [
        ({"mcp_auth_profiles": None}, None),
        ({"mcp_auth_profiles": {}}, None),
        ({"mcp_auth_profiles": {"tickets": "Reader"}}, MissingProfile("tickets", "Reader")),
        ({"mcp_auth_profiles": {"tickets": ["Reader"]}}, None),
    ],
)
async def test_db_free_custom_auth_honors_explicit_assignments_on_a_plain_server(
    monkeypatch: pytest.MonkeyPatch,
    fields: Mapping[str, object],
    expected: MissingProfile | None,
    supplied_id: str,
    fresh: bool,
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "database_url_configured", False)
    caller: Final = _custom_auth_caller(supplied_id=supplied_id, fresh=fresh, **fields)
    plain: Final = _server(profiles=())
    assert await resolve_effective_server(plain, caller) == (plain if expected is None else expected)


@pytest.fixture
def stored_permissions(monkeypatch: pytest.MonkeyPatch) -> RustStoreRows:
    rows: Final = RustStoreRows()
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            team=FakeTeamStore(rows={"ops": {"team_id": "ops", "object_permission_id": "team-link"}}),
            object_permission=rows,
        ),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "database_url_configured", True)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    return rows


def _permission(link: str, **fields: object) -> LiteLLM_ObjectPermissionTable:
    return LiteLLM_ObjectPermissionTable.model_validate({"object_permission_id": link, **fields})


def _custom_auth_caller(
    *, supplied_id: str | None = "link", fresh: bool = False, team_id: str | None = None, **fields: object
) -> UserAPIKeyAuth:
    supplied: Final = None if supplied_id is None else _permission(supplied_id, **fields)
    caller: Final = UserAPIKeyAuth(object_permission_id="link", object_permission=supplied, team_id=team_id)
    caller.authenticated_by_custom_auth = True
    caller.requires_fresh_policy = fresh
    return caller


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("supplied_id", ["link", "other", None])
@pytest.mark.parametrize(
    ("row", "expected"),
    [
        pytest.param(None, None, id="absent"),
        pytest.param(_permission("link", mcp_auth_profiles=None), None, id="stored-without-a-profile"),
        pytest.param(
            _permission("link", mcp_auth_profiles={"tickets": "Reader"}),
            MissingProfile("tickets", "Reader"),
            id="stored-naming-a-profile",
        ),
        pytest.param(ConnectionError("database down"), None, id="lookup-fails"),
        pytest.param(TimeoutError(), None, id="lookup-times-out"),
    ],
)
async def test_custom_auth_with_a_database_is_refused_on_a_plain_server_only_for_a_named_grant(
    stored_permissions: RustStoreRows,
    row: LiteLLM_ObjectPermissionTable | Exception | None,
    expected: MissingProfile | None,
    supplied_id: str | None,
    fresh: bool,
) -> None:
    if row is not None:
        stored_permissions.seed("link", row)
    plain: Final = _server(profiles=())
    outcome: Final = await resolve_effective_server(plain, _custom_auth_caller(supplied_id=supplied_id, fresh=fresh))
    assert outcome == (plain if expected is None else expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_permissions")
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("supplied_id", ["link", "other", None])
async def test_custom_auth_with_an_absent_row_stays_refused_on_a_server_with_profiles(
    supplied_id: str | None, fresh: bool
) -> None:
    caller: Final = _custom_auth_caller(supplied_id=supplied_id, fresh=fresh)
    assert isinstance(await resolve_effective_server(_server(), caller), UnreadableGrants)


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_permissions")
@pytest.mark.parametrize("has_database", [True, False])
@pytest.mark.parametrize("grants", [{}, None, {"tickets": "Reader"}])
async def test_grants_stated_under_another_id_stay_refused_on_a_server_with_profiles(
    monkeypatch: pytest.MonkeyPatch, grants: Mapping[str, str] | None, has_database: bool
) -> None:
    if not has_database:
        monkeypatch.setattr(proxy_server, "prisma_client", None)
        monkeypatch.setattr(proxy_server, "database_url_configured", False)
    caller: Final = _custom_auth_caller(supplied_id="other", mcp_auth_profiles=grants)
    assert isinstance(await resolve_effective_server(_server(), caller), UnreadableGrants)


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_permissions")
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("supplied_id", ["link", "other"])
async def test_custom_auth_with_an_absent_row_keeps_the_profile_its_handler_names(
    supplied_id: str, fresh: bool
) -> None:
    caller: Final = _custom_auth_caller(supplied_id=supplied_id, fresh=fresh, mcp_auth_profiles={"tickets": "Reader"})
    assert await resolve_effective_server(_server(profiles=()), caller) == MissingProfile("tickets", "Reader")


@pytest.mark.asyncio
async def test_custom_auth_that_states_its_grants_is_served_while_the_database_is_down(
    stored_permissions: RustStoreRows,
) -> None:
    stored_permissions.seed("link", ConnectionError("database down"))
    plain: Final = _server(profiles=())
    assert await resolve_effective_server(plain, _custom_auth_caller(mcp_auth_profiles={})) is plain


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh", [False, True])
async def test_the_stored_grant_beats_one_supplied_under_another_id(
    stored_permissions: RustStoreRows, fresh: bool
) -> None:
    stored_permissions.seed("link", _permission("link", mcp_auth_profiles={"tickets": "Writer"}))
    caller: Final = _custom_auth_caller(supplied_id="other", fresh=fresh, mcp_auth_profiles={"tickets": "Reader"})
    assert await resolve_effective_server(_server(profiles=()), caller) == MissingProfile("tickets", "Writer")


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("saved", ["Writer", "gone"])
async def test_a_grant_stated_under_the_linked_id_beats_the_stored_one_for_listing_and_calls(
    stored_permissions: RustStoreRows, saved: str, fresh: bool
) -> None:
    stored_permissions.seed("link", _permission("link", mcp_auth_profiles={"tickets": saved}))
    caller: Final = _custom_auth_caller(fresh=fresh, mcp_auth_profiles={"tickets": "Reader"})
    assert await resolve_effective_server(_server(profiles=()), caller) == MissingProfile("tickets", "Reader")


@dataclass(slots=True)
class _HeldSource:
    """A grant read that stays open until ``release`` is set."""

    release: asyncio.Event = field(default_factory=asyncio.Event)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    reads: int = 0

    async def __call__(self, caller: UserAPIKeyAuth | None) -> GrantOutcome:
        self.reads += 1
        await self.release.wait()
        self.finished.set()
        return (_grants({"tickets": "Build"}),)


@pytest.mark.asyncio
async def test_a_plain_server_stops_waiting_for_a_hanging_read_without_cancelling_it() -> None:
    source: Final = _HeldSource()
    plain: Final = _server(profiles=())
    assert await asyncio.wait_for(resolve_effective_server(plain, None, source), 5) is plain
    source.release.set()
    await asyncio.wait_for(source.finished.wait(), 5)


@pytest.mark.asyncio
async def test_a_server_with_profiles_waits_out_the_read_a_plain_server_gave_up_on() -> None:
    source: Final = _HeldSource()
    plain: Final = _server("plain", profiles=())
    with shared_grant_memo():
        profiled: Final = asyncio.create_task(resolve_effective_server(_server(), None, source, preflight_token=False))
        assert await asyncio.wait_for(resolve_effective_server(plain, None, source), 5) is plain
        assert not profiled.done()
        source.release.set()
        resolved: Final = await asyncio.wait_for(profiled, 5)
    assert isinstance(resolved, MCPServer) and resolved.auth_profile_id == "Build"
    assert source.reads == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("supplied_id", ["link", "other", None])
@pytest.mark.parametrize(
    ("team_row", "expected"),
    [
        pytest.param(
            _permission("team-link", mcp_auth_profiles={"tickets": "Reader"}),
            MissingProfile("tickets", "Reader"),
            id="names-a-profile",
        ),
        pytest.param(_permission("team-link"), None, id="names-none"),
        pytest.param(ConnectionError("database down"), None, id="unreadable"),
    ],
)
async def test_custom_auth_with_an_absent_row_still_answers_to_its_teams_grant(
    stored_permissions: RustStoreRows,
    team_row: LiteLLM_ObjectPermissionTable | Exception,
    expected: MissingProfile | None,
    supplied_id: str | None,
) -> None:
    stored_permissions.seed("team-link", team_row)
    plain: Final = _server(profiles=())
    caller: Final = _custom_auth_caller(supplied_id=supplied_id, team_id="ops")
    assert await resolve_effective_server(plain, caller) == (plain if expected is None else expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("stored_permissions")
async def test_a_virtual_key_whose_permission_row_is_absent_is_refused_only_on_a_server_with_profiles() -> None:
    caller: Final = _custom_auth_caller()
    caller.via_virtual_key = True
    plain: Final = _server(profiles=())
    assert await resolve_effective_server(plain, caller) is plain
    assert await resolve_effective_server(_server(), caller) == UnreadableGrants()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionError("database down"), TimeoutError()], ids=("fails", "times-out"))
async def test_a_failed_grant_lookup_refuses_a_server_with_profiles(
    stored_permissions: RustStoreRows, error: Exception
) -> None:
    stored_permissions.seed("link", error)
    assert await resolve_effective_server(_server(), _custom_auth_caller()) == UnreadableGrants()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    ({"additional_auth": ()}, {"auth_profiles_unreadable": True}),
    ids=("emptied-profile-set", "unreadable-profile-set"),
)
async def test_unreadable_grants_refuse_a_server_whose_profile_set_is_not_known_to_be_absent(
    overrides: Mapping[str, object],
) -> None:
    server: Final = _server(profiles=(), overrides=overrides)
    assert await resolve_effective_server(server, None, _Source(UnreadableGrants())) == UnreadableGrants()


@pytest.mark.asyncio
@pytest.mark.parametrize("host", _UNSUPPORTED_HOSTS.values(), ids=_UNSUPPORTED_HOSTS.keys())
async def test_unreadable_grants_leave_a_host_without_profiles_on_its_default_credential(
    host: Mapping[str, object],
) -> None:
    server: Final = _server(profiles=()).model_copy(update=host)
    assert await resolve_effective_server(server, None, _Source(UnreadableGrants())) is server


@pytest.mark.asyncio
async def test_omitted_custom_auth_grants_still_apply_the_other_carriers_on_a_plain_server() -> None:
    source: Final = _Source(OmittedCustomAuthGrants(other_carriers=(_grants({"tickets": "Reader"}),)))
    assert await resolve_effective_server(_server(profiles=()), None, source) == MissingProfile("tickets", "Reader")
    assert await resolve_effective_server(_server(), None, source) == source.outcome


@pytest.mark.asyncio
async def test_unreadable_grants_leave_out_only_the_servers_with_profiles() -> None:
    source: Final = _Source(UnreadableGrants())
    plain: Final = _server("plain", profiles=())
    profiled: Final = _server("profiled")
    resolutions: Final = await resolve_effective_servers((plain, profiled), None, source)
    assert resolutions.usable == (plain,)
    assert resolutions.left_out == ((profiled, UnreadableGrants()),)
    assert source.calls == [None]


@pytest.mark.asyncio
async def test_every_left_out_server_is_named_in_one_warning_and_the_outcomes_keep_the_input_order(
    caplog: pytest.LogCaptureFixture,
) -> None:
    servers: Final = (_server("a"), _server("plain", profiles=()), _server("b"), _server("c"))
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        resolutions: Final = await resolve_effective_servers(servers, None, _Source(UnreadableGrants()))
    assert [resolution.server for resolution in resolutions.outcomes] == list(servers)
    warnings: Final = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1 and all(f"{name}:" in warnings[0] for name in ("a", "b", "c"))
    assert "plain:" not in warnings[0]


@pytest.mark.asyncio
async def test_removing_the_last_profile_refuses_only_the_named_grant() -> None:
    server: Final = _server(profiles=())
    source: Final = _Source((_grants({"tickets": "Reader"}), _grants({"tickets": "default"})))
    assert await resolve_effective_server(server, None, source) == MissingProfile("tickets", "Reader")
    assert await resolve_effective_server(server, None, _Source(())) is server
    assert await resolve_effective_server(server, None, _Source((_grants({"tickets": "default"}),))) is server


@pytest.mark.asyncio
async def test_resolve_effective_servers_preflights_cold_oauth_profiles_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    both_started: Final = asyncio.Event()
    started: list[str] = []

    async def fake_token_failure(server: MCPServer, _caller: object) -> str | None:
        started.append(server.server_id)
        if len(started) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=2.0)
        return None

    monkeypatch.setattr(global_mcp_server_manager, "profile_token_failure", fake_token_failure)
    servers: Final = (_server("alpha"), _server("beta"))
    source: Final = _Source((_grants({"alpha": "ops", "beta": "ops"}),))
    resolutions: Final = await resolve_effective_servers(servers, None, source)
    assert [s.server_id for s in resolutions.usable] == ["alpha", "beta"]
    assert len(source.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("carriers", "refusal"),
    (
        ((_grants({"tickets": "ci-bot"}),), MissingProfile("tickets", "ci-bot")),
        ((_grants({"other": "ci-bot"}),), None),
        ((_grants({"tickets": "default"}),), None),
        ((), None),
    ),
    ids=("grant-names-the-server", "grant-names-another-server", "default-grant", "no-grant"),
)
async def test_an_empty_profile_set_refuses_only_a_caller_whose_grant_names_a_profile(
    carriers: tuple[ProfileGrants, ...], refusal: MissingProfile | None
) -> None:
    server: Final = _server(profiles=(), overrides={"additional_auth": ()})
    resolved: Final = await resolve_effective_server(server, None, _Source(carriers))
    assert (resolved == refusal) if refusal is not None else (resolved is server)


@pytest.mark.asyncio
async def test_the_default_grant_source_leaves_a_caller_without_grants_on_the_default_credential() -> None:
    server: Final = _server()
    assert await resolve_effective_server(server, None) is server


@pytest.mark.asyncio
async def test_a_server_that_already_has_a_profile_applied_is_not_resolved_again() -> None:
    server: Final = _server()
    selection: Final = select_auth_profile(server, (_grants({"tickets": "Build"}),))
    assert isinstance(selection, StaticAuthProfile)
    applied: Final = with_auth_profile(server, selection)
    assert await resolve_effective_server(applied, None, _ForbiddenSource()) is applied


@pytest.mark.asyncio
async def test_a_batch_of_servers_reads_the_grants_once() -> None:
    source: Final = _Source((_grants({"a": "Build", "b": "ops", "c": "default"}),))
    servers: Final = tuple(_server(name) for name in ("a", "b", "c", "d"))
    resolutions: Final = await resolve_effective_servers(servers, None, source)
    assert len(source.calls) == 1
    assert [server.auth_profile_id for server in resolutions.usable] == ["Build", "ops", None, None]


@pytest.mark.asyncio
async def test_the_memo_serves_one_scope_and_is_dropped_at_its_end() -> None:
    caller: Final = UserAPIKeyAuth(user_id="first")
    other: Final = UserAPIKeyAuth(user_id="second")
    source: Final = _Source((_grants({"a": "Build"}),))
    with shared_grant_memo():
        await resolve_effective_server(_server("a"), caller, source)
        await resolve_effective_servers((_server("a"), _server("b")), caller, source)
        assert source.calls == [caller]
        await resolve_effective_server(_server("a"), other, source)
        await resolve_effective_server(_server("a"), caller, source)
        assert source.calls == [caller, other]
    with shared_grant_memo():
        await resolve_effective_server(_server("a"), caller, source)
    assert source.calls == [caller, other, caller]


@pytest.mark.asyncio
async def test_one_scope_reads_the_grants_of_each_source_separately() -> None:
    caller: Final = UserAPIKeyAuth(user_id="first")
    granting: Final = _Source((_grants({"a": "Build"}),))
    silent: Final = _Source(())
    with shared_grant_memo():
        built: Final = await resolve_effective_server(_server("a"), caller, granting)
        default: Final = await resolve_effective_server(_server("a"), caller, silent)
    assert isinstance(built, MCPServer) and built.auth_profile_id == "Build"
    assert isinstance(default, MCPServer) and default.auth_profile_id is None
    assert len(granting.calls) == len(silent.calls) == 1


@pytest.mark.asyncio
async def test_a_read_that_fails_is_raised_to_every_resolution_in_its_scope_and_not_retried() -> None:
    calls: Final[list[UserAPIKeyAuth | None]] = []  # mutable-ok: the test counts reads

    async def failing(caller: UserAPIKeyAuth | None) -> tuple[ProfileGrants, ...] | UnreadableGrants:
        calls.append(caller)
        raise RuntimeError("the source broke")

    with shared_grant_memo():
        for _ in range(2):
            with pytest.raises(RuntimeError, match="the source broke"):
                await resolve_effective_server(_server("a"), None, failing)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_without_a_request_memo_each_resolution_reads_the_grants() -> None:
    source: Final = _Source(())
    await resolve_effective_server(_server("a"), None, source)
    await resolve_effective_server(_server("a"), None, source)
    assert len(source.calls) == 2


@pytest.mark.asyncio
async def test_stored_profiles_that_could_not_be_read_refuse_a_named_grant() -> None:
    server: Final = _server(profiles=(), overrides={"auth_profiles_unreadable": True})
    source: Final = _Source((_grants({"tickets": "Build"}),))
    assert await resolve_effective_server(server, None, source) == UnreadableProfiles("tickets", "Build")
    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_stored_profiles_that_could_not_be_read_keep_the_default_credential_for_the_default_grant() -> None:
    server: Final = _server(profiles=(), overrides={"auth_profiles_unreadable": True})
    source: Final = _Source((_grants({"tickets": "default"}),))
    assert await resolve_effective_server(server, None, source) is server
    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_resolving_a_named_grant_on_a_host_that_cannot_apply_profiles_is_unusable() -> None:
    server: Final = _server(overrides={"is_byok": True})
    resolved: Final = await resolve_effective_server(server, None, _Source((_grants({"tickets": "Build"}),)))
    assert resolved == UnsupportedProfileHost("tickets", "Build")


@pytest.mark.asyncio
async def test_resolving_a_grant_that_matches_two_profiles_is_unusable() -> None:
    twins: Final = tuple(
        StaticAuthProfile.model_validate({"id": name, "auth_type": "basic", "auth_value": name})
        for name in ("Ops", "ops")
    )
    resolved: Final = await resolve_effective_server(
        _server(profiles=(), overrides={"additional_auth": twins}), None, _Source((_grants({"tickets": "ops"}),))
    )
    assert resolved == AmbiguousProfile("tickets", "ops")


@pytest.mark.asyncio
async def test_concurrent_resolutions_in_one_request_scope_share_one_grant_read() -> None:
    caller: Final = UserAPIKeyAuth(user_id="first")
    source: Final = _Source((_grants({"a": "Build", "b": "ops"}),))
    with shared_grant_memo():
        resolved: Final = await asyncio.gather(
            resolve_effective_server(_server("a"), caller, source),
            resolve_effective_server(_server("b"), caller, source),
        )
    assert len(source.calls) == 1
    assert [server.auth_profile_id for server in resolved if isinstance(server, MCPServer)] == ["Build", "ops"]


@pytest.mark.asyncio
async def test_concurrent_batches_outside_a_request_scope_each_read_the_grants_once() -> None:
    caller: Final = UserAPIKeyAuth(user_id="first")
    source: Final = _Source((_grants({"a": "Build", "b": "ops", "c": "Build"}),))
    batch: Final = tuple(_server(name) for name in ("a", "b", "c"))
    first, second = await asyncio.gather(
        resolve_effective_servers(batch, caller, source), resolve_effective_servers(batch, caller, source)
    )
    assert len(source.calls) == 2
    assert first.usable == second.usable and len(first.usable) == 3


@pytest.mark.asyncio
async def test_a_cancelled_reader_does_not_cancel_the_read_another_resolution_shares() -> None:
    caller: Final = UserAPIKeyAuth(user_id="first")
    source: Final = _Source((_grants({"a": "Build"}),))
    with shared_grant_memo():
        impatient: Final = asyncio.create_task(resolve_effective_server(_server("a"), caller, source))
        await asyncio.sleep(0)
        patient: Final = asyncio.create_task(resolve_effective_server(_server("a"), caller, source))
        await asyncio.sleep(0)
        impatient.cancel()
        resolved: Final = await patient
    assert isinstance(resolved, MCPServer) and resolved.auth_profile_id == "Build"
    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_a_cancelled_joiner_does_not_cancel_the_read_it_joined() -> None:
    caller: Final = UserAPIKeyAuth(user_id="first")
    source: Final = _Source((_grants({"a": "Build"}),))
    with shared_grant_memo():
        patient: Final = asyncio.create_task(resolve_effective_server(_server("a"), caller, source))
        await asyncio.sleep(0)
        impatient: Final = asyncio.create_task(resolve_effective_server(_server("a"), caller, source))
        await asyncio.sleep(0)
        impatient.cancel()
        resolved: Final = await patient
    assert isinstance(resolved, MCPServer) and resolved.auth_profile_id == "Build"
    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_a_child_task_that_runs_after_its_scope_ended_reads_the_current_grants() -> None:
    caller: Final = UserAPIKeyAuth(user_id="first")
    source: Final = _Source((_grants({"a": "Build"}),))
    scope_ended: Final = asyncio.Event()

    async def after_the_scope() -> tuple[MCPServer | UnusableProfile, ...]:
        await scope_ended.wait()
        first: Final = await resolve_effective_server(_server("a"), caller, source)
        second: Final = await resolve_effective_server(_server("a"), caller, source)
        batched: Final = await resolve_effective_servers((_server("a"), _server("b")), caller, source)
        return (first, second, batched.outcomes[0].outcome)

    with shared_grant_memo():
        within: Final = await resolve_effective_server(_server("a"), caller, source)
        child: Final = asyncio.create_task(after_the_scope())
    assert isinstance(within, MCPServer) and within.auth_profile_id == "Build"
    source.outcome = ()
    scope_ended.set()
    resolved: Final = await child
    assert len(source.calls) == 4
    assert [r.auth_profile_id for r in resolved if isinstance(r, MCPServer)] == [None, None, None]


@pytest.mark.asyncio
async def test_a_scope_that_ends_in_another_task_is_closed_without_raising() -> None:
    caller: Final = UserAPIKeyAuth(user_id="first")
    source: Final = _Source((_grants({"a": "Build"}),))
    scope: Final = ExitStack()
    scope.enter_context(shared_grant_memo())
    await resolve_effective_server(_server("a"), caller, source)
    await resolve_effective_server(_server("a"), caller, source)
    assert len(source.calls) == 1

    async def end_scope() -> None:
        scope.close()

    await asyncio.create_task(end_scope())
    await resolve_effective_server(_server("a"), caller, source)
    await resolve_effective_server(_server("a"), caller, source)
    assert len(source.calls) == 3


@pytest.mark.asyncio
async def test_a_scope_that_ends_in_another_task_leaves_that_tasks_own_scope_alone() -> None:
    caller: Final = UserAPIKeyAuth(user_id="first")
    source: Final = _Source((_grants({"a": "Build"}),))
    scope: Final = ExitStack()
    own_scope_read: Final = asyncio.Event()
    foreign_scope_open: Final = asyncio.Event()

    async def other_task() -> None:
        with shared_grant_memo():
            await resolve_effective_server(_server("a"), caller, source)
            own_scope_read.set()
            await foreign_scope_open.wait()
            scope.close()
            await resolve_effective_server(_server("a"), caller, source)

    task: Final = asyncio.create_task(other_task())
    await own_scope_read.wait()
    scope.enter_context(shared_grant_memo())
    foreign_scope_open.set()
    await task
    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_equal_but_distinct_callers_in_one_scope_read_separately() -> None:
    first: Final = UserAPIKeyAuth(user_id="same")
    copy: Final = UserAPIKeyAuth(user_id="same")
    assert first == copy and first is not copy
    source: Final = _Source((_grants({"a": "Build"}),))
    with shared_grant_memo():
        await resolve_effective_server(_server("a"), first, source)
        await resolve_effective_server(_server("a"), copy, source)
    assert source.calls == [first, copy]


@pytest.mark.asyncio
async def test_a_usable_server_resolves_to_the_server_the_grant_selects() -> None:
    resolved: Final = await resolve_usable_server(
        _server(), UserAPIKeyAuth(), _Source((_grants({"tickets": "Build"}),))
    )

    assert (resolved.auth_profile_id, resolved.authentication_token) == ("Build", "build-credential")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (_Source((_grants({"tickets": "missing"}),)), MissingProfile("tickets", "missing")),
        (_Source((_grants({"tickets": "empty"}),)), IncompleteProfile("tickets", "empty")),
        (_Source(UnreadableGrants()), UnreadableGrants()),
    ),
    ids=("missing-profile", "profile-without-a-credential", "unreadable-grants"),
)
async def test_an_unusable_server_raises_its_status_and_detail(source: _Source, expected: UnusableProfile) -> None:
    with pytest.raises(HTTPException) as unavailable:
        await resolve_usable_server(_server(), UserAPIKeyAuth(), source)

    assert (unavailable.value.status_code, unavailable.value.detail) == (
        unusable_profile_status(expected),
        unusable_profile_detail(expected),
    )


def test_selecting_a_profile_clears_default_headers_including_cookies_and_custom_secrets() -> None:
    server: Final = _server().model_copy(
        update={
            "static_headers": {
                "Cookie": "session=default-cookie",
                "X-Service-Token": "default-custom-secret",
                "X-Tenant": "acme",
            },
            "extra_headers": ["Cookie", "X-Service-Token", "X-Tenant"],
        }
    )
    selected: Final = select_auth_profile(server, (_grants({"tickets": "Build"}),))
    assert isinstance(selected, StaticAuthProfile)

    effective: Final = with_auth_profile(server, selected)

    assert effective.static_headers is None
    assert effective.extra_headers is None
    assert effective.env_vars is None


def _permission_row(**fields: object) -> LiteLLM_ObjectPermissionTable:
    return LiteLLM_ObjectPermissionTable(object_permission_id="p", **fields)


def _policy(agent_id: str = "agent-1") -> AgentResponse:
    return AgentResponse(agent_id=agent_id, agent_name=agent_id, agent_card_params={})


def _agent(**fields: object) -> UserAPIKeyAuth:
    """An identity-bound agent as admission leaves it: the policy is set after construction."""
    caller: Final = UserAPIKeyAuth.model_validate({"jwt_claims": {"azp": "app"}, **fields})
    caller.managed_agent_policy = _policy()
    return caller


@dataclass
class _Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


@dataclass(frozen=True)
class _Audit:
    """Two of these compare equal, so only identity tells them apart."""

    def wrote(self, wire_key: str, payload: object) -> None:
        pass

    def serves(self, wire_key: str, payload: object) -> bool:
        return True


@contextmanager
def _audited(audit: CacheAudit | None) -> Generator[None]:
    outer: Final = cache_audit.set(audit)
    try:
        yield
    finally:
        cache_audit.reset(outer)


@pytest.mark.parametrize("copied", [UserAPIKeyAuth.model_copy, copy_caller], ids=["shallow", "deep"])
@pytest.mark.parametrize("opened_for", ["many-servers", "one-server"])
@pytest.mark.parametrize("audit", [None, _Audit()], ids=["unaudited", "same-audit"])
@pytest.mark.parametrize("waited", [0.0, 1.0])
async def test_the_next_scope_of_a_request_reuses_a_fresh_read(
    waited: float, audit: CacheAudit | None, opened_for: str, copied: Callable[[UserAPIKeyAuth], UserAPIKeyAuth]
) -> None:
    server: Final = _server(profiles=())
    source: Final = _Source((_grants(),))
    clock: Final = _Clock()
    caller: Final = _agent()

    async def request() -> None:
        hold_last_grant_read(clock)
        with _audited(audit):
            await resolve_effective_servers([server], caller, source)
            clock.now = waited
            if opened_for == "one-server":
                await resolve_usable_server(server, copied(caller), source)
            else:
                await resolve_effective_servers([server], copied(caller), source)
            await resolve_effective_servers([server], copied(caller), source)

    await asyncio.create_task(request())

    assert len(source.calls) == 1


async def _in_one_resolution(
    server: MCPServer, caller: UserAPIKeyAuth | None, source: GrantSource
) -> MCPServer | UnusableProfile:
    """One server's outcome in a resolution of its own, as a request's paths open one."""
    resolutions: Final = await resolve_effective_servers([server], caller, source)
    left_out: Final = resolutions.left_out
    return left_out[0][1] if left_out else resolutions.usable[0]


def _agent_with(changes: Mapping[str, object]) -> UserAPIKeyAuth:
    return _agent().model_copy(update=changes)


def _with_a_changed_catalog_key() -> UserAPIKeyAuth:
    caller: Final = _agent()
    caller.attach_catalog_key(UserAPIKeyAuth(agent_id="another"))
    return caller


def _virtual_key() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="stub-key", team_id="support")


def _jwt_user() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id="reader", jwt_claims={"sub": "reader"})


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (_agent(), _agent_with({"managed_agent_policy": _policy("agent-2")})),
        (_agent(), _agent_with({"team_id": "billing"})),
        (_agent(), _agent_with({"jwt_claims": {"azp": "another"}})),
        (_virtual_key(), _virtual_key()),
        (_jwt_user(), _jwt_user()),
        (_agent_with({"authenticated_by_custom_auth": True}), _agent_with({"authenticated_by_custom_auth": True})),
        (_agent(object_permission=_permission_row()), _agent(object_permission=_permission_row())),
        (_agent(object_permission_id="p"), _agent(object_permission_id="p")),
        (_with_a_changed_catalog_key(), _with_a_changed_catalog_key()),
    ],
    ids=[
        "another-policy",
        "another-team",
        "other-claims",
        "virtual-key",
        "jwt-user",
        "custom-auth",
        "own-permission",
        "own-permission-id",
        "changed-catalog-key",
    ],
)
async def test_a_caller_that_differs_reads_again(first: UserAPIKeyAuth, second: UserAPIKeyAuth) -> None:
    server: Final = _server(profiles=())
    source: Final = _Source((_grants(),))

    async def request() -> None:
        hold_last_grant_read(_Clock())
        await _in_one_resolution(server, first, source)
        await _in_one_resolution(server, second, source)

    await asyncio.create_task(request())

    assert len(source.calls) == 2


@dataclass
class _Reads:
    """Answers each read with the next step, after the step's time has passed on the clock."""

    steps: list[GrantOutcome | Exception | asyncio.Event]  # mutable-ok: consumed as reads arrive
    clock: _Clock = field(default_factory=_Clock)
    takes: float = 0.0
    reads: int = 0

    async def __call__(self, caller: UserAPIKeyAuth | None) -> GrantOutcome:
        self.reads += 1
        step: Final = self.steps.pop(0)
        self.clock.now += self.takes
        if isinstance(step, Exception):
            raise step
        if isinstance(step, asyncio.Event):
            await step.wait()
            return (_grants(),)
        return step


_DELETED: Final = (MappingProxyType({"tickets": "gone"}),)


@pytest.mark.parametrize(("takes", "waited"), [(0.0, 1.001), (0.6, 0.6)], ids=["older", "slow-to-finish"])
async def test_an_older_read_is_not_reused(takes: float, waited: float) -> None:
    server: Final = _server(profiles=())
    clock: Final = _Clock()
    source: Final = _Reads([(_grants(),), _DELETED], clock, takes)

    async def request() -> MCPServer | UnusableProfile:
        hold_last_grant_read(clock)
        await _in_one_resolution(server, _agent(), source)
        clock.now += waited
        return await _in_one_resolution(server, _agent(), source)

    assert await asyncio.create_task(request()) == MissingProfile("tickets", "gone")
    assert source.reads == 2


@pytest.mark.parametrize(
    "first",
    [UnreadableGrants(), OmittedCustomAuthGrants(other_carriers=()), asyncio.Event()],
    ids=["unreadable", "omitted-custom-auth", "hung"],
)
async def test_a_failed_first_read_does_not_decide_the_operation(first: GrantOutcome | asyncio.Event) -> None:
    server: Final = _server(profiles=())
    release: Final = first if isinstance(first, asyncio.Event) else asyncio.Event()
    source: Final = _Reads([first, _DELETED])

    async def request() -> tuple[MCPServer | UnusableProfile, MCPServer | UnusableProfile]:
        hold_last_grant_read(_Clock())
        return (
            await _in_one_resolution(server, _agent(), source),
            await _in_one_resolution(server, _agent(), source),
        )

    outcomes: Final = await asyncio.create_task(request())
    release.set()

    assert outcomes == (server, MissingProfile("tickets", "gone"))
    assert source.reads == 2


async def test_a_raised_first_read_does_not_decide_the_operation() -> None:
    server: Final = _server(profiles=())
    source: Final = _Reads([RuntimeError("down"), _DELETED])

    async def request() -> MCPServer | UnusableProfile:
        hold_last_grant_read(_Clock())
        with pytest.raises(RuntimeError):
            await _in_one_resolution(server, _agent(), source)
        return await _in_one_resolution(server, _agent(), source)

    assert await asyncio.create_task(request()) == MissingProfile("tickets", "gone")
    assert source.reads == 2


@pytest.mark.parametrize(
    ("first", "second"),
    [(None, _Audit()), (_Audit(), None), (_Audit(), _Audit())],
    ids=["audit-began", "audit-ended", "another-audit"],
)
async def test_a_read_under_another_cache_audit_is_not_reused(
    first: CacheAudit | None, second: CacheAudit | None
) -> None:
    server: Final = _server(profiles=())
    source: Final = _Source((_grants(),))

    async def request() -> None:
        hold_last_grant_read(_Clock())
        with _audited(first):
            await _in_one_resolution(server, _agent(), source)
        with _audited(second):
            await _in_one_resolution(server, _agent(), source)

    await asyncio.create_task(request())

    assert len(source.calls) == 2


async def test_only_one_request_and_one_source_share_a_read() -> None:
    server: Final = _server(profiles=())
    both: Final = (_Source((_grants(),)), _Source((_grants(),)))

    async def request() -> None:
        hold_last_grant_read(_Clock())
        for source in both:
            await _in_one_resolution(server, _agent(), source)

    await asyncio.create_task(request())
    await asyncio.create_task(request())

    assert (len(both[0].calls), len(both[1].calls)) == (2, 2)


@pytest.mark.parametrize(
    "scopes",
    [
        (("plain",), ("profiled",), ("profiled",)),
        (("plain",), ("plain", "profiled"), ("profiled", "plain")),
    ],
    ids=["alone", "mixed"],
)
async def test_a_server_with_profiles_always_reads_the_store(scopes: tuple[tuple[str, ...], ...]) -> None:
    servers: Final = {"plain": _server("wiki", profiles=()), "profiled": _server()}
    source: Final = _Source((_grants(),))

    async def request() -> None:
        hold_last_grant_read(_Clock())
        for scope in scopes:
            await resolve_effective_servers([servers[name] for name in scope], _agent(), source)

    await asyncio.create_task(request())

    assert len(source.calls) == len(scopes)


async def test_a_plain_server_beside_one_with_profiles_takes_the_scopes_read() -> None:
    plain: Final = _server("wiki", profiles=())
    source: Final = _Reads([(_grants(),), (MappingProxyType({"wiki": "gone"}),)])

    async def request() -> ServerResolutions:
        hold_last_grant_read(_Clock())
        await _in_one_resolution(plain, _agent(), source)
        return await resolve_effective_servers([plain, _server()], _agent(), source)

    resolutions: Final = await asyncio.create_task(request())

    assert [unusable for _, unusable in resolutions.left_out] == [MissingProfile("wiki", "gone")]
    assert source.reads == 2


async def test_a_task_that_outlives_the_request_reads_again() -> None:
    server: Final = _server(profiles=())
    source: Final = _Source((_grants(),))
    clock: Final = _Clock()
    started: Final = asyncio.Event()
    request_ended: Final = asyncio.Event()

    async def outliving() -> None:
        await _in_one_resolution(server, _agent(), source)
        started.set()
        await request_ended.wait()
        await _in_one_resolution(server, _agent(), source)

    async def request() -> asyncio.Task[None]:
        hold_last_grant_read(clock)
        child: Final = asyncio.create_task(outliving())
        await started.wait()
        return child

    child: Final = await asyncio.create_task(request())
    assert len(source.calls) == 1
    clock.now = 1.001
    request_ended.set()
    await child

    assert len(source.calls) == 2


async def test_reusing_a_read_does_not_make_it_younger() -> None:
    server: Final = _server(profiles=())
    clock: Final = _Clock()
    source: Final = _Source((_grants(),))

    async def request() -> None:
        hold_last_grant_read(clock)
        for now in (0.0, 0.6, 1.2, 1.8):
            clock.now = now
            await _in_one_resolution(server, _agent(), source)

    await asyncio.create_task(request())

    assert len(source.calls) == 2


@pytest.mark.parametrize("memo_closed", [False, True], ids=["no-memo", "closed-memo"])
async def test_a_read_outside_an_open_memo_serves_the_next_resolution(memo_closed: bool) -> None:
    source: Final = _Source((_grants(),))
    caller: Final = _agent()

    async def request() -> None:
        hold_last_grant_read(_Clock())
        profiled: Final = resolve_effective_server(_server(), caller, source, preflight_token=False)
        if memo_closed:
            with shared_grant_memo():
                late: Final = asyncio.create_task(profiled)
            await late
        else:
            await profiled
        await resolve_usable_server(_server(profiles=()), caller, source)

    await asyncio.create_task(request())

    assert len(source.calls) == 1


@pytest.mark.parametrize(
    "first",
    [UnreadableGrants(), OmittedCustomAuthGrants(other_carriers=()), RuntimeError("down")],
    ids=["unreadable", "omitted-custom-auth", "raised"],
)
async def test_servers_of_one_scope_share_a_failed_read(first: GrantOutcome | Exception) -> None:
    servers: Final = tuple(_server(f"server-{index}", profiles=()) for index in range(3))
    source: Final = _Reads([first, _DELETED])

    async def request() -> None:
        hold_last_grant_read(_Clock())
        if isinstance(first, Exception):
            with pytest.raises(RuntimeError):
                await resolve_effective_servers(servers, _agent(), source)
        else:
            assert (await resolve_effective_servers(servers, _agent(), source)).left_out == ()

    await asyncio.create_task(request())

    assert source.reads == 1


async def test_an_older_read_does_not_replace_a_newer_one() -> None:
    server: Final = _server(profiles=())
    clock: Final = _Clock()
    older_may_finish: Final = asyncio.Event()
    source: Final = _Reads([older_may_finish, _DELETED, _DELETED], clock)

    async def request() -> MCPServer | UnusableProfile:
        hold_last_grant_read(clock)
        older: Final = asyncio.create_task(_in_one_resolution(server, _agent(), source))
        while source.reads == 0:
            await asyncio.sleep(0)
        clock.now = 0.5
        await _in_one_resolution(server, _agent(), source)
        older_may_finish.set()
        await older
        return await _in_one_resolution(server, _agent(), source)

    assert await asyncio.create_task(request()) == MissingProfile("tickets", "gone")


def _linked_grants() -> UserAPIKeyAuth:
    permission: Final = _permission_row().model_copy(update={"mcp_auth_profiles": MappingProxyType({})})
    return _agent_with({"object_permission": permission, "authenticated_by_custom_auth": True})


def _array_metadata() -> UserAPIKeyAuth:
    return _agent_with({"metadata": {"embedding": numpy.array([0.1, 0.2])}, "authenticated_by_custom_auth": True})


@pytest.mark.parametrize("built", [_linked_grants, _array_metadata], ids=["uncopyable-grants", "array-metadata"])
async def test_custom_auth_values_are_never_copied_or_compared(built: Callable[[], UserAPIKeyAuth]) -> None:
    server: Final = _server(profiles=())
    source: Final = _Source((_grants(),))
    callers: Final = (built(), built())

    async def request() -> None:
        hold_last_grant_read(_Clock())
        for caller in callers:
            assert await resolve_usable_server(server, caller, source) is server

    await asyncio.create_task(request())

    assert len(source.calls) == 2
