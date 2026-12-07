"""
Unit tests for AgentRequestHandler - Agent permission management for keys and teams.
"""

import hashlib
import json
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest

from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_ObjectPermissionTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.auth.agent_access_groups import AgentAccessGroupCeiling, CeilingResolver
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
    AgentAccess,
    AgentAccessLookup,
    AgentRequestHandler,
    RestrictedAgentAccess,
    UnrestrictedAgentAccess,
    accessible_agents,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.agents import AgentCaller
from litellm.types.proxy.agent_identity import AgentIdentityBinding
from tests.unit.proxy.rust_auth_stores import FakeTeamStore, RustAuthStores, install_rust_auth_stores


def _key_row(auth: UserAPIKeyAuth) -> dict[str, object]:
    """The combined_view row the key store answers with for ``auth``."""
    return auth.model_dump(exclude_none=True)


def _registry_with(*agent_names: str) -> AgentRegistry:
    registry: Final = AgentRegistry()
    registry.load_agents_from_config(
        [
            {
                "agent_name": name,
                "agent_card_params": {"name": name, "url": "http://localhost", "version": "1.0.0"},
            }
            for name in agent_names
        ]
    )
    return registry


def _agent_id(registry: AgentRegistry, agent_name: str) -> str:
    agent: Final = registry.get_agent_by_name(agent_name)
    assert agent is not None
    return agent.agent_id


def _lookup(result: AgentAccess | Exception) -> AgentAccessLookup:
    async def lookup(_user_api_key_auth: UserAPIKeyAuth | None, /, *, strict: bool) -> AgentAccess:
        if isinstance(result, Exception):
            raise result
        return result

    return lookup


async def _single_context(user_api_key_auth: UserAPIKeyAuth) -> list[UserAPIKeyAuth]:
    return [user_api_key_auth]


def _agent_binding(agent_id: str, *, active: bool = True) -> AgentIdentityBinding:
    return AgentIdentityBinding(
        agent_id=agent_id,
        tenant_id="tenant",
        client_id="client",
        provider="microsoft_entra",
        issuer="issuer",
        revision="current",
        active=active,
    )


@pytest.fixture
def delegate_stores(monkeypatch: pytest.MonkeyPatch) -> tuple[RustAuthStores, AsyncMock]:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    find_agents: Final = AsyncMock(return_value=())
    database: Final = SimpleNamespace(
        writer_db=SimpleNamespace(litellm_agentstable=SimpleNamespace(find_many=find_agents))
    )
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    return install_rust_auth_stores(monkeypatch), find_agents


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", (False, True), ids=("config-agents", "managed-targets"))
@pytest.mark.parametrize(
    ("team_id", "direct_grant", "expected"),
    [
        ("selected", True, ("own", "selected")),
        ("selected", False, ("selected",)),
        (None, True, ("own",)),
        (None, False, ()),
    ],
)
async def test_delegated_admin_lists_and_invokes_only_live_user_and_selected_team_grants(
    monkeypatch: pytest.MonkeyPatch,
    delegate_stores: tuple[RustAuthStores, AsyncMock],
    managed: bool,
    team_id: str | None,
    direct_grant: bool,
    expected: tuple[str, ...],
) -> None:
    from litellm.proxy._types import LiteLLM_TeamTable, LiteLLM_UserTable, Member
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.agent_endpoints.endpoints import agent_directory

    registry: Final = _registry_with("own", "selected", "other")
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    own_id: Final = _agent_id(registry, "own")
    (legacy_id,) = registry.ids_for_agent(own_id) - {own_id}
    stores, find_agents = delegate_stores
    if managed:
        find_agents.return_value = tuple(
            agent.model_copy(update={"identity_managed": True, "identity": _agent_binding(agent.agent_id)})
            for agent in registry.get_agent_list()
        )
    stores.user.writer = {
        "human": LiteLLM_UserTable(user_id="human", teams=["selected", "other"], object_permission_id="own").model_dump(
            mode="json"
        )
    }
    stores.team.writer = {
        name: LiteLLM_TeamTable(
            team_id=name, members_with_roles=[Member(user_id="human", role="user")], object_permission_id=name
        )
        for name in ("selected", "other")
    }
    stores.object_permission.writer.update(
        {
            name: LiteLLM_ObjectPermissionTable(object_permission_id=name, agents=[_agent_id(registry, name)])
            for name in ("selected", "other")
        }
    )
    stores.object_permission.writer["own"] = LiteLLM_ObjectPermissionTable(
        object_permission_id="own", agents=[legacy_id] if direct_grant else []
    )
    caller: Final = UserAPIKeyAuth(
        user_id="human",
        team_id=team_id,
        user_role=LitellmUserRoles.PROXY_ADMIN,
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="stale", agents=[_agent_id(registry, "other")]
        ),
    )
    assert tuple(entry.agent_name for entry in await agent_directory(caller)) == ("own", "selected", "other")
    caller.bind_delegated_user()
    assert tuple(entry.agent_name for entry in await agent_directory(caller)) == expected
    for agent in registry.get_agent_list():
        assert await AgentRequestHandler.is_agent_allowed(agent.agent_id, caller) is (agent.agent_name in expected)
    assert await AgentRequestHandler.is_agent_allowed(legacy_id, caller) is direct_grant


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["active", "disabled", "inactive-binding", "missing-binding", "deleted", "outage"])
async def test_delegated_user_checks_managed_target_state_without_a_virtual_key(
    monkeypatch: pytest.MonkeyPatch, delegate_stores: tuple[RustAuthStores, AsyncMock], state: str
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.agent_endpoints.endpoints import agent_directory
    from litellm.types.agents import AgentResponse

    registered: Final = AgentResponse(agent_id="managed", agent_name="Managed", agent_card_params={})
    registry: Final = AgentRegistry()
    registry.register_agent(registered)
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    binding: Final = _agent_binding(registered.agent_id, active=state != "inactive-binding")
    live: Final = registered.model_copy(
        update={
            "identity_managed": True,
            "enabled": state != "disabled",
            "identity": None if state == "missing-binding" else binding,
        }
    )
    stores, find_agents = delegate_stores
    stores.user.writer = {
        "human": LiteLLM_UserTable(user_id="human", object_permission_id="grant").model_dump(mode="json")
    }
    stores.object_permission.writer["grant"] = LiteLLM_ObjectPermissionTable(
        object_permission_id="grant", agents=[registered.agent_id]
    )
    find_agents.return_value = () if state == "deleted" else (live,)
    caller: Final = UserAPIKeyAuth(api_key="session-id", user_id="human")
    caller.bind_delegated_user()
    if state == "outage":
        find_agents.side_effect = ConnectionError("writer unavailable")
        with pytest.raises(HTTPException) as directory_error:
            await agent_directory(caller)
        with pytest.raises(HTTPException) as invocation_error:
            await AgentRequestHandler.is_agent_allowed(registered.agent_id, caller)
        assert directory_error.value.status_code == invocation_error.value.status_code == 503
        return
    assert tuple(entry.agent_id for entry in await agent_directory(caller)) == (
        ("managed",) if state == "active" else ()
    )
    assert await AgentRequestHandler.is_agent_allowed(registered.agent_id, caller) is (state == "active")
    assert not stores.key.lookups


@pytest.mark.asyncio
class TestAgentRequestHandler:
    """
    Test suite for AgentRequestHandler permission logic.
    """

    async def test_resolve_agent_access_intersection_logic(self):
        """
        Test key/team intersection: when both have restrictions, only common agents are allowed.
        When team has restrictions but key has none, key inherits from team.
        Only a caller with no grant anywhere is unrestricted.
        """
        mock_user_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id="test-team",
        )

        # Case 1: Both key and team have agents - intersection
        with patch.object(AgentRequestHandler, "get_allowed_agents_for_key") as mock_key:
            with patch.object(AgentRequestHandler, "_get_allowed_agents_for_team") as mock_team:
                mock_key.return_value = RestrictedAgentAccess(frozenset({"agent1", "agent2", "agent3"}))
                mock_team.return_value = RestrictedAgentAccess(frozenset({"agent2", "agent4"}))

                result = await AgentRequestHandler.resolve_agent_access(user_api_key_auth=mock_user_auth)
                assert result == RestrictedAgentAccess(frozenset({"agent2"}))

        # Case 2: Team has agents, key has none - inherit from team
        with patch.object(AgentRequestHandler, "get_allowed_agents_for_key") as mock_key:
            with patch.object(AgentRequestHandler, "_get_allowed_agents_for_team") as mock_team:
                mock_key.return_value = UnrestrictedAgentAccess()
                mock_team.return_value = RestrictedAgentAccess(frozenset({"team_agent1", "team_agent2"}))

                result = await AgentRequestHandler.resolve_agent_access(user_api_key_auth=mock_user_auth)
                assert result == RestrictedAgentAccess(frozenset({"team_agent1", "team_agent2"}))

        # Case 3: Key has agents, team has none - key restrictions stand
        with patch.object(AgentRequestHandler, "get_allowed_agents_for_key") as mock_key:
            with patch.object(AgentRequestHandler, "_get_allowed_agents_for_team") as mock_team:
                mock_key.return_value = RestrictedAgentAccess(frozenset({"key_agent1"}))
                mock_team.return_value = UnrestrictedAgentAccess()

                result = await AgentRequestHandler.resolve_agent_access(user_api_key_auth=mock_user_auth)
                assert result == RestrictedAgentAccess(frozenset({"key_agent1"}))

        # Case 4: No grant anywhere - unrestricted (documented open-by-default)
        with patch.object(AgentRequestHandler, "get_allowed_agents_for_key") as mock_key:
            with patch.object(AgentRequestHandler, "_get_allowed_agents_for_team") as mock_team:
                mock_key.return_value = UnrestrictedAgentAccess()
                mock_team.return_value = UnrestrictedAgentAccess()

                result = await AgentRequestHandler.resolve_agent_access(user_api_key_auth=mock_user_auth)
                assert result == UnrestrictedAgentAccess()

    async def test_agent_access_default_deny_is_opt_in(self):
        auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="test-team")
        key_lookup: Final = _lookup(UnrestrictedAgentAccess())
        team_lookup: Final = _lookup(UnrestrictedAgentAccess())

        assert (
            await AgentRequestHandler.resolve_agent_access(
                auth,
                default_deny=lambda: False,
                lookup_key_access=key_lookup,
                lookup_team_access=team_lookup,
            )
            == UnrestrictedAgentAccess()
        )
        assert await AgentRequestHandler.resolve_agent_access(
            auth,
            default_deny=lambda: True,
            lookup_key_access=key_lookup,
            lookup_team_access=team_lookup,
        ) == RestrictedAgentAccess(frozenset())
        assert await AgentRequestHandler.resolve_agent_access(
            None,
            default_deny=lambda: True,
            lookup_key_access=key_lookup,
            lookup_team_access=team_lookup,
        ) == RestrictedAgentAccess(frozenset())

    async def test_explicit_key_and_team_grants_work_with_key_agent_access_required(self):
        auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="test-team")
        unrestricted_lookup: Final = _lookup(UnrestrictedAgentAccess())

        assert await AgentRequestHandler.resolve_agent_access(
            auth,
            default_deny=lambda: True,
            lookup_key_access=unrestricted_lookup,
            lookup_team_access=_lookup(RestrictedAgentAccess(frozenset({"team-agent"}))),
        ) == RestrictedAgentAccess(frozenset({"team-agent"}))

        assert await AgentRequestHandler.resolve_agent_access(
            auth,
            default_deny=lambda: True,
            lookup_key_access=_lookup(RestrictedAgentAccess(frozenset({"key-agent"}))),
            lookup_team_access=unrestricted_lookup,
        ) == RestrictedAgentAccess(frozenset({"key-agent"}))

    async def test_proxy_admin_is_exempt_from_key_agent_access_requirement(self):
        admin: Final = UserAPIKeyAuth(
            api_key="admin-key",
            user_id="admin",
            user_role=LitellmUserRoles.PROXY_ADMIN,
        )
        string_admin: Final = admin.model_copy(update={"user_role": LitellmUserRoles.PROXY_ADMIN.value})
        key_lookup: Final = _lookup(UnrestrictedAgentAccess())
        team_lookup: Final = _lookup(UnrestrictedAgentAccess())

        assert (
            await AgentRequestHandler.resolve_agent_access(
                admin,
                default_deny=lambda: True,
                lookup_key_access=key_lookup,
                lookup_team_access=team_lookup,
            )
            == UnrestrictedAgentAccess()
        )
        assert (
            await AgentRequestHandler.resolve_agent_access(
                string_admin,
                default_deny=lambda: True,
                lookup_key_access=key_lookup,
                lookup_team_access=team_lookup,
            )
            == UnrestrictedAgentAccess()
        )

    async def test_key_agent_access_requirement_precedes_agent_access_group_ceiling(self):
        agent_key: Final = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            agent_id="caller-agent",
        )
        resolve, _ = self._ceiling_resolver(frozenset({"agent-beta"}))
        unrestricted_lookup: Final = _lookup(UnrestrictedAgentAccess())

        assert await AgentRequestHandler.resolve_agent_access(
            agent_key,
            resolve,
            default_deny=lambda: True,
            lookup_key_access=unrestricted_lookup,
            lookup_team_access=unrestricted_lookup,
        ) == RestrictedAgentAccess(frozenset())

    async def test_key_agent_access_requirement_fails_closed_on_lookup_errors(self):
        auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="test-team")
        unrestricted_lookup: Final = _lookup(UnrestrictedAgentAccess())
        key_error_lookup: Final = _lookup(Exception("DB Error"))

        assert await AgentRequestHandler.resolve_agent_access(
            auth,
            default_deny=lambda: True,
            lookup_key_access=key_error_lookup,
            lookup_team_access=unrestricted_lookup,
        ) == RestrictedAgentAccess(frozenset())
        assert (
            await AgentRequestHandler.resolve_agent_access(
                auth,
                default_deny=lambda: False,
                lookup_key_access=key_error_lookup,
                lookup_team_access=unrestricted_lookup,
            )
            == UnrestrictedAgentAccess()
        )

        team_error_lookup: Final = _lookup(Exception("DB Error"))
        key_grant_lookup: Final = _lookup(RestrictedAgentAccess(frozenset({"key-agent"})))
        assert await AgentRequestHandler.resolve_agent_access(
            auth,
            default_deny=lambda: True,
            lookup_key_access=key_grant_lookup,
            lookup_team_access=team_error_lookup,
        ) == RestrictedAgentAccess(frozenset())
        assert (
            await AgentRequestHandler.resolve_agent_access(
                auth,
                default_deny=lambda: False,
                lookup_key_access=key_grant_lookup,
                lookup_team_access=team_error_lookup,
            )
            == UnrestrictedAgentAccess()
        )

    async def test_agent_access_default_deny_reads_general_settings(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.proxy import proxy_server

        auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        monkeypatch.setattr(proxy_server, "prisma_client", None)

        with patch.object(proxy_server, "general_settings", {"agent_access_default_deny": True}):
            assert await AgentRequestHandler.is_agent_allowed("agent-alpha", auth) is False

        with patch.object(proxy_server, "general_settings", {}):
            assert await AgentRequestHandler.is_agent_allowed("agent-alpha", auth) is True

    @pytest.mark.parametrize(
        ("settings", "expected_allowed"),
        [
            pytest.param({"agent_access_default_deny": True}, False, id="true-bool"),
            pytest.param({"agent_access_default_deny": "true"}, False, id="true-lower-string"),
            pytest.param({"agent_access_default_deny": "True"}, False, id="true-capitalized-string"),
            pytest.param({"agent_access_default_deny": 1}, False, id="one"),
            pytest.param({"agent_access_default_deny": False}, True, id="false-bool"),
            pytest.param({"agent_access_default_deny": "false"}, True, id="false-string"),
            pytest.param({"agent_access_default_deny": 0}, True, id="zero"),
            pytest.param({}, True, id="missing"),
            pytest.param({"agent_access_default_deny": "not-a-bool"}, False, id="invalid-string"),
        ],
    )
    async def test_agent_access_default_deny_coerces_general_settings(
        self,
        monkeypatch: pytest.MonkeyPatch,
        settings: dict[str, object],
        expected_allowed: bool,
    ):
        from litellm.proxy import proxy_server

        auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        monkeypatch.setattr(proxy_server, "prisma_client", None)

        with patch.object(proxy_server, "general_settings", settings):
            assert await AgentRequestHandler.is_agent_allowed("agent-alpha", auth) is expected_allowed

    async def test_disjoint_key_and_team_grants_deny_every_agent(self):
        """LIT-5143: a key restricted to one agent inside a team restricted to another
        must reach nothing. The empty intersection used to read as "no restrictions",
        so adding the team grant handed the key every agent on the proxy."""
        mock_user_auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="test-team")

        with patch.object(AgentRequestHandler, "get_allowed_agents_for_key") as mock_key:
            with patch.object(AgentRequestHandler, "_get_allowed_agents_for_team") as mock_team:
                mock_key.return_value = RestrictedAgentAccess(frozenset({"agent-alpha"}))
                mock_team.return_value = RestrictedAgentAccess(frozenset({"agent-beta"}))

                assert await AgentRequestHandler.resolve_agent_access(
                    user_api_key_auth=mock_user_auth
                ) == RestrictedAgentAccess(frozenset())

                for agent_id in ("agent-alpha", "agent-beta", "agent-secret"):
                    assert (
                        await AgentRequestHandler.is_agent_allowed(agent_id=agent_id, user_api_key_auth=mock_user_auth)
                        is False
                    ), agent_id

    @staticmethod
    def _ceiling_resolver(agent_ids: frozenset[str] | None) -> tuple[CeilingResolver, list[str]]:
        """A resolver that records the agent ids it was asked about and answers with a fixed
        ceiling, or None when the agent has no access groups attached."""
        asked: Final[list[str]] = []

        async def resolve(agent_id: str) -> AgentAccessGroupCeiling | None:
            asked.append(agent_id)
            if agent_ids is None:
                return None
            return AgentAccessGroupCeiling(
                access_group_ids=("ag-1",), models=frozenset(), mcp_server_ids=frozenset(), agent_ids=agent_ids
            )

        return resolve, asked

    @staticmethod
    def _key_granting(agent_ids: list[str], agent_id: str | None) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            agent_id=agent_id,
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="obj-1", agents=agent_ids),
        )

    async def test_agent_access_groups_cap_an_otherwise_unrestricted_key(self):
        """A key with no agent grant of its own may still only reach the agents its
        agent's attached access groups name."""
        agent_key: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", agent_id="caller-agent")
        resolve, asked = self._ceiling_resolver(frozenset({"agent-beta"}))

        assert await AgentRequestHandler.resolve_agent_access(agent_key, resolve) == RestrictedAgentAccess(
            frozenset({"agent-beta"})
        )
        assert await AgentRequestHandler.is_agent_allowed("agent-beta", agent_key, resolve) is True
        assert await AgentRequestHandler.is_agent_allowed("agent-alpha", agent_key, resolve) is False
        assert asked == ["caller-agent"] * 3

    @staticmethod
    def _team_grants(grants: dict[str, AgentAccess]) -> AsyncMock:
        async def by_team(user_api_key_auth: UserAPIKeyAuth | None = None, *, strict: bool = False) -> AgentAccess:
            assert user_api_key_auth is not None
            return grants.get(user_api_key_auth.team_id or "", UnrestrictedAgentAccess())

        return AsyncMock(side_effect=by_team)

    async def test_agent_key_acting_for_a_user_is_capped_at_the_invoking_teams_agents(self):
        """LIT-8014: the agent's key and access groups reach alpha and beta, but the human who
        invoked it belongs to a team granted only beta, so on their behalf the agent reaches only beta."""
        agent_key: Final = self._key_granting(["agent-alpha", "agent-beta"], agent_id="caller-agent")
        agent_key.agent_caller = AgentCaller(user_id="alice", team_id="callers")
        resolve, _ = self._ceiling_resolver(frozenset({"agent-alpha", "agent-beta", "agent-gamma"}))

        with patch.object(  # test-quality-ok: the team resolver reads proxy_server globals with no injection seam
            AgentRequestHandler,
            "_get_allowed_agents_for_team",
            self._team_grants({"callers": RestrictedAgentAccess(frozenset({"agent-beta", "agent-gamma"}))}),
        ) as mock_team:
            assert await AgentRequestHandler.resolve_agent_access(agent_key, resolve) == RestrictedAgentAccess(
                frozenset({"agent-beta"})
            )
            assert await AgentRequestHandler.is_agent_allowed("agent-alpha", agent_key, resolve) is False

        assert {call.args[0].team_id for call in mock_team.call_args_list} == {None, "callers"}

    async def test_agent_key_acting_for_a_user_whose_team_grants_no_agent_reaches_none(self):
        agent_key: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", agent_id="caller-agent")
        agent_key.agent_caller = AgentCaller(user_id="alice", team_id="callers")
        resolve, _ = self._ceiling_resolver(None)

        with patch.object(  # test-quality-ok: the team resolver reads proxy_server globals with no injection seam
            AgentRequestHandler,
            "_get_allowed_agents_for_team",
            self._team_grants({"callers": RestrictedAgentAccess(frozenset())}),
        ):
            assert await AgentRequestHandler.resolve_agent_access(agent_key, resolve) == RestrictedAgentAccess(
                frozenset()
            )

    async def test_managed_agent_acting_for_a_user_is_capped_at_the_invoking_teams_agents(self):
        """The managed path must honour the invoking team's ceiling the same way the unmanaged path does:
        the agent's own policy grants alpha and beta, but the human who invoked it reaches only beta."""
        from litellm.types.agents import AgentResponse

        managed: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", agent_id="actor")
        managed.managed_agent_policy = AgentResponse(
            agent_id="actor",
            agent_name="Actor",
            agent_card_params={},
            object_permission={"object_permission_id": "own", "agents": ["agent-alpha", "agent-beta"]},
        )
        managed.agent_caller = AgentCaller(user_id="alice", team_id="callers")

        with patch.object(  # test-quality-ok: the team resolver reads proxy_server globals with no injection seam
            AgentRequestHandler,
            "_get_allowed_agents_for_team",
            self._team_grants({"callers": RestrictedAgentAccess(frozenset({"agent-beta"}))}),
        ):
            assert await AgentRequestHandler.resolve_agent_access(managed) == RestrictedAgentAccess(
                frozenset({"agent-beta"})
            )

    async def test_agent_key_acting_for_an_ungranted_caller_keeps_its_own_agents(self):
        agent_key: Final = self._key_granting(["agent-alpha"], agent_id="caller-agent")
        agent_key.agent_caller = AgentCaller(user_id="alice", team_id="callers")
        resolve, _ = self._ceiling_resolver(None)

        with patch.object(  # test-quality-ok: the team resolver reads proxy_server globals with no injection seam
            AgentRequestHandler, "_get_allowed_agents_for_team", self._team_grants({})
        ):
            assert await AgentRequestHandler.resolve_agent_access(agent_key, resolve) == RestrictedAgentAccess(
                frozenset({"agent-alpha"})
            )

    async def test_agent_access_groups_intersect_with_key_grants(self):
        agent_key: Final = self._key_granting(["agent-alpha", "agent-beta"], agent_id="caller-agent")
        resolve, _ = self._ceiling_resolver(frozenset({"agent-beta", "agent-gamma"}))

        assert await AgentRequestHandler.resolve_agent_access(agent_key, resolve) == RestrictedAgentAccess(
            frozenset({"agent-beta"})
        )
        assert await AgentRequestHandler.is_agent_allowed("agent-gamma", agent_key, resolve) is False

    async def test_agent_access_groups_naming_no_agent_deny_every_agent(self):
        agent_key: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", agent_id="caller-agent")
        resolve, _ = self._ceiling_resolver(frozenset())

        assert await AgentRequestHandler.resolve_agent_access(agent_key, resolve) == RestrictedAgentAccess(frozenset())
        assert await AgentRequestHandler.is_agent_allowed("agent-alpha", agent_key, resolve) is False

    async def test_agent_without_access_groups_keeps_key_grants(self):
        agent_key: Final = self._key_granting(["agent-alpha"], agent_id="caller-agent")
        resolve, asked = self._ceiling_resolver(None)

        assert await AgentRequestHandler.resolve_agent_access(agent_key, resolve) == RestrictedAgentAccess(
            frozenset({"agent-alpha"})
        )
        assert asked == ["caller-agent"]

    async def test_key_without_agent_never_consults_agent_access_groups(self):
        plain_key: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        resolve, asked = self._ceiling_resolver(frozenset())

        assert await AgentRequestHandler.resolve_agent_access(plain_key, resolve) == UnrestrictedAgentAccess()
        assert asked == []

    async def test_empty_access_group_denies_every_agent(self):
        """LIT-5143: a key restricted to an access group that resolves to no agents is
        restricted to nothing, not unrestricted. A failed group lookup still fails open."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        mock_user_auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        mock_user_auth.object_permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="obj-1",
            agents=[],
            agent_access_groups=["group-with-no-agents"],
        )

        with patch.object(AgentRequestHandler, "_get_agents_from_access_groups", new_callable=AsyncMock) as mock_groups:
            mock_groups.return_value = []

            assert await AgentRequestHandler.get_allowed_agents_for_key(
                user_api_key_auth=mock_user_auth
            ) == RestrictedAgentAccess(frozenset())

            assert (
                await AgentRequestHandler.is_agent_allowed(agent_id="agent-secret", user_api_key_auth=mock_user_auth)
                is False
            )

        with patch.object(AgentRequestHandler, "_get_agents_from_access_groups", new_callable=AsyncMock) as mock_groups:
            mock_groups.side_effect = Exception("DB Error")

            assert (
                await AgentRequestHandler.get_allowed_agents_for_key(user_api_key_auth=mock_user_auth)
                == UnrestrictedAgentAccess()
            )

    async def test_is_agent_allowed_respects_permissions(self):
        """
        Test is_agent_allowed: returns True if agent in allowed list or if unrestricted.
        Returns False if agent not in allowed list.
        """
        mock_user_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")

        # Agent in allowed list - should be allowed
        with patch.object(AgentRequestHandler, "resolve_agent_access") as mock_get_allowed:
            mock_get_allowed.return_value = RestrictedAgentAccess(frozenset({"agent1", "agent2"}))
            assert (
                await AgentRequestHandler.is_agent_allowed(agent_id="agent1", user_api_key_auth=mock_user_auth) is True
            )

        # Agent not in allowed list - should be denied
        with patch.object(AgentRequestHandler, "resolve_agent_access") as mock_get_allowed:
            mock_get_allowed.return_value = RestrictedAgentAccess(frozenset({"agent1", "agent2"}))
            assert (
                await AgentRequestHandler.is_agent_allowed(agent_id="agent3", user_api_key_auth=mock_user_auth) is False
            )

        # Restricted to nothing - should deny every agent
        with patch.object(AgentRequestHandler, "resolve_agent_access") as mock_get_allowed:
            mock_get_allowed.return_value = RestrictedAgentAccess(frozenset())
            assert (
                await AgentRequestHandler.is_agent_allowed(agent_id="any_agent", user_api_key_auth=mock_user_auth)
                is False
            )

        # Unrestricted - should allow any agent
        with patch.object(AgentRequestHandler, "resolve_agent_access") as mock_get_allowed:
            mock_get_allowed.return_value = UnrestrictedAgentAccess()
            assert (
                await AgentRequestHandler.is_agent_allowed(agent_id="any_agent", user_api_key_auth=mock_user_auth)
                is True
            )

    async def test_no_auth_allows_all_agents(self):
        """
        Test that when user_api_key_auth is None, all agents are allowed (no restrictions).
        """
        result = await AgentRequestHandler.resolve_agent_access(user_api_key_auth=None)
        assert result == UnrestrictedAgentAccess()

        is_allowed = await AgentRequestHandler.is_agent_allowed(agent_id="any_agent", user_api_key_auth=None)
        assert is_allowed is True

    async def test_resolve_agent_access_handles_errors_gracefully(self):
        """
        Test that errors during permission lookup are handled gracefully. This stays
        fail-open for now to preserve existing availability behavior; fail-closed is
        tracked separately.
        """
        mock_user_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id="test-team",
            object_permission_id="test-permission",
        )

        with patch.object(AgentRequestHandler, "get_allowed_agents_for_key") as mock_key:
            with patch.object(AgentRequestHandler, "_get_allowed_agents_for_team") as mock_team:
                mock_key.side_effect = Exception("DB Error")
                mock_team.return_value = UnrestrictedAgentAccess()

                result = await AgentRequestHandler.resolve_agent_access(user_api_key_auth=mock_user_auth)
                assert result == UnrestrictedAgentAccess()

    async def test_accessible_agents_hides_ungranted_agents_from_non_admins(self):
        """LIT-6862: a key with no agent grant on itself or its team must list nothing,
        while a proxy admin with the same lack of grants still lists every agent."""
        registry: Final = _registry_with("alpha", "beta")
        internal_user: Final = UserAPIKeyAuth(
            api_key="test-key", user_id="alice", team_id="team-no-perms", user_role=LitellmUserRoles.INTERNAL_USER
        )
        proxy_admin: Final = UserAPIKeyAuth(
            api_key="admin-key", user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN
        )

        async def no_grant_anywhere(user_api_key_auth: UserAPIKeyAuth) -> AgentAccess:
            return UnrestrictedAgentAccess()

        assert (
            await accessible_agents(internal_user, registry.get_agent_list(), no_grant_anywhere, _single_context) == ()
        )
        assert {
            agent.agent_name
            for agent in await accessible_agents(
                proxy_admin, registry.get_agent_list(), no_grant_anywhere, _single_context
            )
        } == {"alpha", "beta"}

    async def test_accessible_agents_lists_only_granted_agents(self):
        """A grant for one agent lists that agent and hides the ungranted one."""
        registry: Final = _registry_with("alpha", "beta")
        granted_user: Final = UserAPIKeyAuth(
            api_key="test-key", user_id="bob", team_id="team-granted", user_role=LitellmUserRoles.INTERNAL_USER
        )

        async def alpha_only(user_api_key_auth: UserAPIKeyAuth) -> AgentAccess:
            return RestrictedAgentAccess(frozenset({_agent_id(registry, "alpha")}))

        listed: Final = await accessible_agents(granted_user, registry.get_agent_list(), alpha_only, _single_context)
        assert [agent.agent_name for agent in listed] == ["alpha"]

    async def test_accessible_agents_resolves_dashboard_session_through_real_teams_and_user(self):
        """LIT-6862: a dashboard session carries the shared litellm-dashboard team id, which holds no
        grants. Listing must union the grants of the user's real teams and of the user row instead
        of treating the session as ungranted or as unrestricted."""
        registry: Final = _registry_with("alpha", "beta", "gamma")
        session: Final = UserAPIKeyAuth(
            api_key="session-key",
            user_id="alice",
            team_id=UI_SESSION_TOKEN_TEAM_ID,
            user_role=LitellmUserRoles.INTERNAL_USER,
        )
        admitted_user: Final = UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
        grants: Final = {
            "team-granted": RestrictedAgentAccess(frozenset({_agent_id(registry, "alpha")})),
            "team-no-perms": UnrestrictedAgentAccess(),
            UI_SESSION_TOKEN_TEAM_ID: UnrestrictedAgentAccess(),
        }

        async def effective_contexts(user_api_key_auth: UserAPIKeyAuth) -> list[UserAPIKeyAuth]:
            assert user_api_key_auth is session
            return [
                session.model_copy(update={"team_id": "team-granted"}),
                session.model_copy(update={"team_id": "team-no-perms"}),
                admitted_user,
            ]

        async def resolve_access(user_api_key_auth: UserAPIKeyAuth) -> AgentAccess:
            if user_api_key_auth is admitted_user:
                return RestrictedAgentAccess(frozenset({_agent_id(registry, "beta")}))
            assert user_api_key_auth.team_id is not None
            return grants[user_api_key_auth.team_id]

        listed: Final = await accessible_agents(session, registry.get_agent_list(), resolve_access, effective_contexts)
        assert {agent.agent_name for agent in listed} == {"alpha", "beta"}

    async def testget_allowed_agents_for_key_via_access_group_ids(self):
        """
        Test that get_allowed_agents_for_key includes agents from key's access_group_ids
        (unified access groups) when key has no native object_permission.
        """
        mock_user_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            access_group_ids=["ag-with-agents"],
        )

        with patch.object(AgentRequestHandler, "_get_key_object_permission", return_value=None):
            with patch(
                "litellm.proxy.auth.auth_checks.get_agent_ids_from_access_groups",
                new_callable=AsyncMock,
                return_value=["agent-from-ag-1", "agent-from-ag-2"],
            ):
                result = await AgentRequestHandler.get_allowed_agents_for_key(user_api_key_auth=mock_user_auth)
                assert result == RestrictedAgentAccess(frozenset({"agent-from-ag-1", "agent-from-ag-2"}))

    async def testget_allowed_agents_for_key_combines_native_and_access_groups(self):
        """
        Test that get_allowed_agents_for_key combines agents from native object_permission
        and key's access_group_ids (unified access groups).
        """
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        mock_permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="obj-1",
            agents=["native-agent-1"],
            agent_access_groups=[],
        )
        mock_user_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            access_group_ids=["ag-1"],
        )
        # Attach object_permission so _get_key_object_permission returns it
        mock_user_auth.object_permission = mock_permission

        with patch(
            "litellm.proxy.auth.auth_checks.get_agent_ids_from_access_groups",
            new_callable=AsyncMock,
            return_value=["agent-from-ag"],
        ):
            result = await AgentRequestHandler.get_allowed_agents_for_key(user_api_key_auth=mock_user_auth)
            assert result == RestrictedAgentAccess(frozenset({"agent-from-ag", "native-agent-1"}))

    async def test_is_agent_allowed_accepts_legacy_config_agent_id_grants(self):
        """LIT-5144: object_permission grants stored under the pre-fix full-entry hash
        must keep authorizing the agent after its id became name-based."""
        entry: Final = {
            "agent_name": "granted-agent",
            "agent_card_params": {
                "name": "Granted Agent",
                "url": "http://localhost",
                "version": "1.0.0",
            },
            "static_headers": {"x-upstream-token": "token-v1"},
        }
        registry: Final = AgentRegistry()
        registry.load_agents_from_config([entry])
        agent: Final = registry.get_agent_by_name("granted-agent")
        assert agent is not None
        legacy_id: Final = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        assert legacy_id != agent.agent_id
        mock_user_auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user")

        with patch(
            "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry",
            registry,
        ):
            with patch.object(AgentRequestHandler, "resolve_agent_access") as mock_get_allowed:
                for grant, expected in (
                    (RestrictedAgentAccess(frozenset({legacy_id})), True),
                    (RestrictedAgentAccess(frozenset({agent.agent_id})), True),
                    (RestrictedAgentAccess(frozenset({"unrelated-agent-id"})), False),
                    (RestrictedAgentAccess(frozenset()), False),
                    (UnrestrictedAgentAccess(), True),
                ):
                    mock_get_allowed.return_value = grant
                    assert (
                        await AgentRequestHandler.is_agent_allowed(
                            agent_id=agent.agent_id,
                            user_api_key_auth=mock_user_auth,
                        )
                        is expected
                    ), grant

    async def test_resolve_agent_access_intersects_legacy_team_grant_with_stable_key_grant(self):
        """LIT-5144: a team grant stored under the pre-fix full-entry hash and a key grant
        stored under the name-based id name the same agent; the intersection must resolve
        to that agent instead of collapsing to an empty set."""
        entry: Final = {
            "agent_name": "shared-agent",
            "agent_card_params": {
                "name": "Shared Agent",
                "url": "http://localhost",
                "version": "1.0.0",
            },
        }
        registry: Final = AgentRegistry()
        registry.load_agents_from_config([entry])
        agent: Final = registry.get_agent_by_name("shared-agent")
        assert agent is not None
        legacy_id: Final = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        mock_user_auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="test-team")

        with patch(
            "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry",
            registry,
        ):
            with patch.object(AgentRequestHandler, "get_allowed_agents_for_key") as mock_key:
                with patch.object(AgentRequestHandler, "_get_allowed_agents_for_team") as mock_team:
                    for key_grant, team_grant in (
                        (
                            RestrictedAgentAccess(frozenset({agent.agent_id})),
                            RestrictedAgentAccess(frozenset({legacy_id})),
                        ),
                        (
                            RestrictedAgentAccess(frozenset({legacy_id})),
                            RestrictedAgentAccess(frozenset({agent.agent_id})),
                        ),
                        (
                            RestrictedAgentAccess(frozenset({legacy_id})),
                            UnrestrictedAgentAccess(),
                        ),
                    ):
                        mock_key.return_value = key_grant
                        mock_team.return_value = team_grant
                        assert await AgentRequestHandler.resolve_agent_access(
                            user_api_key_auth=mock_user_auth
                        ) == RestrictedAgentAccess(frozenset({agent.agent_id})), (key_grant, team_grant)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state,allowed",
    [
        ({}, True),
        ({"enabled": False}, False),
    ],
)
async def test_managed_invocation_requires_local_and_directory_admission(
    monkeypatch: pytest.MonkeyPatch, state: dict[str, object], allowed: bool
) -> None:
    from unittest.mock import MagicMock

    from litellm.proxy import proxy_server
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding

    binding: Final = AgentIdentityBinding(
        agent_id="target",
        provider="microsoft_entra",
        tenant_id="tenant",
        client_id="client",
        issuer="issuer",
        revision="revision",
    )
    target: Final = AgentResponse(
        agent_id="target", agent_name="Target", agent_card_params={}, identity=binding, identity_managed=True
    ).model_copy(update=state)
    client: Final = MagicMock()
    client.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=target)
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="human-grant", agents=["target"])
    auth: Final = UserAPIKeyAuth(user_id="human", object_permission=permission)
    assert await AgentRequestHandler.is_agent_allowed("target", auth) is allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [True, False])
async def test_managed_agent_invocation_grants_intersect_verified_user_grants(
    monkeypatch: pytest.MonkeyPatch, delegated: bool
) -> None:
    from unittest.mock import MagicMock

    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.auth import auth_checks
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding, ManagedAgentContext

    database: Final = MagicMock()
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    own: Final = LiteLLM_ObjectPermissionTable(object_permission_id="own", agents=["shared", "agent-only"])
    human_grants: Final = LiteLLM_ObjectPermissionTable(object_permission_id="human", agents=["shared", "human-only"])
    human: Final = LiteLLM_UserTable(user_id="human", teams=[], object_permission=human_grants)
    monkeypatch.setattr(auth_checks, "get_user_object", AsyncMock(return_value=human))
    auth: Final = UserAPIKeyAuth(agent_id="actor", api_key="verified-jwt")
    auth.managed_agent_policy = AgentResponse(
        agent_id="actor", agent_name="Actor", agent_card_params={}, object_permission=own.model_dump()
    )
    auth.managed_agent_context = ManagedAgentContext(
        agent_id="actor", mode="delegated" if delegated else "autonomous", user_id="human" if delegated else None
    )
    access: Final = await AgentRequestHandler.resolve_agent_access(auth)
    assert access == RestrictedAgentAccess(frozenset({"shared"} if delegated else {"shared", "agent-only"}))

    target: Final = AgentResponse(
        agent_id="shared",
        agent_name="Shared",
        agent_card_params={},
        identity_managed=True,
        identity=AgentIdentityBinding(
            agent_id="shared",
            provider="microsoft_entra",
            tenant_id="tenant",
            client_id="client",
            issuer="issuer",
            revision="current",
        ),
    )
    database.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=target)
    assert await AgentRequestHandler.is_agent_allowed("shared", auth) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "revoked", ["user", "team-member", "team-grant", "team-permission", "direct-grant", "access-group"]
)
async def test_delegated_grants_revoke_with_warm_user_team_and_permission_caches(
    monkeypatch: pytest.MonkeyPatch, revoked: str
) -> None:
    stores: Final = install_rust_auth_stores(monkeypatch)
    users: Final = stores.user
    from unittest.mock import MagicMock

    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_AccessGroupTable, LiteLLM_TeamTable, LiteLLM_UserTable
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import verified_human_agent_grants
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    direct: Final = revoked == "direct-grant"
    grouped: Final = revoked == "access-group"
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="grant", agents=["target"])
    human: Final = LiteLLM_UserTable(
        user_id="human",
        teams=[] if direct else ["team"],
        organization_memberships=[],
        object_permission_id="grant" if direct else None,
    )
    team: Final = LiteLLM_TeamTable(
        team_id="team",
        models=[],
        members_with_roles=[{"user_id": "human", "role": "user"}],
        object_permission_id=None if grouped else "grant",
        access_group_ids=["group"] if grouped else [],
    )
    group: Final = LiteLLM_AccessGroupTable(
        access_group_id="group", access_group_name="Group", access_agent_ids=["target"]
    )
    cache: Final = UserApiKeyCache()
    cache.set_cache(AuthObject.user("human"), human)
    cache.set_cache(AuthObject.team("team"), team)
    cache.set_cache(AuthObject.object_permission("grant"), permission)
    cache.set_cache(AuthObject.access_group("group"), group)
    client: Final = MagicMock()
    users.writer = {"human": human.model_dump(mode="json")}
    stores.team.writer = {"team": team}
    stores.object_permission.writer["grant"] = permission
    stores.access_group.writer["group"] = group
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    assert await verified_human_agent_grants("human", "team") == frozenset({"target"})
    users.writer["human"] = (human.model_copy(update={"teams": []}) if revoked == "user" else human).model_dump(
        mode="json"
    )
    assert stores.team.writer is not None
    stores.team.writer["team"] = (
        team.model_copy(update={"members_with_roles": []})
        if revoked == "team-member"
        else team.model_copy(update={"object_permission_id": None})
        if revoked == "team-grant"
        else team
    )
    stores.object_permission.writer["grant"] = (
        permission.model_copy(update={"agents": []}) if direct or revoked == "team-permission" else permission
    )
    stores.access_group.writer["group"] = group.model_copy(update={"access_agent_ids": []}) if grouped else group
    assert await verified_human_agent_grants("human", "team") == frozenset()
    assert all(writer for _, writer in users.sign_ins)
    assert all(use_writer for _, use_writer in stores.team.lookups)
    assert not [lookup for lookup in stores.object_permission.lookups if not lookup[1]]
    assert not [lookup for lookup in stores.access_group.lookups if not lookup[1]]


@pytest.mark.asyncio
async def test_strict_legacy_group_grants_ignore_stale_replica(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.types.agents import AgentResponse

    stale: Final = AgentResponse(agent_id="revoked", agent_name="Revoked", agent_card_params={})
    registry: Final = AgentRegistry()
    registry.register_agent(stale)
    database: Final = MagicMock()
    database.db.litellm_agentstable.find_many = AsyncMock(return_value=[stale])
    database.writer_db.litellm_agentstable.find_many = AsyncMock(return_value=[stale])
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    auth: Final = UserAPIKeyAuth(
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="permission", agent_access_groups=["group"]
        )
    )
    assert await AgentRequestHandler.get_allowed_agents_for_key(auth, strict=True) == RestrictedAgentAccess(
        frozenset({"revoked"})
    )
    database.writer_db.litellm_agentstable.find_many.return_value = []
    assert await AgentRequestHandler.get_allowed_agents_for_key(auth, strict=True) == RestrictedAgentAccess(frozenset())
    database.db.litellm_agentstable.find_many.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("groups", [[], ["group"]])
async def test_legacy_groups_without_database_grant_no_agents(groups: list[str]) -> None:
    assert await AgentRequestHandler._get_db_agent_ids_for_access_groups(None, groups, check_db_only=True) == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("team", [False, True])
async def test_strict_invocation_policy_outage_denies_instead_of_allowing_all(
    monkeypatch: pytest.MonkeyPatch, team: bool
) -> None:
    from fastapi import HTTPException
    from unittest.mock import MagicMock
    from litellm.proxy import proxy_server

    database: Final = MagicMock()
    install_rust_auth_stores(
        monkeypatch, RustAuthStores(team=FakeTeamStore(writer={"team": ConnectionError("writer unavailable")}))
    )
    database.writer_db.litellm_agentstable.find_many = AsyncMock(side_effect=ConnectionError("writer unavailable"))
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    auth: Final = UserAPIKeyAuth(
        team_id="team" if team else None,
        object_permission=None
        if team
        else LiteLLM_ObjectPermissionTable(object_permission_id="grant", agent_access_groups=["group"]),
    )
    with pytest.raises(HTTPException, match="policy is unavailable") as denied:
        await AgentRequestHandler.resolve_key_team_agent_access(auth, strict=True)
    assert denied.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [False, True])
async def test_missing_team_cannot_grant_strict_agent_access(monkeypatch: pytest.MonkeyPatch, available: bool) -> None:
    from unittest.mock import MagicMock
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock() if available else None)
    monkeypatch.setattr(auth_checks, "get_team_object", AsyncMock(return_value=None))
    assert await AgentRequestHandler._get_allowed_agents_for_team(
        UserAPIKeyAuth(team_id="missing"), strict=True
    ) == RestrictedAgentAccess(frozenset())


@pytest.mark.asyncio
@pytest.mark.parametrize("outage", [False, True])
async def test_registered_managed_target_cannot_bypass_missing_or_unavailable_policy(
    monkeypatch: pytest.MonkeyPatch, outage: bool
) -> None:
    from fastapi import HTTPException
    from unittest.mock import MagicMock
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.types.agents import AgentResponse

    registry: Final = AgentRegistry()
    registry.register_agent(
        AgentResponse(agent_id="target", agent_name="Target", agent_card_params={}, identity_managed=True)
    )
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    database: Final = MagicMock()
    database.writer_db.litellm_agentstable.find_unique = AsyncMock(
        return_value=None, side_effect=ConnectionError("unavailable") if outage else None
    )
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    if outage:
        with pytest.raises(HTTPException, match="could not be loaded") as denied:
            await AgentRequestHandler.is_agent_allowed("target", UserAPIKeyAuth())
        assert denied.value.status_code == 503
    else:
        assert await AgentRequestHandler.is_agent_allowed("target", UserAPIKeyAuth()) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("grant", [False, True])
async def test_delegation_without_a_verified_human_never_grants_agents(grant: bool) -> None:
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import ManagedAgentContext
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import verified_human_agent_grants

    auth: Final = UserAPIKeyAuth(agent_id="actor")
    auth.managed_agent_policy = AgentResponse(
        agent_id="actor",
        agent_name="Actor",
        agent_card_params={},
        object_permission={"object_permission_id": "own", "agents": ["target"]} if grant else None,
    )
    auth.managed_agent_context = ManagedAgentContext(agent_id="actor", mode="delegated")
    assert await AgentRequestHandler.resolve_agent_access(auth) == RestrictedAgentAccess(frozenset())
    assert await verified_human_agent_grants(None) == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ("grant", "permission_reference", "groups", "team", "blocked", "expired", "deleted", "outage")
)
async def test_managed_target_rechecks_authoritative_key_after_peer_revocation(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from unittest.mock import MagicMock
    from fastapi import HTTPException
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding

    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="grant", agents=["target"])
    warm: Final = UserAPIKeyAuth(
        api_key="a" * 64, token="a" * 64, object_permission_id="grant", object_permission=permission
    )
    target: Final = AgentResponse(
        agent_id="target",
        agent_name="Target",
        agent_card_params={},
        identity_managed=True,
        identity=AgentIdentityBinding(
            agent_id="target",
            provider="microsoft_entra",
            tenant_id="tenant",
            client_id="client",
            issuer="issuer",
            revision="current",
        ),
    )
    client: Final = MagicMock()
    client.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=target)
    stores: Final = install_rust_auth_stores(monkeypatch)
    keys: Final = stores.key
    keys.rows["a" * 64] = _key_row(warm)
    stores.object_permission.writer["grant"] = permission
    cache: Final = UserApiKeyCache()
    cache.set_cache(AuthObject.virtual_key("a" * 64), warm)
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    assert await AgentRequestHandler.is_agent_allowed("target", warm) is True
    keys.rows["a" * 64] = _key_row(
        warm.model_copy(
            update={
                "object_permission": None,
                "object_permission_id": "replacement" if change == "permission_reference" else "grant",
                "access_group_ids": [],
                "team_id": "new-team" if change == "team" else None,
                "blocked": change == "blocked",
                "expires": "2000-01-01T00:00:00+00:00" if change == "expired" else None,
            }
        )
    )
    stores.object_permission.writer["grant"] = stores.object_permission.writer["replacement"] = permission.model_copy(
        update={"agents": []}
    )
    if change == "team":
        from litellm.proxy._types import LiteLLM_TeamTable
        from litellm.proxy.auth import auth_checks

        stores.object_permission.writer["grant"] = stores.object_permission.writer["replacement"] = permission
        monkeypatch.setattr(
            auth_checks,
            "get_team_object",
            AsyncMock(
                return_value=LiteLLM_TeamTable(
                    team_id="new-team", object_permission=permission.model_copy(update={"agents": ["other"]})
                )
            ),
        )
    if change == "groups":
        warm.object_permission = None
        warm.access_group_ids = ["old-group"]
        from litellm.proxy.auth import auth_checks

        monkeypatch.setattr(auth_checks, "get_agent_ids_from_access_groups", AsyncMock(return_value=["target"]))
    if change == "deleted":
        del keys.rows["a" * 64]
    if change == "outage":
        keys.rows["a" * 64] = RuntimeError("writer unavailable")
    if change in ("blocked", "expired", "deleted", "outage"):
        with pytest.raises((HTTPException, RuntimeError)):
            await AgentRequestHandler.is_agent_allowed("target", warm)
    else:
        assert await AgentRequestHandler.is_agent_allowed("target", warm) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("ceiling", ["agent-group", "caller-team", "group-without-grant"])
@pytest.mark.parametrize("permitted", [False, True])
async def test_managed_target_preserves_ordinary_actor_ceilings_after_key_reload(
    monkeypatch: pytest.MonkeyPatch, ceiling: str, permitted: bool
) -> None:
    from unittest.mock import MagicMock

    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_AccessGroupTable, LiteLLM_TeamTable
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding

    target: Final = AgentResponse(
        agent_id="target",
        agent_name="Target",
        agent_card_params={},
        identity_managed=True,
        identity=AgentIdentityBinding(
            agent_id="target",
            provider="microsoft_entra",
            tenant_id="tenant",
            client_id="client",
            issuer="issuer",
            revision="current",
        ),
    )
    actor: Final = AgentResponse(
        agent_id="ordinary",
        agent_name="Ordinary",
        agent_card_params={},
        access_group_ids=["actor-group"] if ceiling != "caller-team" else [],
    )
    registry: Final = AgentRegistry()
    registry.register_agent(actor)
    registry.register_agent(target)
    permission: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="key-grant", agents=[] if ceiling == "group-without-grant" else ["target"]
    )
    persisted: Final = UserAPIKeyAuth(
        api_key="a" * 64,
        agent_id="ordinary",
        object_permission_id="key-grant",
        object_permission=permission,
    )
    auth: Final = persisted.model_copy()
    auth.agent_caller = AgentCaller(team_id="caller-team") if ceiling == "caller-team" else None
    group: Final = LiteLLM_AccessGroupTable(
        access_group_id="actor-group",
        access_group_name="Actor group",
        access_agent_ids=["target"] if permitted else ["other"],
    )
    team: Final = LiteLLM_TeamTable(
        team_id="caller-team",
        object_permission_id="caller-grant",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="caller-grant",
            agents=["target"] if permitted else ["other"],
        ),
    )
    database: Final = MagicMock()
    stores: Final = install_rust_auth_stores(
        monkeypatch, RustAuthStores(team=FakeTeamStore(writer={"caller-team": team}))
    )
    stores.key.rows["a" * 64] = _key_row(persisted)
    database.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=target)
    stores.object_permission.writer["key-grant"] = permission
    stores.object_permission.writer["caller-grant"] = team.object_permission
    stores.access_group.writer["actor-group"] = group
    cache: Final = UserApiKeyCache()
    cache.set_cache(AuthObject.access_group("actor-group"), group.model_copy(update={"access_agent_ids": ["target"]}))
    cache.set_cache(AuthObject.team("caller-team"), team.model_copy(update={"object_permission": permission}))
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)

    assert await AgentRequestHandler.is_agent_allowed("target", auth) is (
        permitted and ceiling != "group-without-grant"
    )
    assert len(stores.key.lookups) == 1
    assert auth.agent_caller == (AgentCaller(team_id="caller-team") if ceiling == "caller-team" else None)


@pytest.mark.parametrize(
    "direct,teams,selected,explicit,expected",
    [
        (False, ("a",), "b", True, "denied"),
        (False, ("a",), "a", True, "a"),
        (False, ("a",), None, False, "a"),
        (False, ("a",), "default-team", False, "a"),
        (False, ("a", "b"), "b", True, "b"),
        (False, ("b", "a"), None, False, "a"),
        (False, ("b", "a"), "default-team", False, "a"),
        (False, (), None, False, "denied"),
        (True, (), None, False, None),
        (True, ("a",), "b", True, "b"),
    ],
)
async def test_delegated_team_selection_preserves_the_grant_source(
    monkeypatch: pytest.MonkeyPatch,
    direct: bool,
    teams: tuple[str, ...],
    selected: str | None,
    explicit: bool,
    expected: str | None,
) -> None:
    from fastapi import HTTPException

    from litellm.proxy.agent_endpoints.auth import agent_permission_handler as permissions

    sources: Final = [
        (None, frozenset({"actor"}) if direct else frozenset()),
        *((team, frozenset({"actor"})) for team in teams),
    ]
    monkeypatch.setattr(permissions, "_verified_human_agent_sources", AsyncMock(return_value=sources))
    if expected == "denied":
        with pytest.raises(HTTPException) as error:
            await permissions.resolve_delegated_agent_team("human", "actor", selected, explicit_team=explicit)
        assert error.value.status_code == 403
    else:
        assert (
            await permissions.resolve_delegated_agent_team("human", "actor", selected, explicit_team=explicit)
            == expected
        )


@pytest.mark.parametrize(
    "team_id,expected", [(None, {"direct"}), ("a", {"direct", "a-only"}), ("b", {"direct", "b-only"})]
)
async def test_delegated_target_grants_do_not_borrow_another_teams_authority(
    monkeypatch: pytest.MonkeyPatch, team_id: str | None, expected: set[str]
) -> None:
    from litellm.proxy.agent_endpoints.auth import agent_permission_handler as permissions
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import ManagedAgentContext

    sources: Final = [(None, frozenset({"direct"})), ("a", frozenset({"a-only"})), ("b", frozenset({"b-only"}))]
    monkeypatch.setattr(permissions, "_verified_human_agent_sources", AsyncMock(return_value=sources))
    auth: Final = UserAPIKeyAuth(agent_id="actor", team_id=team_id)
    auth.managed_agent_context = ManagedAgentContext(agent_id="actor", mode="delegated", user_id="human")
    auth.managed_agent_policy = AgentResponse(
        agent_id="actor",
        agent_name="Actor",
        agent_card_params={},
        object_permission={"object_permission_id": "own", "agents": ["direct", "a-only", "b-only"]},
    )
    assert await AgentRequestHandler.resolve_agent_access(auth) == RestrictedAgentAccess(frozenset(expected))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "managed,enabled,grant,outage,allowed",
    [
        (True, True, False, False, False),
        (True, True, True, False, True),
        (True, False, True, False, False),
        (False, True, False, False, True),
        (True, True, False, True, False),
    ],
)
async def test_target_authorization_uses_live_policy_despite_stale_unmanaged_registry(
    monkeypatch: pytest.MonkeyPatch, managed: bool, enabled: bool, grant: bool, outage: bool, allowed: bool
) -> None:
    from unittest.mock import MagicMock

    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding

    stale: Final = AgentResponse(agent_id="target", agent_name="Target", agent_card_params={})
    registry: Final = AgentRegistry()
    registry.register_agent(stale)
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    binding: Final = AgentIdentityBinding(
        agent_id="target",
        provider="microsoft_entra",
        tenant_id="tenant",
        client_id="client",
        issuer="issuer",
        revision="current",
    )
    current: Final = stale.model_copy(
        update={
            "identity_managed": managed,
            "identity": binding if managed else None,
            "enabled": enabled,
        }
    )
    database: Final = MagicMock()
    database.writer_db.litellm_agentstable.find_unique = AsyncMock(
        return_value=current,
        side_effect=ConnectionError("writer unavailable") if outage else None,
    )
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="grant", agents=["target"])
    auth: Final = UserAPIKeyAuth(object_permission=permission if grant else None)

    if outage:
        with pytest.raises(HTTPException) as denied:
            await AgentRequestHandler.is_agent_allowed("target", auth)
        assert denied.value.status_code == 503
        return
    assert await AgentRequestHandler.is_agent_allowed("target", auth) is allowed


_PERSONAL_KEY_TEAM_AGENTS: Final = {
    "team-a": ("agent-a",),
    "team-b": ("agent-b",),
    "team-x": ("agent-x",),
    "team-n": ("agent-n",),
    "team-open": (),
    "team-grouped": (),
    "team-unreadable": (),
    UI_TEAM_ID: (),
}


@pytest.fixture
def personal_key_owner_teams(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> UserAPIKeyAuth:
    """A personal key whose owner is on ``request.param`` teams; team-a grants agent-a, team-b grants
    agent-b, team-open grants no agent rule at all, team-grouped declares an access group whose
    lookup fails against the mocked database and team-unreadable names a permission row that did not
    load."""
    from unittest.mock import MagicMock

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_TeamTable, LiteLLM_UserTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        if team_id == "team-unreadable":
            return LiteLLM_TeamTable(team_id=team_id, object_permission_id=f"perm-{team_id}")
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
                agent_access_groups=["grp"] if team_id == "team-grouped" else [],
            ),
        )

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    prisma_client: Final = MagicMock()
    prisma_client.writer_db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    user_api_key_cache: Final = MagicMock()
    user_api_key_cache.async_set_cache = AsyncMock()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock())
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "_check_team_member_budget", AsyncMock(return_value=None))
    monkeypatch.setattr(
        auth_checks,
        "get_user_object",
        AsyncMock(return_value=LiteLLM_UserTable(user_id="alice", teams=list(request.param))),
    )
    return UserAPIKeyAuth(api_key="sk-personal", user_id="alice", team_id=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "personal_key_owner_teams, expected",
    [
        (("team-a", "team-b"), RestrictedAgentAccess(frozenset({"agent-a", "agent-b"}))),
        (("team-b",), RestrictedAgentAccess(frozenset({"agent-b"}))),
        ((), RestrictedAgentAccess(frozenset())),
        (("team-a", "team-open"), RestrictedAgentAccess(frozenset({"agent-a"}))),
    ],
    indirect=["personal_key_owner_teams"],
)
async def test_personal_key_agents_are_the_union_of_its_owner_team_grants(
    personal_key_owner_teams: UserAPIKeyAuth, expected: AgentAccess
) -> None:
    assert await AgentRequestHandler.resolve_key_team_agent_access(personal_key_owner_teams) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("", "team-open")], indirect=True)
async def test_empty_owner_team_id_does_not_restrict_agent_access(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        if not team_id:
            raise RuntimeError("empty team id should not be loaded")
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=[],
            ),
        )

    team_loader: Final = AsyncMock(side_effect=_get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_object", team_loader)

    owner_teams: Final = await auth_checks.personal_key_owner_teams_with_status(
        valid_token=personal_key_owner_teams,
        prisma_client=proxy_server.prisma_client,
        user_api_key_cache=proxy_server.user_api_key_cache,
        proxy_logging_obj=proxy_server.proxy_logging_obj,
    )

    assert owner_teams.unreadable is False
    assert tuple(team.team_id for team in owner_teams.teams) == ("team-open",)
    assert await AgentRequestHandler.resolve_key_team_agent_access(personal_key_owner_teams) == UnrestrictedAgentAccess()
    assert all(call.kwargs["team_id"] == "team-open" for call in team_loader.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-open")], indirect=True)
async def test_personal_key_accessible_agents_keep_declared_grants(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.types.agents import AgentResponse

    agents: Final = (
        AgentResponse(agent_id="agent-a", agent_name="agent-a", agent_card_params={}),
        AgentResponse(agent_id="agent-b", agent_name="agent-b", agent_card_params={}),
    )
    accessible: Final = await accessible_agents(
        personal_key_owner_teams, all_agents=agents, effective_contexts=_single_context
    )
    assert tuple(agent.agent_id for agent in accessible) == ("agent-a",)


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-open")], indirect=True)
@pytest.mark.usefixtures("rust_auth_stores")
async def test_personal_key_strict_agent_access_keeps_declared_grants(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    assert await AgentRequestHandler.resolve_agent_access(
        personal_key_owner_teams, strict=True
    ) == RestrictedAgentAccess(frozenset({"agent-a"}))


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-x", "team-n")], indirect=True)
async def test_personal_key_agent_access_ignores_owner_teams_in_other_org(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        organization_id: Final = "org-1" if team_id == "team-a" else "org-2" if team_id == "team-x" else None
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id=organization_id,
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
            ),
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    auth: Final = personal_key_owner_teams.model_copy(update={"org_id": "org-1"})
    assert await AgentRequestHandler.resolve_agent_access(auth) == RestrictedAgentAccess(
        frozenset({"agent-a", "agent-n"})
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_agent_billing_uses_the_team_granting_the_agent(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id=f"org-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
            ),
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    billed: Final = await AgentRequestHandler.personal_key_agent_billing_auth(personal_key_owner_teams, "agent-b")
    assert billed is not personal_key_owner_teams
    assert (billed.team_id, billed.org_id) == ("team-b", "org-team-b")
    assert (personal_key_owner_teams.team_id, personal_key_owner_teams.org_id) == (None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_org_id,team_org_id,expected_org_id",
    [("org-1", None, "org-1"), (None, "org-2", "org-2")],
)
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_agent_billing_preserves_key_organization(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
    key_org_id: str | None,
    team_org_id: str | None,
    expected_org_id: str,
) -> None:
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id=team_org_id if team_id == "team-b" else "org-team-a",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
            ),
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    auth: Final = personal_key_owner_teams.model_copy(update={"org_id": key_org_id})

    billed: Final = await AgentRequestHandler.personal_key_agent_billing_auth(auth, "agent-b")

    assert billed.team_id == "team-b"
    assert billed.org_id == expected_org_id


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_agent_billing_matches_legacy_agent_ids(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    entry: Final = {
        "agent_name": "legacy-agent",
        "agent_card_params": {"name": "Legacy Agent", "url": "http://localhost", "version": "1.0.0"},
    }
    registry: Final = AgentRegistry()
    registry.load_agents_from_config([entry])
    agent: Final = registry.get_agent_by_name("legacy-agent")
    assert agent is not None
    legacy_id: Final = next(iter(registry.ids_for_agent(agent.agent_id) - {agent.agent_id}))

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id=f"org-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=[legacy_id] if team_id == "team-b" else ["agent-a"],
            ),
        )

    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    billed: Final = await AgentRequestHandler.personal_key_agent_billing_auth(personal_key_owner_teams, agent.agent_id)
    assert (billed.team_id, billed.org_id) == ("team-b", "org-team-b")


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_agent_billing_inherits_adopted_organization_limits(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.models.budget import LiteLLM_BudgetTable
    from litellm.proxy._types import LiteLLM_OrganizationTable, LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    organization: Final = LiteLLM_OrganizationTable(
        organization_id="org-1",
        organization_alias="org-one",
        budget_id="budget-1",
        created_by="test",
        updated_by="test",
        metadata={"k": "v"},
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=100, rpm_limit=5, tpm_limit=50),
    )

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id="org-1" if team_id == "team-b" else "org-team-a",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
            ),
        )

    org_loader: Final = AsyncMock(return_value=organization)
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_org_object_for_request", org_loader)
    auth: Final = personal_key_owner_teams.model_copy(update={"org_id": None})

    billed: Final = await AgentRequestHandler.personal_key_agent_billing_auth(auth, "agent-b")

    assert (
        billed.org_id,
        billed.organization_rpm_limit,
        billed.organization_tpm_limit,
        billed.organization_metadata,
    ) == ("org-1", 5, 50, {"k": "v"})
    assert billed.organization_max_budget == 100
    assert (auth.org_id, auth.organization_rpm_limit, auth.organization_tpm_limit, auth.organization_metadata) == (
        None,
        None,
        None,
        None,
    )
    org_loader.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_agent_billing_keeps_team_controls_when_org_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id="org-1" if team_id == "team-b" else None,
            rpm_limit=5 if team_id == "team-b" else None,
            max_budget=40 if team_id == "team-b" else None,
            metadata={"team_private": True} if team_id == "team-b" else None,
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
            ),
        )

    org_loader: Final = AsyncMock(side_effect=RuntimeError("org lookup failed"))
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "_check_team_member_budget", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_org_object_for_request", org_loader)

    billed: Final = await AgentRequestHandler.personal_key_agent_billing_auth(personal_key_owner_teams, "agent-b")

    assert billed is not personal_key_owner_teams
    assert billed.team_id == "team-b"
    assert billed.team_rpm_limit == 5
    assert billed.team_metadata == {"team_private": True}
    assert billed.team_max_budget == 40
    assert billed.org_id == "org-1"
    assert personal_key_owner_teams.team_id is None
    assert personal_key_owner_teams.team_rpm_limit is None
    org_loader.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_agent_billing_keeps_team_controls_when_membership_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            organization_id=None,
            rpm_limit=5 if team_id == "team-b" else None,
            max_budget=40 if team_id == "team-b" else None,
            metadata={"team_private": True} if team_id == "team-b" else None,
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
            ),
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(
        auth_checks,
        "get_team_membership",
        AsyncMock(side_effect=RuntimeError("membership lookup failed")),
    )

    billed: Final = await AgentRequestHandler.personal_key_agent_billing_auth(personal_key_owner_teams, "agent-b")

    assert billed.team_id == "team-b"
    assert billed.team_rpm_limit == 5
    assert billed.team_metadata == {"team_private": True}
    assert billed.team_max_budget == 40


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strict, expected_team_rpm, expected_member_rpm, expected_metadata",
    [
        pytest.param(False, 2, 3, {"policy_source": "cache"}, id="default-uses-cache"),
        pytest.param(True, 7, 8, {"policy_source": "database"}, id="strict-uses-database"),
    ],
)
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_agent_billing_uses_fresh_membership_for_strict_policy(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
    strict: bool,
    expected_team_rpm: int,
    expected_member_rpm: int,
    expected_metadata: dict[str, str],
) -> None:
    from litellm.models.budget import LiteLLM_BudgetTable
    from litellm.models.team_membership import LiteLLM_TeamMembership
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **kwargs: object) -> LiteLLM_TeamTable:
        database_value: Final = bool(kwargs.get("check_db_only"))
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id=None,
            rpm_limit=7 if database_value else 2,
            metadata={"policy_source": "database" if database_value else "cache"},
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
            ),
        )

    async def _get_team_membership(
        user_id: str, team_id: str, **kwargs: object
    ) -> LiteLLM_TeamMembership:
        database_value: Final = bool(kwargs.get("check_db_only"))
        return LiteLLM_TeamMembership(
            user_id=user_id,
            team_id=team_id,
            litellm_budget_table=LiteLLM_BudgetTable(rpm_limit=8 if database_value else 3),
        )

    team_loader: Final = AsyncMock(side_effect=_get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_object", team_loader)
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(side_effect=_get_team_membership))
    monkeypatch.setattr(auth_checks, "_check_team_member_budget", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    auth: Final = personal_key_owner_teams.model_copy(update={"requires_fresh_policy": strict})

    billed: Final = await AgentRequestHandler.personal_key_agent_billing_auth(auth, "agent-b", strict=strict)

    assert (billed.team_rpm_limit, billed.team_member_rpm_limit, billed.team_metadata) == (
        expected_team_rpm,
        expected_member_rpm,
        expected_metadata,
    )
    assert all(call.kwargs["check_db_only"] is strict for call in team_loader.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_agent_billing_carries_team_rate_limits(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.models.budget import LiteLLM_BudgetTable
    from litellm.models.team_membership import LiteLLM_TeamMembership
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.hooks.parallel_request_limiter_v3 import PROXY_MaxParallelRequestsHandler_v3, run_scoped
    from litellm.proxy.utils import InternalUsageCache

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            team_alias=f"alias-{team_id}",
            organization_id=f"org-{team_id}",
            rpm_limit=1 if team_id == "team-b" else None,
            models=["team-only-model"] if team_id == "team-b" else [],
            metadata={"team_private": True} if team_id == "team-b" else None,
            object_permission_id=f"perm-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
            ),
        )

    membership: Final = LiteLLM_TeamMembership(
        user_id="alice",
        team_id="team-b",
        litellm_budget_table=LiteLLM_BudgetTable(rpm_limit=2),
    )
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=membership))

    billed: Final = await AgentRequestHandler.personal_key_agent_billing_auth(personal_key_owner_teams, "agent-b")
    assert (billed.team_id, billed.org_id, billed.team_rpm_limit, billed.team_member_rpm_limit) == (
        "team-b",
        "org-team-b",
        1,
        2,
    )
    assert billed.team_models == personal_key_owner_teams.team_models
    assert billed.team_metadata == {"team_private": True}
    assert billed.team_object_permission == personal_key_owner_teams.team_object_permission
    assert (personal_key_owner_teams.team_id, personal_key_owner_teams.team_rpm_limit) == (None, None)

    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(DualCache()))
    descriptors: Final = (await run_scoped(limiter, billed, {}, {"kind": "request"}, {"kind": "build"})).descriptors
    team_limits: Final = tuple(
        (descriptor["key"], descriptor["value"], descriptor["rate_limit"]["requests_per_unit"])
        for descriptor in descriptors
        if descriptor["key"] in {"team", "team_member"}
    )
    assert team_limits == (("team", "team-b", 1), ("team_member", "team-b:alice", 2))


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_agent_billing_auth_returns_non_personal_key_unchanged(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    team_key: Final = personal_key_owner_teams.model_copy(update={"team_id": "team-a"})
    assert await AgentRequestHandler.personal_key_agent_billing_auth(team_key, "agent-a") is team_key


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_teamless_delegate_keeps_its_billing_context(personal_key_owner_teams: UserAPIKeyAuth) -> None:
    caller: Final = personal_key_owner_teams
    caller.bind_delegated_user()
    assert await AgentRequestHandler.personal_key_agent_billing_auth(caller, "agent-a", strict=True) is caller


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-open")], indirect=True)
async def test_personal_key_non_strict_agent_check_denies_ungranted_agent(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.agent_endpoints.identity_store import AgentIdentityStore

    monkeypatch.setattr(AgentIdentityStore, "agent", AsyncMock(return_value=None))
    assert await AgentRequestHandler.is_agent_allowed("agent-b", personal_key_owner_teams) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True], ids=["non-strict", "strict"])
@pytest.mark.parametrize(
    "team_a_agents, expected",
    [
        (("agent-a",), RestrictedAgentAccess(frozenset({"agent-a"}))),
        ((), RestrictedAgentAccess(frozenset())),
    ],
    ids=["eligible-grant", "eligible-unrestricted"],
)
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
@pytest.mark.usefixtures("rust_auth_stores")
async def test_unreadable_withheld_team_only_adds_conservative_agent_restriction(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
    team_a_agents: tuple[str, ...],
    expected: AgentAccess,
    strict: bool,
) -> None:
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        if team_id == "team-b":
            return LiteLLM_TeamTable(team_id=team_id, blocked=True, object_permission_id=f"perm-{team_id}")
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(team_a_agents),
                agent_access_groups=[],
            ),
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)

    assert (
        await AgentRequestHandler._personal_key_owner_team_agent_access(personal_key_owner_teams, strict=strict)
        == expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
@pytest.mark.usefixtures("rust_auth_stores")
async def test_unreadable_eligible_owner_team_still_raises_in_strict_agent_access(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from fastapi import HTTPException
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(team_id=team_id, object_permission_id=f"perm-{team_id}")

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)

    with pytest.raises(HTTPException, match="policy is unavailable") as denied:
        await AgentRequestHandler._personal_key_owner_team_agent_access(personal_key_owner_teams, strict=True)
    assert denied.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-open")], indirect=True)
async def test_personal_key_unreadable_owner_team_does_not_make_access_unrestricted(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.agent_endpoints.identity_store import AgentIdentityStore
    from litellm.proxy.auth import auth_checks

    get_team_object = auth_checks.get_team_object

    async def fail_team_a_lookup(team_id: str, **_: object) -> LiteLLM_TeamTable:
        if team_id == "team-a":
            raise RuntimeError("team lookup failed")
        return await get_team_object(
            team_id=team_id,
            prisma_client=proxy_server.prisma_client,
            user_api_key_cache=proxy_server.user_api_key_cache,
            parent_otel_span=personal_key_owner_teams.parent_otel_span,
            proxy_logging_obj=proxy_server.proxy_logging_obj,
        )

    monkeypatch.setattr(auth_checks, "get_team_object", fail_team_a_lookup)
    monkeypatch.setattr(AgentIdentityStore, "agent", AsyncMock(return_value=None))

    assert await AgentRequestHandler.resolve_agent_access(personal_key_owner_teams) == RestrictedAgentAccess(
        frozenset()
    )
    assert await AgentRequestHandler.is_agent_allowed("agent-b", personal_key_owner_teams) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-open",)], indirect=True)
async def test_personal_key_all_unrestricted_owner_teams_remain_unrestricted(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    assert await AgentRequestHandler.resolve_agent_access(personal_key_owner_teams) == UnrestrictedAgentAccess()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", UI_TEAM_ID)], indirect=True)
async def test_personal_key_ui_team_does_not_expand_agent_access(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    assert await AgentRequestHandler.resolve_key_team_agent_access(personal_key_owner_teams) == RestrictedAgentAccess(
        frozenset({"agent-a"})
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_over_budget_team_grants_no_agent_access(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        team: Final = LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id=f"org-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=list(_PERSONAL_KEY_TEAM_AGENTS[team_id]),
            ),
        )
        if team_id == "team-b":
            return team.model_copy(update={"max_budget": 1, "spend": 5})
        return team

    async def _spend_from_fallback(*, fallback_spend: float, **_: object) -> float:
        return fallback_spend

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "get_current_spend", _spend_from_fallback)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "budget_alerts", AsyncMock())
    assert await AgentRequestHandler.resolve_key_team_agent_access(personal_key_owner_teams) == RestrictedAgentAccess(
        frozenset({"agent-a"})
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [False, True], ids=["over-budget", "blocked"])
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-open")], indirect=True)
async def test_personal_key_withheld_restricted_owner_team_denies_all_agents(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
    blocked: bool,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        if team_id == "team-open":
            return LiteLLM_TeamTable(team_id=team_id)
        team: Final = LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=["agent-a"],
            ),
        )
        if blocked:
            return team.model_copy(update={"blocked": True})
        return team.model_copy(update={"max_budget": 1, "spend": 5})

    async def _spend_from_fallback(*, fallback_spend: float, **_: object) -> float:
        return fallback_spend

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "get_current_spend", _spend_from_fallback)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "budget_alerts", AsyncMock())

    access: Final = await AgentRequestHandler.resolve_agent_access(personal_key_owner_teams)

    assert access == RestrictedAgentAccess(frozenset())
    assert isinstance(access, RestrictedAgentAccess)
    assert "agent-a" not in access.agent_ids
    assert "agent-b" not in access.agent_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-x", "team-open")], indirect=True)
async def test_personal_key_unrestricted_over_budget_team_stays_unrestricted(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        if team_id == "team-open":
            return LiteLLM_TeamTable(team_id=team_id)
        return LiteLLM_TeamTable(team_id=team_id, max_budget=1, spend=5)

    async def _spend_from_fallback(*, fallback_spend: float, **_: object) -> float:
        return fallback_spend

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "get_current_spend", _spend_from_fallback)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "budget_alerts", AsyncMock())

    assert await AgentRequestHandler.resolve_agent_access(personal_key_owner_teams) == UnrestrictedAgentAccess()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_window_budget_team_is_not_an_owner_grant(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            budget_limits=(
                [{"budget_duration": "24h", "max_budget": 5.0, "reset_at": None}] if team_id == "team-b" else []
            ),
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(proxy_server, "get_current_spend", AsyncMock(return_value=5.0))
    allowed: Final = await auth_checks.personal_key_owner_teams(
        valid_token=personal_key_owner_teams,
        prisma_client=proxy_server.prisma_client,
        user_api_key_cache=proxy_server.user_api_key_cache,
        proxy_logging_obj=proxy_server.proxy_logging_obj,
    )
    assert tuple(team.team_id for team in allowed) == ("team-a",)


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_strict_personal_key_agent_access_reads_owner_teams_from_the_database(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    """Invocation (strict) must see a revoke at once, so the owner's teams are read with check_db_only
    like the team-key branch, while listing keeps the cached read."""
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    seen: Final[list[bool]] = []  # mutable-ok: records each read mode

    async def _get_team_object(team_id: str, **kwargs: object) -> LiteLLM_TeamTable:
        seen.append(bool(kwargs.get("check_db_only")))
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}", agents=["agent-a"]
            ),
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    await AgentRequestHandler._get_allowed_agents_for_team(personal_key_owner_teams, strict=True)
    await AgentRequestHandler._get_allowed_agents_for_team(personal_key_owner_teams, strict=False)
    assert seen == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_invocation_uses_fresh_owner_team_membership(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.agent_endpoints.identity_store import AgentIdentityStore
    from litellm.proxy.auth import auth_checks

    async def _get_user_object(**kwargs: object) -> LiteLLM_UserTable:
        return LiteLLM_UserTable(
            user_id="alice",
            teams=[] if bool(kwargs.get("check_db_only")) else ["team-a"],
        )

    monkeypatch.setattr(auth_checks, "get_user_object", _get_user_object)
    monkeypatch.setattr(AgentIdentityStore, "agent", AsyncMock(return_value=None))
    cached_auth: Final = personal_key_owner_teams.model_copy(update={"requires_fresh_policy": False})
    fresh_auth: Final = personal_key_owner_teams.model_copy(update={"requires_fresh_policy": True})

    assert await AgentRequestHandler.is_agent_allowed("agent-a", fresh_auth) is False
    assert await AgentRequestHandler.is_agent_allowed("agent-a", cached_auth) is True


@pytest.mark.asyncio
async def test_owner_team_agent_grant_lookup_returns_policy_unavailable_value() -> None:
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentPolicyUnavailable

    team: Final = LiteLLM_TeamTable(team_id="team-unreadable", object_permission_id="perm-unreadable")

    assert await AgentRequestHandler._owner_team_agent_grants(team, strict=True) == AgentPolicyUnavailable(
        team_id="team-unreadable"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_keyless_grant_source_of_the_owner_does_not_inherit_its_teams(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    """The direct-grant source of an admitted subject has the owner's user_id, no team and no api_key.
    It must keep its pre-flag resolution, or a delegated token scoped to team-a reaches agent-b."""
    source: Final = UserAPIKeyAuth(user_id=personal_key_owner_teams.user_id, team_id=None)
    assert await AgentRequestHandler.resolve_key_team_agent_access(source) == UnrestrictedAgentAccess()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_agent_access_is_unchanged_when_flag_off(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", False)
    assert (
        await AgentRequestHandler.resolve_key_team_agent_access(personal_key_owner_teams) == UnrestrictedAgentAccess()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_team_key_agent_access_ignores_its_owner_other_teams(personal_key_owner_teams: UserAPIKeyAuth) -> None:
    from litellm.proxy.auth import auth_checks

    team_key: Final = personal_key_owner_teams.model_copy(update={"team_id": "team-b"})
    assert await AgentRequestHandler.resolve_key_team_agent_access(team_key) == RestrictedAgentAccess(
        frozenset({"agent-b"})
    )
    auth_checks.get_user_object.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "personal_key_owner_teams", [("team-a", "team-grouped"), ("team-a", "team-unreadable")], indirect=True
)
async def test_owner_team_whose_grants_cannot_be_read_grants_no_agent(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    assert await AgentRequestHandler.resolve_key_team_agent_access(personal_key_owner_teams) == RestrictedAgentAccess(
        frozenset({"agent-a"})
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_agent_access_is_denied_when_owner_teams_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(
        auth_checks, "personal_key_owner_teams_with_status", AsyncMock(side_effect=RuntimeError("db down"))
    )
    assert await AgentRequestHandler.resolve_agent_access(personal_key_owner_teams) == RestrictedAgentAccess(
        frozenset()
    )
